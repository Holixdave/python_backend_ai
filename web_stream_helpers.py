"""web_stream_helpers.py — small, dependency-free pieces the website's /ai-query-stream path needs.

Kept free of fastapi / firebase imports on purpose so it can be unit-tested anywhere
(tests/test_web_stream_helpers.py).

  chat_title(text, fileNames)   a short title for a brand-new web chat (sent as the SSE `title` event)
  fallback_name(taken)          two random letters like "CT", "Mi", "nb" — never one already in `taken`
  ApprovalBroker                lets the stream's worker thread ask the website "Allow / Deny?" and wait
                                for POST /ai-approval to answer (same fail-closed rules as gpt2_approvals)
"""
import random
import re
import string
import threading
import time
import uuid
from typing import Dict, Iterable, Optional

# ── titles ──────────────────────────────────────────────────────────────────
TITLE_MAX_CHARS = 48
TITLE_MAX_WORDS = 7

_LEADING_FILLER = re.compile(
    r"^(?:hey|hi|hello|yo|please|pls|plz|kindly|ooor|can you|could you|would you|will you|"
    r"i want you to|i need you to|i want to|i need to|help me|i would like to|tell me|show me)\b[\s,:-]*",
    re.I,
)
_URL = re.compile(r"https?://\S+")
_SPACES = re.compile(r"\s+")
_ATTACH_NOTE = re.compile(r"\[Attached files saved in my workspace:.*?\]", re.S)


def chat_title(text: str, file_names: Optional[Iterable[str]] = None) -> str:
    """A tidy title from the user's first message. "" when there is nothing usable (caller then uses fallback_name)."""
    t = _ATTACH_NOTE.sub(" ", text or "")
    t = _URL.sub(" ", t)
    t = _SPACES.sub(" ", t).strip()
    # drop up to two stacked greetings/fillers: "hey please can you ..."
    for _ in range(3):
        stripped = _LEADING_FILLER.sub("", t).strip()
        if stripped == t:
            break
        t = stripped
    # first sentence / line only
    t = re.split(r"[\n.!?]", t, maxsplit=1)[0].strip(" -:,;\"'`*#>")
    words = t.split(" ")
    if len(words) > TITLE_MAX_WORDS:
        t = " ".join(words[:TITLE_MAX_WORDS])
    if len(t) > TITLE_MAX_CHARS:
        t = t[:TITLE_MAX_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:-") or t[:TITLE_MAX_CHARS]
    if len(t) < 2:
        names = [n for n in (file_names or []) if n]
        t = names[0] if names else ""
    t = t.strip()
    return (t[0].upper() + t[1:]) if t else ""


# ── two-letter fallback name ─────────────────────────────────────────────────
_UP = string.ascii_uppercase
_LOW = string.ascii_lowercase


def fallback_name(taken: Iterable[str] = ()) -> str:
    """Two letters, random every call: "CT", "Mi", "nb" ... Never equal (ignoring case) to anything in `taken`."""
    used = {str(x).strip().lower() for x in (taken or [])}
    # 26*26 = 676 case-insensitive combinations; if somehow all are used, accept a repeat rather than loop forever.
    for _ in range(400):
        style = random.choice(("CT", "Mi", "nb"))      # all caps, Capitalised, all lower
        a, b = random.choice(_LOW), random.choice(_LOW)
        name = {"CT": a.upper() + b.upper(), "Mi": a.upper() + b, "nb": a + b}[style]
        if name.lower() not in used:
            return name
    return random.choice(_UP) + random.choice(_LOW)


# ── approvals over the open stream ───────────────────────────────────────────
ALLOW, ALLOW_ADD, DENY = "allow", "allow_add", "deny"
TIMEOUT, CANCELLED = "timeout", "cancelled"
_VALID = {ALLOW, ALLOW_ADD, DENY}


class ApprovalBroker:
    """One per process. The worker thread calls ask(); the HTTP route calls answer().

    Fails closed: anything that is not an explicit allow (deny, expiry, client left) is "not approved".
    An answer only counts when it comes from the SAME user the request was shown to.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._pending: Dict[str, dict] = {}

    def ask(self, uid: str, spec: dict, emit, stop: Optional[threading.Event] = None,
            default_timeout_s: int = 120, on_add=None) -> str:
        approval_id = uuid.uuid4().hex[:16]
        timeout_s = max(10, int(spec.get("timeoutS") or default_timeout_s))
        now = int(time.time() * 1000)
        card = {
            "type": "approval",
            "id": approval_id, "kind": spec.get("kind") or "fetch", "tool": spec.get("tool"),
            "title": spec.get("title") or "", "target": spec.get("target") or "", "why": spec.get("why") or "",
            "risk": spec.get("risk", "normal"), "allowAdd": bool(spec.get("allowAdd")),
            "status": "pending", "createdAt": now, "expiresAt": now + timeout_s * 1000,
        }
        for k in ("diff", "notebook", "noteId"):
            if spec.get(k) is not None:
                card[k] = spec[k]
        slot = {"uid": uid, "event": threading.Event(), "decision": None}
        with self._lock:
            self._pending[approval_id] = slot
        try:
            emit(card)
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                if stop is not None and stop.is_set():
                    result = CANCELLED
                    emit({"type": "approval_closed", "id": approval_id, "status": "cancelled"})
                    return result
                if slot["event"].wait(timeout=0.5):
                    d = slot["decision"]
                    result = d if d in _VALID else DENY
                    if result == ALLOW_ADD and on_add and card["target"]:
                        try:            # "Allow and add": remember the link in the user's supported list
                            on_add(uid, card["target"])
                        except Exception as e:
                            print(f"[WEB-APPROVAL] could not save supported link: {type(e).__name__}: {e}")
                    emit({"type": "approval_closed", "id": approval_id,
                          "status": "approved" if result in (ALLOW, ALLOW_ADD) else "denied"})
                    return result
            emit({"type": "approval_closed", "id": approval_id, "status": "expired"})
            return TIMEOUT
        finally:
            with self._lock:
                self._pending.pop(approval_id, None)

    def answer(self, uid: str, approval_id: str, decision: str) -> bool:
        """True when a waiting request of this user took the answer."""
        if decision not in _VALID:
            return False
        with self._lock:
            slot = self._pending.get(approval_id)
            if not slot or slot["uid"] != uid or slot["event"].is_set():
                return False
            slot["decision"] = decision
            slot["event"].set()
            return True


broker = ApprovalBroker()


# ── supported links: port of the app's SupportedLinksService.linkToRemember ───
_GH = re.compile(r"^https?://(?:www\.)?github\.com/([^/?#\s]+)/([^/?#\s]+)", re.I)


def link_to_remember(target: str) -> str:
    """GitHub links are remembered as https://github.com/owner/repo, anything else as the exact target."""
    t = (target or "").strip()
    m = _GH.match(t)
    if m:
        repo = m.group(2)
        if repo.lower().endswith(".git"):
            repo = repo[:-4]
        return f"https://github.com/{m.group(1)}/{repo}"
    return t
