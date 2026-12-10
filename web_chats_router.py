"""web_chats_router.py — chat history for the OOOR website.

Every route needs `Authorization: Bearer <Firebase ID token>` and only ever touches that user's own data.

  GET    /web/app-chat?limit=50&before=<ms>   the user's chat FROM THE APP (users/{uid}/chat_history), newest first
  GET    /web/chats                           the website chats: [{id,title,createdAt,updatedAt,count}]
  GET    /web/chats/{id}                      one website chat with its messages
  PUT    /web/chats/{id}                      create / replace: {title, messages:[...], createdAt?}
  DELETE /web/chats/{id}

Website chats live in users/{uid}/web_chats/{id}. `msgs` is stored as one JSON string so nested arrays
(blocks, segments) never hit Firestore's nested-array rules, and the size is capped below the 1 MB doc limit.
"""
import datetime
import json
import re
import time
from typing import Any, List, Optional

import firebase_config  # noqa: F401  (initialises firebase_admin)
from fastapi import APIRouter, Header, HTTPException
from firebase_admin import auth as fb_auth
from firebase_admin import firestore
from pydantic import BaseModel, Field

router = APIRouter(prefix="/web")

MAX_APP_PAGE = 100
MAX_CHATS = 200
MAX_MSGS_BYTES = 800_000          # stay well under Firestore's 1 MiB document limit
MAX_TITLE = 80
_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def _uid(authorization: Optional[str]) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Sign in first")
    try:
        return fb_auth.verify_id_token(authorization.split(" ", 1)[1].strip())["uid"]
    except Exception:
        raise HTTPException(status_code=401, detail="Session expired. Sign in again.")


def _user(uid: str):
    return firestore.client().collection("users").document(uid)


def to_wire(value: Any) -> Any:
    """Firestore value -> plain JSON. Timestamps become epoch milliseconds (what the app's models use)."""
    if isinstance(value, datetime.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=datetime.timezone.utc)
        return int(value.timestamp() * 1000)
    if isinstance(value, dict):
        return {str(k): to_wire(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_wire(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _ms(value: Any) -> int:
    w = to_wire(value)
    return int(w) if isinstance(w, (int, float)) else 0


def _check_id(chat_id: str) -> str:
    if not _ID.match(chat_id or ""):
        raise HTTPException(status_code=400, detail="Bad chat id")
    return chat_id


# ── the app's own chat (read only) ──────────────────────────────────────────
@router.get("/app-chat")
def app_chat(limit: int = 50, before: Optional[int] = None, authorization: Optional[str] = Header(default=None)):
    uid = _uid(authorization)
    limit = max(1, min(int(limit), MAX_APP_PAGE))
    q = _user(uid).collection("chat_history").order_by("timestamp", direction=firestore.Query.DESCENDING)
    if before:
        q = q.where("timestamp", "<", datetime.datetime.fromtimestamp(int(before) / 1000, tz=datetime.timezone.utc))
    docs = list(q.limit(limit + 1).stream())
    has_more = len(docs) > limit
    out = []
    for d in docs[:limit]:
        data = to_wire(d.to_dict() or {})
        data["id"] = d.id
        # secrets of the running job are not for the browser
        for k in ("approval", "approvalDecision", "cancelRequested", "charge"):
            data.pop(k, None)
        out.append(data)
    return {"messages": out, "hasMore": has_more}


# ── website chats ───────────────────────────────────────────────────────────
class ChatBody(BaseModel):
    title: str = ""
    messages: List[Any] = Field(default_factory=list)
    createdAt: Optional[int] = None


@router.get("/chats")
def list_chats(authorization: Optional[str] = Header(default=None)):
    uid = _uid(authorization)
    docs = (_user(uid).collection("web_chats").order_by("updatedAt", direction=firestore.Query.DESCENDING)
            .limit(MAX_CHATS).stream())
    out = []
    for d in docs:
        x = d.to_dict() or {}
        out.append({"id": d.id, "title": x.get("title") or "", "createdAt": _ms(x.get("createdAt")),
                    "updatedAt": _ms(x.get("updatedAt")), "count": int(x.get("count") or 0)})
    return {"chats": out}


@router.get("/chats/{chat_id}")
def get_chat(chat_id: str, authorization: Optional[str] = Header(default=None)):
    uid = _uid(authorization)
    snap = _user(uid).collection("web_chats").document(_check_id(chat_id)).get()
    if not snap.exists:
        raise HTTPException(status_code=404, detail="Chat not found")
    x = snap.to_dict() or {}
    try:
        msgs = json.loads(x.get("msgs") or "[]")
    except ValueError:
        msgs = []
    return {"id": snap.id, "title": x.get("title") or "", "createdAt": _ms(x.get("createdAt")),
            "updatedAt": _ms(x.get("updatedAt")), "messages": msgs}


@router.put("/chats/{chat_id}")
def put_chat(chat_id: str, body: ChatBody, authorization: Optional[str] = Header(default=None)):
    uid = _uid(authorization)
    _check_id(chat_id)
    msgs = json.dumps(body.messages, separators=(",", ":"), default=str)
    if len(msgs.encode("utf-8")) > MAX_MSGS_BYTES:
        raise HTTPException(status_code=413, detail="This chat is too long to sync. Export it and start a new one.")
    now = int(time.time() * 1000)
    _user(uid).collection("web_chats").document(chat_id).set({
        "title": (body.title or "").strip()[:MAX_TITLE],
        "msgs": msgs,
        "count": len(body.messages),
        "createdAt": int(body.createdAt or now),
        "updatedAt": now,
    })
    return {"ok": True, "updatedAt": now}


@router.delete("/chats/{chat_id}")
def delete_chat(chat_id: str, authorization: Optional[str] = Header(default=None)):
    uid = _uid(authorization)
    _user(uid).collection("web_chats").document(_check_id(chat_id)).delete()
    return {"ok": True}



# ── AI settings shared with the app: users/{uid}/ai_config/settings ──────────
# web_search (bool, default true) and supported_links (list of https:// strings) are the same fields the app's
# options sheet reads and writes, so a change on the website shows up in the app and the other way round.
class AiSettingsBody(BaseModel):
    webSearch: Optional[bool] = None
    supportedLinks: Optional[List[str]] = None


class AddLinksBody(BaseModel):
    text: str = Field(..., max_length=20000)


def _settings_ref(uid: str):
    return _user(uid).collection("ai_config").document("settings")


def _read_settings(uid: str) -> dict:
    import gpt2_approvals
    d = {}
    snap = _settings_ref(uid).get()
    if snap.exists:
        d = snap.to_dict() or {}
    ws = d.get("web_search")
    return {"webSearch": ws if isinstance(ws, bool) else True,
            "supportedLinks": gpt2_approvals.normalize_links(d.get("supported_links"))}


def add_supported_link(uid: str, target: str) -> None:
    """Used by the approval flow's "Allow and add to supported pages"."""
    import gpt2_approvals
    from web_stream_helpers import link_to_remember
    cur = _read_settings(uid)["supportedLinks"]
    new = gpt2_approvals.normalize_links(cur + [link_to_remember(target)])
    _settings_ref(uid).set({"supported_links": new}, merge=True)
    gpt2_approvals._links_cache.pop(uid, None)


@router.get("/ai-settings")
def get_ai_settings(authorization: Optional[str] = Header(default=None)):
    return _read_settings(_uid(authorization))


@router.put("/ai-settings")
def put_ai_settings(body: AiSettingsBody, authorization: Optional[str] = Header(default=None)):
    import gpt2_approvals
    uid = _uid(authorization)
    upd: dict = {}
    if body.webSearch is not None:
        upd["web_search"] = bool(body.webSearch)
    if body.supportedLinks is not None:
        upd["supported_links"] = gpt2_approvals.normalize_links(body.supportedLinks)
    if upd:
        _settings_ref(uid).set(upd, merge=True)
        gpt2_approvals._links_cache.pop(uid, None)
    return _read_settings(uid)


@router.post("/supported-links")
def add_supported_links(body: AddLinksBody, authorization: Optional[str] = Header(default=None)):
    """Paste one or more links. Returns {added, supportedLinks}; added == 0 means "No valid links found"."""
    import gpt2_approvals
    uid = _uid(authorization)
    cur = _read_settings(uid)["supportedLinks"]
    found = gpt2_approvals.normalize_links(body.text)
    merged = gpt2_approvals.normalize_links(cur + found)
    added = max(0, len(merged) - len(cur))
    if found and added:
        _settings_ref(uid).set({"supported_links": merged}, merge=True)
        gpt2_approvals._links_cache.pop(uid, None)
    return {"added": added, "valid": len(found), "supportedLinks": merged}


# ── like / dislike + the AI disclaimer: same Firestore layout the app uses ───
#   users/{uid}/message_feedback/{messageId} = {type: "like"|"dislike", updatedAt}
#   performance/{auto}                        = {feedback, reason, suggestions, question, aiAnswer, timestamp}
#   disclaimer_test/main                      = {txt, sub_txt, cat_url}
class FeedbackBody(BaseModel):
    type: str = Field(..., pattern="^(like|dislike)$")
    reason: str = Field("", max_length=200)
    suggestions: str = Field("", max_length=2000)
    question: str = Field("", max_length=4000)
    answer: str = Field("", max_length=20000)


@router.get("/feedback")
def get_feedback(authorization: Optional[str] = Header(default=None)):
    uid = _uid(authorization)
    out = {}
    for d in _user(uid).collection("message_feedback").limit(2000).stream():
        t = (d.to_dict() or {}).get("type")
        if t in ("like", "dislike"):
            out[d.id] = t
    return {"feedback": out}


@router.put("/feedback/{message_id}")
def put_feedback(message_id: str, body: FeedbackBody, authorization: Optional[str] = Header(default=None)):
    uid = _uid(authorization)
    if not _ID.match(message_id):
        raise HTTPException(status_code=400, detail="Bad message id")
    ref = _user(uid).collection("message_feedback").document(message_id)
    if ref.get().exists:
        return {"ok": True, "already": True}        # like the app: one vote per reply
    ref.set({"type": body.type, "updatedAt": firestore.SERVER_TIMESTAMP})
    firestore.client().collection("performance").add({
        "feedback": body.type, "reason": body.reason, "suggestions": body.suggestions,
        "question": body.question, "aiAnswer": body.answer, "timestamp": firestore.SERVER_TIMESTAMP,
        "source": "web", "uid": uid,
    })
    return {"ok": True}


@router.get("/disclaimer")
def get_disclaimer(authorization: Optional[str] = Header(default=None)):
    _uid(authorization)
    d = {}
    try:
        snap = firestore.client().collection("disclaimer_test").document("main").get()
        d = snap.to_dict() or {} if snap.exists else {}
    except Exception:
        d = {}
    return {"text": (d.get("txt") or "").strip(), "subText": d.get("sub_txt") or "", "url": d.get("cat_url") or ""}
