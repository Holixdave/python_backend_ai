#!/usr/bin/env python3
# gpt2_functions.py — helper/tool functions used by gpt2_test.py
# ─────────────────────────────────────────────────────────────────────────────
# Split out of gpt2_test.py to keep that file to just config + the 3 public
# entry points (ask_gpt2, ask_gpt2_stream, _ask_gpt2_core). Everything below
# is pure content moved verbatim — no logic was changed in this split.
#
# Contains: web search chain, image search chain, intent classifier,
# reasoning/formatting helpers, provider-chain callers, vision helper,
# unsure-answer detection, and the file-build tool.
# ─────────────────────────────────────────────────────────────────────────────

import os
import datetime as _dtm
import re
import time
import json
import random
import requests
from typing import Optional
from bs4 import BeautifulSoup
# Pulled back from gpt2_test.py — see the note over the matching import
# there for why this is safe despite being circular.
from gpt2_test import (
    GROQ_API_KEY,
    BRAVE_API_KEY,
    TAVILY_API_KEY,
    TEXT_PROVIDERS,
    VISION_PROVIDERS,
    MAX_RETRIES_PER_PROVIDER,
    RETRY_BASE_DELAY,
    REQUEST_TIMEOUT,
    REASONING_STEP_ICONS,
)
# gpt2_sandbox has no imports back into gpt2_functions/gpt2_test, so this
# is a plain one-directional import — no circularity risk like the one
# above. Reused here so remove_background/create_image share the exact
# same shared, persistent install directory and install logic run_code
# uses, instead of each tool inventing its own pip-install path.
from gpt2_sandbox import _ensure_packages, PACKAGE_INSTALL_DIR


from prompts import INTENT_SYSTEM_PROMPT
import firebase_config  # noqa: F401 (ensures firebase_admin is initialized)
from firebase_admin import firestore

# ---------------------------------------------------------------------------
# WEB SEARCH — multi-engine fallback chain (ddgs -> Brave -> Tavily)
# ---------------------------------------------------------------------------
# Only used by the keyword FALLBACK (when the intent classifier call fails).
# Trimmed: "show me", "get me", "today", "current", "2025/2026", "result",
# "website" fired on ordinary chat/code/design requests and caused junk searches.
from search_query import (  # noqa: F401  (re-exported: other modules import these from here)
    SEARCH_TRIGGER_KEYWORDS, is_meaningful_query, needs_web_search, build_search_query,
    LONG_PROMPT_CHARS, is_long_prompt, instruction_zone,
)


def _search_ddgs(query: str, max_results: int):
    from ddgs import DDGS
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))
    return [
        {"title": r.get("title", "N/A"), "href": r.get("href", ""), "body": r.get("body", "")}
        for r in results
    ]


def _search_brave(query: str, max_results: int):
    if not BRAVE_API_KEY:
        return None
    resp = requests.get(
        "https://api.search.brave.com/res/v1/web/search",
        headers={"Accept": "application/json", "X-Subscription-Token": BRAVE_API_KEY},
        params={"q": query, "count": max_results},
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    items = data.get("web", {}).get("results", [])[:max_results]
    return [
        {"title": it.get("title", "N/A"), "href": it.get("url", ""), "body": it.get("description", "")}
        for it in items
    ]


def _search_tavily(query: str, max_results: int):
    if not TAVILY_API_KEY:
        return None
    resp = requests.post(
        "https://api.tavily.com/search",
        json={"api_key": TAVILY_API_KEY, "query": query, "max_results": max_results},
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    items = data.get("results", [])[:max_results]
    return [
        {"title": it.get("title", "N/A"), "href": it.get("url", ""), "body": it.get("content", "")}
        for it in items
    ]


def _search_ddgs_images(query: str, max_results: int = 200):
    """
    Fetch up to 200 image candidates from DDGS.
    These are only candidates—they must still be verified by the vision model.
    """
    from ddgs import DDGS

    seen = set()
    images = []

    with DDGS() as ddgs:
        for r in ddgs.images(query, max_results=max_results):
            url = r.get("image")
            if not url or url in seen:
                continue

            seen.add(url)

            images.append({
                "image": url,
                "thumbnail": r.get("thumbnail") or url,
                "title": r.get("title", ""),
                "source": r.get("url") or r.get("source", ""),
            })

    return images

_IMAGE_QUERY_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "for", "and", "or", "to", "with",
    "is", "are", "photo", "photos", "image", "images", "picture", "pictures",
}


def _image_candidate_score(query: str, candidate: dict) -> int:
    """
    Cheap, free relevance pre-check using only text metadata (title + the
    source URL) — no network or vision call needed. Runs BEFORE the
    expensive vision-based _verify_image_relevance, so candidates whose own
    title/URL actually mention the subject get checked first, and results
    with no textual connection at all (e.g. a Maldives-beach travel photo
    for a "laptop" query) sink to the back of the queue instead of eating
    one of verify_image_relevance's limited checks before anything good
    gets a chance. This doesn't throw anything away — a real match can
    still have an unhelpful title — it just reorders so the most promising
    candidates are checked first.
    """
    query_words = {
        w for w in re.findall(r"[a-z0-9]+", query.lower())
        if w not in _IMAGE_QUERY_STOPWORDS and len(w) > 2
    }
    if not query_words:
        return 0
    haystack = f"{candidate.get('title', '')} {candidate.get('source', '')}".lower()
    return sum(1 for w in query_words if w in haystack)


GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_CSE_ID = os.getenv("GOOGLE_CSE_ID")
SERPERAPI_KEY = os.getenv("SERPERAPI_KEY")  # serpapi.com
SERPER_API_KEY = os.getenv("SERPER_API_KEY")  # serper.dev

def _search_google_images(query: str, max_results: int):
    if not (GOOGLE_API_KEY and GOOGLE_CSE_ID):
        return None
    resp = requests.get(
        "https://www.googleapis.com/customsearch/v1",
        params={
            "key": GOOGLE_API_KEY, "cx": GOOGLE_CSE_ID,
            "q": query, "searchType": "image", "num": min(max_results, 10),
        },
        timeout=10,
    )
    resp.raise_for_status()
    items = resp.json().get("items", [])
    return [
        {"image": it["link"], "thumbnail": it.get("image", {}).get("thumbnailLink") or it["link"],
         "title": it.get("title", ""), "source": it.get("image", {}).get("contextLink", "")}
        for it in items
    ] or None

def _search_serpapi_images(query: str, max_results: int):
    if not SERPERAPI_KEY:
        return None
    resp = requests.get(
        "https://serpapi.com/search",
        params={"engine": "google_images", "q": query, "api_key": SERPERAPI_KEY, "num": max_results},
        timeout=10,
    )
    resp.raise_for_status()
    items = resp.json().get("images_results", [])[:max_results]
    return [
        {"image": it.get("original"), "thumbnail": it.get("thumbnail") or it.get("original"),
         "title": it.get("title", ""), "source": it.get("link", "")}
        for it in items
    ] or None

def _search_serper_images(query: str, max_results: int):
    if not SERPER_API_KEY:
        return None
    resp = requests.post(
        "https://google.serper.dev/images",
        headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
        json={"q": query, "num": max_results},
        timeout=10,
    )
    resp.raise_for_status()
    items = resp.json().get("images", [])[:max_results]
    return [
        {"image": it.get("imageUrl"), "thumbnail": it.get("thumbnailUrl") or it.get("imageUrl"),
         "title": it.get("title", ""), "source": it.get("link", "")}
        for it in items
    ] or None

def search_images(query: str, max_results: int = 20):
    for engine_name, engine_fn in (
        ("google", _search_google_images),
        ("serpapi", _search_serpapi_images),
        ("serper", _search_serper_images),
        ("ddgs", lambda q, n: _search_ddgs_images(q, n)),
    ):
        try:
            candidates = engine_fn(query, max_results)
        except Exception as e:
            print(f"[IMAGE SEARCH] {engine_name} failed: {e}")
            continue
        if candidates:
            print(f"[IMAGE SEARCH] succeeded via {engine_name} ({len(candidates)} results)")
            candidates.sort(key=lambda c: _image_candidate_score(query, c), reverse=True)
            return candidates
    print("[IMAGE SEARCH] all engines failed")
    return []


def _fetch_og_image(url: str) -> Optional[str]:
    """
    Pulls a page's own declared preview image (og:image meta tag) — the
    page author's explicit answer to "what image represents this", which
    is a far stronger relevance signal than a blind keyword-matched image
    search. Never raises; a failure here just means falling back to
    search_images() instead.
    """
    if not url:
        return None
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        match = re.search(
            r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']',
            resp.text, re.IGNORECASE,
        )
        if match:
            return match.group(1)
    except Exception as e:
        print(f"[OG_IMAGE] failed for {url}: {e}")
    return None


GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

def search_github(query: str, kind: str = "repositories", max_results: int = 5):
    """
    Search GitHub for repositories or code matching a query.
    kind: "repositories" or "code". Returns a list of dicts.
    """
    headers = {"Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    endpoint = "code" if kind == "code" else "repositories"
    resp = requests.get(
        f"https://api.github.com/search/{endpoint}",
        params={"q": query, "per_page": max_results},
        headers=headers,
        timeout=10,
    )
    resp.raise_for_status()
    items = resp.json().get("items", [])

    if kind == "code":
        return [
            {"path": i["path"], "repo": i["repository"]["full_name"], "url": i["html_url"]}
            for i in items
        ]
    return [
        {"name": i["full_name"], "description": i.get("description", ""),
         "stars": i["stargazers_count"], "url": i["html_url"]}
        for i in items
    ]


def fetch_github_file(repo: str, path: str, ref: str = "main") -> str:
    """
    Fetch a single file's raw text content from a GitHub repo.
    repo: "owner/name", path: file path in repo, ref: branch/commit/tag.
    """
    headers = {"Accept": "application/vnd.github.raw+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    resp = requests.get(
        f"https://api.github.com/repos/{repo}/contents/{path}",
        params={"ref": ref}, headers=headers, timeout=10,
    )
    resp.raise_for_status()
    return resp.text


def fetch_document(url: str, max_chars: int = 15000) -> str:
    """
    Downloads a PDF or Word (.docx) document from a URL and extracts its
    text content. Returns the extracted text, truncated to max_chars.
    Raises a clear error if the file type isn't supported or download fails.
    """
    resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    content_type = resp.headers.get("Content-Type", "").lower()

    is_pdf = "pdf" in content_type or url.lower().endswith(".pdf")
    is_docx = "wordprocessingml" in content_type or url.lower().endswith(".docx")

    if is_pdf:
        import io
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(resp.content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)

    elif is_docx:
        import io
        from docx import Document
        doc = Document(io.BytesIO(resp.content))
        text = "\n".join(p.text for p in doc.paragraphs)

    else:
        raise ValueError(f"Unsupported document type for URL: {url} (content-type: {content_type})")

    text = text.strip()
    if not text:
        return "Document was fetched but no extractable text was found (it may be a scanned/image-based file)."
    return text[:max_chars]


# ---------------------------------------------------------------------------
# USER IDENTITY / MEMORY — reuses the same firebase_config init and
# users/{userid} Firestore structure already established in
# firestore_repository.py (chat history lives at
# users/{userid}/utme26_messages/{auto_id}). These tools read the user's
# own profile doc directly, and add a NEW subcollection
# users/{userid}/ai_notes/{auto_id} for facts the AI jots down about the
# user across conversations — separate from raw chat history, deliberately
# small/curated rather than a full transcript.
# ---------------------------------------------------------------------------

def get_user_profile(userid: str) -> dict:
    """
    Fetch this user's display name from Firestore (users/{userid} doc).
    Checks 'name', 'displayName', 'username' fields in that order —
    whichever is actually set on the account. Returns
    {"name": str|None, "found": bool}. Never raises; a Firestore hiccup
    just means the AI doesn't know the user's name this turn, not a
    broken request.
    """
    if not userid:
        return {"name": None, "found": False}
    try:
        doc = firestore.client().collection("users").document(userid).get()
        if not doc.exists:
            return {"name": None, "found": False}
        data = doc.to_dict() or {}
        name = data.get("name") or data.get("displayName") or data.get("username")
        return {"name": name, "found": bool(name)}
    except Exception as e:
        print(f"[USER_PROFILE] failed for userid={userid!r}: {e}")
        return {"name": None, "found": False}


def web_search_off_note() -> str:
    """
    Short internal status-step line shown while search is disabled by the
    user's own settings — this is the "detail" text inside the collapsible
    Thought Process step, NOT the final visible answer (the final answer
    was already fully AI-written before this — see the note in gpt2_test.py
    around web_search_enabled).

    Generated fresh via a small, cheap model call each time instead of one
    fixed hardcoded string, so it doesn't read as the exact same canned
    line on every single turn for a user who has search off long-term.
    Falls back to one plain fixed line if the model call fails for any
    reason — this is decorative, never worth blocking a turn over.
    """
    messages = [
        {"role": "system", "content": (
            "Write ONE short internal status note, max 12 words, in the "
            "same terse third-person style as status steps like 'Reading "
            "your question...' or 'Writing answer...'. It should convey "
            "that web search is off in the user's settings, so the "
            "assistant is answering from what it already knows. Vary the "
            "exact phrasing each time — don't default to one fixed "
            "sentence. Reply with ONLY the note text, nothing else, no "
            "quotes."
        )},
        {"role": "user", "content": "Write the note now."},
    ]
    try:
        answer, _ = _call_provider_chain(TEXT_PROVIDERS, messages, temperature=0.9, max_tokens=40)
        note = (answer or "").strip().strip('"').strip()
        if note:
            return note
    except Exception as e:
        print(f"[WEB_SEARCH_NOTE] generation failed: {e}")
    return "Web search is off — answering from existing knowledge instead."


def is_web_search_enabled(userid: Optional[str]) -> bool:
    """
    Reads users/{userid}/ai_config/settings.web_search from Firestore — the
    exact doc/field the Flutter app's SmartInputBar toggle reads and writes
    (see _loadWebSearchConfig / _setWebSearchEnabled in smart_input_bar.dart).

    This is the ONE place the backend checks that flag. Every internet-
    touching tool (search_web, search_images, fetch_webpage, search_github,
    fetch_github_file, fetch_document, fetch_page_preview_image) routes
    through here — via gpt2_tools.execute_tool's WEB_TOOLS gate, and via the
    direct calls in gpt2_test.py — before it's allowed to run.

    Defaults to True (search stays on) when there's no userid, the doc/field
    doesn't exist yet, or Firestore errors — matches the frontend's own
    default so a slow/missing doc never silently blocks someone who never
    touched the toggle. Never raises.
    """
    if not userid:
        return True
    try:
        doc = (
            firestore.client()
            .collection("users")
            .document(userid)
            .collection("ai_config")
            .document("settings")
            .get()
        )
        if not doc.exists:
            return True
        enabled = (doc.to_dict() or {}).get("web_search")
        return enabled if isinstance(enabled, bool) else True
    except Exception as e:
        print(f"[WEB_SEARCH_CONFIG] failed for userid={userid!r}: {e}")
        return True


def save_user_note(userid: str, note: str) -> bool:
    """
    Jot down a fact/preference about the user for later recall, stored at
    users/{userid}/ai_notes/{auto_id}. Call this when the user shares
    something worth remembering across conversations (their goals,
    preferences, ongoing projects) — not for routine chat content, which
    is already saved separately by remember_turn(). Never raises; returns
    False on failure so the AI can tell the user it couldn't save it.
    """
    if not userid or not note:
        return False
    try:
        firestore.client().collection("users").document(userid).collection("ai_notes").add({
            "note": note,
            "created_at": firestore.SERVER_TIMESTAMP,
        })
        return True
    except Exception as e:
        print(f"[USER_NOTES] save failed for userid={userid!r}: {e}")
        return False


def get_user_notes(userid: str, limit: int = 20) -> list:
    """
    Retrieve previously saved notes about this user, oldest first. Never
    raises; returns [] on any failure or if nothing's been saved yet.
    """
    if not userid:
        return []
    try:
        docs = (
            firestore.client()
            .collection("users").document(userid)
            .collection("ai_notes")
            .order_by("created_at", direction=firestore.Query.DESCENDING)
            .limit(limit)
            .stream()
        )
        # Each note carries its `id` so edit_note / delete_note / copy_note_to_doc (notebook="memory") can target it.
        notes = [{"id": d.id, "note": (d.to_dict() or {}).get("note")} for d in docs if (d.to_dict() or {}).get("note")]
        notes.reverse()
        return notes
    except Exception as e:
        print(f"[USER_NOTES] fetch failed for userid={userid!r}: {e}")
        return []


def save_study_note(userid: str, content: str, title: str = None) -> bool:
    """
    Save a drafted question/note to the user's JAMB study notebook, stored
    at users/{userid}/study_notes/{auto_id}. Never raises; returns False
    on failure so the AI can tell the user it couldn't save it.
    """
    if not userid or not content:
        return False
    try:
        firestore.client().collection("users").document(userid).collection("study_notes").add({
            "content": content,
            "title": title,
            "timestamp": firestore.SERVER_TIMESTAMP,
        })
        return True
    except Exception as e:
        print(f"[STUDY_NOTES] save failed for userid={userid!r}: {e}")
        return False


def get_study_notes(userid: str, limit: int = 20) -> list:
    """
    List the user's saved study notes, newest first — an INDEX only, not the
    notes themselves: id, title, size and date per note (plus a short preview
    when a note has no title). The AI picks the ones it needs and opens them
    with read_note(note_id). Never raises; returns [] on any failure or if
    nothing's saved yet.
    """
    if not userid:
        return []
    try:
        docs = (
            firestore.client()
            .collection("users").document(userid)
            .collection("study_notes")
            # save_study_note writes "timestamp", not "created_at". Firestore's order_by silently drops every
            # doc that lacks the field, so ordering by "created_at" returned nothing at all.
            .order_by("timestamp", direction=firestore.Query.DESCENDING)
            .limit(limit)
            .stream()
        )
        notes = []
        for d in docs:
            data = d.to_dict() or {}
            content = str(data.get("content") or "")
            if not content:
                continue
            # `id` is what read_note / edit_note / delete_note / copy_note_to_doc take (notebook="study").
            entry = {"id": d.id, "title": data.get("title") or data.get("subject") or None,
                     "chars": len(content), "lines": content.count("\n") + 1}
            ts = data.get("updated_at") or data.get("timestamp")
            if hasattr(ts, "isoformat"):
                entry["saved"] = ts.isoformat()[:16].replace("T", " ")
            if not entry["title"]:                      # untitled: a few words so the AI can tell notes apart
                one_line = " ".join(content.split())
                entry["preview"] = one_line[:60] + ("…" if len(one_line) > 60 else "")
            notes.append(entry)
        return notes
    except Exception as e:
        print(f"[STUDY_NOTES] fetch failed for userid={userid!r}: {e}")
        return []


def schedule_reminder(userid: str, message: str, send_at: str) -> dict:
    """
    Schedule a push-notification reminder for the user at a specific time.
    send_at MUST be a full ISO 8601 datetime string (e.g.
    "2026-08-07T14:00:00") — resolve any relative time ("by 2", "tomorrow
    morning") to a real date/time before calling this. Treated as UTC if
    no timezone is included.

    This only WRITES the reminder to Firestore's top-level
    scheduled_reminders collection — it does NOT send anything itself.
    The separate notifier service (zindryx-notifier, always-on) polls
    that collection every ~60s and delivers any reminder whose send_at
    has passed, using the user's fcmToken stored on their users/{userid}
    doc. Never raises; returns {"success": bool, "error": str|None}.
    """
    if not userid or not message or not send_at:
        return {"success": False, "error": "Missing userid, message, or send_at."}
    try:
        from datetime import datetime, timezone
        dt = datetime.fromisoformat(send_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        firestore.client().collection("scheduled_reminders").add({
            "userid": userid,
            "message": message,
            "send_at": dt,
            "sent": False,
            "created_at": firestore.SERVER_TIMESTAMP,
        })
        return {"success": True, "error": None}
    except Exception as e:
        print(f"[SCHEDULE_REMINDER] failed for userid={userid!r}: {e}")
        return {"success": False, "error": str(e)}


def redisplay_images(images: list) -> list:
    """
    Re-renders a real gallery from images the AI already found earlier in
    THIS conversation — for when the user explicitly says something like
    "don't search again, just show me what you found before." Does NOT
    hit any search engine or the internet at all; it only reshapes
    whatever list of image dicts the AI recalls (e.g. from its own
    [INTERNAL MEMORY NOTE] in earlier history — see main.py's
    _build_memory_reply) into the exact same shape search_images returns,
    so gpt2_test.py's gallery-population logic renders it identically.

    images: list of dicts, each needs at minimum {"image": <url>}.
    "title", "thumbnail", "source" are optional and passed through as-is.
    Malformed/missing-url entries are silently skipped rather than
    raising, since a partial gallery beats a hard failure.
    """
    out = []
    for item in images or []:
        if not isinstance(item, dict):
            continue
        url = item.get("image") or item.get("url")
        if not url:
            continue
        out.append({
            "image": url,
            "thumbnail": item.get("thumbnail") or url,
            "title": item.get("title", ""),
            "source": item.get("source", ""),
        })
    return out


# ---------------------------------------------------------------------------
# PREMIUM IMAGE PROVIDERS — each one is only ever "enabled" because its own
# env var is set in Render, never a hardcoded flag. Add a key on Render ->
# it's live next deploy. Remove/blank it -> it's silently skipped, chain
# just falls through to the next enabled provider. No code change needed
# either way.
# ---------------------------------------------------------------------------
STABILITY_API_KEY = os.getenv("STABILITY_API_KEY")
BFL_API_KEY = os.getenv("BFL_API_KEY")            # Black Forest Labs — Flux
IDEOGRAM_API_KEY = os.getenv("IDEOGRAM_API_KEY")
RECRAFT_API_KEY = os.getenv("RECRAFT_API_KEY")
FLAQ_API_KEY = os.getenv("FLAQ_API_KEY")          # flaq.ai
FLAQ_IMAGE_MODEL = os.getenv("FLAQ_IMAGE_MODEL") or "z-image"

# Free accounts get UNLIMITED image generation (Pollinations) — no quota, no counter.


def _dims_to_aspect(width: int, height: int) -> str:
    """Reduces width/height to the nearest common aspect-ratio string the
    paid providers actually accept (they take 'W:H' tokens, not raw px)."""
    ratio = width / height if height else 1.0
    candidates = {
        "1:1": 1.0, "16:9": 16 / 9, "9:16": 9 / 16,
        "4:3": 4 / 3, "3:4": 3 / 4, "3:2": 3 / 2, "2:3": 2 / 3,
    }
    return min(candidates, key=lambda k: abs(candidates[k] - ratio))


def _wants_text_rendering(prompt: str) -> bool:
    """
    Heuristic only, no extra API/model call: true when the prompt is
    clearly asking for legible words/letters baked INTO the image itself
    (a logo, a sign, a poster with a caption) rather than just describing
    a scene. This is Ideogram's actual strength over the others, so it's
    worth moving to the front of the chain specifically for this case.
    """
    p = prompt.lower()
    triggers = (
        "text that says", "word \"", "words \"", "says \"", "caption",
        "logo with", "sign that says", "typography", "lettering",
        "poster with the text", "banner that says", "quote:",
    )
    return any(t in p for t in triggers)


def _build_image_provider_chain(prompt: str) -> list:
    """
    Enabled-only, prompt-aware ordering of the premium providers. A
    provider whose env key isn't set never appears here at all — it's
    filtered out before the tool loop ever tries to call it, so a missing
    key just means "one less option", never a crash.
    """
    providers = [
        {"name": "flaq", "enabled": bool(FLAQ_API_KEY), "call": _generate_flaq},
        {"name": "flux", "enabled": bool(BFL_API_KEY), "call": _generate_flux},
        {"name": "stability", "enabled": bool(STABILITY_API_KEY), "call": _generate_stability},
        {"name": "ideogram", "enabled": bool(IDEOGRAM_API_KEY), "call": _generate_ideogram},
        {"name": "recraft", "enabled": bool(RECRAFT_API_KEY), "call": _generate_recraft},
    ]
    if _wants_text_rendering(prompt):
        # Ideogram jumps to the front only for this specific case; every
        # other prompt keeps the default Flux -> Stability -> Recraft order.
        providers.sort(key=lambda p: p["name"] != "ideogram")
    return [p for p in providers if p["enabled"]]


def _generate_flaq(prompt: str, aspect_ratio: str = "1:1") -> Optional[str]:
    """Flaq AI: submit a task, then poll until it succeeds or fails."""
    if not FLAQ_API_KEY:
        return None
    headers = {"Authorization": f"Bearer {FLAQ_API_KEY}", "Content-Type": "application/json"}
    width, height = (int(x) for x in aspect_ratio.split(":"))  # Flaq takes a ratio, not pixels
    try:
        submit = requests.post(
            "https://api.flaq.ai/api/v1/image/task",
            headers=headers,
            json={"model_name": FLAQ_IMAGE_MODEL, "prompt": prompt, "width": width, "height": height},
            timeout=30,
        )
        submit.raise_for_status()
        task_id = (submit.json().get("data") or {}).get("task_id")
        if not task_id:
            print(f"[IMAGE] flaq gave no task_id: {submit.text[:200]}")
            return None
        deadline = time.time() + 90
        while time.time() < deadline:
            time.sleep(3)
            poll = requests.get(f"https://api.flaq.ai/api/v1/image/{task_id}", headers=headers, timeout=15)
            poll.raise_for_status()
            data = poll.json().get("data") or {}
            status = data.get("task_status")
            if status == "succeed":
                images = (data.get("task_result") or {}).get("images") or []
                return images[0].get("url") if images else None
            if status == "failed":
                print(f"[IMAGE] flaq failed: {data.get('task_status_msg')}")
                return None
        print("[IMAGE] flaq timed out")
        return None
    except Exception as e:
        print(f"[IMAGE] flaq exception: {e}")
        return None


def _generate_stability(prompt: str, aspect_ratio: str = "1:1") -> Optional[str]:
    """Stability AI 'core' endpoint. Returns raw image bytes on success (it
    has no hosted URL of its own), so the caller still has to upload them
    somewhere — see _host_image_bytes."""
    if not STABILITY_API_KEY:
        return None
    try:
        resp = requests.post(
            "https://api.stability.ai/v2beta/stable-image/generate/core",
            headers={"Authorization": f"Bearer {STABILITY_API_KEY}", "Accept": "image/*"},
            files={"none": ""},  # multipart/form-data is required even with no file
            data={"prompt": prompt, "aspect_ratio": aspect_ratio, "output_format": "png"},
            timeout=60,
        )
        if resp.status_code == 200:
            return _host_image_bytes(resp.content, "png")
        print(f"[IMAGE] stability failed {resp.status_code}: {resp.text[:200]}")
        return None
    except Exception as e:
        print(f"[IMAGE] stability exception: {e}")
        return None


def _generate_flux(prompt: str, aspect_ratio: str = "1:1") -> Optional[str]:
    """Black Forest Labs Flux Pro 1.1 — async submit + poll, returns a
    short-lived hosted URL directly (no upload step needed on our side)."""
    if not BFL_API_KEY:
        return None
    dims = {"1:1": (1024, 1024), "16:9": (1344, 768), "9:16": (768, 1344),
            "4:3": (1184, 880), "3:4": (880, 1184), "3:2": (1216, 832), "2:3": (832, 1216)}
    w, h = dims.get(aspect_ratio, (1024, 1024))
    try:
        submit = requests.post(
            "https://api.bfl.ai/v1/flux-pro-1.1",
            headers={"x-key": BFL_API_KEY, "Content-Type": "application/json"},
            json={"prompt": prompt, "width": w, "height": h},
            timeout=30,
        )
        submit.raise_for_status()
        polling_url = submit.json().get("polling_url")
        if not polling_url:
            return None
        for _ in range(30):  # ~30s max wait
            time.sleep(1)
            poll = requests.get(
                polling_url,
                headers={"x-key": BFL_API_KEY}, timeout=15,
            )
            data = poll.json()
            status = data.get("status")
            if status == "Ready":
                return data.get("result", {}).get("sample")
            if status in ("Error", "Failed", "Content Moderated", "Request Moderated"):
                print(f"[IMAGE] flux status={status}")
                return None
        print("[IMAGE] flux timed out waiting for result")
        return None
    except Exception as e:
        print(f"[IMAGE] flux exception: {e}")
        return None


def _generate_ideogram(prompt: str, aspect_ratio: str = "1:1") -> Optional[str]:
    """Ideogram — best of the four at rendering actual legible text inside
    the image. Returns a hosted URL directly."""
    if not IDEOGRAM_API_KEY:
        return None
    ratio_map = {"1:1": "ASPECT_1_1", "16:9": "ASPECT_16_9", "9:16": "ASPECT_9_16",
                 "4:3": "ASPECT_4_3", "3:4": "ASPECT_3_4", "3:2": "ASPECT_3_2", "2:3": "ASPECT_2_3"}
    try:
        resp = requests.post(
            "https://api.ideogram.ai/generate",
            headers={"Api-Key": IDEOGRAM_API_KEY, "Content-Type": "application/json"},
            json={"image_request": {
                "prompt": prompt,
                "aspect_ratio": ratio_map.get(aspect_ratio, "ASPECT_1_1"),
            }},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["data"][0]["url"]
    except Exception as e:
        print(f"[IMAGE] ideogram exception: {e}")
        return None


def _generate_recraft(prompt: str, aspect_ratio: str = "1:1") -> Optional[str]:
    """Recraft — strongest for design/vector-leaning asks (posters, icons).
    Returns a hosted URL directly."""
    if not RECRAFT_API_KEY:
        return None
    dims = {"1:1": (1024, 1024), "16:9": (1365, 768), "9:16": (768, 1365),
            "4:3": (1024, 768), "3:4": (768, 1024), "3:2": (1024, 683), "2:3": (683, 1024)}
    w, h = dims.get(aspect_ratio, (1024, 1024))
    try:
        resp = requests.post(
            "https://external.api.recraft.ai/v1/images/generations",
            headers={"Authorization": f"Bearer {RECRAFT_API_KEY}"},
            json={"prompt": prompt, "size": f"{w}x{h}"},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["data"][0]["url"]
    except Exception as e:
        print(f"[IMAGE] recraft exception: {e}")
        return None


def _host_image_bytes(image_bytes: bytes, ext: str = "png") -> Optional[str]:
    """
    Only Stability hands back raw bytes instead of a hosted URL, so it's
    the only premium provider that needs this. Reuses the exact same
    Supabase bucket/credentials as _upload_to_supabase (build_file) —
    just a binary body and an image content-type instead of text/plain.
    Falls back to None on any failure so the provider chain just moves on
    to the next enabled provider rather than crashing the request.
    """
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        print("[IMAGE] SUPABASE_URL / SUPABASE_SERVICE_KEY not set — skipping upload")
        return None
    import uuid
    storage_path = f"generated_images/{uuid.uuid4().hex}.{ext}"
    upload_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{storage_path}"
    try:
        resp = requests.post(
            upload_url,
            headers={
                "apikey": SUPABASE_SERVICE_KEY,
                "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
                "Content-Type": f"image/{ext}",
                "x-upsert": "true",
            },
            data=image_bytes,
            timeout=30,
        )
        if resp.status_code not in (200, 201):
            print(f"[IMAGE] Supabase upload failed: {resp.status_code} — {resp.text[:200]}")
            return None
        return f"{SUPABASE_URL}/storage/v1/object/public/{SUPABASE_BUCKET}/{storage_path}"
    except Exception as e:
        print(f"[IMAGE] Supabase upload error: {e}")
        return None


def premium_from_user_doc(data: dict) -> bool:
    """isPremium AND not past premiumExpiry (null expiry = lifetime). The app
    only flips isPremium=false when it next launches, so the server checks the
    expiry itself."""
    if not data.get("isPremium", False):
        return False
    expiry = data.get("premiumExpiry")
    if expiry is not None:
        try:
            from datetime import datetime, timezone
            if expiry < datetime.now(timezone.utc):
                return False
        except Exception:
            pass
    return True


def is_user_premium(userid: Optional[str]) -> bool:
    """
    Single source of truth for the tier. Reads isPremium from the same
    users/{uid} Firestore doc the Flutter PaymentService writes — never from
    the request body, so a client can't fake it. Never raises; any failure
    or missing userid counts as free.

    Free users are NOT gated: generate_image always runs for them (via
    Pollinations). This flag only decides WHICH generator runs and which
    version/tier notes the model is shown.
    """
    if not userid:
        return False
    try:
        data = firestore.client().collection("users").document(userid).get().to_dict() or {}
        return premium_from_user_doc(data)
    except Exception as e:
        print(f"[PREMIUM] check failed for userid={userid!r}: {e}")
        return False


# ── Image editing ─────────────────────────────────────────────────────────
_LAST_IMAGE = {}  # userid -> newest image URL (cleared on restart)
FLAQ_EDIT_MODEL = os.getenv("FLAQ_EDIT_MODEL") or "qwen-image-2.0-edit"
BFL_EDIT_MODEL = os.getenv("BFL_EDIT_MODEL") or "flux-2-pro"


def _is_public_https(url: str) -> bool:
    import ipaddress, socket, urllib.parse
    try:
        parts = urllib.parse.urlparse(url)
        if parts.scheme != "https" or not parts.hostname:
            return False
        return all(ipaddress.ip_address(a[4][0]).is_global for a in socket.getaddrinfo(parts.hostname, 443))
    except Exception:
        return False


def _download_image(url: str) -> Optional[bytes]:
    if not _is_public_https(url):
        return None
    r = requests.get(url, timeout=60, allow_redirects=False)
    ok = r.status_code == 200 and r.headers.get("content-type", "").startswith("image/")
    return r.content if ok and len(r.content) <= 10_000_000 else None


def _save_copy(url: str) -> str:
    """Keep our own copy so the link doesn't expire. Falls back to the original link."""
    try:
        data = _download_image(url)
        return (data and _host_image_bytes(data, "png")) or url
    except Exception as e:
        print(f"[IMAGE] save copy failed: {e}")
        return url


def _edit_flaq(url, instruction, target):
    if not FLAQ_API_KEY:
        return None
    headers = {"Authorization": f"Bearer {FLAQ_API_KEY}", "Content-Type": "application/json"}
    r = requests.post("https://api.flaq.ai/api/v1/image/task", headers=headers, timeout=30,
                      json={"model_name": FLAQ_EDIT_MODEL, "prompt": instruction, "image_url_list": [url]})
    r.raise_for_status()
    task_id = (r.json().get("data") or {}).get("task_id")
    deadline = time.time() + 90
    while task_id and time.time() < deadline:
        time.sleep(3)
        data = requests.get(f"https://api.flaq.ai/api/v1/image/{task_id}", headers=headers, timeout=15).json().get("data") or {}
        if data.get("task_status") == "succeed":
            images = (data.get("task_result") or {}).get("images") or []
            return images[0].get("url") if images else None
        if data.get("task_status") == "failed":
            print(f"[IMAGE] flaq edit failed: {data.get('task_status_msg')}")
            return None
    return None


def _edit_flux(url, instruction, target):
    if not BFL_API_KEY:
        return None
    headers = {"x-key": BFL_API_KEY, "Content-Type": "application/json"}
    r = requests.post(f"https://api.bfl.ai/v1/{BFL_EDIT_MODEL}", headers=headers, timeout=30,
                      json={"prompt": instruction, "input_image": url})
    r.raise_for_status()
    polling_url = r.json().get("polling_url")
    deadline = time.time() + 90
    while polling_url and time.time() < deadline:
        time.sleep(2)
        data = requests.get(polling_url, headers=headers, timeout=15).json()
        if data.get("status") == "Ready":
            return (data.get("result") or {}).get("sample")
        if data.get("status") in ("Error", "Failed", "Content Moderated", "Request Moderated", "Task not found"):
            return None
    return None


def _edit_stability(url, instruction, target):
    # Only replaces a named object, so it needs `target`.
    image = STABILITY_API_KEY and target and _download_image(url)
    if not image:
        return None
    r = requests.post("https://api.stability.ai/v2beta/stable-image/edit/search-and-replace",
                      headers={"Authorization": f"Bearer {STABILITY_API_KEY}", "Accept": "image/*"},
                      files={"image": ("image.png", image)},
                      data={"prompt": instruction, "search_prompt": target, "output_format": "png"}, timeout=90)
    r.raise_for_status()
    return _host_image_bytes(r.content, "png")


def _edit_recraft(url, instruction, target):
    # Redraws from the old picture; low strength stays closer to it.
    image = RECRAFT_API_KEY and _download_image(url)
    if not image:
        return None
    r = requests.post("https://external.api.recraft.ai/v1/images/imageToImage",
                      headers={"Authorization": f"Bearer {RECRAFT_API_KEY}"},
                      files={"image": ("image.png", image)},
                      data={"prompt": instruction, "strength": "0.35"}, timeout=90)
    r.raise_for_status()
    return (r.json().get("data") or [{}])[0].get("url")


def _edit_ideogram(url, instruction, target):
    image = IDEOGRAM_API_KEY and _download_image(url)
    if not image:
        return None
    r = requests.post("https://api.ideogram.ai/v1/ideogram-v3/remix",
                      headers={"Api-Key": IDEOGRAM_API_KEY},
                      files={"image": ("image.png", image, "image/png")},
                      data={"prompt": instruction, "image_weight": "80"}, timeout=90)
    r.raise_for_status()
    return (r.json().get("data") or [{}])[0].get("url")


def edit_image(instruction: str, image_url: str = "", target: str = "", userid: Optional[str] = None):
    """Generator, same events as generate_image."""
    def fail(msg):
        return {"type": "image_result", "success": False, "images": [], "error": msg}

    image_url = image_url or _LAST_IMAGE.get(userid, "")
    if not instruction or not image_url:
        yield fail("need an instruction and an image_url")
        return
    if not is_user_premium(userid):
        yield fail("image editing is a Premium feature")
        return
    if not _is_public_https(image_url):
        yield fail("image_url must be a public https link")
        return
    yield {"type": "status", "text": "Editing image...", "detail": instruction[:60], "icon": "image"}
    # Best at keeping the original comes first.
    for name, call in (("flux", _edit_flux), ("flaq", _edit_flaq), ("stability", _edit_stability),
                       ("recraft", _edit_recraft), ("ideogram", _edit_ideogram)):
        try:
            result = call(image_url, instruction[:1000], target)
        except Exception as e:
            print(f"[IMAGE_EDIT] {name} failed: {e}")
            continue
        if result:
            final = _save_copy(result)
            _LAST_IMAGE[userid] = final
            yield {"type": "image_result", "success": True, "images": [
                {"image": final, "thumbnail": final, "title": instruction[:80], "source": f"AI-edited ({name})"}]}
            return
    yield fail("no editing provider succeeded")


def generate_image(prompt: str, width: int = 1024, height: int = 1024, userid: Optional[str] = None):
    """
    Generator — yields {"type": "status", ...} progress events while the
    image is being generated (so the frontend can mount a loading box the
    instant this starts, instead of waiting on dead air), then a single
    final {"type": "image_result", "success", "images": [...]} event.
    `images` is the EXACT same list-of-dicts shape search_images returns,
    so once unwrapped it flows through the identical gallery-rendering
    pipeline in gpt2_test.py with zero frontend changes needed beyond
    listening for the new status events. This is for genuinely new/
    imaginary images (see IMAGE_GEN_AWARENESS in prompts.py); use
    search_images instead for real photos of things that already exist.

    Two completely separate paths, chosen by the account's isPremium flag
    on its Firestore user doc (userid is auto-injected — see
    SESSION_INJECTED_PARAMS in gpt2_tools.py, quota is already checked
    there):

    - Premium: walks _build_image_provider_chain(prompt) — Flux, Stability,
      Ideogram, Recraft, in an order picked for this specific prompt,
      skipping any provider whose env key isn't set, falling through to
      the next enabled one on any failure.
    - Free / no userid: always Pollinations — free, unlimited, never gated.
      Standard quality; Premium gets the clean paid providers above.
    """
    import urllib.parse
    if not prompt:
        yield {"type": "image_result", "success": False, "images": [], "error": "empty prompt"}
        return

    # Defensive cleanup: the model has been observed passing along leaked
    # instructional preamble (e.g. a bracketed "[ADVANCED THINKING ENABLED
    # - ...]" system/persona block that precedes the real user message in
    # some setups) as if it were part of the visual description, instead
    # of extracting just the actual thing to draw. A prompt like that
    # produces unrelated, garbage generations — Pollinations tries to
    # render literal instruction text. Strip any long leading bracketed
    # block and hard-cap length; a real image prompt doesn't need to be
    # this long, and this alone fixes it regardless of where the leak is
    # actually coming from upstream.
    prompt = re.sub(r'^\s*\[[^\]]{20,}\]\s*', '', prompt).strip()
    prompt = prompt[:300]
    if not prompt:
        yield {"type": "image_result", "success": False, "images": [], "error": "empty prompt"}
        return

    # NEW: real progress signal. This used to be a plain function that
    # returned silently until the whole generation was done — the frontend
    # had nothing to render during that wait. Now a "status" event fires
    # the instant generation starts, so the loading box can mount
    # immediately instead of waiting on dead air.
    yield {"type": "status", "text": "Generating image...", "detail": prompt[:60], "icon": "image"}

    is_premium = is_user_premium(userid)

    if is_premium:
        aspect_ratio = _dims_to_aspect(width, height)
        chain = _build_image_provider_chain(prompt)
        for provider in chain:
            yield {"type": "status", "text": f"Trying {provider['name']}...", "detail": None, "icon": "image"}
            image_url = provider["call"](prompt, aspect_ratio)
            if image_url:
                image_url = _save_copy(image_url)
                _LAST_IMAGE[userid] = image_url
                print(f"[IMAGE_GEN] {provider['name']} succeeded for userid={userid!r}")
                yield {
                    "type": "image_result",
                    "success": True,
                    "images": [{
                        "image": image_url,
                        "thumbnail": image_url,
                        "title": prompt[:80],
                        "source": f"AI-generated ({provider['name']})",
                    }],
                }
                return
            print(f"[IMAGE_GEN] {provider['name']} failed, trying next provider")
        print(f"[IMAGE_GEN] every premium provider failed for userid={userid!r}, "
              "falling back to Pollinations so the user still gets an image")
        # falls through to Pollinations below rather than yielding empty

    encoded = urllib.parse.quote(prompt)
    seed = abs(hash(prompt)) % 1_000_000
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width={width}&height={height}&seed={seed}&nologo=true"
    )
    _LAST_IMAGE[userid] = url
    yield {
        "type": "image_result",
        "success": True,
        "images": [{
            "image": url,
            "thumbnail": url,
            "title": prompt[:80],
            "source": "AI-generated",
        }],
    }


def _call_provider_chain(providers: list, messages: list, temperature: float, max_tokens: int, reasoning_effort: str = None):
    """
    Walks `providers` in order. For each enabled provider: retries a couple
    times on 429 (rate limit), but moves to the next provider immediately on
    any other failure (bad key, out of credits, network error, etc.) instead
    of burning time/retries on a dead provider.

    reasoning_effort ("default" or "none") is only ever sent to a provider
    whose config sets supports_reasoning_effort — currently just Qwen 3.6
    27B on Groq. Every other provider ignores this parameter entirely so
    passing it never breaks a non-Qwen call.

    Returns (content, provider_name) on success, or (None, None) if every
    provider in the chain failed.
    """
    last_error = "No provider available."
    print(f"[AI] provider chain starting — {len(providers)} configured, "
          f"temperature={temperature}, max_tokens={max_tokens}, reasoning_effort={reasoning_effort}")

    for provider in providers:
        if not provider["enabled"]:
            print(f"[AI] skipping {provider['name']} — no API key configured")
            continue

        payload = {
            "model": provider["model"],
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if reasoning_effort is not None and provider.get("supports_reasoning_effort"):
            payload["reasoning_effort"] = reasoning_effort
            # FIXED — without this, Groq's reasoning-capable models default
            # to putting reasoning in a separate `message.reasoning` field
            # instead of inlining it as <think>...</think> tags in
            # `message.content`. _split_thinking() only ever looks inside
            # `content`, so the reasoning was very likely being generated
            # the whole time and just landing somewhere this code never
            # read — no error, nothing to catch, it just silently never
            # showed up as thinking steps on the frontend.
            payload["reasoning_format"] = "raw"

        print(f"[AI] trying {provider['name']} ({provider['model']})...")

        for attempt in range(1, MAX_RETRIES_PER_PROVIDER + 1):
            try:
                response = requests.post(
                    provider["url"],
                    headers=provider["headers"],
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )
                if response.status_code == 200:
                    result = response.json()
                    content = result.get("choices", [{}])[0].get("message", {}).get("content")
                    if content and _is_degenerate_output(content):
                        last_error = f"{provider['name']}: degenerate/looping output"
                        print(f"[AI] {provider['name']} returned 200 but content is a repetition loop — trying next provider")
                        break  # try next provider
                    if content:
                        print(f"[AI] answered via {provider['name']} ({len(content)} chars)")
                        return content, provider["name"]
                    last_error = f"{provider['name']}: empty content"
                    print(f"[AI] {provider['name']} returned 200 but empty content — trying next provider")
                    break  # try next provider

                if response.status_code == 429:
                    # Rate limited — worth a quick retry before giving up on this provider
                    if attempt < MAX_RETRIES_PER_PROVIDER:
                        print(f"[AI] {provider['name']} rate limited (429), retry {attempt}/{MAX_RETRIES_PER_PROVIDER}")
                        time.sleep(RETRY_BASE_DELAY * attempt)
                        continue
                    last_error = f"{provider['name']}: rate limited (429)"
                    print(f"[AI] {last_error} — giving up on this provider")
                    break

                # Any other status (401 bad key, 402 out of credit, 404 model
                # gone, 500, etc.) — this provider is down, move on now.
                last_error = f"{provider['name']}: HTTP {response.status_code} — {response.text[:150]}"
                print(f"[AI] {last_error}")
                break

            except requests.exceptions.RequestException as e:
                last_error = f"{provider['name']}: {e}"
                if attempt < MAX_RETRIES_PER_PROVIDER:
                    print(f"[AI] {last_error} — retry {attempt}/{MAX_RETRIES_PER_PROVIDER}")
                    time.sleep(RETRY_BASE_DELAY * attempt)
                    continue
                print(f"[AI] {last_error}")
                break

    print(f"[AI] all providers exhausted — last error: {last_error}")
    return None, None

def _verify_image_relevance(
    query: str,
    prompt: str,
    image_results: list,
    max_verified: int = 12,
):
    """
    Verify DDGS image candidates using the vision model.
    Scans through all candidates until enough verified images are found.
    """

    verified = []

    verify_system = (
        "You are a strict image relevance checker. "
        "Reply with EXACTLY one word: YES or NO. "
        "YES only if the image clearly matches the requested subject."
    )

    for candidate in image_results:

        if len(verified) >= max_verified:
            break

        image_url = candidate.get("image")
        if not image_url:
            continue

        messages = [
            {"role": "system", "content": verify_system},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f'Does this image genuinely show "{query}"? Reply YES or NO only.'
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url},
                    },
                ],
            },
        ]

        for provider in VISION_PROVIDERS:
            if not provider["enabled"]:
                continue

            answer, _ = _call_provider_chain(
                [provider],
                messages,
                temperature=0.0,
                max_tokens=10,
            )

            if answer:
                if answer.strip().upper().startswith("YES"):
                    verified.append(candidate)
                break

    return verified
def search_web(query: str, max_results: int = 20):
    """
    Tries each search engine in order. Returns (formatted_text, sources).
    sources is a list of {"title": str, "url": str} for the frontend to render.

    ORDER CHANGED: Brave and Tavily (real APIs) now go first — ddgs (free,
    unofficial DuckDuckGo scraper) goes LAST. ddgs frequently gets
    rate-limited/soft-blocked on server IPs and silently returns generic,
    low-relevance junk instead of raising an error, which used to make this
    function think the search "succeeded" and stop before ever trying the
    real APIs.

    Also added: a relevance check. If NONE of the query's real keywords
    appear anywhere in a given engine's results, that engine's output is
    treated as junk and we move to the next engine instead of trusting it.

    On total failure, returns ("", []) silently — no raw error text gets
    injected into the model's context or shown to the user.
    """
    if not is_meaningful_query(query):
        print(f"[SEARCH] refused meaningless query {query!r}")
        return "", []
    print(f"[SEARCH TRIGGERED] Query: {query}")

    query_words = set(re.findall(r"[a-z0-9]+", query.lower()))
    query_words = {w for w in query_words if len(w) > 2}  # drop tiny stopword-ish tokens

    for engine_name, engine_fn in (
        ("brave", _search_brave),
        ("tavily", _search_tavily),
        ("ddgs", _search_ddgs),  # unreliable on server IPs — last resort only
    ):
        try:
            results = engine_fn(query, max_results)
        except ImportError:
            print(f"[SEARCH] {engine_name} not installed, skipping")
            continue
        except Exception as e:
            print(f"[SEARCH] {engine_name} failed: {e}")
            continue

        if not results:
            continue

        # Relevance check — reject results that don't actually match the
        # query. This is what catches ddgs's silent junk-fallback behavior
        # (e.g. "JAMB registration" returning door-jamb architecture pages).
        if query_words:
            hits = 0
            for r in results:
                haystack = f"{r.get('title', '')} {r.get('body', '')}".lower()
                haystack_words = set(re.findall(r"[a-z0-9]+", haystack))
                if query_words & haystack_words:
                    hits += 1
            if hits == 0:
                print(f"[SEARCH] {engine_name} results don't match query keywords "
                      f"({query_words}) — treating as junk, trying next engine")
                continue

        formatted = ""
        sources = []
        for i, r in enumerate(results, 1):
            formatted += (
                f"{i}. Title: {r['title']}\n"
                f"   Link: {r['href']}\n"
                f"   Summary: {r['body']}\n\n"
            )
            if r["href"]:
                sources.append({"title": r["title"], "url": r["href"]})

        print(f"[SEARCH] succeeded via {engine_name} ({len(results)} results)")
        return formatted.strip(), sources

    print("[SEARCH] all engines failed, were unavailable, or returned irrelevant junk")
    return "", []
def fetch_webpage(url: str, max_chars: int = 6000) -> str:
    """
    Fetches a webpage by URL and returns its main readable text content.
    Never raises — returns an error string instead, matching the fail-quiet
    pattern the rest of this file uses (og_image, search_web, etc).
    """
    if not url:
        return "No URL provided."
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        return text[:max_chars]
    except Exception as e:
        print(f"[FETCH_WEBPAGE] failed for {url}: {e}")
        return f"Couldn't load that page ({e})."


def fetch_raw_file_content(url: str, max_chars: int = 40000) -> str:
    """
    Fetches a URL's RAW content exactly as-is (no HTML-tag stripping,
    unlike fetch_webpage) — this is for attachments like .html/.txt/.md
    files where the user wants the actual source, not the rendered text,
    and where later line-numbered editing needs the real, untouched
    content. Never raises; returns an error string on failure.
    """
    if not url:
        return ""
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        return resp.text[:max_chars]
    except Exception as e:
        print(f"[FETCH_RAW_FILE] failed for {url}: {e}")
        return f"[Couldn't load this file: {e}]"


def _looks_binary(text) -> bool:
    """True when fetched file text is mostly non-printable (an image/exe/archive decoded as text)."""
    if not text:
        return False
    head = text[:2000]
    if "\x00" in head:
        return True
    bad = sum(1 for ch in head if (ord(ch) < 9 or 13 < ord(ch) < 32) or ch == "\ufffd")
    return bad / max(len(head), 1) > 0.10


def save_uploads_to_workspace(userid: Optional[str], file_urls: list, file_names: list) -> list:
    """
    For every (url, name) pair in a message's attachments: download it ONCE and store it
    in the user's workspace at  uploads/<name>  (zips are unpacked into uploads/<zipname>/).
    The AI then scans uploads/ with workspace_list / workspace_read and copies what it
    wants into the main workspace with workspace_copy.

    Returns [{"filename", "content", "saved", "path"}] — `content` is a text preview (or a
    short note for binary files) so the caller can put it straight into the current turn's
    prompt. Never raises; saved=False when the file couldn't be stored.
    """
    results = []
    names = list(file_names or [])
    for i, url in enumerate(file_urls or []):
        filename = names[i] if i < len(names) and names[i] else f"upload_{i+1}.txt"
        if filename.lower().endswith(".zip") or url.lower().split("?")[0].endswith(".zip"):
            from gpt2_workspace import workspace_ingest_zip_url
            z = workspace_ingest_zip_url(userid, url, filename) if userid else {"success": False, "error": "no userid"}
            if z.get("success"):
                note = (f"[ZIP unpacked into the workspace at '{z['extracted_to']}' "
                        f"({z['files']} files). File tree:\n{z.get('tree','')}\n"
                        "Use workspace_list / workspace_grep / workspace_read to explore it, "
                        "and workspace_copy to move what you need into the main workspace.]")
            else:
                note = f"[Couldn't open this zip: {z.get('error')}]"
            results.append({"filename": filename, "content": note, "saved": z.get("success", False),
                            "path": z.get("extracted_to")})
            continue
        content = fetch_raw_file_content(url)
        saved, path = False, None
        if _looks_binary(content):
            if os.path.splitext(filename)[1].lower() in (".opus", ".ogg", ".oga", ".mp3", ".m4a", ".wav", ".webm", ".flac", ".mpga", ".mpeg"):
                content = ("[Audio file (voice note / recording) — it can't be shown as text. It's saved in the workspace; "
                           "call transcribe_audio_file with its path to get the words.]")
            else:
                content = ("[Binary file — not shown as text. It's saved in the workspace; use workspace_read "
                           "(it extracts pdf/docx/xlsx) or run_code to inspect it.]")
        if userid:
            try:
                from gpt2_workspace import workspace_save_upload
                raw = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
                raw.raise_for_status()
                res = workspace_save_upload(userid, filename, raw.content[:25 * 1024 * 1024])
                saved, path = bool(res.get("success")), res.get("path")
            except Exception as e:
                print(f"[UPLOADS] couldn't store {filename!r} for userid={userid!r}: {e}")
        results.append({"filename": filename, "content": content, "saved": saved, "path": path})
    return results


# ---------------------------------------------------------------------------
# INTENT CLASSIFIER — one small, cheap call per prompt.
#
# This replaces keyword-matching as the primary decision-maker. It gets
# ONLY the user's raw prompt (no backend system prompt, no rules) and
# returns a tiny JSON object. Everything else in ask_gpt2() reads off this
# result instead of scanning the prompt for keywords itself.
#
# If the classifier call fails for any reason (network, bad JSON, rate
# limit) we silently fall back to the old keyword heuristics below — the
# user never sees an error, they just get the slightly-dumber-but-safe
# routing instead.
# ---------------------------------------------------------------------------
INTENT_MODEL = "openai/gpt-oss-20b"   # was: "llama-3.1-8b-instant" — Groq killed it Aug 16, 2026

CODING_KEYWORDS = [
    "code", "write", "build", "create", "implement", "function",
    "class", "widget", "dart", "flutter", "python", "javascript",
    "fix", "debug", "error", "screen", "app", "file",
]

# NEW — deterministic (not model-classified) detection for "this request
# is about visually designing a webpage/UI", so real design guidance gets
# auto-injected into context without depending on the intent classifier
# model correctly adding a new JSON field (which would also require
# editing prompts.py's INTENT_SYSTEM_PROMPT, a file this module doesn't
# have visibility into). A plain keyword check here is simpler and more
# reliable for something this binary.
DESIGN_KEYWORDS = [
    "html", "css", "webpage", "web page", "website", "web design",
    "landing page", "ui design", "user interface", "layout", "frontend",
    "front-end", "front end", "style the page", "design a page",
    "design a site", "web ui", "responsive design",
]


def needs_design_guidance(prompt: str) -> bool:
    t = instruction_zone(prompt).lower()
    return any(k in t for k in DESIGN_KEYWORDS)


_LONG_COMPLEX_KEYWORDS = [k for k in CODING_KEYWORDS if k not in ("file", "write", "create")]


def _long_prompt_intent(prompt: str) -> dict:
    """Neutral intent for a long message: never a search, never a knowledge-base topic."""
    zone = instruction_zone(prompt).lower()
    return {
        "search_type": "none",
        "search_query": "",
        "complex": any(k in zone for k in _LONG_COMPLEX_KEYWORDS),
        "topic": "general",
        "needs_design_guidance": needs_design_guidance(prompt),
        "source": "long_prompt",
    }


# NEW — compact, opinionated web design reference. Injected into context
# automatically (see _ask_gpt2_core in gpt2_test.py) whenever a request
# is classified as design-related, giving the model concrete defaults to
# follow instead of generic/dated guesses (centered Times New Roman
# headers, harsh primary colors, no spacing rhythm, etc — the usual
# tells of a model with no real design reference).
DESIGN_GUIDELINES = """
WEB DESIGN REFERENCE — follow these defaults unless the user specifies otherwise:

SPACING: Use a consistent scale — 4, 8, 12, 16, 24, 32, 48, 64px. Never
arbitrary values like 13px or 27px. Generous whitespace over cramped
layouts; padding inside cards/buttons should rarely be under 12px.

TYPOGRAPHY: One font family for headings, one (can be the same) for body.
Use a real type scale, e.g. 14/16/20/24/32/48px — not random sizes.
Body text: 16px minimum, line-height 1.5-1.7. Avoid pure black (#000) on
pure white (#fff) — use dark gray (#1a1a1a on #fafafa) for less eye strain.

COLOR: Pick ONE accent color, use it sparingly (buttons, links, key
highlights only). Neutral palette (grays) for everything else. Check
contrast: body text needs at least 4.5:1 contrast ratio against its
background. Avoid saturated primary colors (#ff0000, #0000ff) as
backgrounds — desaturate or darken/lighten them.

LAYOUT: Use CSS Grid or Flexbox, never floats or absolute positioning for
page structure. Max content width ~1200px, centered, with side padding on
smaller screens. Mobile-first: design for 375px width first, then expand.

COMPONENTS: Buttons need clear hover/active states and 8-12px border
radius (not fully round unless it's a pill/icon button). Cards: subtle
shadow (0 2px 8px rgba(0,0,0,0.08)) or a thin border, never both stacked
heavily. Avoid harsh drop shadows or gradients unless explicitly asked.

HIERARCHY: Every page needs ONE clear primary action, visually distinct
from secondary actions (solid button vs outline/text button). Don't give
five buttons equal visual weight.

RESPONSIVE: Always include at least one breakpoint (e.g. @media
(max-width: 768px)) — never ship a fixed-width-only layout.

IMAGES: A page with no pictures looks unfinished. Find real photos online with
search_images (search for the actual subject, e.g. "fresh bread bakery", not "image")
and use 2-4 of the URLs that tool returned in <img src="..."> — hero, cards,
gallery. NEVER invent or guess an image URL. Every <img> needs alt text, width and
height (or aspect-ratio), max-width:100%, object-fit:cover, loading="lazy", and its
container needs a soft background colour so the page still looks fine if the photo
fails to load. Don't stretch tiny photos into a full-width hero.

ICONS: Use inline <svg> icons (simple 24x24 stroke icons, stroke="currentColor",
stroke-width 2, rounded caps) for features, buttons and contact rows — they work
offline and take the text colour. Emoji are fine as a quick accent. Do not load icon
fonts or icon libraries from a CDN. One icon style per page.

CHECK BEFORE HANDING OVER: after saving the page, call design_check on it, fix only
the issues it lists, and check again (max 3 rounds). Tell the user what was checked
and what could not be (e.g. remote photos and JavaScript are not rendered by the check).
""".strip()

# NOTE: the intent-classifier system prompt used to be defined right here
# as _INTENT_SYSTEM_PROMPT — it now lives in prompts.py as
# INTENT_SYSTEM_PROMPT (imported above) so every prompt is in one file.


def _fallback_intent(prompt: str) -> dict:
    t = prompt.lower()
    if any(k in t for k in ["jamb", "utme", "zindryx", "waec exam", "post utme"]):
        topic = "jamb"
    elif any(k in t for k in ["mojizela", "coin price", "buy coins", "wallet icon", "tiktok creator"]):
        topic = "mojizela"
    else:
        topic = "general"
    
    # Saved-docs auto-search was removed: this classifier only decides web vs none.
    is_web = needs_web_search(prompt)
    search_type = "web" if is_web else "none"
    search_query = build_search_query(prompt) if is_web else ""

    return {
        "search_type": search_type,
        "search_query": search_query,
        "complex": any(k in t for k in CODING_KEYWORDS),
        "topic": topic,
        "needs_design_guidance": needs_design_guidance(prompt),
        "source": "keyword",
    }


def classify_intent(prompt: str, history: Optional[list] = None) -> dict:
    """
    Single cheap call that decides: does this need a web search (and what
    to actually search for, resolved against recent context), does it need
    the deep/complex track, and which knowledge-base topic (if any)
    applies. Sees a short window of recent history so it can resolve vague
    references ("the damn church", "that place") to the real proper noun
    — no backend rules leak into this call, so it stays fast and cheap.
    """
    if is_long_prompt(prompt):
        print(f"[INTENT] long prompt ({len(prompt)} chars) -> skipping classifier + keyword rules: topic=general search=none")
        return _long_prompt_intent(prompt)

    context_lines = []
    for msg in (history or [])[-6:]:
        if isinstance(msg.get("content"), str):
            role = "User" if msg.get("role") == "user" else "Assistant"
            context_lines.append(f"{role}: {msg['content'][:400]}")
    context_block = "\n".join(context_lines)

    user_payload = (
        (f"CONVERSATION SO FAR:\n{context_block}\n\n" if context_block else "")
        + f"NEWEST MESSAGE: {prompt}"
    )

    try:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {GROQ_API_KEY}"},
            json={
                "model": INTENT_MODEL,
                "messages": [
                    {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ],
                "temperature": 0.0,
                "max_tokens": 400,          # was 200 — gpt-oss burns tokens on internal reasoning before writing content
                "reasoning_effort": "low",  # this is a routing classifier, not a hard problem — keep reasoning minimal so tokens go to the actual JSON
            },
            timeout=10,
        )
        if resp.status_code == 200:
            raw = resp.json()["choices"][0]["message"]["content"].strip()
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()
            data = json.loads(raw)
            topic = data.get("topic")
            if topic not in ("jamb", "mojizela", "general"):
                topic = "general"
            
            search_type = data.get("search_type", "none")
            if search_type not in ("web", "none"):  
                search_type = "none"

            search_query = (data.get("search_query") or "").strip()
            if search_type == "web" and not search_query:
                # classifier said "web" but couldn't name anything to look up.
                # OLD behaviour: search the user's own sentence (= rubbish).
                # NEW: no concrete query means no search.
                search_type = "none"

            # Safety net: if the classifier still just echoed the raw prompt
            # back, or handed back something way longer than a real search
            # query should be, run it through the keyword-stripping fallback
            # as an extra distillation pass rather than sending the user's
            # literal sentence to DDGS.
            if search_type == "web" and search_query:
                is_verbatim_echo = search_query.strip().lower() == prompt.strip().lower()
                is_too_long = len(search_query.split()) > 12
                if is_verbatim_echo or is_too_long:
                    search_query = build_search_query(search_query)
                # Final gate: whatever the classifier gave us, it must be a real
                # lookup phrase. Statements, filler and sentences become "none".
                if not is_meaningful_query(search_query, prompt):
                    print(f"[INTENT] dropping meaningless search query {search_query!r} -> none")
                    search_type, search_query = "none", ""
            
            return {
                "search_type": search_type,
                "search_query": search_query,
                "complex": bool(data.get("complex", True)),
                "topic": topic,
                "needs_design_guidance": needs_design_guidance(prompt),
                "source": "model",
            }
        print(f"[INTENT] classifier HTTP {resp.status_code}, falling back to keywords")
        
    except Exception as e:
        print(f"[INTENT] classifier failed ({e}), falling back to keywords")

    return _fallback_intent(prompt)

# ---------------------------------------------------------------------------
# HELPERS — unchanged
# ---------------------------------------------------------------------------
def get_lean_history(history):
    """
    FIXED — this used to hard-cap history and cut individual messages down
    with a "...[Truncated]..." marker. Per direction: don't strip anything.
    memory_service.py's MEMORY_WINDOW is the real limit on how much history
    exists at all (currently 40 messages) — this function just passes all
    of it straight through, untouched, to match how the working app treats
    history (no re-trimming downstream of the DB fetch).

    Returns (history, False) — kept as a tuple for compatibility with every
    existing caller that does `get_lean_history(history)[0]` or unpacks
    both values; was_truncated is always False now since nothing here
    truncates anymore.
    """
    return history, False

# ---------------------------------------------------------------------------
# NEW — Qwen 3.6 (reasoning_effort on) returns its chain-of-thought inline
# as <think>...</think> inside the same content string, instead of a
# separate field. Left alone, that raw block leaks straight into the
# frontend's answer bubble. These two helpers pull it out and break it
# into individual steps so it can be sent as real "status" events instead
# — the chat bubble only ever gets the clean answer, and the full,
# uncut reasoning shows up step-by-step in the Thought sheet.
# ---------------------------------------------------------------------------
# Every spelling models use for an inline reasoning block: <think>, <thought>, <thinking>, <reasoning> ...
_THINK_NAMES = "think|thinking|thought|thoughts|reasoning|scratchpad"
_THINK_BLOCK_RE = re.compile(r"<(?:%s)>(.*?)</(?:%s)>" % (_THINK_NAMES, _THINK_NAMES), re.DOTALL | re.IGNORECASE)
_THINK_CLOSE_ANY_RE = re.compile(r"</(?:%s)>" % _THINK_NAMES, re.IGNORECASE)
_ORPHAN_THINK_CLOSE_RE = re.compile(r"^.*?</(?:%s)>\s*" % _THINK_NAMES, re.DOTALL | re.IGNORECASE)
_STEP_SPLIT_RE = re.compile(r"(?:^|\n)\s*\d+[\.\)]\s+")


def _split_thinking(raw):
    # type: (str) -> tuple
    """
    Strips a <think>...</think> block out of a raw model response.
    Returns (cleaned_answer, thinking_text_or_None). If there's no
    <think> block, returns the raw text unchanged and None.

    Uses Optional/Tuple-free annotations on purpose — `tuple[str, str | None]`
    is 3.10+ only syntax and will crash the whole module on import for
    older Python runtimes, taking every endpoint down with it.
    """
    if not raw:
        return raw, None
    match = _THINK_BLOCK_RE.search(raw)
    if not match:
        # FIXED — weaker models sometimes start their answer already
        # mid-reasoning and only emit the closing "</think>" with no
        # opening tag at all. That fragment (plus whatever meta-
        # commentary came before it) used to leak straight into the
        # visible answer since it's not a complete <think>...</think>
        # pair. If we see a lone closer, treat everything up to and
        # including it as leaked reasoning debris and drop it.
        if _THINK_CLOSE_ANY_RE.search(raw):
            stripped = _ORPHAN_THINK_CLOSE_RE.sub("", raw, count=1).strip()
            if stripped:
                return stripped, None
        return raw, None
    thinking = match.group(1).strip()
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    # NEW — if the model's ENTIRE response was just the <think> block
    # (nothing after it), don't hand back an empty string. Fall back to
    # the raw, unstripped text so the user at least sees something
    # instead of a blank bubble.
    if not cleaned:
        return raw.strip(), (thinking or None)
    return cleaned, (thinking or None)


def _split_into_steps(thinking):
    # type: (str) -> list
    """
    Breaks an extracted <think> block into individual step strings, full
    text, nothing cut. Expects blank-line-separated paragraphs, each ideally
    starting with a **Bold Header** (from the current REASONING_STEP_HINT),
    but falls back gracefully to numbered-list splitting for older/other
    models that don't follow the hint, and a single step if it's just one
    paragraph.
    """
    if not thinking:
        return []
    # Blank-line splitting first now — that's the shape the new
    # REASONING_STEP_HINT actually asks for (bold-headed paragraphs, not
    # numbers). Numbered-list splitting is now the fallback, for models
    # that ignore the hint and still number their steps out of habit.
    parts = [p.strip() for p in re.split(r"\n\s*\n", thinking) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in _STEP_SPLIT_RE.split(thinking) if p.strip()]
    return parts or [thinking.strip()]


_LEADING_BOLD_HEADER_RE = re.compile(r"^\s*\*\*(.+?)\*\*\s*:?", re.DOTALL)
_LEADING_ICON_TAG_RE = re.compile(r"^\s*\[([a-zA-Z_]+)\]\s*")

# Code-level backstop for the leak REASONING_STEP_HINT's rule #4 asks the
# model itself to avoid: quoting its own literal markdown/formatting syntax
# (e.g. an inline-code-wrapped "### **Section Title**") inside a thinking
# step that gets shown to the user in the Thought Process panel. Removed
# entirely — this content is junk, not a real term worth keeping.
_LEAKED_SYNTAX_RE = re.compile(r"`[^`\n]*[#*_]{2,}[^`\n]*`")

# The Thought Process panel is plain text, not a markdown renderer — any
# leftover backtick-wrapped inline code (e.g. `useState`, `search_web`)
# shows up as literal grave-accent characters and looks broken instead of
# rendering as a styled code chip. Unwrap these: keep the real word/term,
# just drop the backticks around it. Runs AFTER _LEAKED_SYNTAX_RE above, so
# genuine leaked-syntax spans are already gone by the time this runs.
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")


def _scrub_leaked_formatting_syntax(text: str) -> str:
    if not text:
        return text
    text = _LEAKED_SYNTAX_RE.sub("", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    return text.strip()


def _extract_step_icon(step_text: str, default: str = "thinking") -> tuple:
    """
    Pulls a leading [icon_name] tag off a reasoning step, per the format
    REASONING_STEP_HINT asks the model for — e.g. "[verifying] **Checking
    definition:** ...". Returns (icon, cleaned_step_text) where cleaned_step_text
    has the tag stripped so it doesn't show up twice (once as the real icon,
    once as leftover text in the detail). Also runs the leaked-syntax scrub
    (see _scrub_leaked_formatting_syntax above) so this stays the single
    place every step's visible text passes through before reaching the UI.

    Falls back to `default` whenever there's no tag, the tag isn't one of
    REASONING_STEP_ICONS (guards against a hallucinated icon name reaching
    the frontend), or the model ignored the format entirely — this can
    never break a step's display, it just won't get a specific icon.
    """
    if not step_text:
        return default, step_text

    match = _LEADING_ICON_TAG_RE.match(step_text)
    if not match:
        return default, _scrub_leaked_formatting_syntax(step_text)

    icon = match.group(1).strip().lower()
    cleaned = _scrub_leaked_formatting_syntax(step_text[match.end():].lstrip())
    if icon not in REASONING_STEP_ICONS:
        icon = default
    return icon, cleaned


def _derive_step_label(step_text: str, index: int) -> str:
    """
    Turns a raw chain-of-thought step into a short label for the collapsed
    row, instead of the literal "Reasoning step N". Prefers the step's own
    leading **Bold Header**, falls back to the first few words of plain
    text, and only uses a numbered fallback if there's truly nothing to
    work with.
    """
    if not step_text:
        return f"Reasoning step {index}"

    header_match = _LEADING_BOLD_HEADER_RE.match(step_text)
    if header_match:
        label = header_match.group(1).strip().rstrip(":")
        if label:
            return label

    first_line = step_text.strip().splitlines()[0]
    words = first_line.strip("*# ").split()
    if words:
        snippet = " ".join(words[:7])
        return snippet + ("…" if len(words) > 7 else "")

    return f"Reasoning step {index}"


# ---------------------------------------------------------------------------
# GENERIC OPENAI-COMPATIBLE CALLER — used by both text and vision chains
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# NEW — degenerate output guard. A model can return HTTP 200 with non-empty
# content that is actually a broken repetition loop (e.g. the same 20-40
# char chunk repeated dozens of times instead of stopping). That used to be
# accepted as a real answer since the old check only looked for "is content
# non-empty". This catches that failure mode and treats it exactly like an
# empty response — try the next provider in the chain instead of shipping
# garbage to the user.
# ---------------------------------------------------------------------------
_DEGENERATE_LOOP_RE = re.compile(r"(.{10,80}?)\1{3,}", re.DOTALL)


def _is_degenerate_output(content: str) -> bool:
    if not content or len(content) < 200:
        return False
    # Only scan the tail — loops like this build up gradually and are
    # always still looping by the end of the response.
    tail = content[-3000:]
    return bool(_DEGENERATE_LOOP_RE.search(tail))



# ---------------------------------------------------------------------------
# GENERIC OPENAI-COMPATIBLE CALLER — used by both text and vision chains
# ---------------------------------------------------------------------------


def _call_provider_chain_full(providers: list, messages: list, temperature: float, max_tokens: int, reasoning_effort: str = None):
    """
    Identical to _call_provider_chain(), except it also returns the
    provider's finish_reason ("stop" | "length" | ...). This is a separate
    function (rather than changing _call_provider_chain's return signature)
    so every existing caller that does answer, provider = _call_provider_chain(...)
    keeps working untouched. Only the file-build tool below needs the
    third value — finish_reason is the deterministic signal for "did the
    model actually finish, or did it get cut off mid-file" — no guessing,
    no second AI judging completeness, just what the provider itself reports.

    Returns (content, provider_name, finish_reason) on success,
    or (None, None, None) if every provider failed.
    """
    last_error = "No provider available."
    for provider in providers:
        if not provider["enabled"]:
            continue

        payload = {
            "model": provider["model"],
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if reasoning_effort is not None and provider.get("supports_reasoning_effort"):
            payload["reasoning_effort"] = reasoning_effort
            payload["reasoning_format"] = "raw"  # same fix as _call_provider_chain — see comment there

        for attempt in range(1, MAX_RETRIES_PER_PROVIDER + 1):
            try:
                response = requests.post(
                    provider["url"], headers=provider["headers"], json=payload, timeout=REQUEST_TIMEOUT,
                )
                if response.status_code == 200:
                    result = response.json()
                    choice = result.get("choices", [{}])[0]
                    content = choice.get("message", {}).get("content")
                    finish_reason = choice.get("finish_reason")
                    if content and _is_degenerate_output(content):
                        last_error = f"{provider['name']}: degenerate/looping output"
                        print(f"[FILEBUILD] {provider['name']} returned a repetition loop — trying next provider")
                        break
                    if content:
                        print(f"[FILEBUILD] {provider['name']} answered ({len(content)} chars, finish_reason={finish_reason})")
                        return content, provider["name"], finish_reason
                    last_error = f"{provider['name']}: empty content"
                    break
                if response.status_code == 429:
                    if attempt < MAX_RETRIES_PER_PROVIDER:
                        time.sleep(RETRY_BASE_DELAY * attempt)
                        continue
                    last_error = f"{provider['name']}: rate limited (429)"
                    break
                last_error = f"{provider['name']}: HTTP {response.status_code} — {response.text[:150]}"
                break
            except requests.exceptions.RequestException as e:
                last_error = f"{provider['name']}: {e}"
                if attempt < MAX_RETRIES_PER_PROVIDER:
                    time.sleep(RETRY_BASE_DELAY * attempt)
                    continue
                break

    print(f"[FILEBUILD] all providers exhausted — {last_error}")
    return None, None, None

FRIENDLY_FAILURE_MESSAGES = (
    "The server is currently overloaded. Please try your request again in a moment.",
    "We are performing routine maintenance to improve performance. OOOR will be back in a bit.",
    "High traffic alert. The server queue is completely full right now. Please give it a minute and try again.",
)


def _friendly_failure_message() -> str:
    """Returns a randomized, dynamic server overload or maintenance message."""
    return random.choice(FRIENDLY_FAILURE_MESSAGES)


def is_friendly_failure(text: Optional[str]) -> bool:
    """True when `text` is one of the canned 'server busy' replies (so jobs
    can mark the turn as failed and skip charging for it)."""
    return (text or "").strip() in FRIENDLY_FAILURE_MESSAGES


# ---------------------------------------------------------------------------
# VISION — called when imageUrls is present
#
# FIXED (see header notes 7): previously this sent every image in one
# request to the first vision provider and trusted the HTTP 200 response
# unconditionally. If the model itself replied with something like "I'm
# unable to view the images" — which happens on multi-image requests to
# some vision models — that refusal text got returned as if it were a
# real, successful description. Now:
#   1. Each provider's answer is checked against a refusal-phrase list
#      before being accepted.
#   2. If a provider refuses, the next provider in VISION_PROVIDERS is
#      tried with the SAME full image batch.
#   3. If every provider refuses a multi-image batch, we retry by sending
#      images one at a time and merge the per-image descriptions — this
#      isolates whether the batch itself (not the provider) was the
#      problem.
# ---------------------------------------------------------------------------
_VISION_REFUSAL_PHRASES = [
    "unable to view", "can't view", "cannot view",
    "unable to see the image", "can't see the image", "cannot see the image",
    "don't have access to the image", "do not have access to the image",
    "no image was provided", "not able to view", "not able to see the image",
    "i can't process images", "i cannot process images",
]


def _looks_like_vision_refusal(answer: Optional[str]) -> bool:
    """
    A refusal is a SHORT "I can't see the image" reply, or one that OPENS with such a phrase.
    It used to match the phrase ANYWHERE, so a real description of a photo that contains text
    (a sign, a screenshot, a page that says "unable to view ...") was thrown away as a failed
    look and the user got a failure instead of the description.
    """
    if not answer or not answer.strip():
        return True
    a = answer.strip().lower()
    has_phrase = any(p in a[:200] for p in _VISION_REFUSAL_PHRASES)
    if len(a) < 300:
        return any(p in a for p in _VISION_REFUSAL_PHRASES)
    # a long answer is a refusal only if it OPENS like one ("I'm sorry, but I can't view the image ...")
    return has_phrase and bool(re.match(r"\s*(i\b|i'm|sorry|unfortunately|apologies|as an ai|my apologies)", a))


def _vision_messages(prompt: str, image_urls: list, history: list) -> list:
    content = [{"type": "text", "text": prompt}]
    for url in image_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})

    vision_system = (
        "You are a smart visual AI assistant. "
        "Analyse the provided image(s) carefully and answer the user's question accurately. "
        "Describe what you see in detail when asked. "
        "If asked to read text in an image, transcribe it exactly. "
        "If asked to solve a math problem shown in an image, solve it step by step. "
        "Be concise, clear, and helpful. "
        "Current year: " + str(_dtm.datetime.now(_dtm.timezone.utc).year) + "."
    )

    messages = [{"role": "system", "content": vision_system}]
    lean_history, _ = get_lean_history(history)
    for msg in lean_history:
        if isinstance(msg["content"], str):
            messages.append(msg)
    messages.append({"role": "user", "content": content})
    return messages


def ask_with_vision(prompt: str, image_urls: list, history: list = []) -> dict:
    image_urls = image_urls[:3]  # was [:4] — qwen3.6-27b (now primary) caps at 3 images per request
    print(f"[VISION TRIGGERED] Images: {len(image_urls)}, Prompt: {prompt[:60]}")

    messages = _vision_messages(prompt, image_urls, history)

    # Pass 1: try the full batch against each enabled provider in order.
    for provider in VISION_PROVIDERS:
        if not provider["enabled"]:
            continue
        answer, used_provider = _call_provider_chain(
            [provider], messages, temperature=0.5, max_tokens=1024
        )
        if answer and not _looks_like_vision_refusal(answer):
            return {"answer": answer, "sources": [], "provider": used_provider, "ok": True}
        if answer:
            print(f"[VISION] {provider['name']} returned a refusal-like answer on the "
                  f"full {len(image_urls)}-image batch — trying next provider")

    # Pass 2: every provider refused (or failed outright) on the full
    # batch. If there's more than one image, retry describing each image
    # separately, then merge — this is the one case where batching itself
    # seems to be what a provider can't handle, not the provider being
    # generally unavailable.
    if len(image_urls) > 1:
        print("[VISION] full batch failed on every provider — retrying images one at a time")
        descriptions = []
        for i, url in enumerate(image_urls, start=1):
            single_messages = _vision_messages(prompt, [url], history)
            for provider in VISION_PROVIDERS:
                if not provider["enabled"]:
                    continue
                answer, used_provider = _call_provider_chain(
                    [provider], single_messages, temperature=0.5, max_tokens=1024
                )
                if answer and not _looks_like_vision_refusal(answer):
                    descriptions.append(f"Image {i}: {answer}")
                    break
        if descriptions:
            return {
                "answer": "\n\n".join(descriptions),
                "sources": [],
                "provider": "vision-per-image-fallback",
                "ok": True,
            }

    # Nothing could look at the image. "ok": False is the real signal: callers must NOT treat "answer" as
    # something the image said (it is only a canned busy message, and used to be pasted into the prompt as if the
    # photo contained that text).
    return {"answer": _friendly_failure_message(), "sources": [], "provider": None, "ok": False}


def analyze_image(prompt: str, image_urls: list, history: list = None) -> dict:
    """Look at the image(s) the user sent and answer a question about what is in them.

    Args:
        prompt: what to find out about the image (the user's question).
    """
    urls = [u for u in (image_urls or []) if isinstance(u, str) and u.startswith(("http://", "https://"))][:3]
    try:
        import step_images
        _shown = step_images.thumb_urls(urls)
    except Exception:
        _shown = {u: u for u in urls}
    import step_events
    for i, u in enumerate(urls, 1):                     # show each picture in the sheet BEFORE the (slow) look
        step_events.view(f"Image {i}", _shown.get(u, u), None, i, len(urls))
    res = ask_with_vision(prompt, urls, history or [])
    views = [{"url": _shown.get(u, u), "label": f"Image {i}", "ok": bool(res.get("ok"))} for i, u in enumerate(urls, 1)]
    if not res.get("ok"):
        return {"success": False,
                "error": ("The image viewer failed (a technical problem, not the user's fault). You have NOT seen the "
                          "image. Do not describe it or guess what it shows. Tell the user briefly that you could not "
                          "view it right now and ask them to send it again."),
                "_viewed_images": views}
    return {"success": True, "answer": res["answer"], "provider": res.get("provider"), "_viewed_images": views}


_UNSURE_PHRASES = [
    "i don't know", "i do not know", "i'm not sure", "i am not sure",
    "i don't have information", "i do not have information",
    "as of my last update", "as of my knowledge", "i cannot verify",
    "i can't verify", "no information available", "i'm unable to confirm",
    "unable to verify", "unable to confirm", "i'm not certain",
    "i am not certain", "i don't have verified", "i do not have verified",
    "can't guarantee", "cannot guarantee", "i'm unable to provide",
]


def _looks_unsure(answer: str) -> bool:
    a = answer.lower()
    return any(p in a for p in _UNSURE_PHRASES)
# ---------------------------------------------------------------------------
# FILE BUILD TOOL — "universal file builder", the Claude-style artifact
# generator. Detects truncation via the real finish_reason (never an AI
# guessing "does this look done"), auto-continues until the model actually
# reports "stop", uploads the finished file to Supabase Storage, and
# registers a reference in the user's docs so it's searchable later.
# ---------------------------------------------------------------------------
SUPABASE_URL         = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")  # service_role key — server-side only, never the anon key
SUPABASE_BUCKET      = "ooor_bucket"
FILE_BUILD_MAX_CONTINUATIONS = 8

_FENCE_RE = re.compile(r"^```[a-zA-Z]*\n|```$", re.MULTILINE)


def _upload_to_supabase(userid: str, filename: str, content: str) -> Optional[str]:
    """
    Uploads file content to Supabase Storage and returns a public URL, or
    None on failure. Never raises — a failed upload should degrade to
    "here's your file inline" rather than crash the whole build.
    """
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        print("[FILEBUILD] SUPABASE_URL / SUPABASE_SERVICE_KEY not set — skipping upload")
        return None

    storage_path = f"{userid}/{filename}"
    upload_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{storage_path}"

    try:
        resp = requests.post(
            upload_url,
            headers={
                "apikey": SUPABASE_SERVICE_KEY,
                "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
                "Content-Type": "text/plain",
                "x-upsert": "true",  # overwrite if same filename already exists
            },
            data=content.encode("utf-8"),
            timeout=30,
        )
        if resp.status_code not in (200, 201):
            print(f"[FILEBUILD] Supabase upload failed: {resp.status_code} — {resp.text[:200]}")
            return None
        return f"{SUPABASE_URL}/storage/v1/object/public/{SUPABASE_BUCKET}/{storage_path}"
    except Exception as e:
        print(f"[FILEBUILD] Supabase upload error: {e}")
        return None


def _upload_bytes_to_supabase(userid: str, filename: str, data: bytes, content_type: str) -> Optional[str]:
    """
    Same as _upload_to_supabase() but for raw binary content (zips,
    images, etc) instead of text — takes real bytes and an explicit
    content_type rather than assuming text/plain + UTF-8 encoding.
    Never raises; returns None on failure. Same deterministic
    userid/filename -> storage_path -> public URL scheme, so re-uploading
    under the same filename (e.g. after an edit) returns the SAME url.
    """
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        print("[FILEBUILD] SUPABASE_URL / SUPABASE_SERVICE_KEY not set — skipping upload")
        return None

    storage_path = f"{userid}/{filename}"
    upload_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{storage_path}"

    try:
        resp = requests.post(
            upload_url,
            headers={
                "apikey": SUPABASE_SERVICE_KEY,
                "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
                "Content-Type": content_type,
                "x-upsert": "true",
            },
            data=data,
            timeout=30,
        )
        if resp.status_code not in (200, 201):
            print(f"[FILEBUILD] Supabase binary upload failed: {resp.status_code} — {resp.text[:200]}")
            return None
        return f"{SUPABASE_URL}/storage/v1/object/public/{SUPABASE_BUCKET}/{storage_path}"
    except Exception as e:
        print(f"[FILEBUILD] Supabase binary upload error: {e}")
        return None


_BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}"}


def _bracket_balance_ok(text: str) -> bool:
    """
    Heuristic sanity check, not a real parser — just totals up (), [], {}
    across the WHOLE file and confirms opens == closes for each pair. This
    can't catch every possible syntax break (a bracket inside a string
    literal still counts), but it reliably catches the most common
    edit_file mistake: a find/replace that adds or removes one side of a
    pair without the other. Used only as an advisory warning to the AI,
    never as a hard block — a legitimately balanced-looking edit can still
    be wrong in other ways, and this should never stop a real edit from
    saving.
    """
    counts = {ch: 0 for pair in _BRACKET_PAIRS.items() for ch in pair}
    for ch in text:
        if ch in counts:
            counts[ch] += 1
    return all(counts[open_ch] == counts[close_ch] for open_ch, close_ch in _BRACKET_PAIRS.items())


def edit_file(path: str, find_text: str, replace_text: str, userid: Optional[str] = None):
    """
    Surgically edits ONE saved file in place — finds an EXACT, UNIQUE
    match of `find_text` in the file's real saved content and replaces it
    with `replace_text`. Does NOT retype or resend the whole file; the AI
    only has to write the small snippet that's actually changing.

    WHY THIS EXISTS: for a big file, asking even a strong model to output
    the ENTIRE file again just to change one line wastes huge amounts of
    tokens/time, and is exactly where small/weak models start dropping or
    corrupting content they were supposed to leave untouched. This tool
    instead: reads the real content already saved via build_file (see the
    fix above — build_file now saves REAL content, not just a pointer),
    does a plain string find/replace, and re-uploads to the SAME storage
    path — Supabase's x-upsert means this returns the exact same public
    URL back, no new link, no cost of re-uploading unrelated files.

    SAFETY: find_text must match EXACTLY ONCE in the file.
      - 0 matches -> error, asks the AI to re-check the exact text (don't
        guess/retry blindly — re-reading via workspace_read
        first is the correct move).
      - 2+ matches -> error, asks the AI to include more surrounding
        context in find_text to make the match unique, rather than
        silently picking one and possibly editing the wrong occurrence.

    Also runs a bracket-balance sanity check (see _bracket_balance_ok)
    on the result and includes a "bracket_warning" flag if it looks like
    the edit broke a (), [], or {} pairing — advisory only, the edit still
    saves either way, since this heuristic can't tell a real break from a
    bracket that was always inside a string/comment.

    Generator — yields {"type": "status", ...} progress, then a final
    {"type": "file_result", "success", "url", "filename", ...} event,
    same shape build_file() uses.
    """
    if not userid:
        yield {"type": "file_result", "success": False, "url": None, "filename": path or "file", "error": "no userid on this session"}
        return
    if not path:
        yield {"type": "file_result", "success": False, "url": None, "filename": "file", "error": "no path given"}
        return

    yield {"type": "status", "text": f"Reading {path}...", "detail": None, "icon": "docs"}

    from gpt2_workspace import workspace_read_text, workspace_write
    _text, _read_err = workspace_read_text(userid, path)
    if _text is None:
        yield {"type": "file_result", "success": False, "url": None, "filename": path, "error": _read_err}
        return
    doc = {"content": _text}

    content = doc.get("content", "")
    occurrences = content.count(find_text) if find_text else 0

    if occurrences == 0:
        yield {
            "type": "file_result",
            "success": False,
            "url": None,
            "filename": path,
            "error": (
                "find_text did not match anywhere in the file. Re-read the file "
                "(workspace_read) to get the exact current text "
                "before trying again — do not guess."
            ),
        }
        return

    if occurrences > 1:
        yield {
            "type": "file_result",
            "success": False,
            "url": None,
            "filename": path,
            "error": (
                f"find_text matched {occurrences} times — it must match exactly "
                "once. Include more surrounding lines/context in find_text to "
                "make the match unique before retrying."
            ),
        }
        return

    yield {"type": "status", "text": f"Editing {path}...", "detail": None, "icon": "build"}
    new_content = content.replace(find_text, replace_text, 1)
    bracket_warning = not _bracket_balance_ok(new_content)

    yield {"type": "status", "text": "Uploading updated file...", "detail": None, "icon": "upload"}
    file_url = _upload_to_supabase(userid, os.path.basename(path), new_content)

    _ws = workspace_write(userid, path, new_content)   # the ONE file store
    if not _ws.get("success"):
        print(f"[EDIT_FILE] workspace write failed for {path}: {_ws.get('error')}")

    yield {
        "type": "status",
        "text": "Done" + (" — heads up, brackets look unbalanced after this edit, worth double-checking" if bracket_warning else ""),
        "detail": None,
        "icon": "warning" if bracket_warning else "success",
    }
    yield {
        "type": "file_result",
        "success": bool(file_url),
        "url": file_url,
        "filename": path,
        "bracket_warning": bracket_warning,
        "new_size": len(new_content),
    }


EDIT_EXECUTOR_MAX_ATTEMPTS = 3


def _edit_executor_system_prompt() -> str:
    return (
        "You are a precise code-editing executor. You will be given the FULL "
        "current content of one file and a short plain-English instruction "
        "describing a single change to make. Your entire job is to locate the "
        "exact snippet in the file that needs to change and decide what it "
        "should become.\n\n"
        "Respond with ONLY a JSON object, nothing else — no markdown fences, "
        "no explanation before or after:\n"
        '{"find": "<exact substring copied verbatim from the file>", '
        '"replace": "<the new text to put in its place>"}\n\n'
        "Rules:\n"
        "- find must be copied character-for-character from the file content "
        "you were given — do not retype it from memory, do not fix "
        "whitespace, do not guess.\n"
        "- find must be the SMALLEST snippet that still uniquely identifies "
        "the one spot to change — usually one line or a few, not the whole "
        "function or file.\n"
        "- If the instruction only makes sense applied to one specific "
        "occurrence and the file has several similar-looking ones, include "
        "enough surrounding lines in find to make it unique.\n"
        "- Output ONLY the JSON object, nothing before or after it."
    )


def edit_file_by_intent(path: str, instruction: str, userid: Optional[str] = None):
    """
    Two-step "planner -> executor" edit tool, for weak/small backend models
    that struggle to both DECIDE what to change and correctly retype an
    exact, unique find/replace pair in a single shot.

    The calling model (the "planner") only supplies a short plain-English
    instruction here — e.g. "change the submit button's color to blue" —
    NOT exact find/replace text. This function is the "executor": it reads
    the file's real current content, hands both the content and the
    instruction to a dedicated model call whose ONLY job is to return
    {"find", "replace"} JSON, validates that find matches EXACTLY ONCE
    (the same rule edit_file() enforces), and on success calls the real
    edit_file() to apply it.

    If the executor's proposed find text doesn't match exactly once, it's
    told precisely why (0 vs 2+ matches, or invalid JSON) and asked again
    — up to EDIT_EXECUTOR_MAX_ATTEMPTS times, the same kind of corrective
    feedback a human reviewer would give, rather than silently failing or
    guessing which occurrence to touch.

    Generator — yields {"type": "status", ...} progress, then delegates to
    edit_file()'s own final {"type": "file_result", ...} event once a
    valid find/replace pair is found (or yields its own file_result with
    an "error" if every attempt is exhausted).
    """
    if not userid:
        yield {"type": "file_result", "success": False, "url": None, "filename": path or "file", "error": "no userid on this session"}
        return
    if not path:
        yield {"type": "file_result", "success": False, "url": None, "filename": "file", "error": "no path given"}
        return
    if not instruction or not instruction.strip():
        yield {"type": "file_result", "success": False, "url": None, "filename": path, "error": "no instruction given"}
        return

    yield {"type": "status", "text": f"Reading {path}...", "detail": None, "icon": "docs"}
    from gpt2_workspace import workspace_read_text, workspace_write
    _text, _read_err = workspace_read_text(userid, path)
    if _text is None:
        yield {"type": "file_result", "success": False, "url": None, "filename": path, "error": _read_err}
        return
    doc = {"content": _text}

    content = doc.get("content", "")
    if not content:
        yield {"type": "file_result", "success": False, "url": None, "filename": path, "error": "file is empty, nothing to edit"}
        return

    messages = [
        {"role": "system", "content": _edit_executor_system_prompt()},
        {"role": "user", "content": f"FILE CONTENT ({path}):\n\n{content}\n\nINSTRUCTION: {instruction.strip()}"},
    ]

    feedback = None
    for attempt in range(1, EDIT_EXECUTOR_MAX_ATTEMPTS + 1):
        yield {
            "type": "status",
            "text": "Working out the exact edit..." if attempt == 1 else f"Refining edit (attempt {attempt})...",
            "detail": instruction.strip()[:60],
            "icon": "wrench",
        }
        if feedback:
            messages.append({"role": "user", "content": feedback})

        raw, provider, finish_reason = _call_provider_chain_full(
            TEXT_PROVIDERS, messages, temperature=0.1, max_tokens=4000,
        )
        if raw is None:
            yield {"type": "file_result", "success": False, "url": None, "filename": path, "error": "editor model unavailable — try again shortly"}
            return

        messages.append({"role": "assistant", "content": raw})

        try:
            cleaned = _FENCE_RE.sub("", raw).strip()
            parsed = json.loads(cleaned)
            find_text = parsed.get("find", "") or ""
            replace_text = parsed.get("replace", "") or ""
        except Exception:
            feedback = (
                'That was not valid JSON. Respond with ONLY the JSON object '
                '{"find": "...", "replace": "..."}, nothing else — no '
                "explanation, no markdown fences."
            )
            continue

        if not find_text:
            feedback = (
                '"find" was empty. It must be a real, non-empty snippet '
                "copied exactly from the FILE CONTENT shown above."
            )
            continue

        occurrences = content.count(find_text)
        if occurrences == 0:
            feedback = (
                "That exact text was not found in the file — you may have "
                "retyped it slightly wrong (whitespace, quotes, indentation, "
                "etc). Copy the snippet character-for-character from the "
                "FILE CONTENT shown above and try again."
            )
            continue
        if occurrences > 1:
            feedback = (
                f"That text matched {occurrences} places in the file — it "
                "must match exactly once. Include a bit more surrounding "
                "context (e.g. the line above or below it) so it's unique, "
                "then try again."
            )
            continue

        # Valid, unique match — hand off to the real edit_file() to apply
        # it. This is where the actual file gets read again, patched, and
        # re-uploaded — edit_file() re-validates independently, so there's
        # no risk of a race between this check and the real write.
        for event in edit_file(path=path, find_text=find_text, replace_text=replace_text, userid=userid):
            yield event
        return

    yield {
        "type": "file_result",
        "success": False,
        "url": None,
        "filename": path,
        "error": f"Couldn't land a unique edit after {EDIT_EXECUTOR_MAX_ATTEMPTS} attempts — try a more specific instruction, or describe exactly where in the file the change belongs.",
    }


_CHAT_LEAD_RE = re.compile(
    r"^\s*(sure[,!.]|okay[,!.]|alright[,!.]|certainly[,!.]|of course[,!.]|"
    r"here'?s?\b|here is\b|here are\b|i'?ll\b.*\b(continue|resume|finish)\b|"
    r"continuing from\b|\[continuing)",
    re.IGNORECASE,
)
_CHAT_TRAIL_RE = re.compile(
    r"^\s*(let me know\b|i hope this helps\b|hope this helps\b|"
    r"feel free to\b|that'?s (it|all)\b|done[!.]?\s*$)",
    re.IGNORECASE,
)


def _sanitize_file_chunk(text: str) -> str:
    """
    Strips obvious conversational framing from the very start/end of a
    single generation round — "Here's the code:", "Let me know if you need
    anything else", "Continuing from here:", etc. Deliberately
    conservative: only touches the first/last lines of a chunk, never the
    middle, since mid-chunk regex stripping risks deleting real comments
    or content. This runs on EVERY round, including continuations — that's
    what stops a stray "Continuing from where I left off:" line from a
    later round getting permanently baked into full_content, which is
    exactly what was corrupting continuations before: each round's answer
    was appended raw, so any chatter in round 1 stayed in the file's
    context for every round after it, compounding.

    Mid-file drift across the WHOLE assembled file is a different problem,
    handled separately by _verify_file_is_clean() below, which uses a
    model to classify specific lines instead of guessing with regex.
    """
    lines = text.splitlines()
    while lines and (lines[0].strip() == "" or _CHAT_LEAD_RE.match(lines[0])):
        lines.pop(0)
    while lines and (lines[-1].strip() == "" or _CHAT_TRAIL_RE.match(lines[-1])):
        lines.pop()
    return "\n".join(lines)


def _verify_file_is_clean(filename: str, content: str) -> tuple:
    """
    Runs once, on the FULLY ASSEMBLED file, right before upload — this is
    the model tracing its own finished work, not a hardcoded "done" status.
    Deliberately does NOT ask the model to regenerate the file (that risks
    it silently paraphrasing or altering real content while "cleaning" it
    — a worse bug than the one being fixed). Instead it only asks for the
    LINE NUMBERS of any leftover chatter; removal itself happens
    deterministically in Python, so real content can never be rewritten,
    only exact flagged lines dropped.

    Returns (was_dirty: bool, cleaned_content: str, removed_line_numbers: list).
    On any failure (no provider, bad JSON), fails safe: returns not-dirty
    and the original content untouched rather than risking corruption.
    """
    lines = content.splitlines()
    numbered = "\n".join(f"{i + 1}: {line}" for i, line in enumerate(lines))

    verify_system = (
        f"You will be shown a file named '{filename}', with line numbers "
        "prefixed (format 'N: content'). Find any lines that are leftover "
        "conversational AI chatter that doesn't belong in the actual file — "
        "things like 'Here's the code:', 'I'll continue from here', 'Let me "
        "know if you need anything else', greetings, or meta-commentary "
        "about the build process. Do NOT flag real comments that are "
        "genuinely part of the code/document itself (like '# this function "
        "validates input').\n\n"
        "Reply with ONLY a raw JSON array of line numbers to remove, e.g. "
        "[1, 47, 48]. If nothing needs removing, reply with exactly: []"
    )
    messages = [
        {"role": "system", "content": verify_system},
        {"role": "user", "content": numbered},
    ]

    answer, _ = _call_provider_chain(TEXT_PROVIDERS, messages, temperature=0.0, max_tokens=500)
    if not answer:
        return False, content, []

    try:
        raw = answer.strip().strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
        bad_lines = set(json.loads(raw))
    except Exception:
        return False, content, []

    if not bad_lines:
        return False, content, []

    cleaned_lines = [line for i, line in enumerate(lines, start=1) if i not in bad_lines]
    return True, "\n".join(cleaned_lines), sorted(bad_lines)


def build_file(filename: str, content: str, userid: Optional[str] = None):
    """
    Uploads a file whose content the AI has ALREADY WRITTEN ITSELF, as a
    real argument in its own tool call — `content` is the complete,
    finished file text, not a request for this tool to go write one.

    REPLACES build_file_with_continuation(): that version only ever took
    `filename` from the AI's tool-call args, ignored everything else, and
    opened a SEPARATE model conversation seeded with just the raw original
    user message to generate content from scratch. That meant whatever
    specific plan the orchestrating AI had already worked out (e.g. "file
    1 is the login page styled X, file 2 is the dashboard styled Y") was
    thrown away — every file came out generic and disconnected from the
    real plan, and only one file could ever survive per turn since the
    caller kept a single `file_result` variable. Now the AI supplies exact
    content per file, in its own <<TOOL_CALL>>, so multiple distinct
    build_file calls in one turn each carry their own real content.

    Generator — yields the same {"type": "status", ...} shape as before,
    plus a final {"type": "file_result", ...} event.
    """
    if not filename:
        yield {"type": "file_result", "success": False, "url": None, "filename": "file"}
        return
    if not content or not content.strip():
        yield {"type": "status", "text": f"{filename} had no content to save", "detail": None, "icon": "warning"}
        yield {"type": "file_result", "success": False, "url": None, "filename": filename}
        return

    yield {"type": "status", "text": f"Building {filename}...", "detail": None, "icon": "build"}

    # Strip a wrapping ```fence``` if the model added one anyway — the one
    # bit of cleanup still worth doing even on trusted, AI-supplied content.
    clean_content = _FENCE_RE.sub("", content).strip()

    yield {"type": "status", "text": "Uploading file...", "detail": None, "icon": "upload"}
    file_url = _upload_to_supabase(userid or "anonymous", filename, clean_content)

    if userid:
        try:
            from gpt2_workspace import workspace_write
            workspace_write(userid, filename, clean_content)   # the ONE file store
        except Exception as e:
            print(f"[FILEBUILD] couldn't save {filename} to the workspace: {e}")

    yield {
        "type": "status",
        "text": "Done" if file_url else "File built but upload failed",
        "detail": None,
        "icon": "success" if file_url else "warning",
    }
    yield {
        "type": "file_result",
        "success": bool(file_url),
        "url": file_url,
        "filename": filename,
    }


MAX_FILES_PER_BUILD_CALL = 39


def build_multiple_files(files: list, userid: Optional[str] = None):
    """
    Builds and uploads several files in ONE tool call — each item in
    `files` must be a dict like {"filename": ..., "content": ...}.

    WHY THIS EXISTS: calling build_file() once per file would burn one
    full tool-round per file (see MAX_TOOL_ROUNDS in gpt2_tools.py, = 20)
    — so a request for even 25 files couldn't complete in a single turn.
    This tool builds the whole batch inside a SINGLE round instead.

    Capped at MAX_FILES_PER_BUILD_CALL (39) files per call. If more than
    39 are supplied, only the first 39 are built — the rest are silently
    dropped from this call, and the tool result explicitly tells the AI
    to call build_multiple_files again with the remaining files to
    continue, rather than trying to cram everything into one call or
    silently losing the extra files with no explanation.

    Generator — yields {"type": "status", ...} progress per file, plus a
    final {"type": "batch_result", "files": [...], "truncated": bool,
    "remaining_count": int} event. Each entry in the final "files" list
    has the same {"success", "url", "filename"} shape build_file() uses.
    """
    if not files:
        yield {"type": "batch_result", "files": [], "truncated": False, "remaining_count": 0}
        return

    total_requested = len(files)
    truncated = total_requested > MAX_FILES_PER_BUILD_CALL
    batch = files[:MAX_FILES_PER_BUILD_CALL]
    remaining_count = max(0, total_requested - MAX_FILES_PER_BUILD_CALL)

    if truncated:
        yield {
            "type": "status",
            "text": f"Building first {MAX_FILES_PER_BUILD_CALL} of {total_requested} files "
                    f"(call this tool again with the remaining {remaining_count} after)",
            "detail": None,
            "icon": "warning",
        }

    results = []
    for i, item in enumerate(batch, 1):
        filename = (item or {}).get("filename") or f"file_{i}.txt"
        content = (item or {}).get("content") or ""

        if not content.strip():
            yield {"type": "status", "text": f"{filename} had no content, skipped", "detail": None, "icon": "warning"}
            results.append({"success": False, "url": None, "filename": filename})
            continue

        yield {"type": "status", "text": f"Building {filename} ({i}/{len(batch)})...", "detail": None, "icon": "build"}
        clean_content = _FENCE_RE.sub("", content).strip()
        file_url = _upload_to_supabase(userid or "anonymous", filename, clean_content)

        if userid:
            try:
                from gpt2_workspace import workspace_write
                workspace_write(userid, filename, clean_content)   # the ONE file store
            except Exception as e:
                print(f"[FILEBUILD] couldn't save {filename} to the workspace: {e}")

        results.append({"success": bool(file_url), "url": file_url, "filename": filename})

    succeeded = sum(1 for r in results if r["success"])
    yield {
        "type": "status",
        "text": f"Built {succeeded}/{len(batch)} files"
                + (f" — {remaining_count} more to go, call build_multiple_files again" if truncated else ""),
        "detail": None,
        "icon": "success" if succeeded == len(batch) else "warning",
    }
    yield {
        "type": "batch_result",
        "files": results,
        "truncated": truncated,
        "remaining_count": remaining_count,
    }


def build_zip_file(files: list, zip_filename: str, userid: Optional[str] = None):
    """
    Bundles several files into ONE .zip archive and uploads that single
    archive, instead of uploading each file separately — use this when
    the user explicitly wants everything as one downloadable package
    (e.g. "zip these up", "send it all as one file"). This is why
    build_file/build_multiple_files were switched to store REAL content
    directly with the AI's own tool call, instead of re-fetching from
    Supabase after upload — that same real content is what gets packed
    here, no extra round trip needed.

    `files` is the same shape build_multiple_files() takes: a list of
    {"filename": ..., "content": ...} dicts, each with COMPLETE real
    content already written by the AI. Same MAX_FILES_PER_BUILD_CALL (39)
    cap and truncation behavior — if more are supplied, only the first 39
    go into the zip and the result tells the AI how many remain.

    Generator — yields {"type": "status", ...} progress, then a final
    {"type": "file_result", "success", "url", "filename"} event — the
    SAME shape build_file() uses, since this produces exactly one
    downloadable file (the archive itself). Zip content is binary, so
    unlike build_file/build_multiple_files this does NOT write
    the archive into the workspace — edit the individual text files instead.
    """
    import zipfile
    import io

    if not files:
        yield {"type": "file_result", "success": False, "url": None, "filename": zip_filename or "archive.zip"}
        return

    if not zip_filename:
        zip_filename = "archive.zip"
    if not zip_filename.lower().endswith(".zip"):
        zip_filename += ".zip"

    total_requested = len(files)
    truncated = total_requested > MAX_FILES_PER_BUILD_CALL
    batch = files[:MAX_FILES_PER_BUILD_CALL]
    remaining_count = max(0, total_requested - MAX_FILES_PER_BUILD_CALL)

    if truncated:
        yield {
            "type": "status",
            "text": f"Zipping first {MAX_FILES_PER_BUILD_CALL} of {total_requested} files "
                    f"(call build_zip_file again with the remaining {remaining_count} as a separate archive)",
            "detail": None,
            "icon": "warning",
        }

    yield {"type": "status", "text": f"Packing {len(batch)} file(s) into {zip_filename}...", "detail": None, "icon": "build"}

    buffer = io.BytesIO()
    packed = 0
    try:
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for i, item in enumerate(batch):
                inner_name = (item or {}).get("filename") or f"file_{i+1}.txt"
                content = (item or {}).get("content") or ""
                if not content.strip():
                    continue
                clean_content = _FENCE_RE.sub("", content).strip()
                zf.writestr(inner_name, clean_content)
                packed += 1
    except Exception as e:
        print(f"[FILEBUILD] zip packing failed: {e}")
        yield {"type": "file_result", "success": False, "url": None, "filename": zip_filename}
        return

    if packed == 0:
        yield {"type": "status", "text": "No files had content to zip", "detail": None, "icon": "warning"}
        yield {"type": "file_result", "success": False, "url": None, "filename": zip_filename}
        return

    yield {"type": "status", "text": "Uploading archive...", "detail": None, "icon": "upload"}
    zip_bytes = buffer.getvalue()
    file_url = _upload_bytes_to_supabase(userid or "anonymous", zip_filename, zip_bytes, "application/zip")


    yield {
        "type": "status",
        "text": "Done" if file_url else "Zip built but upload failed",
        "detail": None,
        "icon": "success" if file_url else "warning",
    }
    yield {
        "type": "file_result",
        "success": bool(file_url),
        "url": file_url,
        "filename": zip_filename,
        "truncated": truncated,
        "remaining_count": remaining_count,
    }


_REMBG_SESSION = None  # lazy-initialized, reused across calls so the model doesn't reload every request


def _get_rembg_session():
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        from rembg import new_session
        # u2netp: ~4MB, lighter/faster than the default u2net (~176MB) —
        # trades some accuracy for actually being viable on a CPU-only,
        # limited-RAM host like Render's free/Starter tiers. Swap to
        # "u2net" if hosting moves to something with more headroom and
        # quality matters more than footprint.
        _REMBG_SESSION = new_session("u2netp")
    return _REMBG_SESSION


def remove_background(image_url: str, userid: Optional[str] = None, filename: Optional[str] = None):
    """
    Removes the background from an existing image (given its URL) and
    uploads the result as a transparent PNG. Uses rembg (a real ML
    background-removal model) for the actual segmentation — Pillow alone
    has no concept of "subject vs background" in a photo, it can only
    draw/composite/convert, so rembg does the real work and Pillow just
    handles decoding/re-encoding the result into a clean PNG.

    Requires the `rembg` and `pillow` packages to be installed
    (pip install rembg pillow --break-system-packages) — if they're
    missing, this fails with a clear, honest error instead of crashing.

    Generator — yields {"type": "status", ...} progress, then a final
    {"type": "file_result", "success", "url", "filename"} event.
    """
    if not image_url:
        yield {"type": "file_result", "success": False, "url": None, "filename": filename or "image.png", "error": "no image_url given"}
        return

    yield {"type": "status", "text": "Loading image...", "detail": None, "icon": "docs"}

    # Generated-image links (pollinations etc.) re-render on every fetch and often answer 429/503 the
    # second time. Retry a few times with a growing pause before giving up.
    input_bytes, fetch_err = None, None
    for attempt in range(4):
        try:
            resp = requests.get(image_url, timeout=45, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                fetch_err = f"{resp.status_code} from the image host"
                time.sleep(3 * (attempt + 1))
                continue
            resp.raise_for_status()
            input_bytes = resp.content
            break
        except requests.exceptions.Timeout as e:
            fetch_err = e
            time.sleep(2)
        except Exception as e:
            fetch_err = e
            break
    if input_bytes is None:
        yield {"type": "file_result", "success": False, "url": None, "filename": filename or "image.png", "error": f"Couldn't fetch the image: {fetch_err}"}
        return

    yield {"type": "status", "text": "Removing background...", "detail": None, "icon": "build"}

    try:
        import sys as _sys
        if PACKAGE_INSTALL_DIR not in _sys.path:
            _sys.path.append(PACKAGE_INSTALL_DIR)
        try:
            from rembg import remove as rembg_remove
            from PIL import Image
        except ImportError:
            # Not on the host yet — try the SAME shared install path
            # run_code uses instead of failing immediately. First call
            # ever to hit this pays the real cost (rembg pulls in
            # onnxruntime, a large binary wheel); every call after that,
            # from this tool or from run_code, reuses the same shared
            # directory and skips straight to importable.
            yield {"type": "status", "text": "Installing background-removal model (first time only)...", "detail": None, "icon": "sandbox"}
            ok, install_err = _ensure_packages(["rembg", "pillow"])
            if not ok:
                yield {
                    "type": "file_result",
                    "success": False,
                    "url": None,
                    "filename": filename or "image.png",
                    "error": f"Background removal isn't available and couldn't be installed automatically: {install_err}",
                }
                return
            from rembg import remove as rembg_remove
            from PIL import Image
        import io as _io

        session = _get_rembg_session()
        output_bytes = rembg_remove(input_bytes, session=session)

        # Round-trip through Pillow to guarantee a clean, valid PNG
        # regardless of what rembg handed back.
        img = Image.open(_io.BytesIO(output_bytes)).convert("RGBA")
        out_buffer = _io.BytesIO()
        img.save(out_buffer, format="PNG")
        final_bytes = out_buffer.getvalue()
    except Exception as e:
        print(f"[REMOVE_BG] processing failed: {e}")
        yield {"type": "file_result", "success": False, "url": None, "filename": filename or "image.png", "error": f"Background removal failed: {e}"}
        return

    out_filename = filename or "no_background.png"
    if not out_filename.lower().endswith(".png"):
        out_filename += ".png"

    yield {"type": "status", "text": "Uploading result...", "detail": None, "icon": "upload"}
    file_url = _upload_bytes_to_supabase(userid or "anonymous", out_filename, final_bytes, "image/png")


    yield {
        "type": "status",
        "text": "Done" if file_url else "Processed but upload failed",
        "detail": None,
        "icon": "success" if file_url else "warning",
    }
    yield {"type": "file_result", "success": bool(file_url), "url": file_url, "filename": out_filename}


# Whitelisted drawing operations for create_image(). This is a fixed,
# already-audited set of real Pillow calls — the AI supplies DATA (which
# op, with what coordinates/colors), never CODE. This is deliberately not
# an arbitrary-code-execution tool: there is no path from a tool call here
# to executing anything the AI wrote itself.
_IMAGE_MAX_DIM = 2000  # caps memory/time per image; generous for anything UI-mockup-sized


def create_image(
    width: int,
    height: int,
    operations: list,
    background_color: Optional[str] = "#ffffff",
    filename: Optional[str] = None,
    userid: Optional[str] = None,
):
    """
    Draws a real image from a list of structured drawing operations and
    uploads it — NOT by running AI-written code, by interpreting a fixed,
    whitelisted set of operation types against real Pillow calls. Each
    item in `operations` is a dict like:
      {"op": "rectangle", "xy": [x0, y0, x1, y1], "fill": "#ff0000"}
      {"op": "ellipse",   "xy": [x0, y0, x1, y1], "fill": "#00ff00"}
      {"op": "line",      "xy": [x0, y0, x1, y1], "fill": "#000000", "width": 2}
      {"op": "polygon",   "xy": [x0, y0, x1, y1, x2, y2, ...], "fill": "#0000ff"}
      {"op": "text",      "xy": [x, y], "text": "Hello", "fill": "#000000"}
    Unknown op types or malformed entries are skipped individually (with a
    warning collected) rather than failing the whole image.

    width/height capped at _IMAGE_MAX_DIM (2000) each.

    Generator — yields {"type": "status", ...} progress, then a final
    {"type": "file_result", "success", "url", "filename", "warnings"}
    event.
    """
    try:
        import sys as _sys
        if PACKAGE_INSTALL_DIR not in _sys.path:
            _sys.path.append(PACKAGE_INSTALL_DIR)
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            ok, install_err = _ensure_packages(["pillow"])
            if not ok:
                yield {
                    "type": "file_result",
                    "success": False,
                    "url": None,
                    "filename": filename or "image.png",
                    "error": f"Image creation isn't available and couldn't be installed automatically: {install_err}",
                }
                return
            from PIL import Image, ImageDraw, ImageFont
        import io as _io
    except Exception as e:
        yield {
            "type": "file_result",
            "success": False,
            "url": None,
            "filename": filename or "image.png",
            "error": f"Image creation failed to load: {e}",
        }
        return

    width = max(1, min(int(width or 512), _IMAGE_MAX_DIM))
    height = max(1, min(int(height or 512), _IMAGE_MAX_DIM))

    yield {"type": "status", "text": f"Drawing {width}x{height} image...", "detail": None, "icon": "build"}

    img = Image.new("RGBA", (width, height), background_color or "#ffffff")
    draw = ImageDraw.Draw(img)
    warnings = []

    for i, op in enumerate(operations or []):
        try:
            kind = (op or {}).get("op")
            if kind == "rectangle":
                draw.rectangle(op["xy"], fill=op.get("fill"), outline=op.get("outline"), width=op.get("outline_width", 1))
            elif kind == "ellipse":
                draw.ellipse(op["xy"], fill=op.get("fill"), outline=op.get("outline"), width=op.get("outline_width", 1))
            elif kind == "line":
                draw.line(op["xy"], fill=op.get("fill", "#000000"), width=op.get("width", 1))
            elif kind == "polygon":
                draw.polygon(op["xy"], fill=op.get("fill"), outline=op.get("outline"))
            elif kind == "text":
                font = ImageFont.load_default()
                draw.text(op["xy"], str(op.get("text", "")), fill=op.get("fill", "#000000"), font=font)
            else:
                warnings.append(f"op #{i}: unknown op type '{kind}', skipped")
        except Exception as e:
            warnings.append(f"op #{i} ({op.get('op') if isinstance(op, dict) else '?'}): {e}, skipped")

    out_filename = filename or "generated_image.png"
    if not out_filename.lower().endswith(".png"):
        out_filename += ".png"

    buffer = _io.BytesIO()
    img.save(buffer, format="PNG")
    image_bytes = buffer.getvalue()

    yield {"type": "status", "text": "Uploading image...", "detail": None, "icon": "upload"}
    file_url = _upload_bytes_to_supabase(userid or "anonymous", out_filename, image_bytes, "image/png")


    yield {
        "type": "status",
        "text": "Done" if file_url else "Image built but upload failed",
        "detail": None,
        "icon": "success" if file_url else "warning",
    }
    yield {
        "type": "file_result",
        "success": bool(file_url),
        "url": file_url,
        "filename": out_filename,
        "warnings": warnings,
    }


def redisplay_file(url: str, filename: str) -> dict:
    """
    Re-emits a file card for a file that was already built/uploaded
    earlier in THIS conversation — for when the user says "send that file
    again" / "drop it again" without wanting it rebuilt from scratch.
    Mirrors redisplay_images: does NOT regenerate content or re-upload,
    it only reshapes what the AI already recalls (filename + real url,
    e.g. from its own [INTERNAL MEMORY NOTE] in earlier history) into the
    same shape build_file's file_result event uses.
    """
    if not url or not filename:
        return {"success": False, "url": None, "filename": filename or "file"}
    return {"success": True, "url": url, "filename": filename}


def build_file_with_continuation(prompt: str, filename: str, userid: Optional[str], history: list):
    """
    DEPRECATED — no longer registered as a tool (see build_file() above,
    which replaced it). Left in place only for reference/rollback; not
    imported or called anywhere anymore.
    """
    build_system = (
        "You are building a complete, real file for the user based on their "
        "request. Output ONLY the file's raw content — no explanation before "
        "or after, no markdown fences unless the file format itself is "
        "markdown. If your response gets cut off before the file is "
        "complete, you will be asked to continue — when that happens, "
        "resume EXACTLY where you left off, mid-line if necessary, with no "
        "repeated content and no re-introduction. When the file is fully, "
        "genuinely complete, end your output with exactly: <<<FILE_DONE>>>"
    )

    messages = [
        {"role": "system", "content": build_system},
        {"role": "user", "content": prompt.strip()},
    ]

    full_content = ""
    for round_num in range(1, FILE_BUILD_MAX_CONTINUATIONS + 1):
        yield {
            "type": "status",
            "text": f"Building {filename}..." if round_num == 1 else f"Continuing {filename} (part {round_num})...",
            "detail": None,
            "icon": "build"
        }

        answer, provider, finish_reason = _call_provider_chain_full(
            TEXT_PROVIDERS, messages, temperature=0.3, max_tokens=16000,
        )

        if answer is None:
            yield {"type": "status", "text": "Build failed — no provider available", "detail": None, "icon": "warning"}
            yield {"type": "file_result", "success": False, "url": None, "filename": filename}
            return 
        clean_chunk = _sanitize_file_chunk(answer)
        full_content += clean_chunk
        messages.append({"role": "assistant", "content": clean_chunk})

        done_marker_found = "<<<FILE_DONE>>>" in full_content
        if done_marker_found:
            full_content = full_content.replace("<<<FILE_DONE>>>", "").rstrip()

        if finish_reason == "stop" or done_marker_found:
            break

        # finish_reason == "length" (or anything not "stop") — genuinely
        # truncated mid-file. Ask it to continue from exactly where it
        # stopped, with the full accumulated content as context.
        yield {
            "type": "status",
            "text": "Response was cut off mid-file — continuing automatically",
            "detail": f"finish_reason was '{finish_reason}', not 'stop' — the file isn't done yet.",
            "icon": "warning"
        }
        messages.append({
            "role": "user",
            "content": "Continue exactly where you stopped. Do not repeat anything already written.",
        })
    else:
        yield {
            "type": "status",
            "text": f"Stopped after {FILE_BUILD_MAX_CONTINUATIONS} continuation rounds — file may be incomplete",
            "detail": None,
            "icon": "warning"
        }

    # Strip a single wrapping ```fence``` if the model added one anyway
    full_content = _FENCE_RE.sub("", full_content).strip()

    # ── Final trace pass — the AI checks its OWN finished file, with real,
    # visible steps, before anything gets uploaded. This is what actually
    # replaces the old hardcoded "Done" status: instead of just declaring
    # success, it looks at what it built and reports what it found.
    yield {
        "type": "status",
        "text": f"Reviewing {filename} for accuracy...",
        "detail": "Tracing through the finished file to check nothing conversational leaked in.",
        "icon": "search",
    }
    was_dirty, full_content, removed_lines = _verify_file_is_clean(filename, full_content)
    if was_dirty:
        yield {
            "type": "status",
            "text": f"Found {len(removed_lines)} stray line(s) — cleaned up",
            "detail": f"Removed line(s) {removed_lines} that weren't real file content.",
            "icon": "warning",
        }
    else:
        yield {
            "type": "status",
            "text": f"{filename} checks out — no stray content found",
            "detail": None,
            "icon": "success",
        }

    yield {"type": "status", "text": "Uploading file...", "detail": None, "icon": "upload"}
    file_url = _upload_to_supabase(userid or "anonymous", filename, full_content)

    if userid:
        try:
            from gpt2_workspace import workspace_write
            workspace_write(userid, filename, full_content)   # the ONE file store
        except Exception as e:
            print(f"[FILEBUILD] couldn't save {filename} to the workspace: {e}")

    yield {
        "type": "status",
        "text": "Done" if file_url else "File built but upload failed",
        "detail": None,
        "icon": "success" if file_url else "warning"
    }
    yield {
        "type": "file_result",
        "success": bool(file_url),
        "url": file_url,
        "filename": filename,
    }
