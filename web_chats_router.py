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
