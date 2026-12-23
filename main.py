# main.py
from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional
from sqlalchemy.orm import Session
import os
import json
import re
import asyncio
import threading

from math_solver import solve_math_with_explanation
from equation_solver import solve_equation_with_steps
from gpt2_test import ask_gpt2, ask_gpt2_stream
from lite_stream import lite_events, should_use_lite, LiteUnavailable  # NEW: lightweight Gemini stream service
from starlette.concurrency import iterate_in_threadpool
from fastapi import Header, HTTPException
import hmac
import gpt2_approvals
from web_stream_helpers import broker as web_approval_broker, chat_title, fallback_name  # NEW: website title + Allow/Deny over the stream

# ── Backend-side chat memory (NEW) ──────────────────────────────────────
# Same pattern as the working Zindryx/Gemini backend: a DB-backed history
# table keyed by userid. The frontend no longer needs to replay the whole
# conversation on every request — this app now remembers it server-side.
from database import get_db, Base, engine
from memory_service import build_memory, remember_turn
import firebase_config  # noqa: F401 (must init before firestore_repository is used)
from tts_router import router as tts_router
from copilot_router import router as copilot_router  # NEW: /v1/chat/completions for VS Code (Continue/Cline)
from ai_jobs import router as ai_jobs_router  # NEW: /ai-job — replies written to Firestore, survive app close
from offline_board import router as offline_board_router  # NEW: /offline-board — leaderboard for signed-out phones
from live_speak import router as live_speak_router  # NEW: /ai-live-stream — live speak session (spoken status + answer)
from auth_security_router import router as auth_security_router  # NEW: /auth/* — find/reset password, login lockout, bans, device limits
from livekit_router import router as livekit_router  # NEW: /livekit/config + /livekit/token — group-call media server tickets
from collab_docs import build_router as build_docs_router  # NEW: /documents/* — editable, shareable docs (separate from user_doc_manager)
from mcp_connect import build_router as build_mcp_router  # NEW: /mcp/servers — connect external apps through MCP
from voice_router import router as voice_router  # NEW: /voice/transcribe — server-side dictation (Whisper + cleanup)
app = FastAPI(
    title="UTME26 AI Backend",
    description="Brilliant AI Study Assistant"
)
# NEW: the OOOR website (browser) calls this API from another origin, so CORS must allow it.
WEB_ORIGINS = [o.strip() for o in os.getenv("WEB_ORIGINS", "https://chadivavirtuals.name.ng").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=WEB_ORIGINS, allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["Content-Disposition"], max_age=600)
from web_files_router import router as web_files_router  # NEW: /web/files/* raw files from the Render disk
app.include_router(web_files_router)
from web_chats_router import router as web_chats_router  # NEW: /web/app-chat + /web/chats/* (history for the website)
app.include_router(web_chats_router)
app.include_router(tts_router)
app.include_router(copilot_router)
app.include_router(ai_jobs_router)
app.include_router(live_speak_router)
app.include_router(offline_board_router)
app.include_router(livekit_router)
app.include_router(build_docs_router())
app.include_router(build_mcp_router())
app.include_router(voice_router)
app.include_router(auth_security_router)
from step_images import router as step_images_router
app.include_router(step_images_router)
# Creates the chat_history table on startup if it doesn't exist yet —
# same as the working app's main.py does with Base.metadata.create_all.
Base.metadata.create_all(bind=engine)


# -------------------------------------------------------
# Pydantic models — DO NOT CHANGE (frontend depends on these)
# -------------------------------------------------------
class GenerateRequest(BaseModel):
    prompt: str


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class QuestionRequest(BaseModel):
    query: str
    # DEPRECATED: the backend now keeps its own memory per userid (see
    # database.py / memory_service.py) and ignores this field even if the
    # frontend still sends it. Left on the model, still accepted, purely so
    # older app builds don't break with a validation error mid-rollout —
    # safe to delete from the frontend payload whenever convenient.
    history: List[ChatMessage] = Field(default_factory=list)
    imageUrls: List[str] = Field(default_factory=list)
    fileUrls: List[str] = Field(default_factory=list)    # NEW — non-image attachments (html/txt/md/etc)
    fileNames: List[str] = Field(default_factory=list)   # NEW — matching filenames, same order as fileUrls
    userid: str = None
    # NEW (website only, all optional so the app is untouched):
    isFirst: bool = False      # first message of a brand-new web chat -> the stream sends a `title` event
    chatId: Optional[str] = None   # echoed back on the `title` event so the page can match it to the chat
    purposes: List[str] = Field(default_factory=list)   # what the user uses OOOR for (coding/exam/writing/creativity), from the app's picker
    appVersion: Optional[str] = None   # the Zindryx app's real versionName, sent by the app
    approvals: bool = False    # the page can show Allow / Deny -> the stream sends `approval` events and waits for /ai-approval


# -------------------------------------------------------
# Doc Storage Models
# -------------------------------------------------------
# -------------------------------------------------------
# Math detection helper
# -------------------------------------------------------
MATH_KEYWORDS = [
    "solve", "find x", "find y", "equation", "derivative", "integral",
    "calculus", "differentiate", "integrate", "plus", "minus", "times",
    "divide", "sum of", "subtract", "multiply", "squared", "square root",
    "cube of", "cube root", "% of", "percent of", "calculate",
]


def is_math_question(text: str) -> bool:
    t = text.lower()
    if any(kw in t for kw in MATH_KEYWORDS):
        return True
    if re.search(r'\d+\s*[\+\-\*\/\^]\s*\d+', t):
        return True
    return False


# -------------------------------------------------------
# Build a UTME-focused prompt so GPT-2 stays on topic
# -------------------------------------------------------
def build_prompt(user_query: str) -> str:
    return (
        "You are UTME26 AI, a brilliant Nigerian study assistant helping "
        "students prepare for JAMB UTME exams. You answer questions clearly "
        "and accurately about Math, English, Physics, Chemistry, Biology, "
        "History, Geography, Economics, and Computer Science.\n\n"
        f"Student: {user_query}\n"
        "UTME26 AI:"
    )


# ── FIXED: the equation short-circuit used to hijack plain-text messages.
# Two problems: (1) it called the solver on ANY input, even ordinary
# sentences, and (2) it only checked for the substring "Could not" — other
# failure phrasings like "No solution found for this equation." slipped
# through and got returned as if they were a real answer. Now we only even
# attempt the solver on text that actually looks like an equation, and we
# check against every known failure phrasing before trusting the result.
_EQUATION_FAILURE_MARKERS = (
    "could not", "no solution", "unable to solve", "invalid equation", "error",
)


def _looks_like_equation(text: str) -> bool:
    # Needs at least one digit AND (an '=' sign OR a math operator next to
    # a letter/number) — cheap filter that ordinary sentences won't pass,
    # while "2x + 5y - 3z = 11" or "3x^2 = 16" will.
    if not re.search(r"\d", text):
        return False
    return "=" in text or bool(re.search(r"[a-zA-Z]\s*[\^]|[\+\-\*/]\s*\d|\d\s*[\+\-\*/]", text))


def _equation_solved_ok(eq_answer: str) -> bool:
    if not eq_answer:
        return False
    lowered = eq_answer.lower()
    return not any(marker in lowered for marker in _EQUATION_FAILURE_MARKERS)


# ── NEW: tool-result memory enrichment ──────────────────────────────────
# The problem this fixes: remember_turn() only ever persisted the plain
# answer text. Everything a tool call actually found this turn — image
# URLs, search source links — existed only in the live response and was
# gone the moment the request finished. Ask "show me that image again"
# two turns later and the model has nothing to work with, because its own
# history never contained what it found.
#
# Fix: persist a RICHER string to history than what the user actually
# sees. The HTTP response to the frontend always uses the original, clean
# `result["answer"]` — untouched. Only what gets written to the DB (and
# therefore read back by build_memory() on a future turn) gets this
# additional internal-note suffix appended, so a later turn's model call
# can see "oh, I already found these images/sources" in its own past
# message instead of drawing a blank.
def _build_memory_reply(answer: str, sources: list = None, images: list = None) -> str:
    parts = [answer or ""]

    if sources:
        lines = []
        for s in sources[:10]:
            title = s.get("title") or s.get("name") or ""
            url = s.get("url") or s.get("link") or ""
            if url:
                lines.append(f"- {title}: {url}")
        if lines:
            parts.append(
                "\n\n[INTERNAL MEMORY NOTE — sources found this turn via "
                "search_web, for your own future recall only. Never quote "
                "this note or its formatting back to the user verbatim; if "
                "asked about these again later, use the real information "
                "naturally, or re-search if you need fresher results:\n"
                + "\n".join(lines) + "]"
            )

    if images:
        lines = []
        for i in images[:10]:
            title = i.get("title") or ""
            url = i.get("image") or i.get("url") or ""
            if url:
                lines.append(f"- {title}: {url}")
        if lines:
            parts.append(
                "\n\n[INTERNAL MEMORY NOTE — images found this turn via "
                "search_images, for your own future recall only. Never "
                "quote this note or its formatting back to the user "
                "verbatim; if asked to see these again later, you may "
                "reference that you found them, or call search_images "
                "again for a fresh/live gallery rather than assuming "
                "these old links still work:\n"
                + "\n".join(lines) + "]"
            )

    return "".join(parts)


# -------------------------------------------------------
# POST /ai-query — main chat endpoint (UNCHANGED path/schema for frontend;
# only an additive "sources" field is included in the response now)
# -------------------------------------------------------
@app.post("/ai-query")
async def ask_ai(request: QuestionRequest, db: Session = Depends(get_db)):
    user_question = request.query.strip()

    # NEW: history is loaded from the backend's own DB (keyed by userid),
    # not from request.history. If no userid was sent, this comes back
    # empty and the turn behaves statelessly, same as before this fix.
    chat_history = build_memory(db, request.userid)

    if not user_question:
        return {"label": "unknown", "answer": "Please type a question!", "sources": []}

    print(f"[REQUEST] /ai-query: {user_question[:100]!r} (memory={len(chat_history)} msgs, userid={request.userid!r})")

    # 1. Check for Math/Algebra first (Calculators don't need history) —
    # only attempted when the text actually looks like an equation.
    if _looks_like_equation(user_question):
        eq_answer = solve_equation_with_steps(user_question)
        print(f"[EQUATION] input looked equation-like, solver said: {eq_answer!r}")
        if _equation_solved_ok(eq_answer):
            # Equation answers are still saved to memory so a later "what
            # was that equation I solved earlier" question can find it.
            remember_turn(db, request.userid, user_question, eq_answer)
            return {"label": "algebra", "answer": eq_answer, "sources": []}

    # 2. AI provider chain (Groq -> fallback providers) — now with web search
    # sources returned alongside the answer when search was used.
    image_urls = request.imageUrls or []
    result = ask_gpt2(user_question, history=chat_history, image_urls=image_urls if image_urls else None, file_urls=request.fileUrls or None, file_names=request.fileNames or None, userid=request.userid)

    # NEW: persist this turn to the backend memory for next time. The DB
    # gets the enriched version (answer + tool-result notes); the frontend
    # still gets back the original, clean result["answer"] below.
    memory_reply = _build_memory_reply(result["answer"], result.get("sources"), result.get("images"))
    remember_turn(db, request.userid, user_question, memory_reply)

    return {
        "label": "general",
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "images": result.get("images", []),
    }


# -------------------------------------------------------
# POST /ai-query-stream — SSE version of /ai-query. Same math-first check,
# same ask_gpt2 logic underneath, but streams real progress events as they
# actually happen instead of returning one blob at the end.
#
# Event shapes (each is one "data: <json>\n\n" line):
#   {"type": "status", "text": "..."}                    -- real progress
#   {"type": "final", "answer": "...", "sources": [...], "files": [...], "codes": [...]} -- once, last
# -------------------------------------------------------
@app.post("/ai-query-stream")
async def ask_ai_stream(request: QuestionRequest, db: Session = Depends(get_db), authorization: Optional[str] = Header(default=None)):
    user_question = request.query.strip()
    # NEW: when the website sends a Firebase ID token, trust ONLY the uid inside it (the body's userid can be faked).
    if authorization and authorization.lower().startswith("bearer "):
        try:
            from firebase_admin import auth as _fb_auth
            request.userid = _fb_auth.verify_id_token(authorization.split(" ", 1)[1].strip())["uid"]
        except Exception:
            raise HTTPException(status_code=401, detail="Session expired. Sign in again.")

    # NEW: history loaded from backend DB memory, same as /ai-query above.
    chat_history = build_memory(db, request.userid)
    image_urls = request.imageUrls or []

    async def event_generator():
        # NEW: first message of a new website chat -> send the chat's title straight away, before any answer.
        # No usable text (e.g. only a file) -> a random two-letter fallback name like "CT", "Mi", "nb".
        if request.isFirst:
            title = chat_title(user_question, request.fileNames)
            yield f"data: {json.dumps({'type': 'title', 'title': title or fallback_name(), 'fallback': not title, 'chatId': request.chatId})}\n\n"

        if not user_question:
            yield f"data: {json.dumps({'type': 'final', 'answer': 'Please type a question!', 'sources': []})}\n\n"
            return

        print(f"[REQUEST] /ai-query-stream: {user_question[:100]!r} (memory={len(chat_history)} msgs, userid={request.userid!r})")

        # 1. Math/algebra short-circuit
        if _looks_like_equation(user_question):
            eq_answer = solve_equation_with_steps(user_question)
            print(f"[EQUATION] input looked equation-like, solver said: {eq_answer!r}")
            if _equation_solved_ok(eq_answer):
                yield f"data: {json.dumps({'type': 'status', 'text': 'Solving equation...'})}\n\n"
                yield f"data: {json.dumps({'type': 'final', 'answer': eq_answer, 'sources': []})}\n\n"
                remember_turn(db, request.userid, user_question, eq_answer)
                return

        # 1b. NEW: plain chat turns -> lightweight Gemini stream service (cheap, fast).
        # Anything needing tools/files, or any failure BEFORE output, falls through to the full agent below.
        if should_use_lite(user_question, image_urls, request.fileUrls, request.fileNames):
            lite_final = None
            try:
                async for event in iterate_in_threadpool(lite_events(user_question, chat_history, image_urls, request.fileUrls, request.fileNames)):
                    if event["type"] == "final":
                        lite_final = event
                        yield f"data: {json.dumps({k: v for k, v in event.items() if k != 'provider'}, default=str)}\n\n"
                    else:
                        yield f"data: {json.dumps(event, default=str)}\n\n"
            except LiteUnavailable as e:
                print(f"[LITE] unavailable, using full agent instead: {e}")
            if lite_final is not None:
                memory_reply = _build_memory_reply(lite_final["answer"], [], lite_final.get("images"))
                # keep a trace of what was attached so follow-ups ("what was in that pdf?") make sense
                attached = list(request.fileNames or []) + (["image"] * len(image_urls))
                note = f"\n[Attached: {', '.join(attached)}]" if attached else ""
                remember_turn(db, request.userid, user_question + note, memory_reply)
                return

        # 2. Full agent. NEW: it runs in a worker thread and hands events over through a queue, so a tool that
        # needs the user's OK ("OOOR wants to fetch ...") can pause, push an `approval` event down this same
        # stream, and wait for the page's POST /ai-approval. Without `approvals` (the app) nothing changes:
        # no approver is registered, so the gate does nothing exactly as before.
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        done = object()
        uid = request.userid or ""

        from web_chats_router import add_supported_link as _add_link

        def put(item):
            loop.call_soon_threadsafe(q.put_nowait, item)

        def worker():
            token = None
            if request.approvals and uid:
                token = gpt2_approvals.set_approver(
                    lambda spec: web_approval_broker.ask(uid, spec, put, stop, gpt2_approvals.FETCH_TIMEOUT_S, on_add=_add_link))
            try:
                for ev in ask_gpt2_stream(user_question, history=chat_history, image_urls=image_urls if image_urls else None, file_urls=request.fileUrls or None, file_names=request.fileNames or None, userid=request.userid, purposes=request.purposes or None, app_version=request.appVersion):
                    if stop.is_set():
                        break
                    put(ev)
            except Exception as e:
                print(f"[STREAM] agent crashed: {e!r}")
                put({"type": "_crash"})
            finally:
                if token is not None:
                    gpt2_approvals.reset_approver(token)
                put(done)

        threading.Thread(target=worker, daemon=True).start()

        final_answer = None
        final_sources = []
        final_images = []
        try:
            while True:
                event = await q.get()
                if event is done:
                    break
                if event["type"] == "_crash":
                    yield f"data: {json.dumps({'type': 'final', 'answer': 'Something went wrong on my side. Please try again.', 'sources': []})}\n\n"
                elif event["type"] == "status":
                    # 'args' and 'call' are the structured tool-call fields (new, additive):
                    # args = {"query": "..."} as JSON, call = "search_web(query='...')" as code.
                    yield f"data: {json.dumps({'type': 'status', 'text': event['text'], 'detail': event.get('detail'), 'icon': event.get('icon'), 'tool': event.get('tool'), 'args': event.get('args'), 'call': event.get('call')}, default=str)}\n\n"
                elif event["type"] == "think":
                    yield f"data: {json.dumps({'type': 'think', 'step': event.get('step'), 'text': event.get('text'), 'icon': event.get('icon')})}\n\n"
                elif event["type"] == "think_end":
                    yield f"data: {json.dumps({'type': 'think_end'})}\n\n"
                elif event["type"] == "ask_user":
                    # The AI asked a multiple-choice question: forward it and stop (no final).
                    # Remember the question so the next turn (the user's tapped answer) has context.
                    yield f"data: {json.dumps({k: v for k, v in event.items()}, default=str)}\n\n"
                    remember_turn(db, request.userid, user_question, event.get("question", ""))
                    return
                elif event["type"] in ("text", "tool_call", "tool_result", "block", "approval", "approval_closed"):
                    # Interleaved-stream events (gpt2_native.py): forwarded as they happen, in order.
                    yield f"data: {json.dumps(event, default=str)}\n\n"
                elif event["type"] == "final":
                    final_answer = event["answer"]
                    final_sources = event.get("sources", [])
                    final_images = event.get("images", [])
                    yield f"data: {json.dumps({'type': 'final', 'answer': event['answer'], 'segments': event.get('segments', []), 'suggestions': event.get('suggestions', []), 'blocks': event.get('blocks', []), 'sources': event.get('sources', []), 'images': event.get('images', []), 'file': event.get('file'), 'files': event.get('files', []), 'codes': event.get('codes', []), 'models': event.get('models', []), 'model_count': event.get('model_count', 0), 'continue_flag': event.get('continue_flag')}, default=str)}\n\n"
        finally:
            stop.set()      # browser closed / Stop pressed -> a waiting approval is cancelled, the worker winds down

        # NEW: persist the completed turn once the stream is done — the
        # "final" event above always carries the full answer text plus
        # sources/images, so there's nothing to accumulate chunk-by-chunk
        # here. Same enrichment as /ai-query: DB gets the richer version,
        # the SSE stream above already sent the clean answer to the user.
        if final_answer is not None:
            memory_reply = _build_memory_reply(final_answer, final_sources, final_images)
            remember_turn(db, request.userid, user_question, memory_reply)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# -------------------------------------------------------
# POST /ai-approval — the website's answer to an `approval` event on the stream above.
# Body: {"id": "<approval id>", "decision": "allow" | "allow_add" | "deny"}. Only the user the question was shown to
# can answer it; anything unknown / late is simply ignored (the backend already treats silence as "deny").
# -------------------------------------------------------
class ApprovalAnswer(BaseModel):
    id: str
    decision: str


@app.post("/ai-approval")
async def ai_approval(body: ApprovalAnswer, authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Sign in first")
    try:
        from firebase_admin import auth as _fb_auth
        uid = _fb_auth.verify_id_token(authorization.split(" ", 1)[1].strip())["uid"]
    except Exception:
        raise HTTPException(status_code=401, detail="Session expired. Sign in again.")
    return {"ok": web_approval_broker.answer(uid, body.id, body.decision)}



# -------------------------------------------------------
# POST /tools/search-images — used by the Gemini streaming service
# (zindryx-ai-backend). When a student asks for pictures, Gemini calls its
# search_images tool, and that tool calls THIS endpoint, so the exact same
# image search this app already uses (Google CSE -> SerpAPI -> Serper -> ddgs) runs.
# Protected by the shared SERVICE_API_KEY.
# -------------------------------------------------------
class ImageSearchRequest(BaseModel):
    query: str
    max_results: int = 6


@app.post("/tools/search-images")
def tools_search_images(req: ImageSearchRequest, x_service_key: Optional[str] = Header(default=None)):
    key = os.getenv("SERVICE_API_KEY")
    if not key or not hmac.compare_digest(x_service_key or "", key):
        raise HTTPException(status_code=401, detail="Invalid service key")
    from gpt2_functions import search_images
    results = search_images(req.query.strip()[:200], max_results=max(1, min(req.max_results, 10))) or []
    return {"images": results[: max(1, min(req.max_results, 10))]}


# -------------------------------------------------------
# POST /generate-question — UNCHANGED for frontend
# -------------------------------------------------------
@app.post("/generate-question")
async def generate_question(request: GenerateRequest):
    prompt = (
        f"Generate a JAMB UTME exam question about: {request.prompt}\n"
        "Question:"
    )
    try:
        result = ask_gpt2(prompt)
        answer = result["answer"]
        if answer and "unavailable" not in answer.lower():
            if "Question:" in answer:
                answer = answer.split("Question:")[-1].strip()
            return {"question": answer}
        return {"error": "Could not generate question. Try a more specific topic."}
    except Exception as e:
        return {"error": f"Generation failed: {e}"}


# -------------------------------------------------------
# GET / — UNCHANGED
# -------------------------------------------------------
@app.get("/")
async def root():
    return {
        "message": "UTME26 AI backend is running and ready!",
        "endpoints": ["/ai-query", "/ai-live-stream", "/generate-question", "/health"]
    }


# -------------------------------------------------------
# GET /health — UNCHANGED (used by loading screen), now also reports which
# fallback provider keys are loaded so you can see at a glance what's active
# -------------------------------------------------------
@app.get("/health")
async def health():
    from gpt2_test import GROQ_API_KEY, OPENROUTER_API_KEY, CEREBRAS_API_KEY, GEMINI_API_KEY
    return {
        "status": "healthy",
        "groq_key_loaded": GROQ_API_KEY is not None,
        "openrouter_key_loaded": OPENROUTER_API_KEY is not None,
        "cerebras_key_loaded": CEREBRAS_API_KEY is not None,
        "gemini_key_loaded": GEMINI_API_KEY is not None,
    }


# -------------------------------------------------------
