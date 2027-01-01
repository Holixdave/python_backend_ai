#!/usr/bin/env python3


# gpt2_test.py — Multi-provider fallback edition
# ─────────────────────────────────────────────────────────────────────────────
# WHAT CHANGED FROM THE OLD VERSION
#   1. ask_gpt2() / ask_with_vision() no longer hit Groq only. They walk a
#      chain of providers (Groq -> OpenRouter free models -> Cerebras free
#      tier -> Gemini) and fail over automatically. If Groq is out of
#      credits or rate-limited, the user never sees an error — the next
#      provider in the chain just answers instead.
#   2. search_web() walks a chain too: ddgs -> Brave -> Tavily. If every
#      search engine fails, we silently return no web context instead of
#      stuffing a "Search failed: ..." string into the prompt (which used
#      to sometimes leak through to the user as the actual answer).
#   3. ask_gpt2() now returns a dict: {"answer": str, "sources": list,
#      "provider": str}. main.py uses this to add an optional "sources"
#      field to the API response — nothing existing was removed.
#   4. Every new provider is OPTIONAL — controlled by env var presence. If
#      you never set OPENROUTER_API_KEY / CEREBRAS_API_KEY / GEMINI_API_KEY
#      / BRAVE_API_KEY / TAVILY_API_KEY, this behaves exactly like before,
#      just with Groq retried smarter.
#
#   FIXES APPLIED IN THIS PASS (from the Test 1-4 debug session):
#   5. The "Thinking it through..." / "Writing answer..." status event no
#      longer fabricates a fake explanation about temperature/token
#      budgets. That text was hardcoded and shown unconditionally — it
#      never reflected anything the model actually did. Real reasoning
#      (the <think> block, when the model returns one) is still split out
#      and shown as its own separate status events further down; this was
#      just decorative filler sitting in front of it.
#   6. wants_image is now forced to False whenever the user already
#      uploaded image(s) for this turn. Previously the intent classifier
#      had no idea an image had already been provided, so prompts that
#      merely contained words like "image" or "screenshot" would trigger
#      an unrelated online image search on top of the real vision
#      analysis — confusing and wasteful.
#   7. ask_with_vision() no longer trusts a vision provider just because
#      the HTTP call returned 200. Some vision models (notably Groq's
#      llama-4-scout on multi-image requests) can return a normal 200
#      response where the model's own content is a refusal like "I'm
#      unable to view the images" — that used to be accepted as the real
#      answer. Now that's detected and treated as a failure: the next
#      provider is tried, and if every provider refuses a multi-image
#      batch, we fall back to describing each image separately and
#      merging the results.
# ─────────────────────────────────────────────────────────────────────────────

import os
import re
import time
import json
import requests
from datetime import datetime, timedelta, timezone
from typing import Optional
import random
# ---------------------------------------------------------------------------
# CONFIG — API keys. Only GROQ_API_KEY is required. Everything else is an
# optional fallback: if the env var isn't set, that provider is just skipped.
# ---------------------------------------------------------------------------
GROQ_API_KEY:       Optional[str] = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY: Optional[str] = os.getenv("OPENROUTER_API_KEY")
CEREBRAS_API_KEY:   Optional[str] = os.getenv("CEREBRAS_API_KEY")
GEMINI_API_KEY:     Optional[str] = os.getenv("GEMINI_API_KEY")
BRAVE_API_KEY:      Optional[str] = os.getenv("BRAVE_API_KEY")
TAVILY_API_KEY:     Optional[str] = os.getenv("TAVILY_API_KEY")

MAX_RETRIES_PER_PROVIDER: int = 2     # quick retries before moving to the next provider
RETRY_BASE_DELAY:         float = 1.0
REQUEST_TIMEOUT:          int   = 120  # raised from 45 — big max_tokens generations (long code, big tool-call JSON) take longer

# NEW — real answers/tool-calls no longer get artificially capped short.
# This is what was cutting off long code (limited to a few hundred lines)
# and truncating large tool-call JSON payloads mid-array before they could
# close. Raised well above what a single answer realistically needs so the
# model's own context window is the real limit, not this number.
MAX_ANSWER_TOKENS: int = 16000

if not OPENROUTER_API_KEY:
    raise EnvironmentError("OPENROUTER_API_KEY environment variable is not set.")

# ---------------------------------------------------------------------------
# PROVIDER CHAINS (OpenAI-compatible /chat/completions shape)
# Order = priority. First enabled provider that succeeds wins.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# PROVIDER CHAINS (OpenAI-compatible /chat/completions shape)
# Order = priority. First enabled provider that succeeds wins.
#
# OpenRouter is now PRIMARY: it walks its own list of free models (tested
# working via test_models.py) top-to-bottom before ever touching Groq.
# Groq only gets called if every OpenRouter free model in this chain fails
# or is rate-limited. Cerebras stays as the last resort.
# ---------------------------------------------------------------------------
GEMINI_MODELS_CHAIN = [
    "models/gemini-flash-latest",
    "models/gemini-3.5-flash",
    "models/gemini-3-flash-preview",
    "models/gemini-3.1-flash-lite",
    "models/gemini-3.1-flash-lite-preview",
    "models/gemini-flash-lite-latest",
    "models/gemma-4-31b-it",
    "models/gemma-4-26b-a4b-it",
]
# Ordered best -> weakest, based on your test_models.py run. Reasoning/
# thinking model is included (nemotron-3-nano-omni-30b-a3b-reasoning) —
# that's OpenRouter's free "thinking" option.
# Removed after your Render log showed them permanently dead (404): ling-3.0-flash:free (now paid),
# nemotron-3-nano-30b-a3b:free (now paid), nemotron-nano-9b-v2:free (no endpoints), gpt-oss-20b:free (now paid).
FREE_MODEL_CHAIN = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",             # biggest, best general reasoning
    "nvidia/nemotron-3-super-120b-a12b:free",             # strong mid-tier
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", # dedicated reasoning/thinking model
    "google/gemma-4-26b-a4b-it:free",
    "cohere/north-mini-code:free",                        # good for code-specific prompts
    "poolside/laguna-s-2.1:free",
    "poolside/laguna-xs-2.1:free",
]

def _openrouter_provider(model_name: str) -> dict:
    return {
        "name": f"openrouter/{model_name}",
        "enabled": bool(OPENROUTER_API_KEY),
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "headers": {"Content-Type": "application/json", "Authorization": f"Bearer {OPENROUTER_API_KEY}"},
        "model": model_name,
    }
# ---------------------------------------------------------------------------
# GEMINI PROVIDER BUILDERS (Translates list strings to native Google API shapes)
# ---------------------------------------------------------------------------
def _gemini_text_provider(model_name: str) -> dict:
    raw_model_id = model_name.replace("models/", "")
    return {
        "name": f"google/{raw_model_id}",
        "enabled": bool(GEMINI_API_KEY),
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "headers": {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + GEMINI_API_KEY
        },
        "model": raw_model_id,
    }

# Big window (131k in) and big answers (up to 65k out), supports tools, and Groq streams fast. Put first
# because the Gemini free tier below is rate-limited on most requests (see the notes further down), which
# meant every message paid for a string of failed Gemini calls before anything answered.
# MODEL_PIN=groq-gpt-oss-120b (env) makes it the ONLY model used by the chat/tool loop.
_GROQ_GPT_OSS_120B = {
    "name": "groq-gpt-oss-120b",
    "enabled": bool(GROQ_API_KEY),
    "url": "https://api.groq.com/openai/v1/chat/completions",
    "headers": {"Content-Type": "application/json", "Authorization": f"Bearer {GROQ_API_KEY}"},
    "model": "openai/gpt-oss-120b",
}

TEXT_PROVIDERS = [
    _GROQ_GPT_OSS_120B,

    # ── Next: Native Google Gemini endpoints to handle large context & bypass 429s ──
    *[_gemini_text_provider(m) for m in GEMINI_MODELS_CHAIN],

    # ── Secondary: OpenRouter Free Chain ─────────────────────────────────
    *[_openrouter_provider(m) for m in FREE_MODEL_CHAIN],

    # ── Fallback: Groq ──────────────────────────────────────────────────
    {
        "name": "groq-qwen3.6-27b",
        "enabled": bool(GROQ_API_KEY),
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "headers": {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {GROQ_API_KEY}"
        },
        "model": "qwen/qwen3.6-27b",
        "supports_reasoning_effort": True
    },
    {
        "name": "groq-gpt-oss-20b",
        "enabled": bool(GROQ_API_KEY),
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "headers": {"Content-Type": "application/json", "Authorization": f"Bearer {GROQ_API_KEY}"},
        "model": "openai/gpt-oss-20b",
    },

    # ── Last resort ───────────────────────────────────────────────────────
    {
        "name": "cerebras-llama",
        "enabled": bool(CEREBRAS_API_KEY),
        "url": "https://api.cerebras.ai/v1/chat/completions",
        "headers": {"Content-Type": "application/json", "Authorization": f"Bearer {CEREBRAS_API_KEY}"},
        "model": "gpt-oss-120b",
    },
]

# NEW — for requests classify_intent flags "complex": true. TEXT_PROVIDERS
# above is ordered fastest/cheapest-first (flash-lite Gemini variants,
# then free OpenRouter models), which is the right default for quick
# factual answers but means even a genuinely hard reasoning/coding request
# used to start on your WEAKEST model and only reach the stronger ones
# (qwen3.6-27b, gpt-oss-120b) after every flash model failed or rate-
# limited. This chain flips that: strongest reasoning-capable options
# first, flash models kept at the tail purely as a last-resort fallback
# if Groq/Cerebras are both down.
COMPLEX_TEXT_PROVIDERS = [
    _GROQ_GPT_OSS_120B,
    {
        "name": "groq-qwen3.6-27b",
        "enabled": bool(GROQ_API_KEY),
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "headers": {"Content-Type": "application/json", "Authorization": f"Bearer {GROQ_API_KEY}"},
        "model": "qwen/qwen3.6-27b",
        "supports_reasoning_effort": True,
    },
    {
        "name": "cerebras-gpt-oss-120b",
        "enabled": bool(CEREBRAS_API_KEY),
        "url": "https://api.cerebras.ai/v1/chat/completions",
        "headers": {"Content-Type": "application/json", "Authorization": f"Bearer {CEREBRAS_API_KEY}"},
        "model": "gpt-oss-120b",
    },
    {
        "name": "groq-gpt-oss-20b",
        "enabled": bool(GROQ_API_KEY),
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "headers": {"Content-Type": "application/json", "Authorization": f"Bearer {GROQ_API_KEY}"},
        "model": "openai/gpt-oss-20b",
    },
    # Strong free options from the OpenRouter chain, pulled to the front —
    # nemotron-3-ultra is your biggest/best-reasoning free model per the
    # comment on FREE_MODEL_CHAIN below, but it used to sit behind every
    # Gemini flash model in TEXT_PROVIDERS' order.
    _openrouter_provider("nvidia/nemotron-3-ultra-550b-a55b:free"),
    _openrouter_provider("nvidia/nemotron-3-super-120b-a12b:free"),

    # ── Fallback: same flash chain as the simple path, last resort only ──
    *[_gemini_text_provider(m) for m in GEMINI_MODELS_CHAIN],
    *[_openrouter_provider(m) for m in FREE_MODEL_CHAIN],
]

VISION_PROVIDERS = [
    # ── Primary Vision: Groq (fast, and NOT the chronically rate-limited
    # Gemini quota this app's logs show hitting 429 on nearly every text
    # request too) ───────────────────────────────────────────────────────
    {
        "name": "groq-vision",
        "enabled": bool(GROQ_API_KEY),
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "headers": {"Content-Type": "application/json", "Authorization": f"Bearer {GROQ_API_KEY}"},
        "model": "qwen/qwen3.6-27b",  # was: meta-llama/llama-4-scout-17b-16e-instruct — Groq killed it Jun 17, 2026 same wave as the intent model
    },

    # ── Fallback Vision: Gemini (moved down — this project's own logs
    # show these two models rate-limited on the vast majority of calls) ──
    _gemini_text_provider("models/gemini-3.5-flash"),
    _gemini_text_provider("models/gemini-flash-latest"),

    # ── Last resort: free OpenRouter model, prone to "overloaded" errors
    # under its own free-tier load — only reached if both of the above
    # actually fail now, instead of being the only functioning option. ───
    {
        "name": "openrouter-vision-free",
        "enabled": bool(OPENROUTER_API_KEY),
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "headers": {"Content-Type": "application/json", "Authorization": f"Bearer {OPENROUTER_API_KEY}"},
        "model": "qwen/qwen2.5-vl-32b-instruct:free",
    },
]

# ---------------------------------------------------------------------------
# KNOWLEDGE BASE + IMAGE-DECISION PROMPT — content moved to prompts.py, see
# that file's header for the full map of where every prompt block now lives.
# ---------------------------------------------------------------------------
from prompts import ZINDRYX_INFO, MOJIZELA_INFO, IMAGE_GEN_AWARENESS
from prompts import ooor_version_note, image_tier_note, NO_WEB_SEARCH_NOTE

# ---------------------------------------------------------------------------
# REAL SERVER-SIDE DATE/TIME — computed fresh on every call. This is the
# fix for date/time questions going through DDGS: those "what's the date"
# aggregator sites are dynamically rendered per-visitor, so a scraped
# snapshot is often stale or wrong, and the model would hallucinate on top
# of bad snippets. The backend's own clock is ground truth and needs no
# search at all.
# ---------------------------------------------------------------------------
_WAT = timezone(timedelta(hours=1))  # West Africa Time — Nigeria, no DST


def _one_line_detail(text: str, n: int = 300) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[: n - 1] + "…"


def _current_datetime_line() -> str:
    now_wat = datetime.now(_WAT)
    formatted = now_wat.strftime("%A, %B %d, %Y, %I:%M %p")
    return (
        f"REAL CURRENT DATE AND TIME: {formatted} WAT (West Africa Time, GMT+1 — Nigeria). "
        "This is the actual current date/time from the server's own clock — it is always "
        "correct. Never search the web or guess for what today's date or the current time is; "
        "just use this value directly. Only search the web for things that actually require "
        "it (news, prices, events, specific facts) — never for the date or time itself."
    )


# NEUTRAL_SYSTEM_PROMPT (identity/tone/formatting/code/math rules) moved to
# prompts.py — see that file's header for the full map.
from prompts import NEUTRAL_SYSTEM_PROMPT, build_purpose_note
import skills  # skills/ folder: pre-answer rules + post-answer checks (honesty, brevity, ...)

# Questions about the assistant/app itself are answered from OOOR_IDENTITY
# (prompts.py) — never searched. Deterministic backstop for the classifier.
_SELF_QUESTION_MARKERS = (
    "ooor", "zindryx", "hxf software", "hxf softwares",
    "who built you", "who made you", "who created you", "who owns you",
    "what model are you", "which model are you", "are you gpt",
    "are you chatgpt", "are you gemini", "are you claude",
)


def _is_self_question(text: str) -> bool:
    t = (text or "").lower()
    return any(m in t for m in _SELF_QUESTION_MARKERS)


# ---------------------------------------------------------------------------
# Only appended to the system prompt when intent["complex"] == True (already
# false for greetings/small talk, so trivial messages never get this at
# all). This is sent to EVERY provider in the chain via the same `messages`
# payload — not just Qwen — but the old wording only said "when you think
# through this internally", which silently assumes the model already has a
# native thinking mechanism to expose. That's only true for Qwen 3.6 (via
# the reasoning_effort API param). A fallback provider like an OpenRouter
# free model or Cerebras has no native reasoning toggle, so that old
# phrasing did nothing for them — nothing ever told them a <think> block
# was expected, so if Qwen failed and the chain fell through, the fallback
# just answered flat with no reasoning shown at all.
#
# Fixed by explicitly asking for a literal <think>...</think> block by
# name — this works as a pure prompting instruction on ANY model, native
# reasoning support or not. Qwen's own native block (when reasoning_effort
# is on) just satisfies this instruction automatically; every other
# provider now has to actually produce one on request. _THINK_BLOCK_RE
# extracts it identically either way, so nothing downstream needed to
# change — same content-quality rules as before: no generic numbered
# filler, real problem-specific reasoning only.
# ---------------------------------------------------------------------------
# REASONING_STEP_ICONS / REASONING_STEP_HINT moved to prompts.py. Still
# imported into this module's namespace (not just used locally) because
# gpt2_functions.py imports REASONING_STEP_ICONS back from gpt2_test — see
# the circular-import note on that import below.
from prompts import REASONING_STEP_ICONS, REASONING_STEP_HINT


# ---------------------------------------------------------------------------
# Helper/tool functions live in gpt2_functions.py — imported here so every
# existing call inside ask_gpt2 / ask_gpt2_stream / _ask_gpt2_core below
# works completely unchanged. This import happens down here (not at the
# very top of the file) on purpose: gpt2_functions.py imports several
# constants (GROQ_API_KEY, BRAVE_API_KEY, TAVILY_API_KEY, TEXT_PROVIDERS,
# VISION_PROVIDERS) back from THIS module, so those constants must already
# be defined above before gpt2_functions is loaded, or Python's circular
# import resolution breaks.
# ---------------------------------------------------------------------------
from gpt2_functions import (
    search_web,
    build_search_query,
    is_meaningful_query,
    classify_intent,
    get_lean_history,
    _split_thinking,
    _split_into_steps,
    _derive_step_label,
    _extract_step_icon,
    _call_provider_chain,
    _friendly_failure_message,
    ask_with_vision,
    _looks_unsure,
    build_file,
    build_multiple_files,
    build_zip_file,
    edit_file,
    edit_file_by_intent,
    remove_background,
    create_image,
    redisplay_file,
    is_web_search_enabled,
    web_search_off_note,
    save_uploads_to_workspace,
    DESIGN_GUIDELINES,
    edit_image,
    generate_image,       # NEW — was only reachable via the generic
                           # execute_tool() path, which swallowed its
                           # status events. Special-cased below instead.
    is_user_premium,      # tier lookup (isPremium in Firestore) — never gates free users
)
from gpt2_sandbox import run_code  # same reason as generate_image above — special-cased below too

# Shown by the frontend as a chip on every image the model GENERATES (not searched).
GENERATED_IMAGE_MODEL_NAME = "OOOR Sonnic 5gen"


def _format_tool_call_display(tool: str, args: dict) -> str:
    """
    Renders a tool call the way an agent/code editor shows one: a fenced
    python call, one argument per line, long values shortened. Display
    only - the real args dict is untouched and still what gets executed.
    The frontend already renders fenced python in a status event's
    "detail" (the old "Reviewing X's code" event used the same fence), so
    no frontend change is needed.
    """
    lines = []
    for key, value in (args or {}).items():
        note = ""
        if isinstance(value, str):
            if len(value) > 80 or "\n" in value:
                first_line = value.split("\n", 1)[0][:60]
                shown = repr(first_line)
                note = f"  # ...{len(value)} chars total"
            else:
                shown = repr(value)
        else:
            shown = repr(value)   # python-style: None / True / [..] not null / true
            if len(shown) > 100:
                shown = shown[:97] + "..."
        lines.append(f"    {key}={shown},{note}")
    body = "\n".join(lines)
    call = f"{tool}(\n{body}\n)" if lines else f"{tool}()"
    return f"```python\n{call}\n```"


def _tool_call_code(tool: str, args: dict) -> str:
    """The same call as _format_tool_call_display, as plain code with no ``` fence."""
    shown = _format_tool_call_display(tool, args)
    return shown.removeprefix("```python\n").removesuffix("\n```")


def _args_preview(args: dict) -> dict:
    """
    JSON-safe copy of a tool call's args for the frontend: long strings are
    cut to 200 chars (a build_file call would otherwise ship the whole file
    in every status event). Display only - never used to run the tool.
    """
    safe = {}
    for key, value in (args or {}).items():
        if isinstance(value, str) and len(value) > 200:
            value = value[:200] + f"... ({len(value)} chars total)"
        try:
            json.dumps(value)
        except Exception:
            value = repr(value)[:200]
        safe[str(key)] = value
    return safe


def _tool_result_ok(tool_result) -> bool:
    """execute_tool says success=True whenever the function didn't crash, even if
    it returned {"success": false} / {"error": ...}. For the honesty skill only a
    result that does not report failure counts as proof the action happened."""
    try:
        data = json.loads(tool_result) if isinstance(tool_result, str) else tool_result
    except Exception:
        return True
    if isinstance(data, dict):
        if data.get("success") is False or data.get("error"):
            return False
    return True


def _as_list(value):
    """The model sometimes sends a single string where a list is expected."""
    if value is None or value == "":
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _tool_call_event(tool: str, args: dict, text: str = None, icon: str = "tool") -> dict:
    """
    One status event for a tool call, carrying the call as STRUCTURED data
    instead of only a pre-baked string:
      tool  - the function name              (e.g. "search_web")
      args  - the arguments, as a JSON object (e.g. {"query": "..."})
      call  - the call as plain python code    (e.g. "search_web(query='...')")
    "text" and "detail" are still sent exactly as before, so a frontend that
    doesn't know the new fields yet keeps working; a frontend that does can
    render tool/args/call however it wants (code block, collapsible, etc.).
    """
    return {
        "type": "status",
        "text": text or f"Calling {tool}...",
        "detail": _format_tool_call_display(tool, args),
        "icon": icon,
        "tool": tool,
        "args": _args_preview(args),
        "call": _tool_call_code(tool, args),
    }

# ---------------------------------------------------------------------------
# TOOL LOOP — gpt2_tools.py. Lets the AI request one of the functions above
# for itself mid-answer by echoing a <<TOOL_REQUEST>> block, instead of us
# hardcoding which function fires when. See gpt2_tools.py header for the
# full flow. No circular import risk here — gpt2_tools.py only imports
# gpt2_functions.py, never this file.
# ---------------------------------------------------------------------------
from gpt2_tools import (
    build_tool_manifest,
    detect_tool_request,
    get_tool_source,
    parse_tool_call,
    execute_tool,
    normalize_ask_user,
    strip_tool_markers,
    extract_suggestions,
    build_answer_segments,
    MAX_TOOL_ROUNDS,
    compact_tool_history,
    TOOL_REGISTRY,
    TOOL_DESCRIPTIONS,
    SESSION_INJECTED_PARAMS,
)

# SUGGESTION_HINT (static) and TOOL_USE_HINT_TAIL (static wrapper text
# around the dynamic manifest) moved to prompts.py. The manifest itself is
# still generated at import time here since build_tool_manifest() is a
# real function call, not static text.
from prompts import NATIVE_TOOL_HINT, OUTPUT_DISCIPLINE, PREMIUM_MODE_PROMPT
from gpt2_native import native_enabled, run_native_turn, build_tool_schemas, friendly_label
import gpt2_filetrack
import turn_memory as _turn_memory
from prompts import RESUME_HINT, SEARCH_DISCIPLINE_HINT, FILE_STORES_HINT, OUTPUT_FILES_HINT, SUGGESTION_HINT, TOOL_USE_HINT_TAIL, MEMORY_TRUNCATED_NOTE, INLINE_VISUAL_HINT, NOTE_CALLOUT_HINT, CHECK_WORK_HINT, LONG_TEXT_HINT

TOOL_USE_HINT = "\n\n" + build_tool_manifest() + TOOL_USE_HINT_TAIL + SEARCH_DISCIPLINE_HINT + FILE_STORES_HINT + OUTPUT_FILES_HINT + CHECK_WORK_HINT + LONG_TEXT_HINT


# ---------------------------------------------------------------------------
# MAIN ASK FUNCTION
# ---------------------------------------------------------------------------
def ask_gpt2(
    prompt: str,
    history: Optional[list] = None,
    image_urls: Optional[list] = None,
    file_urls: Optional[list] = None,
    file_names: Optional[list] = None,
    userid: Optional[str] = None,
    extra_system_prompt: Optional[str] = None,
    copilot_mode: bool = False,
    premium_mode: bool = False,
    purposes: Optional[list] = None,
    app_version: Optional[str] = None,
) -> dict:
    """
    Non-streaming entry point — unchanged signature/behaviour for existing
    callers (main.py's /ai-query and /generate-question); the new
    extra_system_prompt/copilot_mode kwargs are optional and default to
    None/False everywhere, so nothing about existing callers changes.
    Internally just drains _ask_gpt2_core() and keeps the final result.
    """
    final = None
    for event in _ask_gpt2_core(prompt, history=history, image_urls=image_urls, file_urls=file_urls, file_names=file_names, userid=userid, extra_system_prompt=extra_system_prompt, copilot_mode=copilot_mode, premium_mode=premium_mode, purposes=purposes, app_version=app_version):
        if event["type"] == "final":
            final = event
    return {
        "answer": final["answer"],
        "sources": final["sources"],
        "images": final.get("images", []),
        "provider": final["provider"],
        "file": final.get("file"),
        "files": final.get("files", []),
    }


def ask_gpt2_stream(
    prompt: str,
    history: Optional[list] = None,
    image_urls: Optional[list] = None,
    file_urls: Optional[list] = None,
    file_names: Optional[list] = None,
    userid: Optional[str] = None,
    extra_system_prompt: Optional[str] = None,
    copilot_mode: bool = False,
    premium_mode: bool = False,
    purposes: Optional[list] = None,
    app_version: Optional[str] = None,
):
    """
    Streaming entry point for the /ai-query-stream SSE endpoint. Yields the
    exact same real progress events _ask_gpt2_core() produces — nothing
    synthetic. main.py wraps these as SSE frames. extra_system_prompt and
    copilot_mode are optional and default to None/False, so existing
    callers are unaffected.
    """
    yield from _ask_gpt2_core(prompt, history=history, image_urls=image_urls, file_urls=file_urls, file_names=file_names, userid=userid, extra_system_prompt=extra_system_prompt, copilot_mode=copilot_mode, premium_mode=premium_mode, purposes=purposes, app_version=app_version)


def _sources_from_tool_result(tool_name: str, tool_result: str, ai_args: dict) -> list:
    """
    Normalizes a successful web/GitHub/document tool call's result into the
    same [{"title": ..., "url": ...}, ...] shape the automatic
    classify_intent-triggered search_web path already produces — so
    whichever way a source was found (automatic search OR the AI choosing
    to call a tool itself), it ends up in the same real `sources` list
    shown to the user. Never raises; returns [] on anything unexpected.
    """
    try:
        if tool_name == "search_web":
            # search_web returns (formatted_text, sources) — execute_tool
            # stringifies that tuple as a 2-element JSON array.
            parsed = json.loads(tool_result)
            if isinstance(parsed, list) and len(parsed) == 2 and isinstance(parsed[1], list):
                return parsed[1]
            return []

        if tool_name == "search_github":
            parsed = json.loads(tool_result)
            if isinstance(parsed, list):
                return [
                    {"title": item.get("name") or item.get("path") or "GitHub result", "url": item.get("url")}
                    for item in parsed if isinstance(item, dict) and item.get("url")
                ]
            return []

        if tool_name == "fetch_github_file":
            # This one returns raw file text, not a URL — build the real
            # GitHub URL from the AI's own call args instead.
            repo = ai_args.get("repo")
            path = ai_args.get("path")
            ref = ai_args.get("ref") or "main"
            if repo and path:
                return [{"title": f"{repo}/{path}", "url": f"https://github.com/{repo}/blob/{ref}/{path}"}]
            return []

        if tool_name == "fetch_document":
            # Also returns raw extracted text, not a URL — same fix, pull
            # the URL from the call args.
            url = ai_args.get("url")
            if url:
                return [{"title": url, "url": url}]
            return []

        if tool_name == "fetch_webpage":
            # FIXED — this was the exact gap: fetch_webpage returns plain
            # text (see gpt2_functions.py), no URL inside it at all, and
            # this tool was simply missing from the list of tools that get
            # source-extraction applied — so a real page fetch never
            # showed a source pill, even after the search_web/github/
            # document fix. Same approach: the real URL is only ever in
            # the AI's own call args, never in the function's return value.
            url = ai_args.get("url")
            if url:
                return [{"title": url, "url": url}]
            return []

    except Exception as e:
        print(f"[TOOL SOURCES] failed to extract sources from {tool_name}: {e}")
    return []


def _ask_gpt2_core(
    prompt: str,
    history: Optional[list] = None,
    image_urls: Optional[list] = None,
    file_urls: Optional[list] = None,
    file_names: Optional[list] = None,
    userid: Optional[str] = None,
    extra_system_prompt: Optional[str] = None,
    copilot_mode: bool = False,
    premium_mode: bool = False,
    purposes: Optional[list] = None,
    app_version: Optional[str] = None,
):
    """
    Shared generator. extra_system_prompt (optional, default None) lets a
    caller hand in a CLIENT'S OWN system prompt — e.g. an IDE agent like
    Cline sends tool-call-format instructions ("respond using
    <write_to_file> tags...") as its system message. Without this, that
    instruction set would be silently dropped, and the client's diff/apply
    UI would never fire because the model was never told the format to
    reply in. It's appended to current_identity right before the final
    message list is built (see below) so it's the most recent — highest
    salience — system content, after this backend's own tool-use hints.

    copilot_mode (optional, default False): for requests coming through an
    IDE agent (Cline, Continue) that has ITS OWN tool-call convention and
    its own access to the real project files. Two things go wrong without
    this: (1) this backend's TOOL_USE_HINT gives the model a second,
    competing text convention for tools like run_code/workspace_list,
    which only ever run in this backend's own sandbox — NOT the user's
    actual repo — so the model "investigates" using fake tools and
    confabulates answers about files it never actually saw; (2) the
    classifier's "complex" routing sends the request through a separate,
    weaker reasoning-model path that isn't reliable for coding questions.
    copilot_mode=True skips TOOL_USE_HINT and this backend's own tool-call
    loop entirely (so the model has no competing convention and just
    follows the CLIENT's tool instructions from extra_system_prompt
    instead), and forces normal (non-"complex") routing.

    Yields:
      {"type": "status", "text": str}                                  -- real progress, as it happens
      {"type": "final", "answer": str, "sources": list, "provider": str|None}  -- exactly once, last
    """
    if history is None:
        history = []

    valid_image_urls = [
        url for url in (image_urls or [])
        if isinstance(url, str) and url.startswith(("http://", "https://"))
    ]

    valid_file_urls = [
        url for url in (file_urls or [])
        if isinstance(url, str) and url.startswith(("http://", "https://"))
    ]

    image_results = []  # populated automatically whenever search_images succeeds
    file_results = []  # every successful build_file/redisplay_file call this turn, in order
    file_result = None  # back-compat alias — last file, for the legacy singular "file" field
    tools_called = []  # every tool name the model asked for this turn (attempted)
    tools_ok = []  # generic-path tools that returned success this turn (proof for the honesty skill)
    code_results = []  # every run_code call this turn, in order — its own list, not file_results, so the frontend can tell "here's a saved file" apart from "here's a code-run's stdout/stderr"

    # Non-image attachments (html/txt/md/pdf/zip/etc): each one is stored ONCE in the
    # user's workspace under uploads/ (the single file store), and its text is also folded
    # straight into THIS turn's prompt so a plain "summarise this file" needs no tool call.
    # To keep working on a file, the AI copies it from uploads/ into the main workspace.
    attached_files_note = ""
    if valid_file_urls:
        yield {"type": "status", "text": "Reading attached file(s)...", "detail": None, "icon": "docs"}
        saved_files = save_uploads_to_workspace(userid, valid_file_urls, file_names or [])
        blocks = []
        for f in saved_files:
            saved_tag = f" (saved at {f['path']})" if f.get("saved") and f.get("path") else ""
            blocks.append(f"--- FILE: {f['filename']}{saved_tag} ---\n{f['content']}")
        attached_files_note = (
            "\n\n[The user attached the following file(s) with this message — "
            "their content is included below and the originals are saved in the "
            "workspace folder uploads/. To edit or run one, workspace_copy it into the "
            "main workspace first (or read it in place with workspace_read).]\n\n"
            + "\n\n".join(blocks)
        )
        prompt = f"{prompt}{attached_files_note}"

    vision_ok = None
    vision_analysis = ""
    if valid_image_urls:
        seen_urls = valid_image_urls[:3]
        try:
            import step_images
            _shown = step_images.thumb_urls(seen_urls)          # thumbnails served by this server, nothing stored
        except Exception:
            _shown = {u: u for u in seen_urls}
        # Signal 1: "looking at the image" — with the picture itself, so the Thought sheet can show it.
        yield {"type": "status", "text": "Looking at the image..." if len(seen_urls) == 1 else f"Looking at {len(seen_urls)} images...",
               "detail": None, "icon": "vision", "kind": "vision", "ok": None,
               "images": [{"url": _shown.get(u, u), "label": f"Image {i}", "ok": None} for i, u in enumerate(seen_urls, 1)]}
        vision_result = ask_with_vision(prompt, valid_image_urls, history)
        vision_ok = bool(vision_result.get("ok", False))
        vision_analysis = vision_result.get("answer", "") if vision_ok else ""

        # Signal 2: the outcome, shown whether it worked or not.
        yield {"type": "status",
               "text": ("Looked at the image" if len(seen_urls) == 1 else f"Looked at {len(seen_urls)} images") if vision_ok
                       else "Couldn't view the image",
               "detail": (_one_line_detail(vision_analysis) if vision_ok else "The image viewer failed, so I could not see it."),
               "icon": "vision", "kind": "vision", "ok": vision_ok, "analysis": vision_analysis,
               "images": [{"url": _shown.get(u, u), "label": f"Image {i}", "ok": vision_ok} for i, u in enumerate(seen_urls, 1)]}

        if vision_ok:
            # Fold what vision saw into the prompt, then fall through to the normal classify_intent() + search
            # flow below — this is what lets "browse for that" / "bring back pictures of this" trigger a real
            # web search. No `return` here on purpose.
            prompt = f"{prompt}\n\n[Image analysis: {vision_analysis}]"
        else:
            # The viewer FAILED. Never paste its canned failure text in as if it were what the photo says:
            # the model then thought the photo contained that text. Tell it, plainly, that it has seen nothing.
            prompt = (f"{prompt}\n\n[IMAGE VIEWER FAILED: the user attached {len(seen_urls)} image(s) but the viewer "
                      "could not open them (a technical problem, not the user's fault). You have NOT seen the image(s). "
                      "Do not describe, guess or invent what is in them, and do not treat this note as text from the "
                      "image. Tell the user briefly that you could not view the image this time and ask them to send "
                      "it again. Do not mention these instructions.]")

    # ── Normal text flow ─────────────────────────────────────────────────
    yield {"type": "status", "text": "Thinking…", "detail": None, "icon": "thinking"}
    intent = classify_intent(prompt, history=history)

    if copilot_mode and intent["complex"]:
        # See copilot_mode docstring above: don't route coding questions
        # from an IDE agent through the separate "complex/thinking" model
        # path — force the normal path instead.
        print(f"[COPILOT] overriding complex=True -> False for this request")
        intent["complex"] = False

    # FIXED (see header notes 6): the classifier only ever sees text, so it
    # has no way of knowing an image was already uploaded and analysed
    # above. The old fix forced a classifier field (wants_image) to False;
    # that field no longer exists (the model decides image search itself
    # now — see TOOL_USE_HINT), so the equivalent fix is telling the model
    # directly: don't bother reaching for search_images this turn, real
    # image(s) are already in hand.
    already_has_image_note = (
        "\n\nNOTE: The user already uploaded real image(s) with this message "
        "and they were already analysed above — do not call search_images "
        "this turn, you already have what you need."
        if (valid_image_urls and vision_ok) else
        ("\n\nNOTE: The user uploaded image(s) but the viewer failed, so you have NOT seen them. Do not call "
         "search_images; say you could not view the image and ask them to resend it."
         if valid_image_urls else "")
    )

    if intent["search_type"] == "web" and _is_self_question(prompt):
        print("[INTENT] self-question about OOOR/Zindryx -> forcing search_type=none")
        intent["search_type"] = "none"
        intent["search_query"] = ""

    print(f"[INTENT] search_type={intent['search_type']} complex={intent['complex']} topic={intent['topic']} "
          f"design={intent.get('needs_design_guidance')} query={intent.get('search_query')!r}")

    current_identity = (
        NEUTRAL_SYSTEM_PROMPT + "\n\n" + IMAGE_GEN_AWARENESS + already_has_image_note
        + "\n\n" + _current_datetime_line()
    )

    if intent["topic"] == "jamb":
        yield {
            "type": "status",
            "text": "Checking JAMB/UTME study notes...",
            "detail": "Pulling in the JAMB/UTME/WAEC exam-prep knowledge base for this reply.",
            "icon": "docs"
        }
        current_identity = (
            f"{NEUTRAL_SYSTEM_PROMPT}\n\n{IMAGE_GEN_AWARENESS}{already_has_image_note}\n\n{_current_datetime_line()}\n\n"
            f"CURRENT CONTEXT: {ZINDRYX_INFO}"
        )
    elif intent["topic"] == "mojizela":
        yield {
            "type": "status",
            "text": "Checking Mojizela app details...",
            "detail": "Pulling in the Mojizela app/coins/wallet knowledge base for this reply.",
            "icon": "docs"
        }
        current_identity = f"{NEUTRAL_SYSTEM_PROMPT}\n\n{IMAGE_GEN_AWARENESS}{already_has_image_note}\n\n{_current_datetime_line()}\n\nCURRENT CONTEXT: {MOJIZELA_INFO}"

    # Tier (isPremium in Firestore) -> version + image-generation awareness.
    # Free users are never blocked from image generation; this only tells the
    # model which tier it is talking to.
    user_is_premium = is_user_premium(userid)
    current_identity += ooor_version_note(user_is_premium, app_version or "") + image_tier_note(user_is_premium)

    # ── Inject web search results if needed (saved-docs auto-search was removed) ──
    sources = []

    # Skills (skills/ folder): rules injected before the answer, checks run on it after.
    def _skills_ctx() -> dict:
        return {
            "prompt": prompt,
            "tools_called": tools_called,
            "tools_ok": tools_ok,
            "file_results": file_results,
            "code_results": code_results,
            "image_results": image_results,
            "sources": sources,
        }
    current_identity += skills.run_pre(_skills_ctx())

    # Checked once per turn — same Firestore flag the SmartInputBar toggle
    # writes to (users/{uid}/ai_config/settings.web_search). Used below to
    # gate the auto-classified search AND the "double-check when unsure"
    # safety net further down. Tool-loop requests (the AI calling
    # search_web itself) are gated separately in gpt2_tools.execute_tool.
    web_search_enabled = is_web_search_enabled(userid)

    if intent["search_type"] == "web" and not web_search_enabled:
        yield {
            "type": "status",
            "text": "Web search is off",
            "detail": web_search_off_note(),
            "icon": "warning"
        }
        current_identity += (
            "\n\n[BACKEND NOTE — not from the user]: Web search is turned "
            "OFF in this user's account settings right now. Do not request "
            "search_web or any other internet tool this turn — none of "
            "them will run. If the user's message was actually asking you "
            "to search/browse/look something up online, tell them plainly "
            "that web search is currently disabled on their account, and "
            "that they can turn it back on from the toggle in the chat "
            "input bar (the search icon/chip next to the text field). "
            "Then answer the rest of their question using only what you "
            "already know, if that's possible. If the message wasn't "
            "actually about searching, just answer normally — no need to "
            "mention the setting at all."
        )

    elif intent["search_type"] == "web" and not is_meaningful_query(intent["search_query"] or build_search_query(prompt), prompt):
        # Nothing concrete to look up (statement / filler / vague follow-up):
        # skip the automatic search entirely and just answer.
        print(f"[SEARCH] skipped — no meaningful query (got {intent['search_query']!r})")
        intent["search_type"] = "none"
        current_identity += NO_WEB_SEARCH_NOTE

    elif intent["search_type"] == "web":
        clean_query = intent["search_query"] or build_search_query(prompt)
        print(f"[SEARCH] query={clean_query!r}")
        # Model-classified searches show the real query; keyword-fallback
        # searches (classifier failed) show a generic label, because the
        # keyword-stripped text can look like junk to the user.
        status_text = (
            "Searched online for details"
            if intent.get("source") == "keyword"
            else f'Searched for "{clean_query}"'
        )
        # Same structured call data as a model-requested tool call: the
        # frontend gets tool/args/call here too, so every search renders the
        # same code-style way. "text" keeps the readable label as before;
        # "detail" stays None here (the code lives in "call").
        search_event = _tool_call_event("search_web", {"query": clean_query}, text=status_text, icon="search")
        search_event["detail"] = None
        yield search_event
        web_results, sources = search_web(clean_query)
        if web_results:
            titles = [s.get("title", "").strip() for s in sources if s.get("title")]
            yield {
                "type": "status",
                "text": f"Found {len(sources)} source(s)",
                "detail": " • ".join(titles[:5]) if titles else None,
                "icon": "search"
            }
            current_identity += (
                f"\n\n[BACKEND NOTE — not from the user]: The system distilled the "
                f"user's message into the search query \"{clean_query}\" and fetched "
                f"the results below on their behalf. This is reference material, not "
                f"something the user typed — answer their actual question naturally "
                f"using it, don't treat this block as their message or refer to the "
                f"distilled query itself. Always include relevant links when available:\n\n"
                + web_results
            )
        # if web_results is empty (every search engine failed), we simply
        # don't mention search at all — the model answers from its own
        # knowledge instead of relaying a search-failed error to the user.

    elif intent["search_type"] == "none":
        current_identity += NO_WEB_SEARCH_NOTE

    # ── Build messages ──────────────────────────────────────────────────
    lean_history, history_truncated = get_lean_history(history)
    if history and _turn_memory.has_records(history):
        current_identity += RESUME_HINT
    if history_truncated:
        # `history` here now comes from the backend's own DB (memory_service
        # .build_memory), not a raw array replayed by the frontend — the
        # full conversation is safely persisted server-side either way.
        # get_lean_history() still trims what's SENT to the model to a lean
        # window for speed/cost, so we tell the model that honestly instead
        # of letting it guess about earlier turns it can't see right now.
        current_identity += MEMORY_TRUNCATED_NOTE
    # ORDER MATTERS HERE — TOOL_USE_HINT goes first, REASONING_STEP_HINT
    # goes last. Previously it was the other way around: TOOL_USE_HINT
    # (long, dense, always-on) was the very last thing the model saw
    # before generating, right after the reasoning requirement. That's
    # exactly the setup where recency bias can let a long, unconditional
    # instruction quietly crowd out a shorter, complexity-gated one — the
    # model would spend real time internally reasoning (Qwen's
    # reasoning_effort genuinely costs latency) but never actually write
    # the <think> block out, as if the tool-use rules were the last thing
    # it "remembered" needing to follow. Putting REASONING_STEP_HINT last
    # instead means it's the most recent instruction in context right
    # before the model starts writing its response.
    use_native = (not copilot_mode) and native_enabled()
    if use_native:
        # Real function calling: no text-protocol manifest — keep only the rules that still apply.
        current_identity += NATIVE_TOOL_HINT + SEARCH_DISCIPLINE_HINT + FILE_STORES_HINT + OUTPUT_FILES_HINT + CHECK_WORK_HINT + LONG_TEXT_HINT
    elif not copilot_mode:
        current_identity += TOOL_USE_HINT
    if not copilot_mode and userid:
        try:   # tells the model which files exist and which the user has NOT received (stops rebuild-instead-of-send)
            current_identity += gpt2_filetrack.files_note(userid)
        except Exception as _e:
            print(f"[FILES] note skipped: {type(_e).__name__}: {_e}")
    current_identity += SUGGESTION_HINT
    current_identity += INLINE_VISUAL_HINT
    current_identity += NOTE_CALLOUT_HINT
    # (No longer appending REASONING_STEP_HINT - the model is not asked to think out loud.)
    if intent.get("needs_design_guidance"):
        # NEW — auto-injected whenever needs_design_guidance() (deterministic
        # keyword check in gpt2_functions.py) flags this as a webpage/UI
        # design request. Gives the model concrete, opinionated defaults
        # (spacing scale, type scale, contrast rules, layout patterns)
        # instead of generic/dated guesses — this is the actual fix for
        # "the AI doesn't know web design well."
        current_identity += "\n\n" + DESIGN_GUIDELINES

    _purpose = build_purpose_note(purposes)
    if _purpose:
        current_identity += "\n\n" + _purpose

    if extra_system_prompt:
        # Client-supplied system prompt (e.g. Cline's tool-format
        # instructions) — appended last so it's the freshest instruction
        # the model sees, right before it starts generating. Anything this
        # backend's own hints above say still applies; this just adds the
        # client's own required response format on top.
        current_identity += (
            "\n\n[The client application you're responding through also "
            "requires the following, from its own system prompt — follow "
            "it for how to format actions/edits in your reply:]\n\n"
            + extra_system_prompt
        )

    # Always-on privacy / narration rules; premium style lives here too (not in the user's message).
    if not copilot_mode:
        current_identity += OUTPUT_DISCIPLINE
        if premium_mode:
            current_identity += PREMIUM_MODE_PROMPT

    messages = [{"role": "system", "content": current_identity}]
    messages.extend(lean_history)
    messages.append({"role": "user", "content": prompt.strip()})

    # ── NATIVE PATH: real tool calling + interleaved streaming (gpt2_native.py) ──
    if use_native:
        native_state = {"file_results": file_results, "code_results": code_results,
                        "image_results": image_results, "tools_called": tools_called,
                        "tools_ok": tools_ok, "sources": sources}
        native_session = {"prompt": prompt, "history": history, "userid": userid,
                          "image_urls": valid_image_urls}

        def _native_ctx() -> dict:
            return {"prompt": prompt, "tools_called": native_state["tools_called"],
                    "tools_ok": native_state["tools_ok"], "file_results": native_state["file_results"],
                    "code_results": native_state["code_results"], "image_results": native_state["image_results"],
                    "sources": native_state["sources"]}

        def _describe(tool, args):
            ev = _tool_call_event(tool, args)
            return {"text": friendly_label(tool, args), "icon": ev.get("icon"), "args": ev.get("args", args), "call": ev.get("call")}

        def _native_sources(name, result, args):
            # Prefer the untruncated list captured by execute_tool (see gpt2_tools.py); fall back to parsing the text.
            if name == "search_web":
                kept = native_session.pop("_last_web_sources", None)
                if kept:
                    return kept
            return _sources_from_tool_result(name, result, args)

        def _native_execute(name, args, ctx):
            # generate_image's `prompt` is the model's own image description — not the user's message.
            if name == "generate_image" and isinstance(args.get("prompt"), str) and args["prompt"].strip():
                ctx = dict(ctx, prompt=args["prompt"].strip())
            return execute_tool(name, args, ctx)

        # "drop the file" / "send the file": hand over the file that already exists - never rebuild it
        send_now = []
        try:
            if userid:
                send_now = gpt2_filetrack.build_delivery_calls(
                    userid, gpt2_filetrack.send_request_paths(userid, prompt))
        except Exception as _e:
            print(f"[FILES] send-request check skipped: {type(_e).__name__}: {_e}")
        if send_now:
            print(f"[FILES] user asked for an existing file - delivering without rebuilding: {send_now}")

        yield {"type": "status", "text": "Working…", "detail": None, "icon": "thinking"}
        for ev in run_native_turn(
            messages,
            COMPLEX_TEXT_PROVIDERS if intent["complex"] else TEXT_PROVIDERS,
            native_session,
            tools=build_tool_schemas(TOOL_REGISTRY, TOOL_DESCRIPTIONS, SESSION_INJECTED_PARAMS,
                                     expose=frozenset({("generate_image", "prompt")})),
            execute=_native_execute,
            describe_call=_describe,
            sources_fn=_native_sources,
            normalize_ask=normalize_ask_user,
            max_rounds=MAX_TOOL_ROUNDS,
            temperature=0.2 if intent["complex"] else 0.5,
            max_tokens=MAX_ANSWER_TOKENS,
            reasoning_effort="none",
            post_process=lambda text: skills.run_post(_native_ctx(), text),
            parse_suggestions=extract_suggestions,
            strip_markers=strip_tool_markers,
            build_segments=build_answer_segments,
            on_failure=_friendly_failure_message,
            state=native_state,
            initial_calls=send_now,
        ):
            yield ev
        return

    # FIXED (see header notes 5): this used to always include a fabricated
    # "detail" line about temperature/token budgets, regardless of what
    # actually happened — it was cosmetic text, not a real report of
    # anything the model did. The genuine reasoning (the model's own
    # <think> block, when reasoning_effort is on) is extracted below and
    # emitted as its own separate, real status events — so this one just
    # announces the stage honestly, with nothing invented.
    yield {
        "type": "status",
        "text": "Working…",
        "detail": None,
        "icon": "thinking"
    }

    answer, provider = _call_provider_chain(
        COMPLEX_TEXT_PROVIDERS if intent["complex"] else TEXT_PROVIDERS,
        messages,
        temperature=0.2 if intent["complex"] else 0.6,
        max_tokens=MAX_ANSWER_TOKENS,
        reasoning_effort="none",
    )

    if answer is None:
        yield {"type": "final", "answer": _friendly_failure_message(), "segments": build_answer_segments(_friendly_failure_message()), "sources": [], "images": image_results, "provider": None, "file": file_result, "files": file_results, "codes": code_results, "suggestions": []}
        return

    # NEW — pull any <think>...</think> block Qwen returned inline out of
    # the answer, and emit it as one "status" event per numbered step
    # (full, uncut text in each step's detail) instead of letting it leak
    # into the answer bubble as one giant blob.
    answer, model_thinking = _split_thinking(answer)

    # (Removed the compliance retry: it re-called the model and asked it to rewrite its
    # whole answer inside <think> tags whenever it skipped them. That doubled latency and
    # tokens for nothing the user wanted. If a model returns a <think> block anyway, the
    # _split_thinking parsing above still pulls it out of the answer.)

    # NEW — dedicated "think" event type instead of piggybacking on
    # "status" (icon=="thinking" string-matching was the only way a
    # frontend could tell a reasoning step apart from a tool-progress
    # message before). "think_end" fires once, right after the last step,
    # as an explicit boundary the frontend can key off to close the
    # Thought sheet and start rendering the real answer — no more
    # inferring the boundary from whatever event happens to show up next.
    if model_thinking:
        for i, step in enumerate(_split_into_steps(model_thinking), start=1):
            step_icon, step_clean = _extract_step_icon(step)
            yield {
                "type": "think",
                "step": i,
                "icon": step_icon,
                "text": step_clean,
            }
        yield {"type": "think_end"}

    # ── TOOL LOOP — the AI decided it wants to call one of TOOL_REGISTRY's
    # real functions for itself. Detected from whatever it just echoed
    # (checked against both the visible answer and the extracted thinking,
    # since a model may drop the request inside its <think> block). Each
    # round is a real, visible round trip — nothing here is faked or
    # pre-scripted; the "detail" on every status event is the AI's own
    # echoed text or the tool's real result, verbatim.
    session_context = {
        "prompt": prompt,
        "history": history,
        "userid": userid,
        "image_urls": valid_image_urls,
    }
    tool_round = 0
    search_text = (model_thinking or "") + "\n" + (answer or "")

    # FIXED — verify_image_relevance (and build_file, analyze_image) take a
    # session-injected param (image_results / history / image_urls) that's
    # supposed to be auto-filled, never typed by the model. That guidance
    # only ever got shown during the "show real source" round trip below.
    # When a model skipped straight to a one-shot <<TOOL_CALL>> instead —
    # which several free models do — it never saw that guidance, guessed a
    # plausible-but-wrong param name (e.g. "candidates" instead of
    # "image_results"), and tried to hand-paste the entire previous
    # search_images result set as literal JSON. That routinely got cut off
    # mid-array by the token cap, produced invalid JSON, and leaked the
    # raw half-finished <<TOOL_CALL>> straight into the visible answer.
    # Forcing these specific tools through the guided round trip no matter
    # which way the model requested them closes that off entirely.
    NEEDS_SOURCE_ROUNDTRIP = {"build_file", "analyze_image"}

    while (not copilot_mode) and tool_round < MAX_TOOL_ROUNDS:
        # Some models don't reliably follow the intended 2-step protocol
        # (REQUEST tool name -> we show real source -> model sends CALL with
        # real args) and jump straight to a full <<TOOL_CALL>> on the first
        # try. Previously only the REQUEST marker was ever detected, so a
        # model doing this got silently ignored and its raw <<TOOL_CALL>>
        # text leaked straight into the visible answer. Now: check for a
        # ready-to-run call FIRST (it's more specific/complete) and skip
        # straight to execution if found; only fall back to the
        # source-code round trip when just a bare tool name was requested
        # OR when the tool is one of NEEDS_SOURCE_ROUNDTRIP above.
        direct_call = parse_tool_call(search_text)
        requested_tool = direct_call["tool"] if direct_call else detect_tool_request(search_text)
        if not requested_tool:
            break
        # Discard a guessed one-shot call for these tools — force the
        # guided round trip instead of trusting hand-typed session args.
        if direct_call and requested_tool in NEEDS_SOURCE_ROUNDTRIP:
            direct_call = None
        tool_round += 1

        # (Removed the "Reaching for {tool}..." status here: it dumped the
        # model's raw echoed text into the sheet. The single "Calling
        # {tool}" event below now carries the real call as code instead.)

        if direct_call:
            # Model already supplied real args in one shot — no need to
            # show it the source and round-trip for a second reply.
            call_data = direct_call
            call_answer = answer
        else:
            tool_source = get_tool_source(requested_tool)
            # Tell the model which params it does NOT need to fill in itself
            # — this is the actual fix for verify_image_relevance calls
            # failing: the model was seeing image_results: list in the real
            # source and dutifully trying to retype the entire previous
            # search_images result set as literal JSON, which routinely got
            # cut off mid-array by the token cap and produced invalid JSON.
            auto_supplied_note = ""
            if requested_tool in ("build_file", "analyze_image"):
                auto_supplied_note = (
                    "\n\nNOTE: some of this function's parameters are session "
                    "data you do NOT need to supply — they're filled in "
                    "automatically: `prompt`, `history`, `userid`, "
                    "`image_urls`, and `image_results` (this last one comes "
                    "straight from whatever search_images you already ran "
                    "this turn). Do NOT try to retype those yourself — that's "
                    "what caused failures before. Just fill in the other real "
                    "arguments (e.g. query, filename, max_verified)."
                )
            messages.append({"role": "assistant", "content": answer})
            messages.append({
                "role": "user",
                "content": (
                    f"Here is the real source code for `{requested_tool}`:\n\n"
                    f"```python\n{tool_source}\n```\n\n"
                    f"Now call it for real by replying with ONLY this block, "
                    f"filled in with the actual arguments it needs:\n"
                    f'<<TOOL_CALL>>{{"tool": "{requested_tool}", "args": {{...}}}}<<END_TOOL_CALL>>'
                    + auto_supplied_note
                ),
            })

            # (Removed the "Reviewing {tool}'s code..." status: it showed the
            # tool's internal source to the user. The model still gets the
            # source in `messages` above - only the display is gone.)
            call_answer, _ = _call_provider_chain(
                TEXT_PROVIDERS, messages, temperature=0.0, max_tokens=MAX_ANSWER_TOKENS,
            )
            call_data = parse_tool_call(call_answer)
            if not call_data:
                # RECOVERY, not a dead end — this used to just `break`,
                # which left whatever stale pre-tool-loop `answer` was
                # sitting around (usually just the bare tool marker) as the
                # final response once markers got stripped from it — that's
                # exactly what produced "no response" before. Now: tell the
                # model its call didn't parse, let it either answer without
                # the tool or try again, and get a REAL follow-up answer
                # before this loop iteration ends.
                yield {
                    "type": "status",
                    "text": f"Couldn't get a valid call for {requested_tool} — moving on",
                    "detail": call_answer,
                    "icon": "warning",
                }
                messages.append({"role": "assistant", "content": call_answer})
                messages.append({
                    "role": "user",
                    "content": (
                        f"That call for {requested_tool} wasn't valid — it may "
                        f"have been cut off or malformed. Skip that tool call "
                        f"and just answer the user now with what you already "
                        f"know, or request a different tool if genuinely needed."
                    ),
                })
                yield {
                    "type": "status",
                    "text": "Continuing with the answer...",
                    "detail": None,
                    "icon": "thinking",
                }
                answer, provider = _call_provider_chain(
                    TEXT_PROVIDERS, messages, temperature=0.3, max_tokens=MAX_ANSWER_TOKENS,
                )
                if answer is None:
                    yield {"type": "final", "answer": _friendly_failure_message(), "segments": build_answer_segments(_friendly_failure_message()), "sources": sources, "images": image_results, "provider": None, "file": file_result, "files": file_results, "codes": code_results, "suggestions": []}
                    return
                answer, model_thinking = _split_thinking(answer)
                if model_thinking:
                    for i, step in enumerate(_split_into_steps(model_thinking), start=1):
                        step_icon, step_clean = _extract_step_icon(step)
                        yield {
                            "type": "think",
                            "step": i,
                            "icon": step_icon,
                            "text": step_clean,
                        }
                    yield {"type": "think_end"}
                search_text = (model_thinking or "") + "\n" + (answer or "")
                continue

        # ASK-THE-USER — the model chose to ask a multiple-choice question instead
        # of guessing. Valid call => END the turn right here with an `ask_user`
        # event (no final answer): the app opens its bottom sheet and the tapped
        # answer comes back as the next message. An invalid call falls through to
        # the normal dispatch below, where ask_user() returns an error string
        # that goes back to the model so it can fix the call or just answer.
        if call_data["tool"] == "ask_user":
            ask_payload = normalize_ask_user(call_data["args"])
            if ask_payload:
                yield {"type": "ask_user", **ask_payload}
                return

        tools_called.append(call_data["tool"])
        yield _tool_call_event(call_data["tool"], call_data["args"])

        # SPECIAL-CASED DISPATCH — build_file and redisplay_file need more
        # than execute_tool's generic "drain silently, stringify" handling:
        #
        #   build_file: it's a generator that yields real, user-visible
        #   progress ("Building output.txt...", "Uploading...") — draining
        #   it silently would hide that from the sheet. Called directly so
        #   those events stream live, and its real file_result dict is
        #   appended to file_results (plural, see multi-file rework notes
        #   above build_file()'s definition in gpt2_functions.py).
        #
        #   verify_image_relevance / redisplay_file: return values need to
        #   end up as the real image_results/file_results lists (structured
        #   data for the gallery/file card), not just text fed back to the
        #   model.
        if call_data["tool"] == "build_file":
            # filename + content are REAL AI-supplied args now — this is
            # the actual fix. The old version discarded everything except
            # filename and re-derived content itself via a SEPARATE,
            # disconnected model call, seeded with just the raw original
            # message — so a multi-file plan the orchestrating AI had
            # already worked out never made it into what got built.
            # userid still comes from session, never trusted from the AI.
            file_args = {
                "filename": call_data["args"].get("filename") or "output.txt",
                "content": call_data["args"].get("content") or "",
                "userid": session_context["userid"],
            }
            file_event = None
            for event in build_file(**file_args):
                if event.get("type") == "file_result":
                    file_event = event
                else:
                    event["tool"] = "build_file"
                    yield event
            success = bool(file_event and file_event.get("success"))
            tool_result = json.dumps(file_event, default=str) if file_event else "Tool produced no output."
            if success:
                file_results.append(file_event)
                file_result = file_event  # legacy singular alias — last file wins, back-compat only
        elif call_data["tool"] == "build_multiple_files":
            # NEW — builds a whole batch in ONE tool round instead of one
            # round per file (see MAX_FILES_PER_BUILD_CALL / MAX_TOOL_ROUNDS
            # notes on build_multiple_files() in gpt2_functions.py).
            batch_args = {
                "files": call_data["args"].get("files") or [],
                "userid": session_context["userid"],
            }
            batch_event = None
            for event in build_multiple_files(**batch_args):
                if event.get("type") == "batch_result":
                    batch_event = event
                else:
                    event["tool"] = "build_file"
                    yield event
            batch_files = (batch_event or {}).get("files", [])
            for f in batch_files:
                if f.get("success"):
                    file_results.append(f)
                    file_result = f  # legacy singular alias — last file wins, back-compat only
            success = any(f.get("success") for f in batch_files)
            # If truncated (>39 files requested), tell the model explicitly
            # so it calls build_multiple_files again with the rest instead
            # of assuming everything got built or silently giving up.
            if batch_event and batch_event.get("truncated"):
                tool_result = json.dumps({
                    "built": batch_files,
                    "truncated": True,
                    "remaining_count": batch_event.get("remaining_count", 0),
                    "instruction": (
                        f"Only the first {len(batch_files)} files were built. "
                        f"{batch_event.get('remaining_count', 0)} file(s) remain — "
                        "call build_multiple_files again with ONLY the remaining "
                        "files (do not repeat the ones already built above)."
                    ),
                }, default=str)
            else:
                tool_result = json.dumps(batch_files, default=str) if batch_files else "Tool produced no output."
        elif call_data["tool"] == "build_zip_file":
            # Same single-file-result pattern as build_file — the "file"
            # here is the zip archive itself.
            zip_args = {
                "files": call_data["args"].get("files") or [],
                "zip_filename": call_data["args"].get("zip_filename") or "archive.zip",
                "userid": session_context["userid"],
            }
            zip_event = None
            for event in build_zip_file(**zip_args):
                if event.get("type") == "file_result":
                    zip_event = event
                else:
                    event["tool"] = "build_file"
                    yield event
            success = bool(zip_event and zip_event.get("success"))
            tool_result = json.dumps(zip_event, default=str) if zip_event else "Tool produced no output."
            if success:
                file_results.append(zip_event)
                file_result = zip_event
        elif call_data["tool"] == "edit_file":
            # path/find_text/replace_text are the AI's real args — userid
            # still comes from session, never trusted from the AI. Same
            # single-file-result pattern; on failure (0 or 2+ matches),
            # tool_result carries the specific "error" back to the model
            # so it can re-read the file or narrow find_text instead of
            # silently giving up or guessing.
            edit_args = {
                "path": call_data["args"].get("path") or call_data["args"].get("doc_id"),
                "find_text": call_data["args"].get("find_text") or "",
                "replace_text": call_data["args"].get("replace_text") or "",
                "userid": session_context["userid"],
            }
            edit_event = None
            for event in edit_file(**edit_args):
                if event.get("type") == "file_result":
                    edit_event = event
                else:
                    event["tool"] = "edit_file"
                    yield event
            success = bool(edit_event and edit_event.get("success"))
            tool_result = json.dumps(edit_event, default=str) if edit_event else "Tool produced no output."
            if success:
                file_results.append(edit_event)
                file_result = edit_event
        elif call_data["tool"] == "edit_file_by_intent":
            # NEW — planner/executor split. The model only supplies
            # path + a plain-English instruction here; edit_file_by_intent
            # itself makes a SEPARATE model call internally to work out the
            # actual find/replace pair, validates it, retries on its own if
            # the first attempt isn't unique, then calls edit_file() for
            # real. Same single-file-result pattern as edit_file above —
            # userid still comes from session, never trusted from the AI.
            intent_args = {
                "path": call_data["args"].get("path") or call_data["args"].get("doc_id"),
                "instruction": call_data["args"].get("instruction") or "",
                "userid": session_context["userid"],
            }
            intent_event = None
            for event in edit_file_by_intent(**intent_args):
                if event.get("type") == "file_result":
                    intent_event = event
                else:
                    event["tool"] = "edit_file"
                    yield event
            success = bool(intent_event and intent_event.get("success"))
            tool_result = json.dumps(intent_event, default=str) if intent_event else "Tool produced no output."
            if success:
                file_results.append(intent_event)
                file_result = intent_event
        elif call_data["tool"] == "remove_background":
            bg_args = {
                "image_url": call_data["args"].get("image_url"),
                "filename": call_data["args"].get("filename"),
                "userid": session_context["userid"],
            }
            bg_event = None
            for event in remove_background(**bg_args):
                if event.get("type") == "file_result":
                    bg_event = event
                else:
                    event["tool"] = "remove_background"
                    yield event
            success = bool(bg_event and bg_event.get("success"))
            tool_result = json.dumps(bg_event, default=str) if bg_event else "Tool produced no output."
            if success:
                file_results.append(bg_event)
                file_result = bg_event
        elif call_data["tool"] == "create_image":
            img_args = {
                "width": call_data["args"].get("width") or 512,
                "height": call_data["args"].get("height") or 512,
                "operations": call_data["args"].get("operations") or [],
                "background_color": call_data["args"].get("background_color") or "#ffffff",
                "filename": call_data["args"].get("filename"),
                "userid": session_context["userid"],
            }
            img_event = None
            for event in create_image(**img_args):
                if event.get("type") == "file_result":
                    img_event = event
                else:
                    # Shares the existing image-generating card — both
                    # tools produce "a new image", just via different
                    # methods (ML model vs whitelisted drawing ops); no
                    # reason for the user to see two different visual
                    # languages for the same kind of wait.
                    event["tool"] = "generate_image"
                    yield event
            success = bool(img_event and img_event.get("success"))
            tool_result = json.dumps(img_event, default=str) if img_event else "Tool produced no output."
            if success:
                file_results.append(img_event)
                file_result = img_event
        elif call_data["tool"] == "generate_image":
            # NEW — was previously falling through to the generic
            # execute_tool() path below, which drains a generator silently
            # and only keeps the LAST event. That's why no loading signal
            # was ever reaching the frontend: even after generate_image
            # becomes a generator, execute_tool() would have thrown away
            # every "status" event and returned only the final result.
            # Special-cased here exactly like create_image/remove_background
            # so status events actually get yielded through to the SSE
            # stream as they happen.
            gen_event = None
            for event in generate_image(
                prompt=call_data["args"].get("prompt") or "",
                width=call_data["args"].get("width") or 1024,
                height=call_data["args"].get("height") or 1024,
                userid=session_context["userid"],
            ):
                if event.get("type") == "image_result":
                    gen_event = event
                else:
                    event["tool"] = "generate_image"
                    yield event
            success = bool(gen_event and gen_event.get("success"))
            tool_result = json.dumps(gen_event, default=str) if gen_event else "Tool produced no output."
            if success:
                # Tag every image as AI-GENERATED (vs. web-searched) so the frontend can
                # show the "OOOR Sonnic 5gen" chip on it. Lives on the image dict itself
                # (not a separate SSE event) so it survives history persistence: the
                # frontend stores `images` per message and re-renders them on reload.
                image_results = [
                    {**img, "generated": True, "model": GENERATED_IMAGE_MODEL_NAME}
                    if isinstance(img, dict) else img
                    for img in gen_event.get("images", [])
                ]
                session_context["image_results"] = image_results
        elif call_data["tool"] == "edit_image":
            edit_event = None
            for event in edit_image(
                instruction=call_data["args"].get("instruction") or "",
                image_url=call_data["args"].get("image_url") or "",
                target=call_data["args"].get("target") or "",
                userid=session_context["userid"],
            ):
                if event.get("type") == "image_result":
                    edit_event = event
                else:
                    event["tool"] = "generate_image"  # reuse the loading card
                    yield event
            success = bool(edit_event and edit_event.get("success"))
            tool_result = json.dumps(edit_event, default=str) if edit_event else "Tool produced no output."
            if success:
                image_results = [{**img, "generated": True, "model": GENERATED_IMAGE_MODEL_NAME}
                                 for img in edit_event["images"]]
                session_context["image_results"] = image_results
        elif call_data["tool"] == "run_code":
            # Same reason as generate_image just above: run_code is a
            # generator yielding real "status" events (icon:"sandbox") as
            # it picks an engine and runs — draining it via the generic
            # execute_tool() path below would throw those away and the
            # frontend's running-card would never mount. Special-cased so
            # they stream live; the real {"type":"code_result", ...} dict
            # lands in code_results (own list — a code run isn't a saved
            # file, so it doesn't belong in file_results).
            code_event = None
            for event in run_code(
                code=call_data["args"].get("code") or "",
                language=call_data["args"].get("language") or "python",
                packages=call_data["args"].get("packages"),
                input_files=_as_list(call_data["args"].get("input_files")),
                userid=session_context["userid"],
            ):
                if event.get("type") == "code_result":
                    code_event = event
                else:
                    event["tool"] = "run_code"
                    yield event
            success = bool(code_event and code_event.get("success"))
            tool_result = json.dumps(code_event, default=str) if code_event else "Tool produced no output."
            if code_event:
                # unlike file_results, appended whether or not the run
                # succeeded — a failing run (non-zero exit, real stderr)
                # is still a real result the user should see, not silently
                # dropped the way a failed build_file is.
                code_results.append(code_event)
                # Files the code wrote to ./outputs/ were already uploaded
                # by run_code - surface them as normal file cards, same
                # shape build_file/build_zip_file use.
                for out_f in (code_event.get("files") or []):
                    produced = {
                        "type": "file_result",
                        "success": True,
                        "url": out_f["url"],
                        "filename": out_f["filename"],
                    }
                    file_results.append(produced)
                    file_result = produced
        else:
            success, tool_result = execute_tool(call_data["tool"], call_data["args"], session_context)
            if success and _tool_result_ok(tool_result):
                tools_ok.append(call_data["tool"])
            if success and call_data["tool"] in ("search_images", "redisplay_images"):
                # generate_image no longer reaches this branch — it's
                # special-cased above now so its status events stream live.
                # search_images results ARE the gallery data now — no
                # separate verify_image_relevance parsing step exists
                # anymore, so this has to populate the real `image_results`
                # (what actually reaches the frontend as "images" below),
                # not just session_context for a follow-up call that will
                # never happen.
                try:
                    parsed = json.loads(tool_result)
                    if isinstance(parsed, list):
                        image_results = parsed
                        session_context["image_results"] = parsed
                except Exception:
                    pass
            elif success and call_data["tool"] == "redisplay_file":
                # Same idea as image_results above — redisplay_file returns
                # a real {"success","url","filename"} dict that needs to
                # land in file_results (what actually reaches the frontend
                # as "files"), not just be fed back to the model as text.
                try:
                    parsed = json.loads(tool_result)
                    if isinstance(parsed, dict) and parsed.get("success"):
                        file_results.append(parsed)
                        file_result = parsed
                except Exception:
                    pass
            elif success and call_data["tool"] == "output_files":
                # The model chose these files. Images -> the image gallery
                # (shown ABOVE the reply); everything else -> file cards.
                try:
                    parsed = json.loads(tool_result)
                    for f in (parsed.get("files") or []):
                        if f.get("kind") == "image":
                            image_results = list(image_results) + [{
                                "image": f["url"], "thumbnail": f["url"],
                                "title": f.get("filename", ""), "source": "",
                            }]
                            session_context["image_results"] = image_results
                        else:
                            produced = {"type": "file_result", "success": True,
                                        "url": f["url"], "filename": f["filename"]}
                            file_results.append(produced)
                            file_result = produced
                except Exception as e:
                    print(f"[OUTPUT_FILES] couldn't route result: {e}")
            elif success and call_data["tool"] in ("search_web", "search_github", "fetch_github_file", "fetch_document", "fetch_webpage"):
                # FIXED — same class of bug as image_results above: these
                # tools return real source data, but that data only ever
                # lived inside tool_result's stringified JSON, fed back to
                # the model as text. The actual `sources` list returned to
                # the frontend was only ever populated by the AUTOMATIC
                # classify_intent-triggered search_web call further up —
                # never when the AI decided to call one of these tools
                # itself mid-answer. Deduped by url against whatever's
                # already there (e.g. from an earlier automatic search).
                new_sources = _sources_from_tool_result(call_data["tool"], tool_result, call_data["args"])
                if new_sources:
                    existing_urls = {s.get("url") for s in sources if s.get("url")}
                    for s in new_sources:
                        if s.get("url") and s["url"] not in existing_urls:
                            sources.append(s)
                            existing_urls.add(s["url"])

        yield {
            "type": "status",
            "text": f"{requested_tool} {'succeeded' if success else 'failed'}",
            "detail": tool_result[:500],
            "icon": "success" if success else "warning",
        }

        messages.append({"role": "assistant", "content": call_answer})

        # AGENTIC SEARCH RETRY — only added when the tool that just ran was
        # search_web. Deliberately no hardcoded "if fewer than N sources"
        # check here — we don't compute a quality score ourselves and force
        # a retry off it, because that's just a different hardcoded rule.
        # Instead the AI is handed the real results and asked to judge them
        # itself: thin, off-topic, or stale results should prompt IT to
        # rewrite the query and request search_web again through the exact
        # same <<TOOL_REQUEST>> mechanism — this loop already supports that
        # (up to MAX_TOOL_ROUNDS), it just wasn't being told to use it for
        # self-correction before now.
        retry_guidance = ""
        if call_data["tool"] == "search_web":
            retry_guidance = (
                "\n\nJudge these results yourself before using them: are they "
                "specific, current, and actually relevant to what the user "
                "asked — not just loosely related? If they're thin, off-topic, "
                "or clearly missing what's needed, don't settle for a weak "
                "answer. Instead, rewrite the search query — tighter, more "
                "specific, or worded differently — and request search_web "
                "again the exact same way. Only move on to your final answer "
                "once the results genuinely support it, or you've run out of "
                "reasonable ways to rephrase the query."
            )

        # FIXED — a failed call to one of the session-injected-param tools
        # used to just get told "you may request the tool again the same
        # way", relying on the model correctly re-triggering the full
        # source-showing round trip on its own. In practice it often just
        # retried blind with another guessed arg name, failed again, and
        # burned all MAX_TOOL_ROUNDS the same way. Now: on failure, hand it
        # the real source + auto-supplied-param note directly in this same
        # message, so every retry is grounded in the real signature, not
        # a second guess.
        if not success and call_data["tool"] in NEEDS_SOURCE_ROUNDTRIP:
            retry_tool_source = get_tool_source(call_data["tool"])
            retry_note = (
                "\n\nHere is the real source code again — call it with ONLY "
                f"this block:\n```python\n{retry_tool_source}\n```\n\n"
                'Reply with ONLY: <<TOOL_CALL>>{"tool": "'
                f'{call_data["tool"]}", "args": {{...}}'
                '}<<END_TOOL_CALL>>\n\n'
                "Some of these parameters are session data you do NOT need "
                "to supply — they're filled in automatically: `prompt`, "
                "`history`, `userid`, `image_urls`, and `image_results`. "
                "Do NOT retype those yourself, that's what caused this "
                "failure. Only fill in the other real arguments."
            )
            retry_guidance = retry_guidance + retry_note

        messages.append({
            "role": "user",
            "content": (
                f"Tool result from {call_data['tool']}:\n{tool_result}\n\n"
                f"Continue and give the user your actual answer now, using "
                f"this if it helps. If you need another tool, you may "
                f"request one the same way; otherwise just answer normally."
                + retry_guidance
            ),
        })

        compact_tool_history(messages)   # older tool results shrink; newest 3 stay full
        yield {
            "type": "status",
            "text": "Continuing with the answer...",
            "detail": None,
            "icon": "thinking",
        }
        answer, provider = _call_provider_chain(
            TEXT_PROVIDERS, messages, temperature=0.3, max_tokens=MAX_ANSWER_TOKENS,
        )
        if answer is None:
            yield {"type": "final", "answer": _friendly_failure_message(), "segments": build_answer_segments(_friendly_failure_message()), "sources": sources, "images": image_results, "provider": None, "file": file_result, "files": file_results, "codes": code_results, "suggestions": []}
            return

        answer, model_thinking = _split_thinking(answer)
        if model_thinking:
            for i, step in enumerate(_split_into_steps(model_thinking), start=1):
                step_icon, step_clean = _extract_step_icon(step)
                yield {
                    "type": "think",
                    "step": i,
                    "icon": step_icon,
                    "text": step_clean,
                }
            yield {"type": "think_end"}
        search_text = (model_thinking or "") + "\n" + (answer or "")

    # (Removed the 'unsure -> search again -> rewrite' retry: it cost an extra
    # model call per message. The answer is returned as-is.)

    final_answer_clean, final_suggestions = extract_suggestions(strip_tool_markers(answer))
    final_answer_clean = skills.run_post(_skills_ctx(), final_answer_clean)
    final_segments = build_answer_segments(final_answer_clean)
    yield {"type": "final", "answer": final_answer_clean, "segments": final_segments, "sources": sources, "images": image_results, "provider": provider, "file": file_result, "files": file_results, "codes": code_results, "suggestions": final_suggestions}
