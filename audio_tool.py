# audio_tool.py — AI-callable tool: transcribe_audio_file
# ─────────────────────────────────────────────────────────────────────────────
# Lets the model turn a voice note / recording into text. Works two ways:
#   * path — a file already in the user's workspace (attachments sent through /ai-job land in uploads/<name>)
#   * url  — a public http(s) link to an audio file (downloaded safely, then transcribed)
#
# It REUSES the Whisper-on-Groq pipeline already in voice_router.py (same key, same hallucination filter), so the
# only thing it needs is GROQ_API_KEY.
#
# Contract (same as the other tools): never raises — returns {"success": False, "error": "..."} so the model can
# recover. Translation is NOT done here: the tool returns the transcript + detected language and the MODEL
# translates it into whatever language the user asked for, then gives the result back ready to copy.
# ─────────────────────────────────────────────────────────────────────────────
import ipaddress
import os
import socket
import urllib.parse
from typing import Optional

import requests

import gpt2_workspace as ws
import voice_router as vr

MAX_AUDIO_BYTES = 20 * 1024 * 1024        # Groq's limit is 25 MB; stay under it
MIN_AUDIO_BYTES = vr.MIN_BYTES
RATE_PER_HOUR = 40
URL_TIMEOUT_S = 30
MAX_REDIRECTS = 3

# extension -> mime. These are the formats Groq's Whisper endpoint accepts directly (.opus/.ogg = WhatsApp voice notes).
_MIME = {
    ".opus": "audio/ogg", ".ogg": "audio/ogg", ".oga": "audio/ogg",
    ".mp3": "audio/mpeg", ".mpeg": "audio/mpeg", ".mpga": "audio/mpeg",
    ".m4a": "audio/mp4", ".mp4": "audio/mp4",
    ".wav": "audio/wav", ".webm": "audio/webm", ".flac": "audio/flac",
}
# Content-Type of a download -> extension, for links whose path has no useful extension.
_CT_EXT = {
    "audio/ogg": ".ogg", "application/ogg": ".ogg", "audio/opus": ".opus", "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
    "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/m4a": ".m4a", "audio/aac": ".m4a", "video/mp4": ".mp4",
    "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/webm": ".webm", "video/webm": ".webm",
    "audio/flac": ".flac", "audio/x-flac": ".flac",
}


class _Bad(Exception):
    """A user-facing problem; the message goes straight back to the model."""


# ── safe download (the AI must not be able to point us at the server's own network) ──
def _resolve(host: str) -> list:
    return [ai[4][0] for ai in socket.getaddrinfo(host, None)]


def _check_public(url: str) -> None:
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise _Bad("The link must be a normal http(s) URL.")
    try:
        ips = _resolve(p.hostname)
    except OSError:
        raise _Bad("Couldn't find that website.")
    if not ips:
        raise _Bad("Couldn't find that website.")
    for ip in ips:
        a = ipaddress.ip_address(ip.split("%")[0])
        if a.is_private or a.is_loopback or a.is_link_local or a.is_reserved or a.is_multicast or a.is_unspecified:
            raise _Bad("That link points to a private address, so it can't be opened.")


def _download(url: str) -> tuple:
    """-> (bytes, filename). Follows at most MAX_REDIRECTS, re-checking every hop, and stops at MAX_AUDIO_BYTES."""
    cur = url
    for _ in range(MAX_REDIRECTS + 1):
        _check_public(cur)
        try:
            r = requests.get(cur, stream=True, timeout=URL_TIMEOUT_S, allow_redirects=False,
                             headers={"User-Agent": "Mozilla/5.0", "Accept": "audio/*,*/*;q=0.5"})
        except requests.RequestException as e:
            raise _Bad(f"Couldn't download the audio ({type(e).__name__}).")
        try:
            if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("Location"):
                cur = urllib.parse.urljoin(cur, r.headers["Location"])
                continue
            if r.status_code != 200:
                raise _Bad(f"The link answered with an error (http {r.status_code}).")
            declared = int(r.headers.get("Content-Length") or 0)
            if declared > MAX_AUDIO_BYTES:
                raise _Bad(f"Audio is {declared // (1024 * 1024)} MB — the limit is {MAX_AUDIO_BYTES // (1024 * 1024)} MB.")
            buf, total = [], 0
            for chunk in r.iter_content(64 * 1024):
                total += len(chunk)
                if total > MAX_AUDIO_BYTES:
                    raise _Bad(f"Audio is bigger than the {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit.")
                buf.append(chunk)
            name = os.path.basename(urllib.parse.unquote(urllib.parse.urlparse(cur).path)) or "audio"
            if os.path.splitext(name)[1].lower() not in _MIME:
                ct = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                name = os.path.splitext(name)[0] + _CT_EXT.get(ct, "")
            return b"".join(buf), name
        finally:
            r.close()
    raise _Bad("The link redirects too many times.")


def _from_workspace(userid: str, path: str) -> tuple:
    try:
        full = ws._safe_path(userid, path)
    except ValueError as e:
        raise _Bad(str(e))
    if not os.path.isfile(full):
        raise _Bad(f"'{path}' is not a file. Use workspace_list — the user's attachments are in uploads/.")
    size = os.path.getsize(full)
    if size > MAX_AUDIO_BYTES:
        raise _Bad(f"Audio is {size // (1024 * 1024)} MB — the limit is {MAX_AUDIO_BYTES // (1024 * 1024)} MB. Ask the user for a shorter clip.")
    with open(full, "rb") as f:
        return f.read(), os.path.basename(full)


def transcribe_audio_file(userid: str, path: str = "", url: str = "", language: str = "auto") -> dict:
    """Turn a voice note / audio recording into text (speech-to-text). Give EITHER path (a workspace file, usually
    uploads/<name>.opus) OR url (a public link to an audio file). language = 'auto' (default) or a code like 'en', 'fr', 'yo', 'ha'."""
    try:
        path, url = (path or "").strip(), (url or "").strip()
        if not path and not url:
            return {"success": False, "error": "Give either `path` (a workspace file — attachments are in uploads/, see workspace_list) or `url` (a link to the audio)."}
        # A URL passed as `path` is a common slip — treat it as a url.
        if path.lower().startswith(("http://", "https://")):
            path, url = "", path
        try:
            data, name = _download(url) if url else _from_workspace(userid, path)
            ext = os.path.splitext(name)[1].lower()
            if ext not in _MIME:
                raise _Bad(f"'{ext or 'this file'}' is not a supported audio type. Supported: {', '.join(sorted(_MIME))}.")
            if len(data) < MIN_AUDIO_BYTES:
                raise _Bad("That recording is too short to contain speech.")
        except _Bad as e:
            return {"success": False, "error": str(e)}
        if not ws._rate_ok(userid, "transcribe", RATE_PER_HOUR):
            return {"success": False, "error": "Too many transcriptions this hour — try again later."}

        lang = (language or "auto").strip().lower()
        # The vocabulary hint is English/Nigerian-student flavoured; it would bias Whisper's language guess, so only use it for 'en'.
        prompt = vr.build_prompt("") if lang == "en" else ""
        raw, detected, provider = vr.speech_to_text(data, name, _MIME[ext], lang, prompt)
        if vr.is_hallucination(raw):
            return {"success": True, "empty": True, "text": "", "summary": "No clear speech was found in this recording."}

        text = vr.basic_tidy(raw)
        return {
            "success": True, "empty": False, "text": text, "language": detected, "provider": provider,
            "summary": (f"Transcribed {name} ({detected or 'language unknown'}). If the user asked for a translation, "
                        "translate this text yourself into the language they want, then give ONLY the final text so it is ready to copy."),
        }
    except vr.ProviderFailed as e:
        print(f"[AUDIO_TOOL] speech models failed: {e}")
        return {"success": False, "error": "The speech-to-text service failed right now. Try again in a moment."}
    except Exception as e:                      # a tool must never raise into the chat loop
        return {"success": False, "error": f"transcribe_audio_file failed: {type(e).__name__}"}
