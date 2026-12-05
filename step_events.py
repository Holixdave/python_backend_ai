# step_events.py — live "Looking at page 1 / page 2 …" while a tool is still running.
# ─────────────────────────────────────────────────────────────────────────────
# Tools that LOOK at pictures (design_check, analyze_image) call view() for each picture as soon as it exists,
# and again with ok=True/False once it has been reviewed. gpt2_native runs those tools on a worker thread with
# a reporter set, and turns every view into a stream event right away, so the app's sheet fills in picture by
# picture instead of all at once at the end.
#
# With no reporter set (tests, the old non-native path) view() does nothing.
# ─────────────────────────────────────────────────────────────────────────────
import contextvars
from typing import Callable, Optional

_reporter: contextvars.ContextVar = contextvars.ContextVar("step_events_reporter", default=None)


def set_reporter(fn: Optional[Callable[[dict], None]]):
    return _reporter.set(fn)


def reset_reporter(token) -> None:
    _reporter.reset(token)


def view(label: str, url: str, ok: Optional[bool] = None, index: int = 0, total: int = 0) -> None:
    """One picture being looked at: ok=None while looking, True/False once judged. Never raises."""
    fn = _reporter.get()
    if fn is None or not url:
        return
    try:
        fn({"label": str(label or ""), "url": url, "ok": ok, "index": int(index or 0), "total": int(total or 0)})
    except Exception as e:
        print(f"[STEP_EVENTS] reporter failed: {type(e).__name__}: {e}")
