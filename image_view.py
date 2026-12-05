# image_view.py — view_image: let the AI LOOK at a picture by its link.
# ─────────────────────────────────────────────────────────────────────────────
# analyze_image only sees what the user attached, and design_check only sees workspace files. This covers the
# rest: an image the AI just made with generate_image, one from search_images, or any image link.
#
# Approval: images already shown in this turn (generate_image / search_images results — session "image_results")
#   are looked at without asking. Any other link goes through the normal fetch approval (gpt2_approvals:
#   fetch_target), so the user is asked first unless it's a link they typed or a supported site.
# Safety: the server downloads the picture for the app's sheet thumbnail, so links to private / local network
#   addresses are refused before anything is fetched.
# The picture shows live in the app's sheet like the other looking tools (step_events / step_images).
# ─────────────────────────────────────────────────────────────────────────────
import ipaddress
import socket
from typing import Optional
from urllib.parse import urlparse


def shown_this_turn(url: str, ctx: dict) -> bool:
    """True if this image was already shown to the user this turn (made or found by a tool)."""
    u = (url or "").strip()
    for item in (ctx or {}).get("image_results") or []:
        if isinstance(item, dict) and u and u in (item.get("image"), item.get("thumbnail")):
            return True
    return False


def _public_url_problem(url: str) -> Optional[str]:
    """Why this link must not be fetched by the server, or None if it's a normal public http(s) link."""
    try:
        p = urlparse(url)
    except Exception:
        return "that isn't a valid link"
    if p.scheme not in ("http", "https") or not p.hostname:
        return "only http(s) image links can be viewed"
    try:
        infos = socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except Exception:
        return f"couldn't find the site {p.hostname}"
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return "that link points to a private or local network address"
    return None


def view_image(url: str, question: str = "", history: list = None) -> dict:
    """
    LOOK at one picture by its link and answer a question about it: an image you made with generate_image, one
    from search_images, or any image URL. (Photos the user attached: analyze_image. Files in your workspace,
    including videos: design_check.)

    Args:
        url: the image's http(s) link, exactly as a tool gave it to you
        question: what to find out, e.g. "does the text on the poster read correctly?"
    """
    url = str(url or "").strip()
    problem = _public_url_problem(url)
    if problem:
        return {"success": False, "error": f"Can't view that image: {problem}."}
    from gpt2_functions import analyze_image
    q = str(question or "").strip() or "Describe this image accurately, including any text in it."
    return analyze_image(q, [url], history or [])
