# notes_tools.py — edit_note, delete_note, copy_note_to_doc
# ─────────────────────────────────────────────────────────────────────────────
# Before this, the AI could only ADD notes (save_study_note / save_user_note), so "fix my note" made a duplicate.
#
# Notebooks (both live under users/{uid}/...):
#     "study"   -> study_notes/{id}  {content, title, timestamp}     (the JAMB study notebook)
#     "memory"  -> ai_notes/{id}     {note, created_at}              (facts the AI remembers about the user)
# get_study_notes / get_user_notes now return each note's `id`, which is what these tools take.
#
# Approval: edit_note and delete_note ALWAYS ask the user first. gpt2_approvals.needs_approval() calls
#   approval_spec() below, which reads the note and puts a red/green `diff` on the approval request, so the
#   user sees exactly what will change before tapping Allow. They fail CLOSED: with no way to ask (old
#   /ai-query-stream path) the change is not made. copy_note_to_doc only creates a new doc, so it doesn't ask.
#
# Event: after a change, the tool result carries a `note_change` card ({"type": "card"} block on the reply doc)
#   with the same diff, so the chat shows what was added (green) and removed (red). See CARDS_CONTRACT.md §8.
# ─────────────────────────────────────────────────────────────────────────────
import difflib
import hashlib
import re
from typing import Optional

from card_tools import clip, fail, ok

NOTEBOOKS = {
    # name: (collection, text field, title field or None, timestamp field)
    "study": ("study_notes", "content", "title", "timestamp"),
    "memory": ("ai_notes", "note", None, "created_at"),
}
_NOTEBOOK_ALIASES = {"study_notes": "study", "notebook": "study", "jamb": "study", "user": "memory",
                     "user_notes": "memory", "ai_notes": "memory", "about_me": "memory"}
MAX_NOTE_CHARS = 20_000
MAX_SEGMENTS = 400          # keeps the approval request / card well under Firestore's 1 MB doc limit
# A word or punctuation run WITH its trailing spaces is one token: whitespace is never a token of its own, so
# SequenceMatcher doesn't drown in thousands of identical " " tokens (that made long notes take minutes).
_TOKEN_RE = re.compile(r"\w+\s*|[^\w\s]+\s*|\s+", re.UNICODE)
_MAX_WORD_PAIRS = 1_500_000     # above len(old)*len(new) tokens, diff by line instead of by word


class NoteError(Exception):
    pass


def _db():
    import firebase_config  # noqa: F401  (initialises firebase_admin before firestore.client())
    from firebase_admin import firestore
    return firestore.client()


def _notebook(name: str) -> str:
    n = str(name or "study").strip().lower().replace(" ", "_")
    n = _NOTEBOOK_ALIASES.get(n, n)
    if n not in NOTEBOOKS:
        raise NoteError(f"Unknown notebook '{name}'. Use 'study' (study notebook) or 'memory' (things remembered about the user).")
    return n


def _ref(userid: str, notebook: str, note_id: str):
    note_id = str(note_id or "").strip()
    if not userid:
        raise NoteError("No signed-in user.")
    if not note_id or "/" in note_id:
        raise NoteError("note_id is required — get it from get_study_notes / get_user_notes (each note has an `id`).")
    return _db().collection("users").document(userid).collection(NOTEBOOKS[notebook][0]).document(note_id)


def _load(userid: str, notebook: str, note_id: str) -> tuple:
    """(ref, data) for an existing note, else NoteError."""
    ref = _ref(userid, notebook, note_id)
    snap = ref.get()
    if not snap.exists:
        raise NoteError(f"No note with id '{note_id}' in the {notebook} notebook. Call "
                        f"{'get_study_notes' if notebook == 'study' else 'get_user_notes'} to get the right id.")
    return ref, (snap.to_dict() or {})


def _text(notebook: str, data: dict) -> str:
    return str(data.get(NOTEBOOKS[notebook][1]) or "")


def _title(notebook: str, data: dict) -> str:
    field = NOTEBOOKS[notebook][2]
    return str((data.get(field) if field else "") or data.get("subject") or "")


# ── the red / green diff ─────────────────────────────────────────────────────
def text_diff(old: str, new: str) -> dict:
    """Word-level diff the app paints inline: segments of op "same" (plain), "add" (green), "del" (red).
    Reading the segments in order gives the old text if you skip "add", and the new text if you skip "del"."""
    a, b = _TOKEN_RE.findall(old or ""), _TOKEN_RE.findall(new or "")
    if len(a) * len(b) > _MAX_WORD_PAIRS:                 # very long notes: by line keeps it fast
        a, b = (old or "").splitlines(keepends=True), (new or "").splitlines(keepends=True)
    segs: list = []

    def push(op: str, text: str):
        if not text:
            return
        if segs and segs[-1]["op"] == op:
            segs[-1]["text"] += text
        else:
            segs.append({"op": op, "text": text})

    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            push("same", "".join(a[i1:i2]))
        else:                                            # replace = delete old then add new
            push("del", "".join(a[i1:i2]))
            push("add", "".join(b[j1:j2]))

    words = lambda op: sum(len(re.findall(r"\w+", s["text"])) for s in segs if s["op"] == op)
    added, removed = words("add"), words("del")
    truncated = len(segs) > MAX_SEGMENTS
    if truncated:
        segs = segs[:MAX_SEGMENTS] + [{"op": "same", "text": " …"}]
    return {"segments": segs, "added": added, "removed": removed, "truncated": truncated}


def _fingerprint(*parts: str) -> str:
    return hashlib.sha1("\x00".join(parts).encode("utf-8")).hexdigest()[:12]


# ── approval (called by gpt2_approvals.needs_approval) ───────────────────────
def approval_spec(tool: str, args: dict, userid: Optional[str]) -> Optional[dict]:
    """The approval request for edit_note / delete_note, with the diff. None if the call is invalid (bad id,
    no change…) — the tool itself then reports that error without touching anything."""
    a = args or {}
    try:
        nb = _notebook(a.get("notebook"))
        _, data = _load(userid or "", nb, a.get("note_id"))
    except NoteError:
        return None
    old, title = _text(nb, data), _title(nb, data)
    label = clip(title or old.replace("\n", " "), 60) or "a note"
    where = "study notebook" if nb == "study" else "saved memories"
    if tool == "delete_note":
        return {"kind": "note_delete", "tool": tool, "title": "OOOR wants to delete a note",
                "target": f"{label}  ({where})", "why": "The note will be removed for good.", "risk": "high",
                "notebook": nb, "noteId": a.get("note_id"), "diff": text_diff(old, ""),
                "key": f"note_delete:{nb}:{a.get('note_id')}:{_fingerprint(old)}", "failClosed": True}
    new = str(a.get("content") or "")
    new_title = str(a.get("title") or "")
    if not new.strip() or (new == old and (not new_title or new_title == title)):
        return None
    diff = text_diff(old, new)
    out = {"kind": "note_edit", "tool": tool, "title": "OOOR wants to edit a note",
           "target": f"{label}  ({where})", "why": f"Adds {diff['added']} word(s), removes {diff['removed']}.",
           "risk": "normal", "notebook": nb, "noteId": a.get("note_id"), "diff": diff,
           "key": f"note_edit:{nb}:{a.get('note_id')}:{_fingerprint(old, new, new_title)}", "failClosed": True}
    if new_title and new_title != title and NOTEBOOKS[nb][2]:
        out["titleDiff"] = text_diff(title, new_title)
    return out


# ── tools ────────────────────────────────────────────────────────────────────
def _card(action: str, nb: str, note_id: str, title: str, diff: dict, **extra) -> dict:
    return {"type": "note_change", "action": action, "notebook": nb, "note_id": note_id,
            "title": clip(title, 80), "diff": diff, **extra}


def edit_note(userid: str, note_id: str, content: str, title: str = "", notebook: str = "study") -> dict:
    """
    Change an EXISTING saved note in place (never save a new one to "fix" an old one). The user is shown what
    changes, green added and red removed, and must approve first. Get note_id from get_study_notes or
    get_user_notes first.

    Args:
        note_id: the note's id from get_study_notes / get_user_notes
        content: the COMPLETE new text of the note (not just the changed part)
        title: optional new title (study notebook only)
        notebook: "study" (study notebook, default) or "memory" (facts saved about the user)
    """
    try:
        nb = _notebook(notebook)
        new = str(content or "")
        if not new.strip():
            return fail("content is empty. To remove a note use delete_note instead.")
        if len(new) > MAX_NOTE_CHARS:
            return fail(f"That note is too long (max {MAX_NOTE_CHARS} characters).")
        ref, data = _load(userid, nb, note_id)
        coll, text_field, title_field, _ = NOTEBOOKS[nb]
        old, old_title = _text(nb, data), _title(nb, data)
        new_title = str(title or "").strip()
        if new == old and (not new_title or new_title == old_title):
            return ok("The note already says exactly that — nothing changed. Tell the user.")
        from firebase_admin import firestore
        patch = {text_field: new, "updated_at": firestore.SERVER_TIMESTAMP}
        if title_field and new_title:
            patch[title_field] = clip(new_title, 200)
        ref.update(patch)
        diff = text_diff(old, new)
        extra = {"title_diff": text_diff(old_title, new_title)} if title_field and new_title and new_title != old_title else {}
        return ok(f"Note updated (+{diff['added']} / -{diff['removed']} words). A card shows the change in green/red — "
                  "don't repeat the whole note; say in a line what you changed.",
                  _card("edit", nb, note_id, new_title or old_title or new.replace("\n", " "), diff, **extra))
    except NoteError as e:
        return fail(str(e))
    except Exception as e:
        print(f"[NOTES] edit failed for userid={userid!r}: {type(e).__name__}: {e}")
        return fail(f"Couldn't edit the note ({type(e).__name__}). Tell the user it didn't work.")


def delete_note(userid: str, note_id: str, notebook: str = "study") -> dict:
    """
    Delete ONE saved note for good. The user sees the note (in red) and must approve first. Get note_id from
    get_study_notes or get_user_notes first. One call per note.

    Args:
        note_id: the note's id from get_study_notes / get_user_notes
        notebook: "study" (study notebook, default) or "memory" (facts saved about the user)
    """
    try:
        nb = _notebook(notebook)
        ref, data = _load(userid, nb, note_id)
        old, title = _text(nb, data), _title(nb, data)
        ref.delete()
        return ok("Note deleted. A card shows what was removed — don't repeat it; confirm in a line.",
                  _card("delete", nb, note_id, title or old.replace("\n", " "), text_diff(old, "")))
    except NoteError as e:
        return fail(str(e))
    except Exception as e:
        print(f"[NOTES] delete failed for userid={userid!r}: {type(e).__name__}: {e}")
        return fail(f"Couldn't delete the note ({type(e).__name__}). Tell the user it didn't work.")


def copy_note_to_doc(userid: str, note_id: str, notebook: str = "study", title: str = "") -> dict:
    """
    Copy a saved note into a NEW editable document (open / edit / share / download as Word or PDF). The note
    itself is left as it is.

    Args:
        note_id: the note's id from get_study_notes / get_user_notes
        notebook: "study" (study notebook, default) or "memory" (facts saved about the user)
        title: optional document title (defaults to the note's title)
    """
    try:
        nb = _notebook(notebook)
        _, data = _load(userid, nb, note_id)
        text, note_title = _text(nb, data), _title(nb, data)
        if not text.strip():
            return fail("That note is empty, so there is nothing to copy.")
        doc_title = clip(str(title or "").strip() or note_title or text.strip().split("\n")[0], 120) or "Note"
        import collab_docs
        view = collab_docs.create_record(userid, doc_title, text)
        card = collab_docs._card(view)
        return ok(f"Copied the note into a new document \"{view['title']}\" (id {view['doc_id']}). A card with "
                  "Open / Share / Download is shown; the original note is unchanged. Don't paste the text again.",
                  card, doc_id=view["doc_id"])
    except NoteError as e:
        return fail(str(e))
    except Exception as e:
        print(f"[NOTES] copy failed for userid={userid!r}: {type(e).__name__}: {e}")
        return fail(f"Couldn't copy the note into a document ({type(e).__name__}). Tell the user it didn't work.")
