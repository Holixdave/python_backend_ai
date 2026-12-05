# notes_tools.py — edit_note, delete_note, copy_note_to_doc
# ─────────────────────────────────────────────────────────────────────────────
# Before this, the AI could only ADD notes (save_study_note / save_user_note), so "fix my note" made a duplicate.
#
# Notebooks (both live under users/{uid}/...):
#     "study"   -> study_notes/{id}  {content, title, timestamp}     (the JAMB study notebook)
#     "memory"  -> ai_notes/{id}     {note, created_at}              (facts the AI remembers about the user)
# get_study_notes / get_user_notes now return each note's `id`, which is what these tools take.
#
# Diff: the SAME git-style text the workspace edit tools use (gpt2_filediff), so the app paints it with the
#   component it already has:  "@@ line N @@" header, "- " removed line (red), "+ " added line (green),
#   "  " unchanged context. No separate card.
#
# Approval: edit_note and delete_note ALWAYS ask the user first. gpt2_approvals.needs_approval() calls
#   approval_spec() below, which reads the note and puts that +/- `diff` on the approval request, so the user
#   sees exactly what will change before tapping Allow. They fail CLOSED: with no way to ask (old
#   /ai-query-stream path) the change is not made. copy_note_to_doc only creates a new doc, so it doesn't ask.
#
# After the change, the tool result carries `path` + `diff`, and gpt2_native.tool_output_preview() puts them in
#   the tool step's output, exactly like workspace_edit. See CARDS_CONTRACT.md §8.
# ─────────────────────────────────────────────────────────────────────────────
import hashlib
from typing import Optional

from card_tools import clip, fail, ok
from gpt2_filediff import file_diff

NOTEBOOKS = {
    # name: (collection, text field, title field or None, timestamp field)
    "study": ("study_notes", "content", "title", "timestamp"),
    "memory": ("ai_notes", "note", None, "created_at"),
}
_NOTEBOOK_ALIASES = {"study_notes": "study", "notebook": "study", "jamb": "study", "user": "memory",
                     "user_notes": "memory", "ai_notes": "memory", "about_me": "memory"}
MAX_NOTE_CHARS = 20_000
MAX_DIFF_LINES = 80         # longer diffs end with "  … N more lines"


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


# ── the +/- diff ─────────────────────────────────────────────────────────────
def note_diff(old: str, new: str, old_title: str = "", new_title: str = "") -> dict:
    """Git-style diff text, same format as workspace_edit:  "- " line removed (red), "+ " line added (green),
    "  " unchanged, "@@ line N @@" where a change starts. A title change comes first under "@@ title @@"."""
    lines, added, removed = [], 0, 0
    if new_title and new_title != old_title:
        lines.append("@@ title @@")
        if old_title:
            lines.append("- " + old_title)
            removed += 1
        lines.append("+ " + new_title)
        added += 1
    if old != new:
        a, r, text = file_diff(old or "", new or "", max_lines=MAX_DIFF_LINES)
        added, removed = added + a, removed + r
        if text:
            lines.append(text)
    return {"text": "\n".join(lines), "added": added, "removed": removed}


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
                "notebook": nb, "noteId": a.get("note_id"), "diff": note_diff(old, "")["text"],
                "key": f"note_delete:{nb}:{a.get('note_id')}:{_fingerprint(old)}", "failClosed": True}
    new = str(a.get("content") or "")
    new_title = str(a.get("title") or "")
    if not new.strip() or (new == old and (not new_title or new_title == title)):
        return None
    d = note_diff(old, new, title, new_title if NOTEBOOKS[nb][2] else "")
    return {"kind": "note_edit", "tool": tool, "title": "OOOR wants to edit a note",
            "target": f"{label}  ({where})", "why": f"+{d['added']} line(s), -{d['removed']} line(s).",
            "risk": "normal", "notebook": nb, "noteId": a.get("note_id"), "diff": d["text"],
            "key": f"note_edit:{nb}:{a.get('note_id')}:{_fingerprint(old, new, new_title)}", "failClosed": True}


# ── tools ────────────────────────────────────────────────────────────────────
def _changed(summary: str, nb: str, note_id: str, label: str, d: dict) -> dict:
    """Result the tool step shows like a workspace edit: `path` line, then the +/- `diff` (no card)."""
    where = "Study notes" if nb == "study" else "Memories"
    return ok(summary, path=f"{where} / {clip(label.replace(chr(10), ' '), 60) or 'note'}", diff=d["text"],
              added=d["added"], removed=d["removed"], notebook=nb, note_id=note_id)


def read_note(userid: str, note_id: str, notebook: str = "study") -> dict:
    """
    Open ONE saved note in full. get_study_notes only lists ids, titles and sizes, so call this for the notes
    you actually need. Read a note before editing it (edit_note needs the complete new text).

    Args:
        note_id: the note's id from get_study_notes / get_user_notes
        notebook: "study" (study notebook, default) or "memory" (facts saved about the user)
    """
    try:
        nb = _notebook(notebook)
        _, data = _load(userid, nb, note_id)
        text = _text(nb, data)
        out = {"success": True, "id": note_id, "notebook": nb, "title": _title(nb, data) or None,
               "chars": len(text), "content": text}
        ts = data.get("updated_at") or data.get(NOTEBOOKS[nb][3])
        if hasattr(ts, "isoformat"):
            out["saved"] = ts.isoformat()[:16].replace("T", " ")
        return out
    except NoteError as e:
        return fail(str(e))
    except Exception as e:
        print(f"[NOTES] read failed for userid={userid!r}: {type(e).__name__}: {e}")
        return fail(f"Couldn't open the note ({type(e).__name__}). Tell the user it didn't work.")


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
        d = note_diff(old, new, old_title, new_title if title_field else "")
        return _changed(f"Note updated (+{d['added']} / -{d['removed']} lines). The user already sees the change as "
                        "+/- lines — don't repeat the whole note; say in a line what you changed.",
                        nb, note_id, new_title or old_title or new, d)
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
        return _changed("Note deleted. The user already sees what was removed as - lines — don't repeat it; "
                        "confirm in a line.", nb, note_id, title or old, note_diff(old, ""))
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
