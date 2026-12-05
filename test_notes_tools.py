"""Offline tests for notes_tools (edit_note / delete_note / copy_note_to_doc), the red/green diff, and the
approval gate around them. No Firebase: a tiny in-memory Firestore.
Run:  python -m unittest tests.test_notes_tools -v"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:                                    # edit_note reads firestore.SERVER_TIMESTAMP; stub it where Firebase isn't installed
    import firebase_admin.firestore     # noqa: F401
except ImportError:
    import types
    _fa, _fs = types.ModuleType("firebase_admin"), types.ModuleType("firebase_admin.firestore")
    _fs.SERVER_TIMESTAMP = "SERVER_TIMESTAMP"
    _fa.firestore = _fs
    sys.modules.update({"firebase_admin": _fa, "firebase_admin.firestore": _fs})

import gpt2_approvals as ap
import notes_tools as nt
import collab_docs as cd


class _Snap:
    def __init__(self, ref, data):
        self.id, self._data, self.exists = ref.id, data, data is not None

    def to_dict(self):
        return dict(self._data) if self._data is not None else None


class _Ref:
    def __init__(self, store, path):
        self.store, self.path, self.id = store, path, path.rsplit("/", 1)[-1]

    def get(self):
        return _Snap(self, self.store.get(self.path))

    def set(self, data):
        self.store[self.path] = dict(data)

    def update(self, patch):
        self.store[self.path].update(patch)

    def delete(self):
        self.store.pop(self.path, None)

    def collection(self, name):
        return _Col(self.store, f"{self.path}/{name}")


class _Col:
    def __init__(self, store, path):
        self.store, self.path = store, path

    def document(self, doc_id=None):
        return _Ref(self.store, f"{self.path}/{doc_id or os.urandom(6).hex()}")


class _Client:
    def __init__(self):
        self.store = {}

    def collection(self, name):
        return _Col(self.store, name)


UID = "u1"
STUDY = f"users/{UID}/study_notes"
MEMORY = f"users/{UID}/ai_notes"


class Base(unittest.TestCase):
    def setUp(self):
        self.db = _Client()
        self._orig = (nt._db, cd._db)
        nt._db = cd._db = lambda: self.db
        self.db.store[f"{STUDY}/n1"] = {"content": "The capital of Nigeria is Lagos.", "title": "Geo", "timestamp": 1}
        self.db.store[f"{MEMORY}/m1"] = {"note": "User studies medicine", "created_at": 1}
        self.token = ap.set_approver(None)

    def tearDown(self):
        nt._db, cd._db = self._orig
        ap.reset_approver(self.token)


class Diff(unittest.TestCase):
    def test_git_style_lines(self):
        d = nt.note_diff("Hmmm\n24454\nWwww\n111\nkeep", "Hmmm\nQdad\nWwww\nkeep")
        self.assertEqual(d["text"].split("\n"),
                         ["@@ line 1 @@", "  Hmmm", "- 24454", "+ Qdad", "  Wwww", "- 111", "  keep"])
        self.assertEqual((d["added"], d["removed"]), (1, 2))

    def test_delete_is_all_minus(self):
        d = nt.note_diff("gone\nnow", "")
        self.assertEqual(d["text"].split("\n"), ["@@ line 1 @@", "- gone", "- now"])
        self.assertEqual((d["added"], d["removed"]), (0, 2))

    def test_title_change_comes_first(self):
        d = nt.note_diff("same", "same", "Geo", "Geography")
        self.assertEqual(d["text"], "@@ title @@\n- Geo\n+ Geography")

    def test_long_diff_is_fast_and_capped(self):
        import time
        old = "\n".join(f"line a{i}" for i in range(5000))
        new = "\n".join(f"line b{i}" if i % 2 else f"line a{i}" for i in range(5000))
        t = time.time()
        d = nt.note_diff(old, new)
        self.assertLess(time.time() - t, 3)
        self.assertLessEqual(len(d["text"].split("\n")), nt.MAX_DIFF_LINES + 1)
        self.assertTrue(d["text"].endswith("more lines"))


class Tools(Base):
    def test_edit_in_place_and_card(self):
        r = nt.edit_note(UID, "n1", "The capital of Nigeria is Abuja.", title="Geography")
        self.assertTrue(r["success"], r)
        doc = self.db.store[f"{STUDY}/n1"]
        self.assertEqual(doc["content"], "The capital of Nigeria is Abuja.")
        self.assertEqual(doc["title"], "Geography")
        self.assertEqual(len([k for k in self.db.store if k.startswith(STUDY + "/")]), 1)   # no duplicate made
        self.assertNotIn("card", r)
        self.assertEqual((r["notebook"], r["note_id"], r["path"]), ("study", "n1", "Study notes / Geography"))
        self.assertEqual(r["diff"].split("\n"), ["@@ title @@", "- Geo", "+ Geography", "@@ line 1 @@",
                                                  "- The capital of Nigeria is Lagos.",
                                                  "+ The capital of Nigeria is Abuja."])

    def test_edit_memory_note(self):
        r = nt.edit_note(UID, "m1", "User studies medicine at UNILAG", notebook="memory")
        self.assertTrue(r["success"], r)
        self.assertEqual(self.db.store[f"{MEMORY}/m1"]["note"], "User studies medicine at UNILAG")

    def test_edit_errors(self):
        self.assertFalse(nt.edit_note(UID, "nope", "x")["success"])
        self.assertFalse(nt.edit_note(UID, "n1", "   ")["success"])
        self.assertFalse(nt.edit_note(UID, "n1", "x", notebook="diary")["success"])
        self.assertFalse(nt.edit_note(UID, "../m1", "x")["success"])
        same = nt.edit_note(UID, "n1", "The capital of Nigeria is Lagos.")
        self.assertTrue(same["success"])
        self.assertNotIn("card", same)

    def test_delete(self):
        r = nt.delete_note(UID, "n1")
        self.assertTrue(r["success"], r)
        self.assertNotIn(f"{STUDY}/n1", self.db.store)
        self.assertNotIn("card", r)
        self.assertEqual(r["diff"], "@@ line 1 @@\n- The capital of Nigeria is Lagos.")
        self.assertFalse(nt.delete_note(UID, "n1")["success"])

    def test_read_note(self):
        r = nt.read_note(UID, "n1")
        self.assertTrue(r["success"], r)
        self.assertEqual((r["id"], r["title"], r["content"], r["chars"]),
                         ("n1", "Geo", "The capital of Nigeria is Lagos.", 32))
        self.assertEqual(nt.read_note(UID, "m1", notebook="memory")["content"], "User studies medicine")
        self.assertFalse(nt.read_note(UID, "nope")["success"])

    def test_read_does_not_ask(self):
        token = ap.set_approver(lambda spec: ap.DENY)
        try:
            self.assertIsNone(ap.check("read_note", {"note_id": "n1"}, {"userid": UID}))
        finally:
            ap.reset_approver(token)

    def test_copy_to_doc_leaves_note(self):
        r = nt.copy_note_to_doc(UID, "n1")
        self.assertTrue(r["success"], r)
        self.assertEqual(r["card"]["type"], "doc")
        doc = self.db.store[f"shared_docs/{r['doc_id']}"]
        self.assertEqual((doc["title"], doc["markdown"], doc["ownerUid"]), ("Geo", "The capital of Nigeria is Lagos.", UID))
        self.assertIn(f"{STUDY}/n1", self.db.store)


class Gate(Base):
    def _approver(self, decision):
        seen = []

        def ask(spec):
            seen.append(spec)
            return decision
        ap.set_approver(ask)
        return seen

    def test_edit_asks_with_diff_then_runs(self):
        seen = self._approver(ap.ALLOW)
        args = {"note_id": "n1", "content": "The capital of Nigeria is Abuja."}
        self.assertIsNone(ap.check("edit_note", args, {"userid": UID}))
        self.assertEqual(seen[0]["kind"], "note_edit")
        self.assertIn("+ The capital of Nigeria is Abuja.", seen[0]["diff"])
        self.assertIn("- The capital of Nigeria is Lagos.", seen[0]["diff"])
        self.assertEqual(seen[0]["why"], "+1 line(s), -1 line(s).")

    def test_denied_edit_is_blocked(self):
        self._approver(ap.DENY)
        ctx = {"userid": UID}
        msg = ap.check("edit_note", {"note_id": "n1", "content": "changed"}, ctx)
        self.assertIn("did not edit that note", msg)

    def test_delete_asks(self):
        seen = self._approver(ap.TIMEOUT)
        msg = ap.check("delete_note", {"note_id": "n1"}, {"userid": UID})
        self.assertEqual((seen[0]["kind"], seen[0]["risk"]), ("note_delete", "high"))
        self.assertIn("did not respond in time", msg)

    def test_no_approver_fails_closed(self):
        msg = ap.check("delete_note", {"note_id": "n1"}, {"userid": UID})
        self.assertIn("NOT DONE", msg)

    def test_a_different_edit_asks_again(self):
        seen = self._approver(ap.ALLOW)
        ctx = {"userid": UID}
        ap.check("edit_note", {"note_id": "n1", "content": "one"}, ctx)
        ap.check("edit_note", {"note_id": "n1", "content": "one"}, ctx)        # same change: approved already
        ap.check("edit_note", {"note_id": "n1", "content": "two"}, ctx)        # new change: ask again
        self.assertEqual(len(seen), 2)

    def test_tool_step_shows_the_diff(self):
        import json
        import gpt2_native
        r = nt.edit_note(UID, "n1", "The capital of Nigeria is Abuja.")
        out = gpt2_native.tool_output_preview("edit_note", True, json.dumps(r))
        self.assertEqual(out.split("\n"), ["Study notes / Geo", "@@ line 1 @@",
                                           "- The capital of Nigeria is Lagos.", "+ The capital of Nigeria is Abuja."])

    def test_copy_does_not_ask(self):
        seen = self._approver(ap.DENY)
        self.assertIsNone(ap.check("copy_note_to_doc", {"note_id": "n1"}, {"userid": UID}))
        self.assertEqual(seen, [])

    def test_policy_crash_blocks_note_change(self):
        self._approver(ap.ALLOW)

        def boom():
            raise RuntimeError("firestore down")
        nt._db = boom
        self.assertIn("NOT DONE", ap.check("edit_note", {"note_id": "n1", "content": "x"}, {"userid": UID}))


if __name__ == "__main__":
    unittest.main()
