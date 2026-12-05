"""design_check on a real video: ffmpeg pulls stills across it, each is reviewed and reported live.
The vision reviewer is faked (no network).   python -m unittest test_video_check -v"""
import os, shutil, subprocess, sys, tempfile, types, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_TMP = tempfile.mkdtemp(prefix="videocheck-")
os.environ.setdefault("WORKSPACE_ROOT", os.path.join(_TMP, "ws"))
os.environ.setdefault("WORKSPACE_PERSIST", "0")
if "gpt2_functions" not in sys.modules:
    _stub = types.ModuleType("gpt2_functions")
    _stub._upload_bytes_to_supabase = lambda *a, **k: "https://fake/x"
    sys.modules["gpt2_functions"] = _stub

import gpt2_design_check as dc
import gpt2_workspace as w
import step_events

U = "video-user"
FFMPEG = shutil.which("ffmpeg")


@unittest.skipUnless(FFMPEG, "ffmpeg not installed")
class VideoCheck(unittest.TestCase):
    def setUp(self):
        self.full = w._safe_path(U, "outputs/clip.mp4")
        os.makedirs(os.path.dirname(self.full), exist_ok=True)
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=8:size=640x360:rate=24",
                        "-pix_fmt", "yuv420p", self.full], check=True, timeout=60)
        self.looked = []
        self.orig = dc._look, dc._store_view
        dc._look = lambda kind, brief, label, data_url, why=None: (
            self.looked.append((kind, label, data_url[:22])) or {"ok": label != "frame 3 · 0:03", "issues": []})
        dc._store_view = lambda data: f"https://srv/step-image/{len(data)}"

    def tearDown(self):
        dc._look, dc._store_view = self.orig

    def test_frames_reviewed_and_reported_live(self):
        live = []
        token = step_events.set_reporter(live.append)
        try:
            res = dc.design_check(U, "outputs/clip.mp4", brief="intro clip")
        finally:
            step_events.reset_reporter(token)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["kind"], "video")
        self.assertEqual(res["pages_total"], 6)
        self.assertEqual([l for _, l, _ in self.looked],
                         ["frame 1 · 0:01", "frame 2 · 0:02", "frame 3 · 0:03", "frame 4 · 0:05", "frame 5 · 0:06",
                          "frame 6 · 0:07"])
        self.assertTrue(all(k == "video" and u.startswith("data:image/") for k, _, u in self.looked))
        self.assertEqual(len(live), 12)                               # each frame: "looking", then judged
        self.assertEqual([v["ok"] for v in live[:6]], [None, True, None, True, None, False])
        self.assertIn("still frames", res["not_tested"][0])
        self.assertEqual(len(res["_viewed_images"]), 6)

    def test_short_clip_gets_fewer_frames(self):
        short = w._safe_path(U, "outputs/short.mp4")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=24",
                        "-pix_fmt", "yuv420p", short], check=True, timeout=60)
        res = dc.design_check(U, "outputs/short.mp4")
        self.assertEqual(res["pages_total"], 3)

    def test_not_a_video(self):
        bad = w._safe_path(U, "outputs/fake.mp4")
        with open(bad, "wb") as f:
            f.write(b"this is not a video")
        res = dc.design_check(U, "outputs/fake.mp4")
        self.assertFalse(res["success"])
        self.assertIn("couldn't read the video", res["error"])

    def test_unsupported_still_says_what_works(self):
        txt = w._safe_path(U, "outputs/notes.txt")
        with open(txt, "w") as f:
            f.write("hi")
        self.assertIn("videos", dc.design_check(U, "outputs/notes.txt")["error"])


if __name__ == "__main__":
    unittest.main()
