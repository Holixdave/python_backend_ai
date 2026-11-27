"""Offline tests for transcribe_audio_file. Run:  python -m unittest tests.test_audio_tool -v"""
import os, sys, tempfile, unittest
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import audio_tool as at
import voice_router as vr
import gpt2_workspace as ws


def patch(tc, obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    tc.addCleanup(lambda: setattr(obj, name, old))


class AudioTool(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        patch(self, ws, "_safe_path", lambda uid, rel="": os.path.realpath(os.path.join(self.root, rel.lstrip("/"))) if not ".." in rel else (_ for _ in ()).throw(ValueError("outside the workspace")))
        patch(self, ws, "_rate_ok", lambda *a, **k: True)
        os.makedirs(os.path.join(self.root, "uploads"))

    def _file(self, name, size=5000):
        p = os.path.join(self.root, "uploads", name)
        with open(p, "wb") as f:
            f.write(b"x" * size)
        return f"uploads/{name}"

    def test_happy_path_opus(self):
        rel = self._file("PTT-1.opus")
        seen = {}
        def fake(data, filename, mime, language, prompt):
            seen.update(filename=filename, mime=mime, language=language, prompt=prompt)
            return "how far, i dey come", "en", "groq/whisper-large-v3"
        patch(self, vr, "speech_to_text", fake)
        r = at.transcribe_audio_file("u", rel)
        self.assertTrue(r["success"]); self.assertFalse(r["empty"])
        self.assertIn("i dey come", r["text"].lower())
        self.assertEqual(seen["mime"], "audio/ogg"); self.assertEqual(seen["language"], "auto"); self.assertEqual(seen["prompt"], "")

    def test_hallucination_is_empty(self):
        rel = self._file("a.opus")
        patch(self, vr, "speech_to_text", lambda *a: ("Thank you.", "en", "groq/x"))
        r = at.transcribe_audio_file("u", rel)
        self.assertTrue(r["success"]); self.assertTrue(r["empty"])

    def test_bad_inputs_never_raise(self):
        self.assertFalse(at.transcribe_audio_file("u", "")["success"])
        self.assertFalse(at.transcribe_audio_file("u", "uploads/missing.opus")["success"])
        self.assertFalse(at.transcribe_audio_file("u", self._file("doc.pdf"))["success"])
        self.assertFalse(at.transcribe_audio_file("u", self._file("tiny.opus", 10))["success"])
        self.assertFalse(at.transcribe_audio_file("u", "../etc/passwd")["success"])

    def test_too_big(self):
        patch(self, at, "MAX_AUDIO_BYTES", 1000)
        self.assertFalse(at.transcribe_audio_file("u", self._file("big.mp3", 5000))["success"])

    def test_provider_failure_is_a_clean_error(self):
        rel = self._file("a.opus")
        def boom(*a):
            raise vr.ProviderFailed("no GROQ_API_KEY")
        patch(self, vr, "speech_to_text", boom)
        r = at.transcribe_audio_file("u", rel)
        self.assertFalse(r["success"]); self.assertNotIn("GROQ", r["error"])


class FakeResp:
    def __init__(self, status=200, body=b"x" * 5000, headers=None):
        self.status_code, self._b, self.headers = status, body, headers or {}
    def iter_content(self, n):
        for i in range(0, len(self._b), n):
            yield self._b[i:i + n]
    def close(self):
        pass


class AudioUrl(unittest.TestCase):
    def setUp(self):
        patch(self, ws, "_rate_ok", lambda *a, **k: True)
        patch(self, at, "_resolve", lambda host: ["93.184.216.34"])
        patch(self, vr, "speech_to_text", lambda data, fn, mime, lang, prompt: ("hello from a link", "en", "groq/x"))

    def test_url_ok(self):
        calls = []
        patch(self, at.requests, "get", lambda u, **k: calls.append(u) or FakeResp())
        r = at.transcribe_audio_file("u", url="https://example.com/v/note.opus")
        self.assertTrue(r["success"]); self.assertIn("hello", r["text"].lower())
        self.assertEqual(calls, ["https://example.com/v/note.opus"])

    def test_url_in_path_param_is_accepted(self):
        patch(self, at.requests, "get", lambda u, **k: FakeResp())
        self.assertTrue(at.transcribe_audio_file("u", path="https://example.com/a.mp3")["success"])

    def test_extension_from_content_type(self):
        patch(self, at.requests, "get", lambda u, **k: FakeResp(headers={"Content-Type": "audio/ogg; codecs=opus"}))
        self.assertTrue(at.transcribe_audio_file("u", url="https://example.com/download?id=5")["success"])

    def test_private_and_bad_urls_refused(self):
        patch(self, at, "_resolve", lambda host: ["169.254.169.254"])
        self.assertFalse(at.transcribe_audio_file("u", url="http://metadata.internal/a.mp3")["success"])
        patch(self, at, "_resolve", lambda host: ["127.0.0.1"])
        self.assertFalse(at.transcribe_audio_file("u", url="http://localhost/a.mp3")["success"])
        self.assertFalse(at.transcribe_audio_file("u", url="file:///etc/passwd")["success"])
        self.assertFalse(at.transcribe_audio_file("u", url="ftp://example.com/a.mp3")["success"])

    def test_redirect_to_private_is_refused(self):
        ips = {"example.com": ["93.184.216.34"], "inner.local": ["10.0.0.5"]}
        patch(self, at, "_resolve", lambda host: ips[host])
        patch(self, at.requests, "get", lambda u, **k: FakeResp(302, headers={"Location": "http://inner.local/x.mp3"}))
        r = at.transcribe_audio_file("u", url="https://example.com/a.mp3")
        self.assertFalse(r["success"]); self.assertIn("private", r["error"])

    def test_too_big_and_http_error(self):
        patch(self, at, "MAX_AUDIO_BYTES", 1000)
        patch(self, at.requests, "get", lambda u, **k: FakeResp(body=b"x" * 5000))
        self.assertFalse(at.transcribe_audio_file("u", url="https://example.com/a.mp3")["success"])
        patch(self, at.requests, "get", lambda u, **k: FakeResp(404))
        self.assertFalse(at.transcribe_audio_file("u", url="https://example.com/a.mp3")["success"])

    def test_network_error_is_clean(self):
        def boom(*a, **k):
            raise at.requests.ConnectionError("x")
        patch(self, at.requests, "get", boom)
        self.assertFalse(at.transcribe_audio_file("u", url="https://example.com/a.mp3")["success"])

    def test_needs_path_or_url(self):
        self.assertFalse(at.transcribe_audio_file("u")["success"])


if __name__ == "__main__":
    unittest.main()
