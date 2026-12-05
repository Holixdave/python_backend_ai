"""view_image: approval rules and the private-address block. No network: DNS and the vision call are faked.
python -m unittest test_view_image -v"""
import os, socket, sys, types, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

calls = []
if "gpt2_functions" not in sys.modules:
    sys.modules["gpt2_functions"] = types.ModuleType("gpt2_functions")
sys.modules["gpt2_functions"].analyze_image = lambda prompt, urls, history=None: (
    calls.append((prompt, urls)) or {"success": True, "answer": "a red poster"})

import gpt2_approvals as ap
import image_view as iv

GEN = "https://image.pollinations.ai/prompt/red%20poster?seed=4"
OTHER = "https://example.org/cat.png"


def fake_dns(ip):
    return lambda host, port, *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]


class ViewImage(unittest.TestCase):
    def setUp(self):
        calls.clear()
        self._dns = socket.getaddrinfo
        socket.getaddrinfo = fake_dns("93.184.216.34")
        self._links = ap.supported_links_for
        ap.supported_links_for = lambda uid: []

    def tearDown(self):
        socket.getaddrinfo = self._dns
        ap.supported_links_for = self._links

    def test_image_made_this_turn_needs_no_approval(self):
        ctx = {"userid": "u", "prompt": "make a poster", "image_results": [{"image": GEN, "thumbnail": GEN}]}
        self.assertIsNone(ap.needs_approval("view_image", {"url": GEN}, ctx))

    def test_other_link_asks_first(self):
        spec = ap.needs_approval("view_image", {"url": OTHER}, {"userid": "u", "prompt": "look at a cat"})
        self.assertEqual((spec["kind"], spec["target"]), ("fetch", OTHER))

    def test_link_the_user_typed_needs_no_approval(self):
        self.assertIsNone(ap.needs_approval("view_image", {"url": OTHER}, {"userid": "u", "prompt": f"what is in {OTHER}"}))

    def test_views_and_passes_question(self):
        r = iv.view_image(GEN, "is the text readable?")
        self.assertTrue(r["success"])
        self.assertEqual(calls, [("is the text readable?", [GEN])])

    def test_private_addresses_refused_before_fetching(self):
        for ip in ("127.0.0.1", "10.0.0.5", "169.254.169.254", "192.168.1.1"):
            socket.getaddrinfo = fake_dns(ip)
            r = iv.view_image("http://internal.example/x.png")
            self.assertFalse(r["success"], ip)
            self.assertIn("private or local", r["error"])
        self.assertEqual(calls, [])

    def test_bad_links(self):
        self.assertIn("http(s)", iv.view_image("file:///etc/passwd")["error"])
        self.assertIn("http(s)", iv.view_image("")["error"])


if __name__ == "__main__":
    unittest.main()
