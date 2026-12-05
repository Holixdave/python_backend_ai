"""Offline test: a looking tool (design_check) shows each picture live — on the Thought step AND on the tool's
chip — then the final pictures. Scripted fake model, no network.   python -m unittest test_step_views -v"""
import json, os, sys, tempfile, time, types, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_TMP = tempfile.mkdtemp(prefix="stepviews-")
os.environ.setdefault("WORKSPACE_ROOT", os.path.join(_TMP, "ws"))
os.environ.setdefault("WORKSPACE_PERSIST", "0")
if "gpt2_functions" not in sys.modules:
    _stub = types.ModuleType("gpt2_functions")
    _stub._upload_bytes_to_supabase = lambda *a, **k: "https://fake/x"
    sys.modules["gpt2_functions"] = _stub

import gpt2_native as n
import step_events

U = "views-user"
PAGES = [("page 1", "https://srv/step-image/p1", True), ("page 2", "https://srv/step-image/p2", False)]


def fake_design_check(name, args, ctx):
    """Behaves like the real one: reports each page while looking, then returns the summary."""
    for i, (label, url, ok) in enumerate(PAGES, 1):
        step_events.view(label, url, None, i, len(PAGES))
        time.sleep(0.01)
        step_events.view(label, url, ok, i, len(PAGES))
    return True, json.dumps({"success": True, "status": "needs_fixes", "issues": ["page 2: text cut off"],
                             "_viewed_images": [{"label": l, "url": u, "ok": ok} for l, u, ok in PAGES]})


def stream_script(rounds):
    def stream(providers, messages, tools, **kw):
        r = rounds.pop(0) if rounds else {"text": "done"}
        if r.get("text"):
            yield ("text", r["text"])
        yield ("done", {"provider": "fake", "tool_calls": r.get("calls", [])})
    return stream


class StepViews(unittest.TestCase):
    def run_turn(self, execute):
        rounds = [{"calls": [{"id": "c1", "name": "design_check", "arguments": json.dumps({"path": "outputs/site.html"})}]},
                  {"text": "Checked it."}]
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "check my page"}]
        return list(n.run_native_turn(msgs, [{"name": "fake", "enabled": True}], {"userid": U, "prompt": "check"},
                                      tools=[{"function": {"name": "design_check"}}], execute=execute,
                                      describe_call=lambda t, a: {"text": t}, stream=stream_script(rounds),
                                      max_rounds=4, state={}))

    def test_pictures_stream_live_then_final(self):
        events = self.run_turn(fake_design_check)
        vision = [e for e in events if e["type"] == "status" and e.get("kind") == "vision"]
        progress = [e for e in vision if e.get("progress")]
        self.assertEqual([e["text"] for e in progress],
                         ["Looking at page 1 of 2", "Looked at page 1 of 2", "Looking at page 2 of 2", "Looked at page 2 of 2"])
        self.assertEqual([len(e["images"]) for e in progress], [1, 1, 2, 2])          # page 2 joins page 1
        self.assertEqual(vision[-1]["text"], "Checked site.html — found problems to fix")
        self.assertEqual([i["ok"] for i in vision[-1]["images"]], [True, False])

        chip_live = [e for e in events if e["type"] == "tool_progress"]
        self.assertEqual(len(chip_live), 4)
        self.assertEqual(chip_live[-1]["images"][1], {"url": "https://srv/step-image/p2", "label": "page 2", "ok": False})

        result = next(e for e in events if e["type"] == "tool_result")
        self.assertEqual([i["url"] for i in result["images"]], [u for _, u, _ in PAGES])
        self.assertNotIn("_viewed_images", result["summary"])                          # pictures never reach the model
        chip = next(b for b in [e for e in events if e["type"] == "final"][-1]["blocks"] if b["type"] == "tool")
        self.assertEqual(len(chip["images"]), 2)

        order = [e["type"] for e in events]
        self.assertLess(order.index("tool_progress"), order.index("tool_result"))    # live, not after the fact

    def test_tool_crash_does_not_hang(self):
        def boom(name, args, ctx):
            step_events.view("page 1", "https://srv/step-image/x", None, 1, 1)
            raise RuntimeError("renderer died")
        events = self.run_turn(boom)
        result = next(e for e in events if e["type"] == "tool_result")
        self.assertFalse(result["ok"])

    def test_view_without_reporter_is_a_no_op(self):
        step_events.view("page 1", "https://srv/x")          # no reporter set: must not raise


if __name__ == "__main__":
    unittest.main()
