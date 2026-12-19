"""pf.new_fpdf registers fonts on the SAME object that draws, including FPDF subclasses (the bug that made the AI
loop on "Undefined font: poppinsB"). fpdf2 is faked with its real font-key rule: family.lower() + style.
python -m unittest test_pdf_fonts -v"""
import os, sys, types, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fonts"))
sys.path.insert(0, os.path.join(HERE, "..", "fonts"))     # this file lives in tests/, the fonts folder is one level up


class FakeFPDF:
    """fpdf2's rule: add_font/set_font key = family.lower() + style.upper(); fonts live on the object."""
    def __init__(self, **kw):
        self.fonts, self.kw = {}, kw

    def add_font(self, family, style="", fname=None):
        assert fname and os.path.isfile(fname), fname
        self.fonts[family.lower() + style.upper()] = fname

    def set_font(self, family, style="", size=0):
        key = family.lower() + style.upper()
        if key not in self.fonts:
            raise Exception(f"Undefined font: {key}")


sys.modules["fpdf"] = types.SimpleNamespace(FPDF=FakeFPDF)
import pdf_fonts as pf


class NewFpdf(unittest.TestCase):
    def test_plain(self):
        pdf = pf.new_fpdf("Lora", "Poppins", format="A4")
        pdf.set_font("Poppins", "B", 28)
        pdf.set_font("Lora", "I", 9)
        self.assertEqual(pdf.kw, {"format": "A4"})

    def test_subclass_gets_the_fonts(self):
        class StudyGuidePDF(FakeFPDF):
            def header(self):
                self.set_font("Lora", "I", 9)
        pdf = pf.new_fpdf("Lora", "Poppins", cls=StudyGuidePDF)
        self.assertIsInstance(pdf, StudyGuidePDF)
        pdf.header()
        pdf.set_font("Poppins", "B", 14)

    def test_the_bug_it_replaces(self):
        first = FakeFPDF()
        pf.add_to_fpdf(first, "Poppins")
        second = FakeFPDF()                                   # pdf = StudyGuidePDF() after registering on FPDF()
        with self.assertRaisesRegex(Exception, "Undefined font: poppinsB"):
            second.set_font("Poppins", "B", 28)


class Emoji(unittest.TestCase):
    """The colour emoji font: the clusters stay whole (skin tone / flag / keycap / ZWJ) and really render in colour."""
    RIDDLES = {"🎣🚣🏽🌊🕴️😨": 5, "🇮🇱👑👷‍♂️🧱🛕": 5, "🧔🏻‍♂️👩🏻‍🦱👩🏻🤕4️⃣⚰️🚶🏻‍♂️": 7, "👩🏻🤰🏻🌟🐑👼🏼🤴🏼": 6}

    def test_clusters_stay_whole(self):
        for text, expected in self.RIDDLES.items():
            runs = pf.split_emoji(text)
            self.assertEqual(sum(1 for is_e, _ in runs if is_e), expected, text)
            self.assertFalse([r for is_e, r in runs if not is_e], text)

    def test_text_and_emoji_are_split(self):
        self.assertEqual(pf.split_emoji("Peter 🎣 4️⃣ ♂ ☀️"),
                         [(False, "Peter "), (True, "🎣"), (False, " "), (True, "4️⃣"), (False, " ♂ "), (True, "☀️")])

    def test_reportlab_refuses_the_bitmap_font(self):
        with self.assertRaisesRegex(ValueError, "emoji_image"):
            pf.register("NotoColorEmoji")

    def test_renders_in_colour_not_boxes(self):
        try:
            pf.emoji_path()
            from PIL import Image  # noqa: F401
        except (FileNotFoundError, ImportError) as e:
            self.skipTest(str(e))
        pic = pf.emoji_image("🎣🚣🏽🌊", height=120)
        self.assertEqual(pic.height, 120)
        colours = {p for p in pic.convert("RGBA").getdata() if p[3] > 0}
        self.assertGreater(len(colours), 200)                     # an empty box is a handful of grey/black pixels


if __name__ == "__main__":
    unittest.main()
