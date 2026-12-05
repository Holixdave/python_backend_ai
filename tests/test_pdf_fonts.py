"""pf.new_fpdf registers fonts on the SAME object that draws, including FPDF subclasses (the bug that made the AI
loop on "Undefined font: poppinsB"). fpdf2 is faked with its real font-key rule: family.lower() + style.
python -m unittest test_pdf_fonts -v"""
import os, sys, types, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fonts"))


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


if __name__ == "__main__":
    unittest.main()
