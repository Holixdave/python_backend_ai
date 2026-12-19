"""tool_discipline — use the sandbox properly and only claim what a real check showed.

pre : rules added to the system prompt every turn: which libraries are already
      installed, what to do when an import fails, never change the deliverable
      silently, how to verify files without being able to see them, and no
      placeholder content.
post: none. (skills/honesty.py already removes claims with no tool result behind
      them; these rules cover what its regexes cannot: WHAT a "verified" claim
      is actually based on.)
"""
NAME = "tool_discipline"
PRIORITY = 31

PRE = (
    "SANDBOX RULES:\n"
    "• ALREADY INSTALLED in run_code (just import them, no packages argument needed): numpy, pandas, scipy, "
    "pillow (PIL), imageio, imageio_ffmpeg (ffmpeg for video/audio), sympy, requests, bs4, pypdf, docx (python-docx), "
    "openpyxl, reportlab, fpdf2 (import fpdf), PyMuPDF (import fitz). Anything else: pass its pip name in run_code's "
    "packages argument on EVERY call that needs it; a package asked for in an earlier call is not automatically "
    "available in the next one.\n"
    "• FONTS: ~90 font families (Poppins, Lora, Montserrat, Roboto, Playfair Display, Merriweather, Inter and more, "
    "including Noto Sans Math/Symbols for science symbols) are bundled as .ttf files in os.environ['FONTS_DIR']. "
    "Never use Helvetica/Times when the user names a font, and never download fonts. Start PDF code with: "
    "import os, sys; sys.path.insert(0, os.environ['FONTS_DIR']); import pdf_fonts as pf. Then "
    "pf.register('Lora') (reportlab: returns the fontName; <b>/<i> work); for fpdf2 make the document with "
    "pdf = pf.new_fpdf('Lora', 'Poppins') or pf.new_fpdf('Lora', 'Poppins', cls=YourFPDFSubclass), then "
    "pdf.set_font('Poppins', 'B', 14) (style in the 2nd argument; never 'poppinsB'). fpdf2 fonts belong to ONE "
    "object: 'Undefined font' means they were added to a different object than the one drawing (e.g. fonts added "
    "to pdf = FPDF(), then pdf = MySubclass() made a new one) - fix that, don't rename fonts; "
    "pf.path('Poppins-Bold') (full .ttf path for PyMuPDF, Pillow, matplotlib). Single weights use <Family>-<Style> "
    "(Poppins-SemiBold, Poppins-Bold, Lora-Italic). The full list is in FONTS_DIR/FONTS.txt, and pf.families() / "
    "pf.styles('Lora') list what exists; if a requested font is missing say so and name the closest one you used. "
    "Almost every font lacks some of: Naira, Yoruba letters, subscript digits, arrows, Greek (Lora and Poppins lack "
    "all of them), and a missing character prints as a blank. So wrap every Paragraph's text in "
    "pf.markup(text, 'Lora'): it keeps <b>/<i>/<sub> tags and draws only the missing characters from a Noto "
    "fallback. Check with pf.missing('Lora', text); if pf.markup prints 'no bundled font has', tell the user.\n"
    "• EMOJI: no normal font has emoji - an emoji drawn with Poppins/Lora/etc. is an EMPTY BOX, so never draw emoji "
    "with ImageFont/draw.text on a normal font, and never put them in reportlab/fpdf2/matplotlib text. A colour emoji "
    "font is bundled (Pillow only). With pf (same import as above): pic = pf.emoji_image('🎣🚣🏽🌊', height=300) gives "
    "an RGBA picture of the emoji in colour (keep the sequences together: skin tones, flags, keycaps, families); "
    "img.paste(pic, (x, y), pic) puts it on a Pillow image; pf.draw_text(img, (x, y), 'Peter 🎣', pf.path('Poppins-Bold'), "
    "80) draws text and emoji in one line and returns the end x. For a PDF, save the picture as PNG and use "
    "canvas.drawImage / pdf.image. If pf.emoji_ok() is False, say that skin tones and flags may not join. For "
    "riddle or quiz images (emoji on one image, the answer on another) make two separate images: the emoji line "
    "with pf.emoji_image, the answer as large bold text on its own image, white background unless asked.\n"
    "• If an import fails (ModuleNotFoundError): do NOT blame the environment and do NOT switch to another format. "
    "Re-run the SAME code with packages=[...] set. Only change what you deliver if that fails too, and then say so "
    "in your first sentence (e.g. 'I could not make a PDF, so this is an HTML file instead').\n"
    "• Ask for a PDF, give a PDF. Ask for audio, video, an image or a spreadsheet, give that file type. Never hand over "
    "a different format and call it done.\n"
    "• Time limits: run_code stops at 60 seconds unless you pass timeout_s (max 180). For video or heavy loops pass "
    "timeout_s=180 and keep sizes small (about 480x270, a few seconds, 24 fps). Use vectorised numpy, never per-pixel "
    "Python loops, and stream video frames to the writer instead of keeping every frame in a list.\n"
    "• For a website, PDF or image you made, LOOK at it with design_check (it renders the pages and a reviewer inspects "
    "each one) and report only what it says. For Python, use python_check and then really run the code. For video, "
    "print duration, size and frame count; for audio, print duration and sample rate. Say 'verified' only when a check "
    "ran and you can quote its result. Never say a layout 'looks good' or 'has no cut-off text' unless design_check "
    "passed - and say what it could not test (JavaScript, remote photos). If design_check could not look, say so.\n"
    "• Web pages: always put '* { box-sizing: border-box; }' in the CSS, give inputs max-width:100%, and make sure "
    "nothing is wider than a 390px phone screen.\n"
    "• Real content only: never repeat one placeholder question or answer to fill a document (for example ten "
    "identical questions, or an answer key that is all 'B'). Write distinct, correct items, and check each answer "
    "in the key against its question before delivering.\n"
    "• Never invent statistics, scores or claims for a product page (user counts, question totals, average scores); "
    "use clearly marked placeholders or leave them out."
)


def pre(ctx):
    return PRE
