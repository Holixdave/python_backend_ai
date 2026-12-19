"""Helper for the bundled fonts in this folder (list: FONTS.txt). Names are <Family>-<Style>.

Use it from run_code like this (the sandbox runs Python in isolated mode, so add the path first):

    import os, sys
    sys.path.insert(0, os.environ["FONTS_DIR"])
    import pdf_fonts as pf

reportlab
    body = pf.register("Lora")                    # all Lora-* files + the <b>/<i> mapping; returns "Lora"
    head = pf.register("Poppins")
    ParagraphStyle("b", fontName=body)            # <b> -> Lora-Bold, <i> -> Lora-Italic
    canvas.setFont("Poppins-SemiBold", 14)        # any single weight by its full name
    pf.register("Poppins-SemiBold")               # (registering one weight alone also works)

fpdf2  (fonts belong to ONE FPDF object: register them on the exact object you draw on)
    pdf = pf.new_fpdf("Lora", "Poppins")                    # makes the FPDF AND registers the fonts on it
    pdf = pf.new_fpdf("Lora", "Poppins", cls=MyPDF)         # same, for your own FPDF subclass (header/footer)
    pdf.set_font("Poppins", "B", 14)                        # family name + style "", "B", "I" or "BI"
    fam = pf.add_to_fpdf(pdf, "Lora")             # (or register on an object you already have)
    pf.add_to_fpdf(pdf, "Poppins-SemiBold")       # other weights: use the full name as the family, style ""
    Never write set_font("poppinsB", ...): the style goes in the 2nd argument. "Undefined font" means the fonts
    were registered on a DIFFERENT object (e.g. pdf = FPDF(), fonts added, then pdf = MyPDF() made a new one).

PyMuPDF (import fitz)
    page.insert_text((72, 72), "Hi", fontname="PoppinsBold", fontfile=pf.path("Poppins-Bold"))

Pillow / matplotlib
    ImageFont.truetype(pf.path("Lora-Bold"), 24)
    font_manager.fontManager.addfont(pf.path("Lora-Regular"))

Emoji (IMPORTANT: no normal font has emoji - an emoji drawn with one is an empty box)
    pic = pf.emoji_image("🎣🚣🏽🌊🕴️😨", height=300)   # RGBA picture of the emoji in colour
    img.paste(pic, (x, y), pic)                         # onto a Pillow image (third argument keeps transparency)
    end_x = pf.draw_text(img, (x, y), "Peter 🎣🌊", pf.path("Poppins-Bold"), 80)   # text + emoji in one line
    PDF: reportlab/fpdf2 cannot draw the emoji font; save pic as PNG and use drawImage / pdf.image.
    pf.emoji_ok() must be True for skin tones, flags, keycaps and families to join; pf.split_emoji(text) lists the runs.
    Draw the emoji and the answer text as separate pictures when they are meant to be separate.

Missing characters (IMPORTANT)
    Most fonts lack some of: Naira, Yoruba dot-below letters, subscript digits, arrows, Greek (Lora and
    Poppins lack all of them). Wrap Paragraph text:  Paragraph(pf.markup(text, "Lora"), style)  and the
    missing characters are drawn from a Noto fallback automatically. pf.missing("Lora", text) lists them.
    FONTS.txt shows what each family lacks.

Introspection:  pf.families()   pf.styles("Lora")   pf.has("Lora-Bold")   pf.path("Lora")  (= Lora-Regular)

Note: layout tables (kerning/ligatures) are stripped to keep the files small, which is invisible in
reportlab/PyMuPDF output.
"""
import os

FONTS_DIR = os.environ.get("FONTS_DIR") or os.path.dirname(os.path.abspath(__file__))

_INDEX = None  # {family: {style: path}}


def _index():
    global _INDEX
    if _INDEX is None:
        idx = {}
        for fn in os.listdir(FONTS_DIR):
            if fn.lower().endswith(".ttf") and "-" in fn:
                fam, _, style = fn[:-4].partition("-")
                idx.setdefault(fam, {})[style] = os.path.join(FONTS_DIR, fn)
        _INDEX = idx
    return _INDEX


def families():
    return sorted(_index())


def styles(family):
    return sorted(_index().get(_family(family), {}))


def _family(name):
    """Case-insensitive family lookup ('poppins' -> 'Poppins'); raises KeyError with suggestions."""
    idx = _index()
    if name in idx:
        return name
    low = {f.lower().replace(" ", ""): f for f in idx}
    key = name.lower().replace(" ", "").replace("-", "")
    if key in low:
        return low[key]
    near = [f for f in idx if key[:4] and key[:4] in f.lower()][:8]
    raise KeyError(f"font family {name!r} not found. Close matches: {near or 'none'}. All: see FONTS.txt")


def _split(name):
    """'Poppins-SemiBold' -> ('Poppins', 'SemiBold'); 'Lora' -> ('Lora', 'Regular')."""
    fam, _, style = name.partition("-")
    return _family(fam), (style or "Regular")


def has(name):
    try:
        fam, style = _split(name)
    except KeyError:
        return False
    return style in _index()[fam]


def path(name):
    """Full path of a font file. 'Lora' means Lora-Regular."""
    fam, style = _split(name)
    avail = _index()[fam]
    if style not in avail:
        raise KeyError(f"{fam} has no style {style!r}. Available: {sorted(avail)}")
    return avail[style]


def _pick(avail, *wanted):
    for w in wanted:
        if w in avail:
            return w
    return None


def _not_emoji(name):
    """reportlab and fpdf2 cannot draw the colour emoji font (it is a bitmap font); say what to do instead."""
    if name.partition("-")[0] == "NotoColorEmoji":
        raise ValueError("NotoColorEmoji is a colour bitmap font: reportlab/fpdf2/matplotlib cannot draw it. "
                         "Use pf.emoji_image(text, height) and put that picture in the PDF (drawImage / pdf.image), "
                         "or pf.draw_text(img, ...) when drawing on a Pillow image.")


def register(name):
    """Register a font family (or one weight) with reportlab. Returns the name to use as fontName."""
    _not_emoji(name)
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    done = set(pdfmetrics.getRegisteredFontNames())

    def _reg(face, file):
        if face not in done:
            pdfmetrics.registerFont(TTFont(face, file))
            done.add(face)

    if "-" in name:                                   # a single weight, e.g. Poppins-SemiBold
        fam, style = _split(name)
        face = f"{fam}-{style}"
        _reg(face, path(face))
        return face

    fam = _family(name)
    avail = _index()[fam]
    for style, file in avail.items():
        _reg(f"{fam}-{style}", file)
    normal = _pick(avail, "Regular", "Medium", "Light") or sorted(avail)[0]
    _reg(fam, avail[normal])                          # alias so fontName="Lora" works
    bold = _pick(avail, "Bold", "SemiBold") or normal
    ital = _pick(avail, "Italic") or normal
    bital = _pick(avail, "BoldItalic", "SemiBoldItalic") or ital
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    registerFontFamily(fam, normal=fam, bold=f"{fam}-{bold}", italic=f"{fam}-{ital}", boldItalic=f"{fam}-{bital}")
    return fam


# Tried in this order for characters the main font lacks (together they cover Naira, Yoruba letters,
# sub/superscripts, Greek, arrows, equilibrium arrows and the common maths symbols).
FALLBACKS = ["NotoSans-Regular", "NotoSansMath-Regular", "NotoSansSymbols-Regular",
             "NotoSansSymbols2-Regular", "STIXTwoText-Regular"]


def _glyphs(face_name):
    from reportlab.pdfbase import pdfmetrics
    if face_name not in pdfmetrics.getRegisteredFontNames():
        register(face_name)
    return pdfmetrics.getFont(face_name).face.charToGlyph


def missing(font, text):
    """Characters of `text` that the font cannot draw (they would show as blanks/boxes)."""
    glyphs = _glyphs(font)
    return sorted({c for c in text if ord(c) > 32 and ord(c) not in glyphs and ord(c) != 0xA0})


def markup(text, font, fallbacks=None):
    """For reportlab Paragraph text: wrap each character `font` lacks in <font name=...> using the first
    bundled fallback font that has it. Tags and &entities in `text` are left alone, so <b>, <i>, <sub>,
    <br/> keep working. Use it on every Paragraph that may contain Naira, Yoruba letters, subscripts,
    Greek, arrows or maths symbols:   Paragraph(pf.markup("H₂O ⇌ ₦500", "Lora"), style)
    (canvas.drawString has no markup, so use a Paragraph, or pick a font with full coverage.)"""
    primary = _glyphs(font)
    chain = [f for f in (fallbacks or FALLBACKS) if has(f)]
    maps = {f: _glyphs(f) for f in chain}
    uncovered = set()

    def face_for(ch):
        if ord(ch) <= 32 or ord(ch) in primary or ord(ch) == 0xA0:
            return None
        for f in chain:
            if ord(ch) in maps[f]:
                return f
        uncovered.add(ch)
        return None

    import re
    out = []
    for piece in re.split(r"(<[^>]*>|&#?\w+;)", text):
        if not piece or piece[0] in "<&" and re.fullmatch(r"<[^>]*>|&#?\w+;", piece):
            out.append(piece)
            continue
        run, cur = [], None
        for ch in piece:
            f = face_for(ch)
            if f != cur and run:
                out.append(f'<font name="{cur}">{"".join(run)}</font>' if cur else "".join(run))
                run = []
            cur = f
            run.append(ch)
        if run:
            out.append(f'<font name="{cur}">{"".join(run)}</font>' if cur else "".join(run))
    if uncovered:
        print("[pdf_fonts] no bundled font has: " + " ".join(f"{c} (U+{ord(c):04X})" for c in sorted(uncovered)))
    return "".join(out)


# ── Colour emoji (Pillow only) ────────────────────────────────────────────────────────────────────────────
# Noto Color Emoji is a COLOUR BITMAP font. Ordinary text fonts have no emoji, so an emoji drawn with them
# is an empty box; reportlab/fpdf2/matplotlib cannot draw the emoji font at all; and Pillow can only load it
# at size 109. These helpers hide all of that:
#     pf.emoji_image("🎣🚣🏽🌊", height=300)               -> RGBA picture of just emoji (paste it, or put it in a PDF)
#     pf.draw_text(img, (40, 40), "Peter 🎣🌊", pf.path("Poppins-Bold"), 80)   -> text + emoji on a Pillow image
# Pillow needs its raqm layout engine (libfribidi) to join skin tones, flags, keycaps and families; the
# Dockerfile installs it. If it is missing, pf.emoji_ok() is False and those sequences fall apart.
import re

_EMOJI_FILE = "NotoColorEmoji-Regular.ttf"
_EMOJI_SYSTEM = ("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
                 "/usr/share/fonts/noto/NotoColorEmoji.ttf",
                 "/usr/share/fonts/truetype/noto-color-emoji/NotoColorEmoji.ttf")
_EMOJI_STRIKE = 109          # the only size the bitmap font can be loaded at

_PICT = "[\U0001F000-\U0001FAFF]"                                           # pictographs, tone modifiers, flags
_SYM = ("[\u00A9\u00AE\u203C\u2049\u2122\u2139\u2190-\u21FF\u2300-\u23FF\u24C2\u25A0-\u25FF\u2600-\u27BF"
        "\u2900-\u297F\u2B00-\u2BFF\u3030\u303D\u3297\u3299]")               # older symbols (☀ ✡ ☄ ♂ ...)
_TONE = "[\U0001F3FB-\U0001F3FF]"
_EMOJI_RE = re.compile(
    "(?:[\U0001F1E6-\U0001F1FF]{2}"                                         # flag      🇮🇱
    "|[0-9#*]\uFE0F?\u20E3"                                                 # keycap    4️⃣
    f"|(?:{_PICT}|{_SYM}(?=[\uFE0F\u200D]))"                                # emoji; a plain old symbol only counts when
    f"{_TONE}?\uFE0F?"                                                      #   it is marked as emoji (FE0F) or joined (ZWJ)
    f"(?:\u200D(?:{_PICT}|{_SYM}){_TONE}?\uFE0F?)*)"                        # joined parts 👷‍♂️ 👩‍👦‍👦
)


def emoji_path():
    """Path of the colour emoji font: FONTS_DIR first, then the usual system locations."""
    for p in (os.path.join(FONTS_DIR, _EMOJI_FILE), *_EMOJI_SYSTEM):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Noto Color Emoji font not found (expected {os.path.join(FONTS_DIR, _EMOJI_FILE)})")


def emoji_ok():
    """True when Pillow can join emoji sequences (skin tones, flags, keycaps, families)."""
    from PIL import features
    return bool(features.check("raqm"))


def emoji_font():
    """Pillow font for emoji at the one size the bitmap font allows (109). Draw with embedded_color=True."""
    from PIL import ImageFont
    return ImageFont.truetype(emoji_path(), _EMOJI_STRIKE)


def split_emoji(text):
    """[(is_emoji, run), ...] - text cut into normal runs and emoji clusters (a skin-toned or joined emoji is ONE run)."""
    out, pos = [], 0
    for m in _EMOJI_RE.finditer(text):
        if m.start() > pos:
            out.append((False, text[pos:m.start()]))
        out.append((True, m.group()))
        pos = m.end()
    if pos < len(text):
        out.append((False, text[pos:]))
    return out


def emoji_image(text, height=128):
    """RGBA picture of `text` drawn in colour emoji, `height` px tall, transparent background.
    Use for a line of emoji (a riddle) or to put emoji into a PDF: the picture is the only way reportlab/fpdf2 can show them."""
    from PIL import Image, ImageDraw
    if not emoji_ok():
        print("[pdf_fonts] Pillow has no raqm (libfribidi missing): skin tones, flags, keycaps and families will "
              "come out as separate emoji")
    font = emoji_font()
    asc, desc = font.getmetrics()
    width = max(1, int(font.getlength(text)) + 8)
    im = Image.new("RGBA", (width, asc + desc), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((4, 0), text, font=font, embedded_color=True)
    box = im.getbbox()                                                      # trim the empty margin, keep the line height
    if box:
        im = im.crop((box[0], 0, box[2], im.height))
    if im.height != height:
        im = im.resize((max(1, round(im.width * height / im.height)), int(height)), Image.LANCZOS)
    return im


def draw_text(img, xy, text, font_path, size, fill=(0, 0, 0, 255)):
    """Draw `text` on a Pillow image: normal characters with font_path at `size` px, every emoji in colour.
    xy is the top-left of the line. Returns the x where the text ends (so you can keep drawing after it)."""
    from PIL import ImageDraw, ImageFont
    font = ImageFont.truetype(font_path, size)
    draw = ImageDraw.Draw(img)
    asc, desc = font.getmetrics()
    x, y = xy
    for is_emoji, run in split_emoji(text):
        if is_emoji:
            pic = emoji_image(run, height=int(size * 1.15))
            img.paste(pic, (int(x), int(y + (asc + desc - pic.height) / 2)), pic)
            x += pic.width + size * 0.08
        else:
            draw.text((x, y), run, font=font, fill=fill)
            x += font.getlength(run)
    return x


def new_fpdf(*names, cls=None, **kwargs):
    """Make an fpdf2 document AND register the fonts on it, in one step:
        pdf = pf.new_fpdf("Lora", "Poppins")              # plain FPDF
        pdf = pf.new_fpdf("Lora", "Poppins", cls=MyPDF)   # your FPDF subclass (custom header/footer)
    Then pdf.set_font("Poppins", "B", 14). kwargs go to the class (e.g. orientation="L", format="A4")."""
    if cls is None:
        from fpdf import FPDF as cls
    pdf = cls(**kwargs)
    for name in names:
        add_to_fpdf(pdf, name)
    return pdf


def add_to_fpdf(pdf, name):
    """Register with an fpdf2 FPDF object. Returns the family name to pass to pdf.set_font().
    Fonts belong to THIS object only: a new FPDF()/subclass object made later has none (use new_fpdf)."""
    _not_emoji(name)
    if "-" in name:                                   # a single weight: its own family, no style flag
        fam, style = _split(name)
        face = f"{fam}-{style}"
        pdf.add_font(family=face, style="", fname=path(face))
        return face
    fam = _family(name)
    avail = _index()[fam]
    for flag, style in (("", "Regular"), ("B", "Bold"), ("I", "Italic"), ("BI", "BoldItalic")):
        if style in avail:
            pdf.add_font(family=fam, style=flag, fname=avail[style])
    return fam
