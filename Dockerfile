FROM python:3.13-slim

# ffmpeg for video/audio work inside the sandbox. The image's own Python (3.13) is the ONLY
# interpreter the sandbox uses (gpt2_sandbox.py runs user code with sys.executable), so
# numpy/pillow/imageio below are always importable without any runtime pip install.
#
# fonts-noto-color-emoji : the colour emoji font. Without it every emoji in an image/PDF is drawn as an
#                          empty box (tofu). It is copied next to the other bundled fonts further down.
# libfribidi0            : Pillow's text layout engine (raqm) needs it at runtime. Without it Pillow cannot
#                          join emoji sequences, so skin tones, flags, keycaps and families (e.g. 🚣🏽 🇮🇱 4️⃣)
#                          come out as separate pieces.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-noto-color-emoji libfribidi0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the small background-removal model once at build time, so no request ever waits for it.
ENV U2NET_HOME=/app/.u2net
RUN python -c "from rembg import new_session; new_session('u2netp')" || echo "model preload skipped"

COPY . .

# Bundled fonts (fonts/FONTS.txt lists them). gpt2_sandbox.py passes this path to run_code so PDF code
# can load e.g. Poppins/Lora; see fonts/pdf_fonts.py.
ENV FONTS_DIR=/app/fonts

# Put the colour emoji font in FONTS_DIR too: the sandbox only gets that folder (subprocess mode passes the
# path, docker mode mounts it at /fonts), not the system font directories. Fails the build on purpose if the
# font is not where apt put it, so a missing emoji font is noticed at deploy time, not by a user.
RUN f="$(dpkg -L fonts-noto-color-emoji | grep -i -m1 '\.ttf$')" \
    && test -n "$f" && cp "$f" /app/fonts/NotoColorEmoji-Regular.ttf \
    && python -c "from PIL import features; print('Pillow raqm (emoji sequences):', features.check('raqm'))"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "10000"]
