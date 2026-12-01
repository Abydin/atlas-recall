#!/usr/bin/env python3
"""Regenerate docs/recall-demo.gif from REAL `recall` output.

Creates a small sample corpus (8 notes about coffee, bikes and bread) in a
throwaway directory, runs the actual `recall` commands against it with an
isolated HOME and config, captures stdout, and renders the transcript as a
terminal-style GIF with Pillow. Output text is never edited, only chosen
(short queries) so it fits in 90 columns by 24 rows.

Usage:
    pip install -e . pillow
    python scripts/make_demo_gif.py [output.gif]
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLS, ROWS = 90, 24
FONT_PATHS = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]
FONT_SIZE = 14
PAD = 14
BG, FG, PROMPT, DIM = (22, 24, 30), (214, 218, 226), (120, 200, 140), (130, 138, 152)

NOTES = {
    "coffee-brewing": "# Coffee brewing\nPour-over ratio and grind size notes. Use 1:16 coffee to water.\nSee [[water-temperature]] and [[grind-size]].\n",
    "water-temperature": "# Water temperature\n96C for light roasts, 92C for dark roasts. Off the boil by about 30 seconds.\nRelated: [[kettle-choice]]\n",
    "grind-size": "# Grind size\nMedium-fine for pour-over, coarse for French press. Adjust if the brew runs slow.\nRelated: [[coffee-brewing]]\n",
    "kettle-choice": "# Kettle choice\nA gooseneck kettle gives a slow, even pour. Electric kettles hold temperature well.\n",
    "bike-maintenance": "# Bike maintenance\nChain lube schedule: every 200 km, wipe the chain first. See [[tyre-pressure]].\n",
    "tyre-pressure": "# Tyre pressure\nRoad tyres 80 to 100 psi. Check before every ride.\n",
    "sourdough-starter": "# Sourdough starter\nFeed daily at 1:1:1 flour, water, starter. Keep it warm, around 24C.\n",
    "espresso-dialing": "# Espresso dialing\nAim for a 1:2 ratio in 28 seconds. Finer [[grind-size]] slows the shot.\n",
}

# (command shown, argv after `recall`, show_output)
STEPS = [
    ("recall init notes > /dev/null", ["init", "notes"], False),
    ("recall index", ["index"], True),
    ('recall query "water temperature for a light roast"', ["query", "water temperature for a light roast"], True),
    ('recall find "chain lube"', ["find", "chain lube"], True),
    ("recall trace coffee-brewing", ["trace", "coffee-brewing"], True),
]


def find_recall() -> str:
    beside = Path(sys.executable).parent / "recall"
    found = str(beside) if beside.exists() else shutil.which("recall")
    if not found:
        sys.exit("recall not found; run `pip install -e .` first")
    return found


def capture() -> list:
    """Run the real commands; return [(shown_command, [output lines] or None)]."""
    recall = find_recall()
    with tempfile.TemporaryDirectory(prefix="demo-") as tmp:
        work = Path(tmp) / "demo"
        notes = work / "notes"
        notes.mkdir(parents=True)
        for name, body in NOTES.items():
            (notes / f"{name}.md").write_text(body, encoding="utf-8")
        env = dict(os.environ, HOME=str(work), ATLAS_RECALL_CONFIG=str(work / "config.json"))
        out = []
        for shown, argv, show in STEPS:
            r = subprocess.run([recall, *argv], cwd=work, env=env, capture_output=True, text=True, check=True)
            out.append((shown, r.stdout.rstrip("\n").split("\n") if show else None))
    text = "\n".join(c + "\n" + "\n".join(o or []) for c, o in out)
    if "/" in text.replace("/dev/null", "").replace("notes/", ""):
        sys.exit("unexpected path-like text in transcript; refusing to render")
    for line in text.split("\n"):
        if len(line) > COLS:
            sys.exit(f"line exceeds {COLS} cols: {line!r}")
    return out


def render(transcript, dest: Path) -> None:
    font = next((ImageFont.truetype(p, FONT_SIZE, index=0) for p in FONT_PATHS if Path(p).exists()), None)
    if font is None:
        sys.exit("no monospace font found")
    cw = font.getlength("M")
    lh = FONT_SIZE + 5
    size = (int(cw * COLS) + 2 * PAD, lh * ROWS + 2 * PAD)
    frames, durs = [], []

    def draw(lines, cursor=True):
        img = Image.new("RGB", size, BG)
        d = ImageDraw.Draw(img)
        view = lines[-ROWS:]
        for i, (text, kind) in enumerate(view):
            y = PAD + i * lh
            if kind == "cmd":
                d.text((PAD, y), "$ ", font=font, fill=PROMPT)
                d.text((PAD + cw * 2, y), text, font=font, fill=FG)
            else:
                d.text((PAD, y), text, font=font, fill=FG if kind == "out" else DIM)
        if cursor and view:
            last = view[-1]
            x = PAD + cw * (len(last[0]) + (2 if last[1] == "cmd" else 0))
            y = PAD + (len(view) - 1) * lh
            d.rectangle([x, y + 2, x + cw * 0.6, y + lh - 3], fill=FG)
        return img.quantize(colors=16, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

    def emit(lines, ms, cursor=True):
        frames.append(draw(lines, cursor))
        durs.append(ms)

    lines = []
    emit([("", "cmd")], 700)
    for shown, output in transcript:
        lines.append(("", "cmd"))
        for n in range(2, len(shown) + 3, 2):
            lines[-1] = (shown[:n], "cmd")
            emit(lines, 90)
        lines[-1] = (shown, "cmd")
        emit(lines, 600)
        if output is not None:
            for text in output:
                lines.append((text, "out"))
                emit(lines, 300)
        emit(lines, 1800)
        lines.append(("", "out"))
    lines.append(("", "cmd"))
    emit(lines, 1500)
    frames[0].save(dest, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True, disposal=1)
    print(f"{dest}: {dest.stat().st_size} bytes, {len(frames)} frames, {sum(durs)/1000:.1f}s")


def main() -> None:
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "docs" / "recall-demo.gif"
    dest.parent.mkdir(parents=True, exist_ok=True)
    render(capture(), dest)


if __name__ == "__main__":
    main()
