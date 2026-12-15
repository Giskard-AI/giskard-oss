# pyright: basic
# ruff: noqa
"""PROTOTYPE, throwaway. Renders before/after as an animated GIF (rich -> SVG -> rsvg -> PIL).
Usage: ../../.venv/bin/python prototype_rich_report/make_gif.py OUT.gif"""

import io
import subprocess
import sys

from PIL import Image
from rich.console import Console

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import run  # pyright: ignore[reportImplicitRelativeImport]

W = 100
res = run.build_suite()
quiet = open("/dev/null", "w")


def png(renderable, title):
    c = Console(
        record=True, width=W, force_terminal=True, color_system="truecolor", file=quiet
    )
    c.print(renderable)
    svg = (
        c.export_svg(title=title)
        .replace("Fira Code, monospace", "Menlo")
        .replace("Fira Code", "Menlo")
    )
    out = subprocess.run(
        ["rsvg-convert", "-z", "1.0"],
        input=svg.encode(),
        capture_output=True,
        check=True,
    ).stdout
    return Image.open(io.BytesIO(out)).convert("RGB")


seq = []  # (image, ms)
seq.append((png(run.before(res), "BEFORE: current print_report()"), 5000))
for i, f in enumerate(run.live_frames(res, W, ticks=3)):
    last = i == len(list(run.live_frames(res, W, ticks=3))) - 1
    seq.append((png(f, "AFTER A: inline log (live)"), 5000 if last else 80))
seq.append((png(run.variant_b(res, W), "AFTER B: table + category bars"), 4500))
seq.append((png(run.variant_c(res, W), "AFTER C: panel dashboard"), 4500))

cw = max(i.width for i, _ in seq)
ch = max(i.height for i, _ in seq)
bg = seq[0][0].getpixel((cw_ := 20, 60))
frames = []
for img, _ in seq:
    canvas = Image.new("RGB", (cw, ch), bg)
    canvas.paste(img, (0, 0))
    frames.append(
        canvas.resize((cw * 3 // 4, ch * 3 // 4), Image.Resampling.LANCZOS).quantize(
            128
        )
    )
frames[0].save(
    sys.argv[1],
    save_all=True,
    append_images=frames[1:],
    duration=[d for _, d in seq],
    loop=0,
    optimize=True,
)
print(len(frames), "frames", frames[0].size)
