"""Render chosen moments and a contact sheet: python stills.py 16x9 0.1 0.4 1.2 ..."""

import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

from core import font
from scenes import render

fmt = sys.argv[1]
times = [float(x) for x in sys.argv[2:]]
out = Path(__file__).resolve().parent.parent / "build" / "stills" / fmt
out.mkdir(parents=True, exist_ok=True)
thumbs = []
for t in times:
	t0 = time.time()
	img = Image.fromarray(render(t, fmt))
	img.save(out / f"t{t:05.2f}.png")
	print(f"{t:5.2f}s  {1000 * (time.time() - t0):.0f} ms", flush=True)
	thumbs.append((t, img))
tw = 480 if fmt == "16x9" else 270
th = int(tw * thumbs[0][1].height / thumbs[0][1].width)
cols = 4 if fmt == "16x9" else 6
rows = (len(thumbs) + cols - 1) // cols
sheet = Image.new("RGB", (cols * tw, rows * (th + 28)), (30, 30, 30))
d = ImageDraw.Draw(sheet)
for i, (t, img) in enumerate(thumbs):
	x, y = (i % cols) * tw, (i // cols) * (th + 28)
	sheet.paste(img.resize((tw, th)), (x, y + 28))
	d.text((x + 6, y + 4), f"{t:.2f}s", font=font(18, "Semibold"), fill=(255, 200, 120))
sheet.save(out / "contact.png")
print("sheet", out / "contact.png")
