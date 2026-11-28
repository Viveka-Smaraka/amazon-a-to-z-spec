"""Brand layers (official logo, only moved/scaled/faded/masked) and shapes measured from them."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from core import pil_to_layer

ASSETS = Path(__file__).resolve().parent.parent / "assets"
LOGO_W, LOGO_H = 3618, 1092  # 6x raster of the 603x182 SVG

# Measured from wordmark_white.png (6x px): a | m | a | z | o | n
LETTER_A = (2, 536)
LETTER_Z = (2070, 2510)
WORDMARK_BOTTOM = 645


@lru_cache(maxsize=None)
def logo_layer(name):
	"""'logo_reversed', 'wordmark_white' or 'smile_orange' as premultiplied float layers."""
	return pil_to_layer(Image.open(ASSETS / f"{name}.png"))


@lru_cache(maxsize=None)
def logo_scaled(name, width):
	"""The logo resized once per target width (LANCZOS), so a resting logo is pixel-clean."""
	img = Image.open(ASSETS / f"{name}.png")
	h = round(LOGO_H * width / LOGO_W)
	return pil_to_layer(img.resize((int(width), int(h)), Image.LANCZOS))


@lru_cache(maxsize=None)
def smile_path():
	"""Centre line of the smile from its left tip to the arrowhead, in 6x logo px."""
	a = np.asarray(Image.open(ASSETS / "smile_orange.png"))[..., 3] > 128
	pts = []
	for x in range(516, 2236, 6):
		ys = np.where(a[:, x])[0]
		if len(ys) == 0:
			continue
		runs = np.split(ys, np.where(np.diff(ys) > 1)[0] + 1)
		main = max(runs, key=lambda r: r.mean())  # the lowest run is the curve itself
		pts.append((x, (main.min() + main.max()) / 2))
	# The hook: up into the arrowhead's corner, like the smile's own arrow.
	x_end, y_end = pts[-1]
	pts += [(x_end + 60, y_end - 55), (x_end + 120, y_end - 110), (2390, 735)]
	return np.array(pts, np.float32)


def a_to_z_mask_cols(progress):
	"""Reveal column (6x px) for an a->z wipe: from the start of 'a' to the end of 'z', then the rest."""
	return LETTER_A[0] + (LOGO_W - LETTER_A[0]) * progress
