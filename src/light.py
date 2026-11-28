"""THE light line. Every scene draws the orange line through draw_light(), so it looks
identical everywhere: a white-hot head, an orange body, a soft glow and a wide bloom."""

import math

import cv2
import numpy as np

from core import HOT, ORANGE, add_light, resample_path


def path_slice(pts, s0, s1, n=96):
	"""Part of a polyline between arc-length fractions s0..s1, resampled to n points."""
	dense, length = resample_path(pts, 400)
	if length <= 0 or s1 <= s0:
		return None
	i0, i1 = s0 * 399, s1 * 399
	idx = np.linspace(i0, i1, n)
	x = np.interp(idx, np.arange(400), dense[:, 0])
	y = np.interp(idx, np.arange(400), dense[:, 1])
	return np.stack([x, y], 1).astype(np.float32)


def draw_light(
	canvas,
	pts,
	head=1.0,
	tail=1.0,
	width=6.0,
	intensity=1.0,
	hot=1.0,
	glow=1.0,
	head_flare=1.0,
	color=ORANGE,
	fade_tail=True,
	strands=0,
	seed=0,
):
	"""Draw the light along screen-space polyline `pts`.

	head: arc fraction where the head is (0..1); tail: visible length behind it (fraction of path).
	hot: how white the head end is; strands: extra thin filaments (the S1 rush)."""
	if intensity <= 0.002:
		return canvas
	s1 = max(0.0, min(1.0, head))
	s0 = max(0.0, s1 - tail)
	part = path_slice(pts, s0, s1)
	if part is None:
		return canvas
	H, W = canvas.shape[:2]
	w = max(1.0, width)
	pad = int(w * 16 + 24)
	x0 = int(max(0, math.floor(part[:, 0].min()) - pad))
	y0 = int(max(0, math.floor(part[:, 1].min()) - pad))
	x1 = int(min(W, math.ceil(part[:, 0].max()) + pad))
	y1 = int(min(H, math.ceil(part[:, 1].max()) + pad))
	if x0 >= x1 or y0 >= y1:
		return canvas
	rw, rh = x1 - x0, y1 - y0
	local = (part - (x0, y0)) * 4  # 2 bits of sub-pixel precision for cv2.line shift
	n = len(local)
	body = np.zeros((rh, rw), np.uint8)
	core = np.zeros((rh, rw), np.uint8)
	for i in range(n - 1):
		f = (i + 1) / (n - 1)  # 0 at tail, 1 at head
		a = f ** 0.8 if fade_tail else 1.0
		p, q = tuple(int(v) for v in local[i]), tuple(int(v) for v in local[i + 1])
		cv2.line(body, p, q, int(255 * a), int(max(1, round(w))), cv2.LINE_AA, 2)
		cv2.line(core, p, q, int(255 * a * f ** 3), int(max(1, round(w * 0.45))), cv2.LINE_AA, 2)
	if strands:
		rng = np.random.default_rng(seed)
		for k in range(strands):
			off = rng.normal(0, w * 1.6, 2)
			jit = rng.uniform(0.4, 1.0)
			for i in range(n - 1):
				f = (i + 1) / (n - 1)
				spread = (1 - f) * 2.2 + 0.2
				p = tuple(int(v) for v in local[i] + off * 4 * spread)
				q = tuple(int(v) for v in local[i + 1] + off * 4 * spread)
				cv2.line(body, p, q, int(150 * jit * f**1.5), 1, cv2.LINE_AA, 2)
	b = body.astype(np.float32) / 255
	c = core.astype(np.float32) / 255
	g1 = cv2.GaussianBlur(b, (0, 0), w * 1.2 + 1)
	g2 = cv2.GaussianBlur(b, (0, 0), w * 4.5 + 3)
	col = np.asarray(color, np.float32)
	rgb = (
		b[..., None] * col * 1.05
		+ c[..., None] * (HOT - col * 0.6) * hot
		+ g1[..., None] * col * 0.9 * glow
		+ g2[..., None] * col * 0.45 * glow
	)
	if head_flare > 0 and s1 > 0.001:
		hx, hy = part[-1] - (x0, y0)
		yy, xx = np.ogrid[0:rh, 0:rw]
		d2 = (xx - hx) ** 2 + (yy - hy) ** 2
		r = w * 2.2
		flare = np.exp(-d2 / (2 * r * r)) + 0.22 * np.exp(-d2 / (2 * (r * 2.4) ** 2))
		rgb += flare[..., None].astype(np.float32) * HOT * head_flare * hot
	add_light(canvas, rgb * intensity, x0, y0)
	return canvas


def glow_dot(canvas, x, y, r, intensity=1.0, color=None):
	"""A soft point of light (the arrowhead's dot at the end)."""
	color = HOT if color is None else np.asarray(color, np.float32)
	H, W = canvas.shape[:2]
	R = int(r * 8 + 4)
	x0, y0, x1, y1 = int(max(0, x - R)), int(max(0, y - R)), int(min(W, x + R)), int(min(H, y + R))
	if x0 >= x1 or y0 >= y1:
		return canvas
	yy, xx = np.ogrid[y0:y1, x0:x1]
	d2 = (xx - x) ** 2 + (yy - y) ** 2
	f = np.exp(-d2 / (2 * r * r)) + 0.3 * np.exp(-d2 / (2 * (3 * r) ** 2))
	canvas[y0:y1, x0:x1, :3] += f[..., None].astype(np.float32) * color * intensity
	return canvas
