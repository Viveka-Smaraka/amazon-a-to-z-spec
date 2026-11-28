"""Core helpers: timing/easing, colour, fonts, premultiplied RGBA layers, compositing, camera."""

import math
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 60
FONT_PATH = "/System/Library/Fonts/SFNS.ttf"


# Timing ---------------------------------------------------------------------------


def clamp(x, a=0.0, b=1.0):
	return a if x < a else b if x > b else x


def seg(t, t0, t1):
	"""0 before t0, 1 after t1, linear between."""
	if t1 <= t0:
		return 1.0 if t >= t1 else 0.0
	return clamp((t - t0) / (t1 - t0))


def lerp(a, b, t):
	return a + (b - a) * t


def smooth(t):
	t = clamp(t)
	return t * t * (3 - 2 * t)


def ease_in_out(t):
	t = clamp(t)
	return 4 * t * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def ease_out(t, p=3):
	t = clamp(t)
	return 1 - (1 - t) ** p


def ease_in(t, p=3):
	t = clamp(t)
	return t**p


def ease_out_expo(t):
	t = clamp(t)
	return 1.0 if t >= 1 else 1 - 2 ** (-10 * t)


def ease_out_back(t, s=1.4):
	t = clamp(t)
	return 1 + (s + 1) * (t - 1) ** 3 + s * (t - 1) ** 2


def hexc(h, a=1.0):
	h = h.lstrip("#")
	return np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


ORANGE = hexc("#FF9900")
HOT = np.array([1.0, 0.93, 0.78], np.float32)
STAGE = hexc("#070707")
SQUID = hexc("#232F3E")
APP_BG = "#0F1111"
APP_CARD = "#212426"
BUY_NOW = "#FFA41C"
ADD_CART = "#FFD814"


# Fonts and text -------------------------------------------------------------------


@lru_cache(maxsize=64)
def font(size, weight="Bold"):
	f = ImageFont.truetype(FONT_PATH, int(round(size)))
	try:
		f.set_variation_by_name(weight)
	except Exception:
		pass
	return f


def text_size(text, size, weight="Bold"):
	l, t, r, b = font(size, weight).getbbox(text)
	return r - l, b - t


def pil_to_layer(img):
	"""PIL RGBA -> premultiplied float32 HxWx4."""
	a = np.asarray(img.convert("RGBA"), np.float32) / 255.0
	a[..., :3] *= a[..., 3:4]
	return a


def text_layer(text, size, color="#FFFFFF", weight="Bold", pad=None):
	"""Premultiplied layer with the text, plus the baseline-left origin offset."""
	f = font(size, weight)
	pad = int(size * 0.3) if pad is None else pad
	l, t, r, b = f.getbbox(text)
	w, h = r - l + 2 * pad, b - t + 2 * pad
	img = Image.new("RGBA", (max(1, w), max(1, h)), (0, 0, 0, 0))
	ImageDraw.Draw(img).text((pad - l, pad - t), text, font=f, fill=color)
	return pil_to_layer(img)


# Layers and compositing (all premultiplied float32) --------------------------------


def blank(w, h, c=4):
	return np.zeros((h, w, c), np.float32)


def over(dst, src, x=0, y=0, opacity=1.0):
	"""Composite premultiplied src over dst at integer offset, clipped."""
	H, W = dst.shape[:2]
	h, w = src.shape[:2]
	x0, y0 = max(0, x), max(0, y)
	x1, y1 = min(W, x + w), min(H, y + h)
	if x0 >= x1 or y0 >= y1 or opacity <= 0:
		return dst
	s = src[y0 - y : y1 - y, x0 - x : x1 - x]
	if opacity < 1:
		s = s * opacity
	d = dst[y0:y1, x0:x1]
	a = s[..., 3:4]
	d[..., :3] = s[..., :3] + d[..., :3] * (1 - a)
	if dst.shape[2] == 4:
		d[..., 3:4] = a + d[..., 3:4] * (1 - a)
	return dst


def add_light(dst, rgb, x=0, y=0, gain=1.0):
	"""Additive light (rgb HxWx3) onto dst at offset."""
	H, W = dst.shape[:2]
	h, w = rgb.shape[:2]
	x0, y0 = max(0, x), max(0, y)
	x1, y1 = min(W, x + w), min(H, y + h)
	if x0 >= x1 or y0 >= y1:
		return dst
	dst[y0:y1, x0:x1, :3] += rgb[y0 - y : y1 - y, x0 - x : x1 - x, :3] * gain
	return dst


def _roi_for(points, W, H, pad=2):
	x0 = int(max(0, math.floor(points[:, 0].min()) - pad))
	y0 = int(max(0, math.floor(points[:, 1].min()) - pad))
	x1 = int(min(W, math.ceil(points[:, 0].max()) + pad))
	y1 = int(min(H, math.ceil(points[:, 1].max()) + pad))
	return x0, y0, x1, y1


def place(dst, layer, M, opacity=1.0, blur=0.0):
	"""Warp a premultiplied layer by 2x3 affine M (layer px -> dst px) and composite over dst."""
	if opacity <= 0.003:
		return dst
	H, W = dst.shape[:2]
	h, w = layer.shape[:2]
	corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
	pts = corners @ M[:, :2].T + M[:, 2]
	pad = int(blur * 3) + 2
	x0, y0, x1, y1 = _roi_for(pts, W, H, pad)
	if x0 >= x1 or y0 >= y1:
		return dst
	M2 = M.copy().astype(np.float32)
	M2[:, 2] -= (x0, y0)
	warped = cv2.warpAffine(layer, M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
	if blur > 0.4:
		warped = cv2.GaussianBlur(warped, (0, 0), blur)
	return over(dst, warped, x0, y0, opacity)


def place_quad(dst, layer, quad, opacity=1.0, blur=0.0):
	"""Perspective-warp a layer onto a destination quad (4x2: tl, tr, br, bl)."""
	if opacity <= 0.003:
		return dst
	H, W = dst.shape[:2]
	h, w = layer.shape[:2]
	quad = np.asarray(quad, np.float32)
	pad = int(blur * 3) + 2
	x0, y0, x1, y1 = _roi_for(quad, W, H, pad)
	if x0 >= x1 or y0 >= y1:
		return dst
	src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
	P = cv2.getPerspectiveTransform(src, quad - np.array([x0, y0], np.float32))
	warped = cv2.warpPerspective(layer, P, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
	if blur > 0.4:
		warped = cv2.GaussianBlur(warped, (0, 0), blur)
	return over(dst, warped, x0, y0, opacity)


def affine(cx, cy, scale=1.0, rot=0.0, ax=0.5, ay=0.5, w=0, h=0):
	"""Matrix placing a w x h layer with its anchor (ax, ay) at (cx, cy), scaled and rotated (deg)."""
	r = math.radians(rot)
	c, s = math.cos(r) * scale, math.sin(r) * scale
	ox, oy = ax * w, ay * h
	return np.array([[c, -s, cx - (c * ox - s * oy)], [s, c, cy - (s * ox + c * oy)]], np.float32)


def compose(A, B):
	"""A after B for 2x3 affines."""
	A3 = np.vstack([A, [0, 0, 1]])
	B3 = np.vstack([B, [0, 0, 1]])
	return (A3 @ B3)[:2].astype(np.float32)


class Camera:
	"""Stage -> screen: zoom about a stage point, which lands on screen centre (+ shake), with roll."""

	def __init__(self, W, H, cx=None, cy=None, zoom=1.0, roll=0.0, sx=0.0, sy=0.0):
		self.W, self.H = W, H
		self.cx = W / 2 if cx is None else cx
		self.cy = H / 2 if cy is None else cy
		self.zoom, self.roll, self.sx, self.sy = zoom, roll, sx, sy

	@property
	def M(self):
		r = math.radians(self.roll)
		c, s = math.cos(r) * self.zoom, math.sin(r) * self.zoom
		tx = self.W / 2 + self.sx - (c * self.cx - s * self.cy)
		ty = self.H / 2 + self.sy - (s * self.cx + c * self.cy)
		return np.array([[c, -s, tx], [s, c, ty]], np.float32)

	def pts(self, p):
		p = np.asarray(p, np.float32).reshape(-1, 2)
		M = self.M
		return p @ M[:, :2].T + M[:, 2]

	def place(self, dst, layer, cx, cy, scale=1.0, rot=0.0, ax=0.5, ay=0.5, opacity=1.0, blur=0.0):
		h, w = layer.shape[:2]
		M = compose(self.M, affine(cx, cy, scale, rot, ax, ay, w, h))
		return place(dst, layer, M, opacity, blur)


# Shapes ------------------------------------------------------------------------------


def rounded_rect(w, h, r, fill, outline=None, width=0, ss=2):
	"""Antialiased rounded rectangle (supersampled) as a premultiplied layer."""
	img = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
	ImageDraw.Draw(img).rounded_rectangle(
		(0, 0, w * ss - 1, h * ss - 1), r * ss, fill=fill, outline=outline, width=width * ss
	)
	return pil_to_layer(img.resize((w, h), Image.LANCZOS))


def radial(w, h, cx, cy, rx, ry=None, power=2.0):
	ry = rx if ry is None else ry
	y, x = np.mgrid[0:h, 0:w].astype(np.float32)
	d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
	return np.exp(-d * power).astype(np.float32)


def resample_path(pts, n):
	"""Resample a polyline to n points evenly by arc length; returns (points, total length)."""
	pts = np.asarray(pts, np.float32)
	d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
	if d[-1] <= 1e-6:
		return np.repeat(pts[:1], n, axis=0), 0.0
	s = np.linspace(0, d[-1], n)
	x = np.interp(s, d, pts[:, 0])
	y = np.interp(s, d, pts[:, 1])
	return np.stack([x, y], 1).astype(np.float32), float(d[-1])


def bezier(p0, p1, p2, p3, n=80):
	t = np.linspace(0, 1, n, dtype=np.float32)[:, None]
	p0, p1, p2, p3 = (np.asarray(p, np.float32) for p in (p0, p1, p2, p3))
	return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def to_uint8(rgb):
	return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
