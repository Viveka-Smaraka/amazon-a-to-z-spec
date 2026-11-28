"""3D bits drawn by projection: the night city with the delivery route (S4) and the doorstep
with the kraft box (S5)."""

import math
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core import font, pil_to_layer


class Cam3D:
	"""Orbit camera: z is up, pitch is the angle above the ground (90 = straight down)."""

	def __init__(self, W, H, target, yaw, pitch, dist, fov=40.0, shift=(0.0, 0.0)):
		self.W, self.H = W, H
		self.f = (H / 2) / math.tan(math.radians(fov) / 2) if W >= H else (W / 2) / math.tan(math.radians(fov) / 2)
		y, p = math.radians(yaw), math.radians(min(89.5, pitch))
		t = np.asarray(target, np.float64)
		self.eye = t + dist * np.array([math.cos(p) * math.sin(y), -math.cos(p) * math.cos(y), math.sin(p)])
		fwd = t - self.eye
		self.fwd = fwd / np.linalg.norm(fwd)
		right = np.cross(self.fwd, [0, 0, 1.0])
		self.right = right / np.linalg.norm(right)
		self.up = np.cross(self.right, self.fwd)
		self.shift = shift

	def project(self, P):
		P = np.asarray(P, np.float64).reshape(-1, 3)
		v = P - self.eye
		x, y, z = v @ self.right, v @ self.up, v @ self.fwd
		z = np.maximum(z, 1e-3)
		sx = self.W / 2 + self.shift[0] + self.f * x / z
		sy = self.H / 2 + self.shift[1] - self.f * y / z
		return np.stack([sx, sy], 1).astype(np.float32), z

	def depth(self, P):
		return np.atleast_1d((np.asarray(P, np.float64).reshape(-1, 3) - self.eye) @ self.fwd)


# City -----------------------------------------------------------------------------------

BLOCK, STREET = 100.0, 38.0
PITCH = BLOCK + STREET
N = 6  # blocks from centre in each direction


@lru_cache(maxsize=2)
def city_buildings(n=N):
	"""[(x0, y0, x1, y1, height, delay, seed)] for every building."""
	rng = np.random.default_rng(21)
	out = []
	for i in range(-n, n + 1):
		for j in range(-n, n + 1):
			bx, by = i * PITCH, j * PITCH
			cut = rng.integers(1, 4)
			parts = [(0, 0, 1, 1)]
			if cut >= 2:
				m = rng.uniform(0.35, 0.65)
				parts = [(0, 0, m, 1), (m, 0, 1, 1)]
			if cut == 3:
				m2 = rng.uniform(0.35, 0.65)
				a = parts.pop()
				parts += [(a[0], 0, a[2], m2), (a[0], m2, a[2], 1)]
			dist = math.hypot(i, j)
			for (u0, v0, u1, v1) in parts:
				g = 4.0
				x0 = bx - BLOCK / 2 + u0 * BLOCK + g
				x1 = bx - BLOCK / 2 + u1 * BLOCK - g
				y0 = by - BLOCK / 2 + v0 * BLOCK + g
				y1 = by - BLOCK / 2 + v1 * BLOCK - g
				h = rng.uniform(14, 60) * (1.6 if dist < 2.5 else 1.0) * (1.4 if rng.random() < 0.12 else 1.0)
				out.append((x0, y0, x1, y1, h, dist * 0.05 + rng.uniform(0, 0.12), int(rng.integers(1 << 30))))
	return out


def street_x(i):
	return i * PITCH + PITCH / 2


ROUTE_NODES = [(-4.5, -4.5), (-4.5, -1.5), (-1.5, -1.5), (-1.5, 1.5), (2.5, 1.5), (2.5, 3.0)]
HOME = (2.5 * PITCH + 0.0, 3.0 * PITCH)


def route_world(z=1.5, step=6.0):
	pts = []
	nodes = [(u * PITCH, v * PITCH) for (u, v) in ROUTE_NODES]
	# nodes sit on street centrelines: offset by half a pitch so they run between blocks
	nodes = [(x + PITCH / 2 * (1 if x >= 0 else 1), y + PITCH / 2) for (x, y) in nodes]
	for (x0, y0), (x1, y1) in zip(nodes, nodes[1:]):
		n = max(2, int(math.hypot(x1 - x0, y1 - y0) / step))
		for k in range(n):
			t = k / n
			pts.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, z))
	pts.append((*nodes[-1], z))
	return np.array(pts), nodes[-1]


def draw_city(W, H, cam, rise=1.0, window_on=1.0, n=N):
	"""Returns an RGB float32 image of the city (ground, streets, buildings, windows)."""
	img = np.zeros((H, W, 3), np.uint8)
	img[:] = (9, 11, 14)
	# streets: lighter strips between blocks
	ext = (n + 1) * PITCH
	for k in range(-n - 1, n + 1):
		s = street_x(k)
		for quad in (
			[(s - STREET / 2, -ext, 0), (s + STREET / 2, -ext, 0), (s + STREET / 2, ext, 0), (s - STREET / 2, ext, 0)],
			[(-ext, s - STREET / 2, 0), (ext, s - STREET / 2, 0), (ext, s + STREET / 2, 0), (-ext, s + STREET / 2, 0)],
		):
			p, z = cam.project(quad)
			if (z > 1).all():
				cv2.fillConvexPoly(img, np.round(p * 16).astype(np.int32), (24, 20, 17), cv2.LINE_AA, 4)
		# faint centre lines
		for a, b in (((s, -ext, 0.2), (s, ext, 0.2)), ((-ext, s, 0.2), (ext, s, 0.2))):
			p, z = cam.project([a, b])
			if (z > 1).all():
				cv2.line(img, tuple(np.round(p[0] * 16).astype(int)), tuple(np.round(p[1] * 16).astype(int)), (40, 34, 28), 1, cv2.LINE_AA, 4)
	blds = city_buildings(n)
	order = sorted(blds, key=lambda b: -cam.depth([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0])[0])
	for (x0, y0, x1, y1, h, delay, seed) in order:
		hh = h * max(0.02, min(1.0, (rise - delay) / 0.55)) if rise < 1.6 else h
		hh = max(0.6, hh)
		top = [(x0, y0, hh), (x1, y0, hh), (x1, y1, hh), (x0, y1, hh)]
		bot = [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]
		faces = []
		for k in range(4):
			a, b = k, (k + 1) % 4
			quad = [bot[a], bot[b], top[b], top[a]]
			mid = np.mean(quad, 0)
			nrm = np.array([[0, -1, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]][k], float)
			if (cam.eye - mid) @ nrm > 0:
				faces.append((quad, k, nrm))
		for quad, k, nrm in faces:
			p, z = cam.project(quad)
			if (z <= 1).any():
				continue
			shade = 0.55 + 0.25 * max(0, nrm @ np.array([-0.4, -0.7, 0.0]))
			col = (int(22 * shade + 6), int(20 * shade + 6), int(17 * shade + 6))
			cv2.fillConvexPoly(img, np.round(p * 16).astype(np.int32), col, cv2.LINE_AA, 4)
			# windows
			if window_on > 0 and hh > 8:
				rng = np.random.default_rng(seed + k)
				rows = int(hh / 7)
				length = abs(quad[1][0] - quad[0][0]) + abs(quad[1][1] - quad[0][1])
				cols = max(1, int(length / 8))
				lit = rng.random((rows, cols)) < 0.28
				if lit.any():
					rr, cc = np.nonzero(lit)
					u = (cc + 0.5) / cols
					v = (rr + 0.6) / rows
					A, B = np.array(quad[0]), np.array(quad[1])
					P = A[None, :] + (B - A)[None, :] * u[:, None]
					P[:, 2] = v * hh
					q, zz = cam.project(P)
					warm = rng.random(len(q)) < 0.75
					for (sx, sy), w_ in zip(q, warm):
						c = (120, 200, 255) if w_ else (255, 225, 190)  # BGR-ish swapped below
						cv2.circle(img, (int(sx * 4), int(sy * 4)), 4, c, -1, cv2.LINE_AA, 2)
		p, z = cam.project(top)
		if (z > 1).all():
			cv2.fillConvexPoly(img, np.round(p * 16).astype(np.int32), (38, 33, 29), cv2.LINE_AA, 4)
	return img[..., ::-1].astype(np.float32) / 255.0  # cv2 drew BGR


def home_pin(scale=1.0):
	s = int(120 * scale) + 4
	img = Image.new("RGBA", (s, int(s * 1.35)), (0, 0, 0, 0))
	d = ImageDraw.Draw(img)
	r = s * 0.42
	cx = s / 2
	d.ellipse((cx - r, s * 0.08, cx + r, s * 0.08 + 2 * r), fill="#FF9900")
	d.polygon([(cx - r * 0.72, s * 0.08 + r * 1.55), (cx + r * 0.72, s * 0.08 + r * 1.55), (cx, s * 1.3)], fill="#FF9900")
	# little house
	hx, hy, hw = cx, s * 0.08 + r, r * 0.55
	d.polygon([(hx - hw, hy), (hx, hy - hw * 0.9), (hx + hw, hy)], fill="#0F1111")
	d.rectangle((hx - hw * 0.7, hy, hx + hw * 0.7, hy + hw * 0.8), fill="#0F1111")
	return pil_to_layer(img)


# Doorstep and box -----------------------------------------------------------------------

BOX_W, BOX_D, BOX_H = 60.0, 46.0, 40.0
TEX = 600


@lru_cache(maxsize=4)
def kraft(face, w=TEX, h=None, seed=3):
	"""Kraft cardboard texture with fibres, edge darkening, soft dents; the top face carries tape."""
	h = h or int(w * (BOX_H / BOX_W if face == "front" else BOX_D / BOX_W if face == "top" else BOX_H / BOX_D))
	rng = np.random.default_rng(seed + hash(face) % 100)
	base = np.array([0.72, 0.53, 0.33], np.float32)
	noise = rng.normal(0, 1, (h // 4 + 1, w // 4 + 1)).astype(np.float32)
	noise = cv2.resize(cv2.GaussianBlur(noise, (0, 0), 1.2), (w, h))
	fibres = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=6, sigmaY=0.6)
	t = base[None, None, :] * (1 + 0.05 * noise[..., None] + 0.04 * fibres[..., None])
	yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
	edge = np.minimum.reduce([xx, yy, w - 1 - xx, h - 1 - yy]) / (0.06 * w)
	t *= (0.86 + 0.14 * np.clip(edge, 0, 1))[..., None]
	for _ in range(3):  # soft dents
		cx, cy, r = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h, rng.uniform(0.05, 0.12) * w
		t *= (1 - 0.06 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))[..., None]
	if face == "top":  # packing tape along the seam
		band = (np.abs(xx - w / 2) < w * 0.09).astype(np.float32)
		band = cv2.GaussianBlur(band, (0, 0), 1.0)
		t = t * (1 - band[..., None] * 0.25) + band[..., None] * np.array([0.80, 0.66, 0.45]) * 0.25
		seam = (np.abs(xx - w / 2) < 1.2).astype(np.float32)
		t *= (1 - 0.35 * seam)[..., None]
	a = np.ones((h, w, 1), np.float32)
	return np.concatenate([np.clip(t, 0, 1), a], -1)


def box_corners(lift=0.0, squash=0.0):
	"""8 world corners of the box resting on z=lift (bottom face), with a little squash on landing."""
	hw, hd = BOX_W / 2 * (1 + squash * 0.04), BOX_D / 2 * (1 + squash * 0.04)
	h = BOX_H * (1 - squash * 0.06)
	z0, z1 = lift, lift + h
	return {
		"bfl": (-hw, -hd, z0), "bfr": (hw, -hd, z0), "bbr": (hw, hd, z0), "bbl": (-hw, hd, z0),
		"tfl": (-hw, -hd, z1), "tfr": (hw, -hd, z1), "tbr": (hw, hd, z1), "tbl": (-hw, hd, z1),
	}


def face_point(c, face, u, v):
	"""World point at (u, v) on a face: u left->right, v top->bottom as seen from outside."""
	if face == "front":
		tl, tr, bl = np.array(c["tfl"]), np.array(c["tfr"]), np.array(c["bfl"])
	elif face == "right":
		tl, tr, bl = np.array(c["tfr"]), np.array(c["tbr"]), np.array(c["bfr"])
	else:  # top: far edge at v=0
		tl, tr, bl = np.array(c["tbl"]), np.array(c["tbr"]), np.array(c["tfl"])
	return tl + (tr - tl) * u + (bl - tl) * v


def smile_on_face(c, smile_uv):
	"""World polyline of the box smile, given (u, v) points on the front face."""
	return np.array([face_point(c, "front", u, v) for u, v in smile_uv]) + np.array([0, -0.3, 0])


@lru_cache(maxsize=2)
def door_backdrop(W, H):
	"""Night doorstep wall and door, as an RGB float image (camera-independent backdrop)."""
	img = Image.new("RGB", (W, H), (10, 10, 11))
	d = ImageDraw.Draw(img)
	cx = W / 2
	dw, dh = W * 0.30 if W > H else W * 0.56, H * 0.78 if W > H else H * 0.52
	top = H * 0.06 if W > H else H * 0.18
	d.rectangle((cx - dw / 2 - 26, top - 26, cx + dw / 2 + 26, top + dh), fill=(26, 22, 19))
	d.rectangle((cx - dw / 2, top, cx + dw / 2, top + dh), fill=(33, 24, 18))
	for i in range(2):
		for j in range(3):
			x0 = cx - dw / 2 + dw * (0.1 + i * 0.42)
			y0 = top + dh * (0.06 + j * 0.31)
			d.rectangle((x0, y0, x0 + dw * 0.38, y0 + dh * 0.27), outline=(48, 36, 27), width=4)
	d.ellipse((cx + dw * 0.36, top + dh * 0.52, cx + dw * 0.41, top + dh * 0.555), fill=(160, 130, 90))
	arr = np.asarray(img, np.float32) / 255
	yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
	porch = np.exp(-(((xx - cx + dw * 0.05) / (W * 0.35)) ** 2 + ((yy - top) / (H * 0.45)) ** 2))
	arr = arr * (0.55 + 0.9 * porch[..., None]) + porch[..., None] * np.array([0.10, 0.06, 0.02]) * 0.6
	return np.clip(arr, 0, 1).astype(np.float32)


def draw_floor(canvas, cam, light=1.0):
	"""Wooden boards from the door to the camera; returns the board-gap lines (world) for the light."""
	H, W = canvas.shape[:2]
	img = np.zeros((H, W, 3), np.uint8)
	gaps = []
	for k in range(-12, 4):
		y0, y1 = k * 14.0, (k + 1) * 14.0
		quad = [(-400, y0, 0), (400, y0, 0), (400, y1, 0), (-400, y1, 0)]
		p, z = cam.project(quad)
		if (z <= 1).any():
			continue
		tone = 0.85 + 0.15 * ((k * 37) % 5) / 4
		col = (int(26 * tone), int(36 * tone), int(52 * tone))  # BGR warm brown
		cv2.fillConvexPoly(img, np.round(p * 16).astype(np.int32), col, cv2.LINE_AA, 4)
		a, b = cam.project([(-400, y0, 0.1), (400, y0, 0.1)])[0]
		cv2.line(img, tuple((a * 16).astype(int)), tuple((b * 16).astype(int)), (8, 10, 13), 2, cv2.LINE_AA, 4)
		gaps.append(y0)
	rgb = img[..., ::-1].astype(np.float32) / 255
	mask = rgb.sum(-1, keepdims=True) > 0
	ys = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
	rgb = rgb * (0.6 + 0.8 * ys) * light
	canvas[..., :3] = np.where(mask, rgb, canvas[..., :3])
	return gaps


@lru_cache(maxsize=2)
def notification(w):
	"""iOS-style banner: Delivered."""
	s = w / 760
	h = int(150 * s)
	img = Image.new("RGBA", (int(w), h), (0, 0, 0, 0))
	d = ImageDraw.Draw(img)
	d.rounded_rectangle((0, 0, w - 1, h - 1), int(40 * s), fill=(38, 38, 40, 235))
	ic = int(80 * s)
	x0, y0 = int(28 * s), (h - ic) // 2
	d.rounded_rectangle((x0, y0, x0 + ic, y0 + ic), int(18 * s), fill="#FF9900")
	# a plain box glyph on the icon (not a logo)
	bx, by, bw = x0 + ic * 0.22, y0 + ic * 0.3, ic * 0.56
	d.rectangle((bx, by, bx + bw, by + bw * 0.75), outline="#0F1111", width=max(2, int(5 * s)))
	d.line((bx, by + bw * 0.25, bx + bw, by + bw * 0.25), fill="#0F1111", width=max(2, int(4 * s)))
	tx = x0 + ic + int(26 * s)
	d.text((tx, int(30 * s)), "Delivered", font=font(34 * s, "Semibold"), fill="#FFFFFF")
	d.text((tx, int(78 * s)), "Your package was left at the front door.", font=font(28 * s, "Regular"), fill="#D0D0D4")
	d.text((w - int(90 * s), int(32 * s)), "now", font=font(26 * s, "Regular"), fill="#A0A0A6")
	return pil_to_layer(img)


@lru_cache(maxsize=4)
def glass_card(w, step):
	"""'Arriving today' card with a 4-step tracker; `step` 0..4 = steps done (x10 for the active fill)."""
	s = w / 620
	h = int(250 * s)
	img = Image.new("RGBA", (int(w), h), (0, 0, 0, 0))
	d = ImageDraw.Draw(img)
	d.rounded_rectangle((0, 0, w - 1, h - 1), int(32 * s), fill=(255, 255, 255, 34), outline=(255, 255, 255, 70), width=2)
	d.text((int(34 * s), int(28 * s)), "Arriving today", font=font(44 * s, "Bold"), fill="#FFFFFF")
	d.text((int(34 * s), int(88 * s)), "Out for delivery · 2 stops away", font=font(26 * s, "Regular"), fill="#E2E2E2")
	labels = ["Ordered", "Shipped", "Out for delivery", "Arriving"]
	y = int(170 * s)
	x0, x1 = int(50 * s), int(w - 50 * s)
	d.line((x0, y, x1, y), fill=(255, 255, 255, 70), width=max(2, int(5 * s)))
	done = step / 10
	d.line((x0, y, x0 + (x1 - x0) * min(1, done / 3), y), fill="#FF9900", width=max(2, int(5 * s)))
	for i in range(4):
		x = x0 + (x1 - x0) * i / 3
		on = done >= i
		r = int(12 * s)
		d.ellipse((x - r, y - r, x + r, y + r), fill="#FF9900" if on else (90, 90, 90, 255))
		f = font(20 * s, "Semibold" if on else "Regular")
		tw = f.getlength(labels[i])
		d.text((min(max(x - tw / 2, 6), w - tw - 6), y + int(22 * s)), labels[i], font=f, fill="#FFFFFF" if on else "#A8A8A8")
	return pil_to_layer(img)
