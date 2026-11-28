"""From A to Z: one continuous shot, built frame by frame from the beat sheet (seconds)."""

import math
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

import ui
import world
from assets import LETTER_A, LETTER_Z, LOGO_W, WORDMARK_BOTTOM, logo_scaled, smile_path
from core import (
	ORANGE,
	SQUID,
	STAGE,
	Camera,
	affine,
	bezier,
	compose,
	ease_in,
	ease_in_out,
	ease_out,
	ease_out_back,
	font,
	lerp,
	over,
	place,
	place_quad,
	pil_to_layer,
	resample_path,
	seg,
	smooth,
	text_layer,
	to_uint8,
)
from light import draw_light, glow_dot

DURATION = 21.2
SIGNATURE = "Built entirely in code"
DISCLAIMER = "Spec ad · not affiliated with Amazon"

LAYOUTS = {
	"16x9": dict(
		W=1920, H=1080, logo_w=900, phone_scale=0.50, phone_y=0.0, fan=dict(dx=330, dy=26, z=-160, rot=17, lift=-40),
		type_size=150, lines=None, card_scale=1.0, buy_zoom=1.75, glass=(0.06, 0.70, 560), notif_w=780,
		push_zoom=1.32, door_dist=235, door_fov=34, search_zoom=1.9,
	),
	"9x16": dict(
		W=1080, H=1920, logo_w=760, phone_scale=0.78, phone_y=0.02, fan=dict(dx=175, dy=190, z=-140, rot=11, lift=-30),
		type_size=150, a2z_size=118, lines=2, card_scale=1.0, buy_zoom=1.45, glass=(0.08, 0.76, 880), notif_w=960,
		push_zoom=1.25, door_dist=300, door_fov=40, search_zoom=1.45,
	),
}


# Background ------------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _static_bg(W, H):
	y, x = np.mgrid[0:H, 0:W].astype(np.float32)
	base = np.ones((H, W, 3), np.float32) * STAGE
	squid = np.exp(-(((x / W) ** 2) / 0.10 + ((y / H) ** 2) / 0.18))[..., None]
	base = base * (1 - squid * 0.6) + SQUID * squid * 0.6
	r = np.sqrt(((x - W / 2) / W) ** 2 + ((y - H / 2) / H) ** 2)
	vign = np.clip(1.15 - r * 0.9, 0.55, 1.0)[..., None]
	return base, vign


@lru_cache(maxsize=2)
def _grain(W, H):
	rng = np.random.default_rng(5)
	return [rng.normal(0, 1, (H, W, 1)).astype(np.float32) for _ in range(6)]


def background(t, W, H):
	base, _ = _static_bg(W, H)
	w, h = W // 8, H // 8
	cx = 0.5 + 0.12 * math.sin(t * 0.35) + 0.05 * math.sin(t * 1.1)
	cy = 0.58 + 0.08 * math.cos(t * 0.27)
	breathe = 0.85 + 0.15 * math.sin(t * 1.3)
	yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
	g = np.exp(-(((xx / w - cx) / 0.45) ** 2 + ((yy / h - cy) / 0.55) ** 2)) * breathe
	g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
	amber = np.array([0.20, 0.10, 0.025], np.float32)
	out = np.zeros((H, W, 4), np.float32)
	out[..., :3] = base + g * amber * 0.55
	out[..., 3] = 1
	return out


def finish(canvas, t, W, H, blur=0.0):
	rgb = canvas[..., :3]
	if blur > 0.4:
		rgb = cv2.GaussianBlur(rgb, (0, 0), blur)
	_, vign = _static_bg(W, H)
	rgb = rgb * vign
	# soft highlight roll-off so the light blooms instead of clipping
	knee = 0.8
	hi = rgb > knee
	rgb = np.where(hi, knee + (1 - knee) * (1 - np.exp(-(rgb - knee) / (1 - knee))), rgb)
	g = _grain(W, H)[int(t * 24) % 6]
	rgb = rgb + g * 0.012
	return to_uint8(rgb)


# Logo placement and the smile line -----------------------------------------------------


def logo_geom(L, cx=None, cy=None, scale=1.0):
	"""Top-left, pixel scale and the smile polyline (stage px) for the logo at (cx, cy)."""
	W, H = L["W"], L["H"]
	cx = W / 2 if cx is None else cx
	cy = H / 2 if cy is None else cy
	lw = L["logo_w"] * scale
	s = lw / LOGO_W
	lh = 1092 * s
	x0, y0 = cx - lw / 2, cy - lh / 2
	smile = smile_path() * s + (x0, y0)
	return x0, y0, s, smile


def draw_logo(canvas, cam, L, cx, cy, scale=1.0, wordmark=1.0, smile=1.0, reveal=1.0, blur=0.0, opacity=1.0):
	"""Official logo, only moved/scaled/faded/masked. reveal: a->z wipe of the wordmark (0..1)."""
	W, H = L["W"], L["H"]
	lw = int(round(L["logo_w"] * scale * cam.zoom))
	if lw < 8:
		return
	x0, y0, s, _ = logo_geom(L, cx, cy, scale)
	tl = cam.pts([(x0, y0)])[0]
	if smile > 0:
		lay = logo_scaled("smile_orange", lw)
		place(canvas, lay, np.array([[1, 0, tl[0]], [0, 1, tl[1]]], np.float32), opacity * smile, blur)
	if wordmark > 0 and reveal > 0:
		lay = logo_scaled("wordmark_white", lw)
		if reveal < 1:
			cut = int(lw * (LETTER_A[0] + (LOGO_W - LETTER_A[0]) * reveal) / LOGO_W)
			soft = max(2, int(lw * 0.02))
			ramp = np.clip((cut - np.arange(lay.shape[1])) / soft, 0, 1).astype(np.float32)
			lay = lay * ramp[None, :, None]
		place(canvas, lay, np.array([[1, 0, tl[0]], [0, 1, tl[1]]], np.float32), opacity * wordmark, blur)


def under_wordmark_path(L, cx, cy, scale=1.0):
	"""Straight path just under the wordmark from the start of 'a' to the end of 'z'."""
	x0, y0, s, _ = logo_geom(L, cx, cy, scale)
	y = y0 + (WORDMARK_BOTTOM + 30) * s
	return np.array([(x0 + LETTER_A[0] * s, y), (x0 + LETTER_Z[1] * s, y)], np.float32)


def morph(a, b, k, n=120):
	pa, _ = resample_path(a, n)
	pb, _ = resample_path(b, n)
	return pa + (pb - pa) * k


# Phone ------------------------------------------------------------------------------------


def phone_center(L, t):
	W, H = L["W"], L["H"]
	rise = seg(t, 1.75, 2.40)
	y_rest = H / 2 + L["phone_y"] * H
	y = lerp(H * 1.55, y_rest, ease_out_back(rise, 1.1)) if rise < 1 else y_rest
	return W / 2, y


def screen_to_stage(L, t, px, py):
	"""Point on the phone screen (screen px) -> stage px."""
	cx, cy = phone_center(L, t)
	s = L["phone_scale"]
	return cx + (px - ui.SW / 2) * s, cy + (py - ui.SH / 2) * s


def draw_phone(canvas, cam, L, t, screen_layer, cards_drawn_separately=False):
	cx, cy = phone_center(L, t)
	s = L["phone_scale"]
	scr = ui.masked_screen(screen_layer)
	cam.place(canvas, scr, cx, cy, s)
	cam.place(canvas, ui.phone_body(), cx, cy, s)


def field_line(L, t):
	x0, y0, x1, y1 = ui.FIELD_BOX
	a = screen_to_stage(L, t, x0 + 24, y1 + 2)
	b = screen_to_stage(L, t, x1 - 24, y1 + 2)
	return np.array([a, b], np.float32)


# Cards in 3D --------------------------------------------------------------------------------

FOCAL = 1400.0


def quad3d(cx, cy, cz, w, h, rot_y=0.0, rot_x=0.0, origin=(0, 0)):
	ry, rx = math.radians(rot_y), math.radians(rot_x)
	corners = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], np.float32)
	Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]], np.float32)
	Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]], np.float32)
	P = corners @ (Ry @ Rx).T + (cx - origin[0], cy - origin[1], cz)
	k = FOCAL / (FOCAL + P[:, 2])
	return np.stack([origin[0] + P[:, 0] * k, origin[1] + P[:, 1] * k], 1)


def card_state(L, t, i):
	"""(stage quad, depth, opacity) of result card i."""
	s = L["phone_scale"]
	sx, sy = ui.card_slots()[i]
	px, py = screen_to_stage(L, t, sx + ui.CARD_W / 2, sy + ui.CARD_H / 2)
	w, h = ui.CARD_W * s, ui.CARD_H * s
	f = L["fan"]
	W, H = L["W"], L["H"]
	order = [0, 1, 2, 3, 4, 5]
	slot = [0, -1, 1, -2, 2, 3][i]  # card 1 in the middle, the others either side
	if L["W"] >= L["H"]:
		slot = [0, -1, 1, -2, 2, 3][i] if i < 5 else -3
		fx = W / 2 + slot * f["dx"]
		fy = H / 2 + abs(slot) * f["dy"] + f["lift"]
		fz = f["z"] + abs(slot) * 90
		frot = -slot * f["rot"]
		fscale = 1.25
	else:
		grid = [(0, 0), (-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2)][i]
		fx = W / 2 + grid[0] * f["dx"] * 1.6
		fy = H / 2 + grid[1] * f["dy"] * 1.5 + f["lift"]
		fz = f["z"] + (abs(grid[0]) + abs(grid[1])) * 70
		frot = -grid[0] * f["rot"]
		fscale = 1.05
	lift = ease_in_out(seg(t, 3.40 + i * 0.05, 4.37 - (5 - i) * 0.02))
	land = seg(t, 4.80, 5.12)  # S3: card 1 grows back into the screen, the rest fall away
	cx, cy = lerp(px, fx, lift), lerp(py, fy, lift)
	cz = lerp(0, fz, lift) - math.sin(lift * math.pi) * 120
	rot = lerp(0, frot, lift)
	ww, hh = lerp(w, w * fscale, lift), lerp(h, h * fscale, lift)
	opacity = 1.0
	if land > 0:
		if i == 0:
			k = ease_in_out(land)
			scx, scy = phone_center(L, t)
			cx, cy, cz, rot = lerp(cx, scx, k), lerp(cy, scy, k), lerp(cz, 0, k), lerp(rot, 0, k)
			ww, hh = lerp(ww, ui.SW * s, k), lerp(hh, ui.SH * s, k)
		else:
			k = ease_in(land, 2)
			cy += k * H * 0.5
			cz += k * 600
			opacity = 1 - k
	quad = quad3d(cx, cy, cz, ww, hh, rot, lerp(0, 4, lift), origin=(W / 2, H / 2))
	return quad, cz, opacity


# Scenes ----------------------------------------------------------------------------------------


def scene_logo_open(canvas, t, L):
	"""S1 0.00-1.60 the slam, then the a->z reveal, then rest. Also S2's rise-away (to 2.1)."""
	W, H = L["W"], L["H"]
	shake = 0.0
	if 0.17 <= t < 0.55:
		a = (1 - seg(t, 0.17, 0.55)) ** 2 * 16
		shake = a
	cam = Camera(W, H, zoom=1.0 + 0.02 * seg(t, 0.67, 1.6), sx=shake * math.sin(t * 91), sy=shake * math.cos(t * 77))
	rise = ease_in_out(seg(t, 1.60, 2.10))
	cy = H / 2 - rise * H * 0.42
	scale = 1 - 0.12 * rise
	opacity = 1 - seg(t, 1.75, 2.05)
	x0, y0, s, smile = logo_geom(L, None, cy, scale)
	smile_scr = cam.pts(smile)
	w = 9 * L["logo_w"] / 900 * cam.zoom
	if t < 0.17:
		k = ease_in(t / 0.17, 2.4)
		c = smile_scr.mean(0)
		for j, back in enumerate((0.0, 0.05, 0.11)):
			kk = max(0.0, k - back)
			sc = lerp(0.03, 1.0, kk)
			pts = c + (smile_scr - c) * sc + np.array([0, -H * 0.10 * (1 - kk)])
			draw_light(canvas, pts, 1.0, 1.0, w * max(0.25, sc), intensity=(0.45 + 0.8 * kk) * (1 - j * 0.32), strands=7 if j == 0 else 0, seed=j + 1)
	elif t < 0.67:
		slam = 1 - seg(t, 0.17, 0.42)
		cool = seg(t, 0.23, 0.67)
		draw_logo(canvas, cam, L, None, cy, scale, wordmark=1.0, smile=ease_in_out(cool), reveal=ease_in_out(seg(t, 0.23, 0.67)))
		draw_light(canvas, smile_scr, 1.0, 1.0, w, intensity=(1 - cool) * (1 + 1.2 * slam), hot=0.6 + slam)
		# shards
		if t < 0.6:
			rng = np.random.default_rng(11)
			age = t - 0.17
			for _ in range(34):
				i = rng.integers(len(smile_scr))
				p = smile_scr[i]
				ang = rng.uniform(-math.pi, 0) if rng.random() < 0.7 else rng.uniform(0, math.pi)
				v = rng.uniform(300, 1300) * cam.zoom
				a, b = p + np.array([math.cos(ang), math.sin(ang)]) * v * age, p + np.array([math.cos(ang), math.sin(ang)]) * v * (age + 0.03)
				fade = max(0.0, 1 - age / rng.uniform(0.18, 0.42))
				if fade > 0:
					draw_light(canvas, np.array([a, b]), 1, 1, w * 0.35, intensity=fade * 0.9, glow=0.6, head_flare=0.3)
		# the reveal light runs a->z just under the wordmark
		run = seg(t, 0.23, 0.67)
		if 0 < run < 1:
			path = cam.pts(under_wordmark_path(L, None, cy, scale))
			draw_light(canvas, path, ease_in_out(run), 0.22, w * 0.55, intensity=0.95)
	else:
		draw_logo(canvas, cam, L, None, cy, scale, opacity=opacity)
	return cam, smile_scr


def scene_phone(canvas, t, L):
	"""S2 1.60-4.80 search and cards; S3 4.80-7.20 one tap."""
	W, H = L["W"], L["H"]
	# camera: push toward card 1 (4.3-4.8), back to the phone, then glide to Buy Now, then fly through
	cam = Camera(W, H)
	q0, _, _ = card_state(L, min(t, 4.79), 0)
	c1 = q0.mean(0)
	push = ease_in_out(seg(t, 4.30, 4.80)) * (1 - ease_in_out(seg(t, 4.80, 5.15)))
	bx0, by0, bx1, by1 = ui.BUY_BOX
	buy_c = screen_to_stage(L, t, (bx0 + bx1) / 2, (by0 + by1) / 2)
	glide = ease_in_out(seg(t, 5.15, 5.50))
	fly = seg(t, 6.75, 7.20)
	search = ease_in_out(seg(t, 2.42, 2.78)) * (1 - ease_in_out(seg(t, 3.28, 3.62)))
	sfx, sfy = screen_to_stage(L, t, ui.SW / 2, 470)
	zoom = lerp(1.0, L["search_zoom"], search)
	zoom = lerp(zoom, L["push_zoom"], push)
	zoom = lerp(zoom, L["buy_zoom"], glide)
	cx, cy = lerp(W / 2, sfx, search), lerp(H / 2, sfy, search)
	cx, cy = lerp(cx, c1[0], push), lerp(cy, c1[1], push)
	cx, cy = lerp(cx, buy_c[0], glide), lerp(cy, buy_c[1] - H * 0.06 / L["buy_zoom"], glide)
	if fly > 0:
		f = ease_in(fly, 2.6)
		sc = screen_to_stage(L, t, bx1 - 70, (by0 + by1) / 2)  # where the line left the button
		cx, cy = lerp(cx, sc[0], ease_in_out(fly)), lerp(cy, sc[1], ease_in_out(fly))
		zoom *= 1 + f * 9
	land_bump = math.exp(-((t - 2.40) / 0.05) ** 2) * 6 if 2.3 < t < 2.6 else 0
	drift = 0.006 * math.sin(t * 0.9)
	cam = Camera(W, H, cx, cy - land_bump, zoom * (1 + drift), roll=0.4 * math.sin(t * 0.5))
	# screen content
	if t < 3.30:
		typed = int(len(ui.QUERY) * seg(t, 2.50, 3.30) + 1e-6)
		rows = 0 if typed < 3 else min(4, 1 + (typed - 3) // 3)
		screen = ui.search_screen(typed, int(t * 2.2) % 2 == 0 or 2.5 < t < 3.3, rows)
	elif t < 4.80:
		screen = ui.results_screen()
	else:
		fill = ease_in_out(seg(t, 5.50, 5.97))
		screen = ui.product_screen(int(round(fill * 100)))
	ps = L["phone_scale"]
	pcx, pcy = phone_center(L, t)
	if t >= 4.80:
		k = seg(t, 4.80, 5.12)
		if k < 1:  # card 1 grows into the product page: show results bg underneath, fading
			screen = screen * ease_in_out(k) + ui.results_screen() * (1 - ease_in_out(k))
	# toast and tap ripple are part of the screen
	if t >= 6.03:
		screen = screen.copy()
		rk = seg(t, 6.03, 6.45)
		if rk < 1:
			bx, by = (bx0 + bx1) / 2 + 120, (by0 + by1) / 2
			img = Image.new("L", (ui.SW, ui.SH), 0)
			r = 24 + rk * 150
			ImageDraw.Draw(img).ellipse((bx - r, by - r, bx + r, by + r), outline=int(200 * (1 - rk)), width=int(10 * (1 - rk)) + 2)
			a = np.asarray(img, np.float32)[..., None] / 255
			screen[..., :3] = screen[..., :3] * (1 - a) + a
		tk = ease_out(seg(t, 6.10, 6.35)) * (1 - ease_in(seg(t, 6.95, 7.10)))
		if tk > 0:
			ty = lerp(1460, 1300, tk)
			over(screen, ui.toast(), 40, int(ty), opacity=min(1, tk * 1.4))
	# phone press on tap
	press = math.exp(-((t - 6.05) / 0.05) ** 2) * 0.012 if 5.95 < t < 6.2 else 0
	scr = ui.masked_screen(screen)
	cam.place(canvas, scr, pcx, pcy, ps * (1 - press))
	cam.place(canvas, ui.phone_body(), pcx, pcy, ps * (1 - press))
	w = 7 * cam.zoom * (L["phone_scale"] / 0.47) ** 0.5
	# a light copy peels off the rising logo and becomes the search field's focus line
	if 1.66 <= t < 2.42:
		k = ease_in_out(seg(t, 1.68, 2.40))
		rise = ease_in_out(seg(t, 1.60, 2.10))
		_, _, _, smile = logo_geom(L, None, H / 2 - rise * H * 0.42, 1 - 0.12 * rise)
		src = Camera(W, H, zoom=1.02).pts(smile)
		dst = cam.pts(field_line(L, t))
		draw_light(canvas, morph(src, dst, k), 1.0, 1.0, w * lerp(1.0, 0.5, k), intensity=0.95)
	# the line as the search field's focus line (2.40-3.40)
	if 2.38 <= t < 3.45:
		fl = cam.pts(field_line(L, t))
		draw_light(canvas, fl, 1.0, 1.0, w * 0.5, intensity=0.9 * (1 - seg(t, 3.30, 3.45)), head_flare=0.6)
	# cards
	if 3.30 <= t < 5.20:
		states = [(i, *card_state(L, t, i)) for i in range(6)]
		for i, quad, z, op in sorted(states, key=lambda s: -s[2]):
			if i == 0 and t >= 5.12:
				continue
			shadow = seg(t, 3.4, 3.9)
			q = cam.pts(quad)
			if shadow > 0 and op > 0:
				sh = np.zeros((ui.CARD_H, ui.CARD_W, 4), np.float32)
				sh[..., 3] = 0.45 * shadow * op
				place_quad(canvas, sh, q + (12, 24), blur=14 * cam.zoom)
			place_quad(canvas, ui.result_card(i), q, opacity=op)
		# the line traces card 1
		tr = seg(t, 3.95, 4.55)
		if tr > 0 and t < 4.95:
			q = cam.pts(card_state(L, t, 0)[0])
			loop = np.vstack([q[3], q[0], q[1], q[2], q[3]])
			draw_light(canvas, loop, ease_in_out(tr), 0.55 + 0.45 * tr, w * 0.6, intensity=1.0 - seg(t, 4.75, 4.95))
	# Buy Now fill: the line is the fill's leading edge (5.50-5.97), then it shoots out
	fill = seg(t, 5.50, 5.97)
	if 5.45 < t < 6.95:
		yb = (by0 + by1) / 2
		a = cam.pts([screen_to_stage(L, t, bx0 + 30, yb), screen_to_stage(L, t, bx1 - 30, yb)])
		path = np.array([a[0], a[1]])
		inten = 1.0 if t < 6.03 else 0.65 + 0.35 * math.exp(-(t - 6.03) * 8)
		if t < 6.6:
			draw_light(canvas, path, max(0.02, ease_in_out(fill)), 0.55, w * 0.7, intensity=inten)
		else:  # shoots out of the button, up and toward the camera
			k = ease_in(seg(t, 6.6, 6.95), 2)
			out = bezier(a[1], a[1] + (W * 0.1, -H * 0.25), (W * 0.6, -H * 0.1), (W * 0.5, -H * 0.6))
			full = np.vstack([path, out])
			draw_light(canvas, full, 0.35 + 0.65 * k, 0.35, w * (0.7 + 2.5 * k), intensity=1.0, strands=4 if k > 0.3 else 0, seed=5)
	return cam


def city_cam(L, t):
	W, H = L["W"], L["H"]
	keys = [
		(7.20, (0, 0, 0), 0, 89, 2100),
		(8.60, (60, 60, 0), -28, 52, 1150),
		(9.60, (world.HOME[0] - 60, world.HOME[1] - 120, 0), -36, 42, 720),
		(10.0, (world.HOME[0], world.HOME[1], 20), -40, 38, 240),
	]
	for (t0, a0, y0, p0, d0), (t1, a1, y1, p1, d1) in zip(keys, keys[1:]):
		if t <= t1 or t1 == keys[-1][0]:
			k = ease_in_out(seg(t, t0, t1)) if t1 != 10.0 else ease_in(seg(t, t0, t1), 2)
			tgt = np.array(a0) + (np.array(a1) - np.array(a0)) * k
			near = 1.0 if W >= H else 0.72  # portrait: closer, so the city fills the tall frame
			return world.Cam3D(W, H, tgt, lerp(y0, y1, k), lerp(p0, p1, k), lerp(d0, d1, k) * near, fov=44 if W >= H else 62)


def scene_city(canvas, t, L):
	"""S4 7.20-10.00 the route."""
	W, H = L["W"], L["H"]
	cam = city_cam(L, t)
	rise = seg(t, 7.20, 8.30) * 1.5
	city = world.draw_city(W, H, cam, rise=rise, n=6 if W >= H else 10)
	canvas[..., :3] = city
	route, end = world.route_world()
	pts, z = cam.project(route)
	keep = z > 5
	pts = pts[keep]
	w = max(3.0, 2400 / cam.depth([*world.HOME, 0])[0] * 2.2) if True else 4
	w = float(np.clip(w, 3, 9)) * (L["W"] / 1920 if W >= H else 1.0)
	head = ease_in_out(seg(t, 7.55, 9.60))
	if len(pts) > 2 and head > 0:
		draw_light(canvas, pts, head, 1.0, w, intensity=1.0, fade_tail=False)
	# home pin
	pin = ease_out_back(seg(t, 9.55, 9.85), 2.0)
	if pin > 0:
		p, zz = cam.project([(end[0], end[1], 2)])
		sc = float(np.clip(900 / zz[0], 0.4, 2.2)) * pin * (1.0 if W >= H else 1.3)
		lay = world.home_pin(1.0)
		M = affine(p[0][0], p[0][1], sc, 0, 0.5, 0.97, lay.shape[1], lay.shape[0])
		glow_dot(canvas, p[0][0], p[0][1], 10 * sc, 0.8 * pin, ORANGE)
		place(canvas, lay, M)
	# glass card
	gk = ease_out(seg(t, 8.00, 8.45)) * (1 - seg(t, 9.70, 9.95))
	if gk > 0:
		gx, gy, gw = L["glass"]
		step = 20 if t < 8.6 else 25 if t < 9.2 else 30
		card = world.glass_card(gw, step)
		x, y = int(W * gx) if W >= H else int((W - gw) / 2), int(H * gy + (1 - gk) * 40)
		h_, w_ = card.shape[:2]
		x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w_), min(H, y + h_)
		if x1 > x0 and y1 > y0:  # frosted glass: blur what is behind it
			region = canvas[y0:y1, x0:x1, :3]
			a = card[y0 - y : y1 - y, x0 - x : x1 - x, 3:4] > 0
			blurred = cv2.GaussianBlur(region, (0, 0), 18) * 0.75
			canvas[y0:y1, x0:x1, :3] = np.where(a, region * (1 - gk) + blurred * gk, region)
		over(canvas, card, x, y, gk)
	return cam


def door_cam(L, t):
	W, H = L["W"], L["H"]
	k = smooth(seg(t, 10.0, 13.3))
	return world.Cam3D(W, H, (0, 8, 24), lerp(26, 18, k), lerp(17, 13, k), lerp(L["door_dist"], L["door_dist"] * 0.88, k), fov=L["door_fov"])


SMILE_UV = None


def box_smile_uv():
	"""The smile on the box face: the measured logo curve shape, normalised onto the front face."""
	global SMILE_UV
	if SMILE_UV is None:
		p = smile_path().copy()
		p -= p.min(0)
		p /= p.max(0)[0]
		u = 0.16 + p[:, 0] * 0.68
		v = 0.42 + p[:, 1] * 0.68  # p is already scaled by the curve's width
		SMILE_UV = np.stack([u, v], 1)
	return SMILE_UV


@lru_cache(maxsize=2)
def front_ink():
	"""Front-face texture with the printed smile (the line, cooled into ink)."""
	tex = world.kraft("front").copy()
	h, w = tex.shape[:2]
	uv = box_smile_uv()
	pts = (uv * (w, h) * 4).astype(np.int32)
	ink = np.zeros((h, w), np.uint8)
	cv2.polylines(ink, [pts], False, 255, int(w * 0.03), cv2.LINE_AA, 2)
	a = ink.astype(np.float32)[..., None] / 255 * 0.9
	tex[..., :3] = tex[..., :3] * (1 - a) + np.array([0.12, 0.08, 0.05]) * a
	return tex


def scene_door(canvas, t, L):
	"""S5 10.00-13.30 the door."""
	W, H = L["W"], L["H"]
	cam = door_cam(L, t)
	bd = world.door_backdrop(W, H)
	floor_far, _ = cam.project([(0, 60, 0)])
	shift = int(floor_far[0][1] - (H * 0.84 if W >= H else H * 0.70))
	M = np.float32([[1, 0, 0], [0, 1, shift]])
	canvas[..., :3] = cv2.warpAffine(bd, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
	world.draw_floor(canvas, cam)
	# box height: hover, descend, land (12.00) with a small squash
	if t < 11.4:
		lift = 30 + 3 * math.sin((t - 10.0) * 2 * math.pi * 0.8)
	elif t < 12.0:
		lift = lerp(30 + 3 * math.sin(1.4 * 2 * math.pi * 0.8), 0, ease_in(seg(t, 11.4, 12.0), 2.2))
	else:
		lift = 0
	squash = math.exp(-((t - 12.02) / 0.06) ** 2) if 11.9 < t < 12.3 else 0
	c = world.box_corners(lift, squash)
	# shadow grows and darkens as the box lands
	near = 1 - min(1.0, lift / 35)
	sp, _ = cam.project([(-world.BOX_W * 0.62, -world.BOX_D * 0.62, 0), (world.BOX_W * 0.62, -world.BOX_D * 0.62, 0), (world.BOX_W * 0.62, world.BOX_D * 0.62, 0), (-world.BOX_W * 0.62, world.BOX_D * 0.62, 0)])
	sh = np.zeros((64, 64, 4), np.float32)
	sh[..., 3] = 1
	sc = 1.25 - 0.25 * near
	ctr = sp.mean(0)
	place_quad(canvas, sh, ctr + (sp - ctr) * sc, opacity=0.35 + 0.45 * near, blur=(26 - 16 * near) * W / 1920)
	# faces
	P = {k: cam.project([v])[0][0] for k, v in c.items()}
	shade = {"top": 1.10, "front": 0.92, "right": 0.66}
	ink = seg(t, 10.83, 11.5)
	faces = {
		"top": [P["tbl"], P["tbr"], P["tfr"], P["tfl"]],
		"right": [P["tfr"], P["tbr"], P["bbr"], P["bfr"]],
		"front": [P["tfl"], P["tfr"], P["bfr"], P["bfl"]],
	}
	for name in ("top", "right", "front"):
		tex = world.kraft(name)
		if name == "front":
			tex = world.kraft("front") * (1 - ink) + front_ink() * ink
		lit = tex.copy()
		lit[..., :3] *= shade[name]
		place_quad(canvas, lit, np.array(faces[name]))
	# bevelled edges catch the light
	for a, b, s_ in (("tfl", "tfr", 0.5), ("tfr", "tbr", 0.3), ("tfr", "bfr", 0.25)):
		p0, p1 = P[a], P[b]
		cv2.line(canvas, tuple(np.round(p0 * 4).astype(int)), tuple(np.round(p1 * 4).astype(int)), (0.95 * s_ + 0.4, 0.8 * s_ + 0.3, 0.6 * s_ + 0.2, 1), max(1, int(2 * W / 1920)), cv2.LINE_AA, 2)
	# the light: along the boards, once around the box, then onto its face as the smile
	gap = -28.0
	floor_pts = [(x, gap, 0.3) for x in np.linspace(-260, -world.BOX_W / 2 - 4, 30)]
	fl, fr = np.array(c["bfl"]), np.array(c["bfr"])
	tl, tr = np.array(c["tfl"]), np.array(c["tfr"])
	off = np.array([0, -0.6, 0])
	edge = lambda a, b, n=14: [tuple(a + (b - a) * k + off) for k in np.linspace(0, 1, n)]
	wrap = edge(fl, fr) + edge(fr, tr) + edge(tr, tl) + edge(tl, fl + (tl - fl) * 0.45)
	smile_w = [tuple(p) for p in world.smile_on_face(c, box_smile_uv())]
	path3 = np.array(floor_pts + [tuple(fl + off)] + wrap + smile_w)
	pts, z = cam.project(path3)
	seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
	total = seg_len.sum()
	smile_len = np.linalg.norm(np.diff(pts[-len(smile_w):], axis=0), axis=1).sum()
	head = ease_in_out(seg(t, 10.0, 10.83))
	w = 6.0 * W / 1920 * (1.4 if W < H else 1.0)
	if head > 0 and t < 11.6:
		frac = smile_len / total
		tail = 0.30 if head < 1 else frac
		cool = seg(t, 10.83, 11.5)
		draw_light(canvas, pts, head, tail, w, intensity=1 - cool, hot=1 - cool * 0.8)
	# notification
	nk = ease_out(seg(t, 12.25, 12.55)) * (1 - ease_in(seg(t, 13.05, 13.30)))
	if nk > 0:
		nw = L["notif_w"]
		lay = world.notification(nw)
		over(canvas, lay, int((W - nw) / 2), int(lerp(-200, 34 if W >= H else 90, nk)), nk)
	return cam


# Type ------------------------------------------------------------------------------------------


def type_size(L, which):
	return L["type_size"] if which == "love" or L["lines"] is None else L["a2z_size"]


def type_lines(L, which):
	if which == "love":
		words = [["Everything", "you", "love."]] if L["lines"] is None else [["Everything"], ["you", "love."]]
	else:
		words = [["From", "A", "to", "Z."]]
	return words


@lru_cache(maxsize=8)
def type_layout(fmt, which):
	"""Word layers and their top-left positions; also the glyph boxes of A and Z (for the arrow)."""
	L = LAYOUTS[fmt]
	W, H = L["W"], L["H"]
	size = type_size(L, which)
	f = font(size, "Bold")
	lines = type_lines(L, which)
	space = f.getlength(" ")
	line_h = size * 1.08
	total_h = line_h * len(lines)
	out, glyphs = [], {}
	asc = f.getbbox("Ag")[1]
	for li, words in enumerate(lines):
		widths = [f.getlength(wd) for wd in words]
		lw = sum(widths) + space * (len(words) - 1)
		x = (W - lw) / 2
		y = H / 2 - total_h / 2 + li * line_h - (H * 0.04 if which == "a2z" else 0)
		for wd, ww in zip(words, widths):
			out.append((wd, x, y))
			for ch, cx_off in (("A", None), ("Z", None)):
				if ch in wd:
					i = wd.index(ch)
					gx = x + f.getlength(wd[:i])
					gw = f.getlength(ch)
					glyphs[ch] = (gx, y, gw, size)
			x += ww + space
	return out, glyphs


@lru_cache(maxsize=64)
def word_mask(text, size):
	f = font(size, "Bold")
	w = int(f.getlength(text)) + int(size * 0.4)
	h = int(size * 1.5)
	img = Image.new("L", (w, h), 0)
	ImageDraw.Draw(img).text((0, 0), text, font=f, fill=255)
	return np.asarray(img, np.float32) / 255


def draw_words(canvas, cam, L, fmt, which, t_in, alpha=1.0, fill_photo=0.0, rise=0.0, blur=0.0, orange_word=None):
	W, H = L["W"], L["H"]
	size = type_size(L, which)
	words, _ = type_layout(fmt, which)
	collage = ui.product_collage(W, H)
	for i, (wd, x, y) in enumerate(words):
		k = ease_out(seg(t_in, i * 0.08, i * 0.08 + 0.45))
		if k <= 0:
			continue
		m = word_mask(wd, size)
		h, w = m.shape
		lay = np.zeros((h, w, 4), np.float32)
		white = np.ones(3, np.float32)
		col = ORANGE * 1.0 if wd.rstrip(".") == orange_word else white
		xi, yi = int(x), int(y + (1 - k) * size * 0.4 + rise)
		if fill_photo > 0:
			ys, xs = slice(max(0, yi), min(H, yi + h)), slice(max(0, xi), min(W, xi + w))
			patch = np.ones((h, w, 3), np.float32) * col
			sub = collage[ys, xs]
			patch[ys.start - yi : ys.start - yi + sub.shape[0], xs.start - xi : xs.start - xi + sub.shape[1]] = (
				sub * fill_photo + col * (1 - fill_photo)
			)
		else:
			patch = np.ones((h, w, 3), np.float32) * col
		lay[..., :3] = patch * m[..., None]
		lay[..., 3] = m
		M = compose(cam.M, np.float32([[1, 0, xi], [0, 1, yi]]))
		place(canvas, lay, M, alpha * k, blur + (1 - k) * 8)


def a2z_arrow(L, fmt):
	"""From under the A to under the Z, sagging like the smile and hooking up at the end (stage px)."""
	_, g = type_layout(fmt, "a2z")
	size = type_size(L, "a2z")
	ax, ay, aw, _ = g["A"]
	zx, zy, zw, _ = g["Z"]
	base = max(ay, zy) + size * 1.12
	x0, x1 = ax + aw * 0.2, zx + zw * 0.85
	curve = bezier((x0, base), (x0 + (x1 - x0) * 0.3, base + size * 0.35), (x0 + (x1 - x0) * 0.7, base + size * 0.35), (x1, base), 90)
	hook = np.array([(x1 + size * 0.12, base - size * 0.13), (x1 + size * 0.2, base - size * 0.3)], np.float32)
	return np.vstack([curve, hook])


def scene_type(canvas, t, L, fmt):
	"""S6 13.30-16.50 A to Z."""
	W, H = L["W"], L["H"]
	cam = Camera(W, H, zoom=1.0 + 0.03 * seg(t, 13.3, 16.8), roll=0.3 * math.sin(t * 0.6))
	out1 = seg(t, 14.85, 15.15)
	if t < 15.15:
		settle = ease_in_out(seg(t, 14.05, 14.55))
		draw_words(canvas, cam, L, fmt, "love", t - 13.35, alpha=1 - out1, fill_photo=1 - settle, rise=-out1 * 60, blur=out1 * 10, orange_word="love" if settle > 0.5 else None)
	if t >= 14.95:
		fade = 1 - seg(t, 16.45, 16.75)
		draw_words(canvas, cam, L, fmt, "a2z", t - 14.95, alpha=fade)
	run = seg(t, 15.20, 16.00)
	if run > 0 and t < 16.55:
		arrow = cam.pts(a2z_arrow(L, fmt))
		w = 9 * L["logo_w"] / 900
		draw_light(canvas, arrow, ease_in_out(run), 1.0, w, intensity=1.0)
	return cam


def scene_hero(canvas, t, L, fmt):
	"""S7 16.50-19.20 hero; S8 19.20-21.20 end card."""
	W, H = L["W"], L["H"]
	shake = 0.0
	if 16.8 <= t < 17.1:
		shake = (1 - seg(t, 16.8, 17.1)) ** 2 * 7
	cam = Camera(W, H, zoom=1.0 + 0.025 * seg(t, 16.8, 19.2), sx=shake * math.sin(t * 83), sy=shake * math.cos(t * 71))
	_, _, s, smile = logo_geom(L)
	smile_scr = cam.pts(smile)
	w = 9 * L["logo_w"] / 900 * cam.zoom
	if t < 16.8:
		k = ease_in_out(seg(t, 16.5, 16.8))
		arrow = Camera(W, H, zoom=1.0 + 0.03 * seg(t, 13.3, 16.8)).pts(a2z_arrow(L, fmt))
		draw_light(canvas, morph(arrow, smile_scr, k), 1.0, 1.0, w, intensity=1.0, hot=0.6 + 0.4 * k)
		return cam
	reveal = ease_in_out(seg(t, 16.8, 17.25))
	defocus = ease_in(seg(t, 18.6, 19.2), 1.6)
	op = 1 - seg(t, 18.95, 19.35)
	if op > 0:
		draw_logo(canvas, cam, L, None, None, 1.0, reveal=reveal, blur=defocus * 16, opacity=op)
	flash = 1 - seg(t, 16.8, 16.98)
	if flash > 0:
		draw_light(canvas, smile_scr, 1.0, 1.0, w, intensity=flash * 1.6, hot=1.0)
	if 0 < reveal < 1:
		path = cam.pts(under_wordmark_path(L, None, None))
		draw_light(canvas, path, reveal, 0.22, w * 0.55, intensity=0.9)
	# alive: a slow light passing beneath (never over the logo)
	alive = seg(t, 17.3, 18.7)
	if 0 < alive < 1:
		x0, y0, s_, _ = logo_geom(L)
		yb = y0 + 1092 * s_ + 26 * L["logo_w"] / 900
		lx = lerp(x0 - 60, x0 + L["logo_w"] + 60, ease_in_out(alive))
		p = cam.pts([(lx, yb)])[0]
		glow_dot(canvas, p[0], p[1], 22 * L["logo_w"] / 900, 0.16 * math.sin(alive * math.pi), ORANGE)
	# the arrowhead's light becomes a single dot
	tip = smile_scr[-1]
	dot_in = seg(t, 18.6, 18.95)
	if dot_in > 0:
		r = lerp(18, 5, ease_in_out(seg(t, 18.9, 19.5))) * L["logo_w"] / 900
		inten = smooth(dot_in) * (1 - seg(t, 20.6, 21.1) * 0.0)
		end = seg(t, 19.2, 19.6)
		cx, cy = lerp(tip[0], W / 2, ease_in_out(end)), lerp(tip[1], H / 2 - H * 0.07, ease_in_out(end))
		glow_dot(canvas, cx, cy, r, inten * 1.2, ORANGE * 0.6 + 0.4)
	# end card
	ek = ease_out(seg(t, 19.35, 19.85))
	if ek > 0:
		sig = text_layer(SIGNATURE, 52 * L["logo_w"] / 900, "#F2F2F2", "Semibold")
		over(canvas, sig, int((W - sig.shape[1]) / 2), int(H / 2 - sig.shape[0] / 2 + (1 - ek) * 12), ek)
		small = text_layer(DISCLAIMER, 24 * L["logo_w"] / 900, "#8A8A8A", "Regular")
		over(canvas, small, int((W - small.shape[1]) / 2), int(H / 2 + 52 * L["logo_w"] / 900), ek)
	return cam


def watermark(canvas, t, L):
	if t >= 19.2:
		return
	W, H = L["W"], L["H"]
	lay = text_layer(DISCLAIMER, 17 if W >= H else 22, "#FFFFFF", "Regular")
	x = W - lay.shape[1] - 26 if W >= H else (W - lay.shape[1]) // 2
	y = H - lay.shape[0] - 18 if W >= H else H - lay.shape[0] - 40
	over(canvas, lay, x, y, 0.35)


# Frame ------------------------------------------------------------------------------------------


def render(t, fmt="16x9"):
	L = LAYOUTS[fmt]
	W, H = L["W"], L["H"]
	canvas = background(t, W, H)
	blur = 0.0
	if t < 2.15:
		scene_logo_open(canvas, t, L)
	if 1.70 <= t < 7.25:
		scene_phone(canvas, t, L)
	if 7.05 <= t < 10.10:
		if t < 7.25:  # through the screen into the night city
			k = seg(t, 7.05, 7.25)
			tmp = background(t, W, H)
			scene_city(tmp, t, L)
			flash = (1 - abs(k - 0.5) * 2) * 0.12
			canvas[..., :3] = canvas[..., :3] * (1 - k) + tmp[..., :3] * k + flash * ORANGE
		else:
			scene_city(canvas, t, L)
		blur = 18 * ease_in(seg(t, 9.60, 10.05), 1.8)
	if 9.90 <= t < 13.34:
		if t < 10.10:
			k = seg(t, 9.90, 10.10)
			tmp = background(t, W, H)
			scene_door(tmp, t, L)
			tmp[..., :3] = cv2.GaussianBlur(tmp[..., :3], (0, 0), 14 * (1 - k) + 0.5)
			canvas[..., :3] = cv2.GaussianBlur(canvas[..., :3], (0, 0), blur + 0.5) * (1 - k) + tmp[..., :3] * k
			blur = 0
		else:
			scene_door(canvas, t, L)
			blur = 12 * ease_in(seg(t, 13.0, 13.35), 1.6)
			if t >= 13.0:
				k = ease_in_out(seg(t, 13.0, 13.33))
				canvas[..., :3] *= 1 - k
				canvas[..., :3] += background(t, W, H)[..., :3] * k
	if 13.30 <= t < 16.80:
		scene_type(canvas, t, L, fmt)
	if 16.50 <= t:
		scene_hero(canvas, t, L, fmt)
	watermark(canvas, t, L)
	return finish(canvas, t, W, H, blur)


# Motion blur: extra sub-frame samples on the fast moves
BLUR_SPANS = [(0.0, 0.32, 4), (6.70, 6.85, 4), (6.85, 7.30, 10), (7.20, 7.70, 2), (9.55, 10.05, 2), (16.70, 16.95, 3)]


def render_frame(n, fmt="16x9"):
	t = n / 60.0
	samples = 1
	for a, b, s in BLUR_SPANS:
		if a <= t < b:
			samples = max(samples, s)
	if samples == 1:
		return render(t, fmt)
	acc = None
	for k in range(samples):
		tk = t - (k / samples) * (1 / 60) * 0.85
		f = render(max(0.0, tk), fmt).astype(np.float32)
		acc = f if acc is None else acc + f
	return (acc / samples + 0.5).astype(np.uint8)
