"""The phone (titanium body) and the app screens, dark mode, rebuilt by eye.
Fictional product and store: everything is drawn here, no real listings or other brands."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core import ADD_CART, APP_BG, APP_CARD, BUY_NOW, font, pil_to_layer

SW, SH = 860, 1864  # screen px
BEZEL, RIM = 16, 22
PW, PH = SW + 2 * (BEZEL + RIM), SH + 2 * (BEZEL + RIM)
SCREEN_R = 120
QUERY = "wireless headphones"
SUGGESTIONS = [
	"wireless headphones",
	"wireless headphones noise cancelling",
	"wireless headphones for sleeping",
	"wireless headphones bluetooth",
	"wireless earbuds",
]
PRODUCT = "Aurora ANC Wireless Headphones, 40 h battery"
TEXT = "#E7E9EA"
MUTED = "#A6ACAF"
FIELD = "#2B2F31"
CARD_W, CARD_H = 400, 560

# Product colours for the six results (body, accent)
PRODUCT_COLOURS = [
	("#1C1D20", "#FF9900"),
	("#E9E6E1", "#B9B2A8"),
	("#1F2A44", "#5D7BB8"),
	("#C98F8A", "#F0D6CF"),
	("#7E8F7A", "#C7D2BF"),
	("#9EA3A8", "#E2E5E8"),
]


# Product art ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def headphones(size, body="#1C1D20", accent="#FF9900", bg="#F3F3F3"):
	"""Over-ear headphones on a light product-photo background, drawn in code."""
	s = 3
	S = size * s
	img = Image.new("RGBA", (S, S), bg)
	d = ImageDraw.Draw(img)
	# soft floor shadow
	sh = Image.new("L", (S, S), 0)
	ImageDraw.Draw(sh).ellipse((S * 0.18, S * 0.80, S * 0.82, S * 0.90), fill=90)
	sh = sh.filter(ImageFilter.GaussianBlur(S * 0.03))
	img.paste(Image.new("RGBA", (S, S), (0, 0, 0, 255)), (0, 0), sh)
	# headband
	d.arc((S * 0.2, S * 0.12, S * 0.8, S * 0.78), 192, 348, fill=body, width=int(S * 0.07))
	d.arc((S * 0.225, S * 0.145, S * 0.775, S * 0.755), 196, 344, fill=accent, width=int(S * 0.012))
	# yokes
	for x in (0.24, 0.76):
		d.rounded_rectangle((S * (x - 0.025), S * 0.42, S * (x + 0.025), S * 0.56), S * 0.02, fill=body)
	# ear cups
	for x in (0.24, 0.76):
		d.ellipse((S * (x - 0.12), S * 0.5, S * (x + 0.12), S * 0.82), fill=body)
		d.ellipse((S * (x - 0.085), S * 0.55, S * (x + 0.085), S * 0.77), fill=accent)
		d.ellipse((S * (x - 0.06), S * 0.58, S * (x + 0.06), S * 0.74), fill=body)
	# highlight
	hl = Image.new("L", (S, S), 0)
	ImageDraw.Draw(hl).arc((S * 0.23, S * 0.15, S * 0.77, S * 0.74), 215, 285, fill=120, width=int(S * 0.018))
	hl = hl.filter(ImageFilter.GaussianBlur(S * 0.006))
	img.paste(Image.new("RGBA", (S, S), (255, 255, 255, 255)), (0, 0), hl)
	return img.resize((size, size), Image.LANCZOS)


@lru_cache(maxsize=16)
def product_collage(w, h, seed=7):
	"""Colourful still-life collage of drawn products, used to fill the letters of 'Everything you love.'"""
	rng = np.random.default_rng(seed)
	img = Image.new("RGB", (w, h), "#2A2420")
	d = ImageDraw.Draw(img)
	palette = ["#E85D3F", "#F2B33D", "#3F7CAC", "#7DB46C", "#C9567E", "#F4EDE4", "#2E8C8C", "#FF9900", "#8E6CC0"]
	# warm backdrop bands
	for i in range(14):
		x0 = rng.uniform(-0.2, 1.0) * w
		d.rectangle((x0, 0, x0 + rng.uniform(0.08, 0.3) * w, h), fill=palette[i % len(palette)])
	for i in range(70):
		c = palette[rng.integers(len(palette))]
		x, y = rng.uniform(0, w), rng.uniform(0, h)
		r = rng.uniform(0.04, 0.16) * h
		kind = rng.integers(4)
		if kind == 0:  # ball / fruit
			d.ellipse((x - r, y - r, x + r, y + r), fill=c)
			d.ellipse((x - r * 0.5, y - r * 0.6, x - r * 0.1, y - r * 0.2), fill="#FFFFFF")
		elif kind == 1:  # book / box
			d.rounded_rectangle((x - r * 0.7, y - r, x + r * 0.7, y + r), r * 0.15, fill=c)
			d.rectangle((x - r * 0.7, y - r * 0.2, x + r * 0.7, y), fill="#F4EDE4")
		elif kind == 2:  # mug
			d.rounded_rectangle((x - r * 0.6, y - r * 0.7, x + r * 0.5, y + r * 0.7), r * 0.2, fill=c)
			d.arc((x + r * 0.3, y - r * 0.35, x + r * 0.9, y + r * 0.35), 270, 90, fill=c, width=int(r * 0.18))
		else:  # sneaker-ish
			d.rounded_rectangle((x - r, y - r * 0.25, x + r, y + r * 0.35), r * 0.3, fill=c)
			d.rectangle((x - r, y + r * 0.2, x + r, y + r * 0.38), fill="#F4EDE4")
	img = img.filter(ImageFilter.GaussianBlur(1.2))
	return np.asarray(img, np.float32) / 255.0


# Pieces -----------------------------------------------------------------------------


def _stars(d, x, y, size, rating=4.6, color="#FFA41C"):
	for i in range(5):
		cx = x + i * size * 1.15 + size / 2
		pts = []
		for k in range(10):
			ang = -np.pi / 2 + k * np.pi / 5
			r = size / 2 if k % 2 == 0 else size / 4.6
			pts.append((cx + r * np.cos(ang), y + size / 2 + r * np.sin(ang)))
		fill = color if i + 1 <= rating + 0.25 else "#4A4F52"
		d.polygon(pts, fill=fill)


def _magnifier(d, x, y, s, color=MUTED, width=3):
	d.ellipse((x, y, x + s * 0.72, y + s * 0.72), outline=color, width=width)
	d.line((x + s * 0.62, y + s * 0.62, x + s, y + s), fill=color, width=width + 1)


def _status_bar(d):
	d.text((96, 38), "9:41", font=font(34, "Semibold"), fill=TEXT)
	# dynamic island
	d.rounded_rectangle((SW / 2 - 125, 22, SW / 2 + 125, 92), 35, fill="#000000")
	# signal, wifi, battery
	for i in range(4):
		h = 10 + i * 5
		d.rounded_rectangle((640 + i * 13, 70 - h, 649 + i * 13, 70), 2, fill=TEXT)
	d.arc((702, 40, 742, 80), 225, 315, fill=TEXT, width=5)
	d.arc((712, 52, 732, 72), 225, 315, fill=TEXT, width=5)
	d.rounded_rectangle((754, 46, 806, 70), 7, outline=TEXT, width=3)
	d.rounded_rectangle((758, 50, 794, 66), 4, fill=TEXT)


def _header(d, query, cursor):
	"""App header with the search field; returns the field box (for the focus line)."""
	d.rectangle((0, 0, SW, 230), fill="#131A22")
	_status_bar(d)
	box = (34, 120, SW - 34, 200)
	d.rounded_rectangle(box, 18, fill=FIELD)
	_magnifier(d, box[0] + 26, box[1] + 24, 32)
	if query:
		d.text((box[0] + 80, box[1] + 20), query, font=font(36, "Regular"), fill=TEXT)
		if cursor:
			tw = font(36, "Regular").getlength(query)
			d.rectangle((box[0] + 84 + tw, box[1] + 18, box[0] + 87 + tw, box[1] + 62), fill="#FF9900")
	else:
		d.text((box[0] + 80, box[1] + 20), "Search", font=font(36, "Regular"), fill=MUTED)
		if cursor:
			d.rectangle((box[0] + 80, box[1] + 18, box[0] + 83, box[1] + 62), fill="#FF9900")
	return box


FIELD_BOX = (34, 120, SW - 34, 200)


@lru_cache(maxsize=64)
def search_screen(typed, cursor, rows):
	"""Search with live autocomplete: `typed` characters of QUERY, `rows` suggestion rows shown."""
	img = Image.new("RGBA", (SW, SH), APP_BG)
	d = ImageDraw.Draw(img)
	q = QUERY[:typed]
	_header(d, q, cursor)
	matches = [s for s in SUGGESTIONS if q and s.startswith(q)] or (SUGGESTIONS[:4] if q else [])
	y = 236
	for s in matches[:rows]:
		_magnifier(d, 52, y + 34, 30, width=3)
		f_b, f_r = font(36, "Bold"), font(36, "Regular")
		d.text((110, y + 26), q, font=f_b, fill=TEXT)
		d.text((110 + f_b.getlength(q), y + 26), s[len(q) :], font=f_r, fill=MUTED)
		d.line((110, y + 102, SW - 40, y + 102), fill="#2A2E30", width=2)
		d.line((SW - 92, y + 40, SW - 62, y + 70), fill=MUTED, width=3)
		d.line((SW - 92, y + 40, SW - 92, y + 62), fill=MUTED, width=3)
		d.line((SW - 92, y + 40, SW - 70, y + 40), fill=MUTED, width=3)
		y += 104
	return pil_to_layer(img)


@lru_cache(maxsize=4)
def results_screen():
	"""Results page background (the six cards are separate layers so they can lift off)."""
	img = Image.new("RGBA", (SW, SH), APP_BG)
	d = ImageDraw.Draw(img)
	_header(d, QUERY, False)
	d.text((40, 250), "Results", font=font(40, "Bold"), fill=TEXT)
	d.text((40, 300), "Price and other details may vary based on size and colour", font=font(24, "Regular"), fill=MUTED)
	return pil_to_layer(img)


def card_slots():
	"""Top-left corners of the six result cards on the results screen (2 columns x 3 rows)."""
	slots = []
	for r in range(3):
		for c in range(2):
			slots.append((20 + c * (CARD_W + 20), 350 + r * (CARD_H + 20)))
	return slots


@lru_cache(maxsize=8)
def result_card(i):
	body, accent = PRODUCT_COLOURS[i]
	img = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
	d = ImageDraw.Draw(img)
	d.rounded_rectangle((0, 0, CARD_W - 1, CARD_H - 1), 22, fill=APP_CARD)
	photo = headphones(CARD_W - 40, body, accent)
	mask = Image.new("L", photo.size, 0)
	ImageDraw.Draw(mask).rounded_rectangle((0, 0, photo.size[0] - 1, photo.size[1] - 1), 14, fill=255)
	img.paste(photo, (20, 20), mask)
	names = ["Aurora ANC Wireless", "Lumen Studio Over-Ear", "Halo Bluetooth Pro", "Bloom Soft Wireless", "Sage Air Headphones", "Echo Lite Wireless"]
	prices = [("129", "99"), ("89", "00"), ("149", "50"), ("64", "99"), ("99", "99"), ("49", "95")]
	d.text((22, CARD_W + 6), names[i], font=font(27, "Semibold"), fill=TEXT)
	_stars(d, 22, CARD_W + 48, 24, 4.6 - 0.2 * (i % 3))
	d.text((170, CARD_W + 48), f"({2481 - i * 317:,})", font=font(22, "Regular"), fill=MUTED)
	sup, big = font(22, "Bold"), font(44, "Bold")
	d.text((22, CARD_W + 88), "$", font=sup, fill=TEXT)
	d.text((38, CARD_W + 78), prices[i][0], font=big, fill=TEXT)
	d.text((44 + big.getlength(prices[i][0]), CARD_W + 88), prices[i][1], font=sup, fill=TEXT)
	return pil_to_layer(img)


BUY_BOX = (40, 1598, SW - 40, 1690)
CART_BOX = (40, 1486, SW - 40, 1578)


@lru_cache(maxsize=4)
def product_screen_base():
	"""Product page without the Buy Now fill (drawn per frame by the line)."""
	img = Image.new("RGBA", (SW, SH), APP_BG)
	d = ImageDraw.Draw(img)
	_header(d, QUERY, False)
	d.text((40, 250), "Visit the Aurora Store", font=font(26, "Regular"), fill="#7FD3E6")
	d.text((40, 290), PRODUCT, font=font(30, "Semibold"), fill=TEXT)
	_stars(d, 40, 340, 30, 4.6)
	d.text((220, 340), "4.6  (2,481)", font=font(26, "Regular"), fill=MUTED)
	photo = headphones(SW - 80, "#1C1D20", "#FF9900", "#F7F7F7")
	mask = Image.new("L", photo.size, 0)
	ImageDraw.Draw(mask).rounded_rectangle((0, 0, photo.size[0] - 1, photo.size[1] - 1), 24, fill=255)
	img.paste(photo, (40, 392), mask)
	# dots under the photo
	for k in range(5):
		d.ellipse((SW / 2 - 50 + k * 22, 1200, SW / 2 - 40 + k * 22, 1210), fill="#E7E9EA" if k == 0 else "#4A4F52")
	sup, big = font(32, "Bold"), font(84, "Bold")
	d.text((40, 1250), "$", font=sup, fill=TEXT)
	d.text((64, 1230), "129", font=big, fill=TEXT)
	d.text((70 + big.getlength("129"), 1250), "99", font=sup, fill=TEXT)
	d.text((40, 1352), "FREE delivery ", font=font(32, "Regular"), fill=TEXT)
	d.text((40 + font(32, "Regular").getlength("FREE delivery "), 1352), "Today", font=font(32, "Bold"), fill=TEXT)
	d.text((40, 1404), "In stock", font=font(32, "Semibold"), fill="#5FC35F")
	d.rounded_rectangle(CART_BOX, 46, fill=ADD_CART)
	f = font(34, "Semibold")
	t = "Add to Cart"
	d.text(((SW - f.getlength(t)) / 2, CART_BOX[1] + 26), t, font=f, fill="#0F1111")
	# Buy Now track (empty); the fill and its label are drawn per frame
	d.rounded_rectangle(BUY_BOX, 46, fill="#3A2C14")
	return img


@lru_cache(maxsize=128)
def product_screen(fill_q):
	"""Product page with Buy Now filled to fill_q/100 (left to right)."""
	img = product_screen_base().copy()
	d = ImageDraw.Draw(img)
	fill = fill_q / 100
	x0, y0, x1, y1 = BUY_BOX
	if fill > 0:
		layer = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
		ImageDraw.Draw(layer).rounded_rectangle(BUY_BOX, 46, fill=BUY_NOW)
		a = np.asarray(layer.split()[3]).copy()
		a[:, int(x0 + (x1 - x0) * fill) :] = 0
		layer.putalpha(Image.fromarray(a))
		img.alpha_composite(layer)
	f = font(34, "Semibold")
	d.text(((SW - f.getlength("Buy Now")) / 2, y0 + 26), "Buy Now", font=f, fill="#0F1111" if fill > 0.55 else "#E7C48A")
	return pil_to_layer(img)


@lru_cache(maxsize=2)
def toast():
	w, h = SW - 80, 150
	img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
	d = ImageDraw.Draw(img)
	d.rounded_rectangle((0, 0, w - 1, h - 1), 28, fill="#1D3B2A")
	d.ellipse((34, 43, 98, 107), fill="#5FC35F")
	d.line((50, 76, 62, 89, 84, 61), fill="#0F1111", width=8, joint="curve")
	d.text((124, 38), "Order placed, thank you.", font=font(34, "Semibold"), fill="#E7F6EC")
	d.text((124, 84), "Arriving today", font=font(26, "Regular"), fill="#A9D9B9")
	return pil_to_layer(img)


# Phone body ------------------------------------------------------------------------


@lru_cache(maxsize=2)
def phone_body():
	"""Titanium frame and black bezel with a transparent screen opening."""
	s = 2
	img = Image.new("RGBA", (PW * s, PH * s), (0, 0, 0, 0))
	R = (SCREEN_R + BEZEL + RIM) * s
	# brushed titanium: horizontal gradient with a soft specular band
	x = np.linspace(0, 1, PW * s)[None, :]
	base = 0.42 + 0.18 * np.exp(-((x - 0.18) ** 2) / 0.004) + 0.10 * np.exp(-((x - 0.86) ** 2) / 0.01) - 0.08 * x
	ti = np.clip(np.repeat(base, PH * s, 0), 0, 1)
	rgb = np.stack([ti * 0.92, ti * 0.90, ti * 0.86], -1)
	metal = Image.fromarray((rgb * 255).astype(np.uint8), "RGB").convert("RGBA")
	shape = Image.new("L", (PW * s, PH * s), 0)
	ImageDraw.Draw(shape).rounded_rectangle((0, 0, PW * s - 1, PH * s - 1), R, fill=255)
	img.paste(metal, (0, 0), shape)
	d = ImageDraw.Draw(img)
	# bezel
	b = RIM * s
	d.rounded_rectangle((b, b, PW * s - b - 1, PH * s - b - 1), R - b, fill=(4, 4, 5, 255))
	# screen opening
	o = (RIM + BEZEL) * s
	hole = Image.new("L", (PW * s, PH * s), 0)
	ImageDraw.Draw(hole).rounded_rectangle((o, o, PW * s - o - 1, PH * s - o - 1), SCREEN_R * s, fill=255)
	alpha = np.asarray(img.split()[3], np.float32) * (1 - np.asarray(hole, np.float32) / 255)
	img.putalpha(Image.fromarray(alpha.astype(np.uint8)))
	# side buttons
	d = ImageDraw.Draw(img)
	for y0, y1 in ((380, 470), (520, 640), (680, 800)):
		d.rounded_rectangle((0, y0 * s, 6 * s, y1 * s), 3 * s, fill=(150, 148, 142, 255))
	return pil_to_layer(img.resize((PW, PH), Image.LANCZOS))


@lru_cache(maxsize=2)
def screen_mask():
	m = Image.new("L", (SW * 2, SH * 2), 0)
	ImageDraw.Draw(m).rounded_rectangle((0, 0, SW * 2 - 1, SH * 2 - 1), SCREEN_R * 2, fill=255)
	return np.asarray(m.resize((SW, SH), Image.LANCZOS), np.float32)[..., None] / 255.0


def masked_screen(layer):
	"""Clip a screen layer to the rounded screen shape and add the dynamic island."""
	out = layer * screen_mask()
	return out
