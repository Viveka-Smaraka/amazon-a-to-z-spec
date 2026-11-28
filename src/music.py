"""Original score, made in code: warm, optimistic, 100 BPM (one bar = 2.4 s), F major.

Felt keys, plucks, soft sub and pad from frame 0; kick, claps and hats from the drop (7.20);
a lift when the box lands (12.00); a breath before the hero (16.50, only a reversed swell);
a full warm chord and a low hit on 16.80, ringing under the end card. Musical hits also mark
the slam (0.17). Output: build/audio/music.wav (48 kHz stereo)."""

from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
DUR = 21.2
BEAT = 0.6
BAR = 2.4
N = int(SR * DUR)
OUT = Path(__file__).resolve().parent.parent / "build" / "audio"
rng = np.random.default_rng(42)


def hz(note):
	"""MIDI note number -> Hz."""
	return 440.0 * 2 ** ((note - 69) / 12)


# F major progression, one chord per bar: F, Dm, Bb, C, F, Dm, Bb, (breath), F (hero)
F, Dm, Bb, C = [53, 57, 60], [50, 53, 57], [46, 50, 53], [48, 52, 55]
BARS = [F, Dm, Bb, C, F, Dm, Bb]


def env(n, a=0.01, d=0.3, s=0.0, r=0.0, hold=None):
	"""Attack/decay(-to-sustain)/release envelope over n samples."""
	t = np.arange(n) / SR
	e = np.minimum(1, t / max(a, 1e-4))
	dec = s + (1 - s) * np.exp(-np.maximum(0, t - a) / max(d, 1e-4))
	e = e * dec
	if hold is not None and r > 0:
		e *= np.where(t > hold, np.exp(-(t - hold) / r), 1)
	return e


def add(buf, sig, t0, gain=1.0, pan=0.0):
	i = int(t0 * SR)
	if i >= N:
		return
	sig = sig[: N - i] * gain
	l, r = np.sqrt(0.5 * (1 - pan)), np.sqrt(0.5 * (1 + pan))
	buf[i : i + len(sig), 0] += sig * l
	buf[i : i + len(sig), 1] += sig * r


def lp(x, f, order=2):
	return sosfilt(butter(order, f, "low", fs=SR, output="sos"), x)


def hp(x, f, order=2):
	return sosfilt(butter(order, f, "high", fs=SR, output="sos"), x)


def bp(x, f0, f1, order=2):
	return sosfilt(butter(order, [f0, f1], "band", fs=SR, output="sos"), x)


# Instruments -----------------------------------------------------------------------------


def felt_key(note, dur, vel=1.0):
	"""Soft felt piano: few harmonics, quick hammer, long gentle decay, low-passed."""
	n = int(SR * (dur + 1.2))
	t = np.arange(n) / SR
	f = hz(note)
	sig = sum(a * np.sin(2 * np.pi * f * k * t * (1 + 0.0004 * k)) for k, a in ((1, 1), (2, 0.35), (3, 0.12), (4, 0.05)))
	sig *= env(n, 0.006, 1.1, 0.0) * (0.8 + 0.2 * np.exp(-t * 18))
	return lp(sig, 2600) * vel


def pluck(note, vel=1.0):
	n = int(SR * 0.5)
	t = np.arange(n) / SR
	f = hz(note)
	tri = 2 * np.abs(2 * ((f * t) % 1) - 1) - 1
	sig = tri * env(n, 0.002, 0.13) + 0.3 * np.sin(2 * np.pi * f * 2 * t) * env(n, 0.002, 0.06)
	return lp(sig, 4200) * vel


def pad(notes, dur):
	n = int(SR * (dur + 0.6))
	t = np.arange(n) / SR
	sig = np.zeros(n)
	for note in notes:
		for det in (-0.12, 0.0, 0.11):
			f = hz(note + 12) * 2 ** (det / 12)
			saw = 2 * ((f * t + rng.random()) % 1) - 1
			sig += saw
	sig = lp(sig / (len(notes) * 3), 1400)
	a = np.minimum(1, t / 0.6) * np.where(t > dur, np.exp(-(t - dur) / 0.35), 1)
	return sig * a


def sub(note, dur):
	n = int(SR * (dur + 0.2))
	t = np.arange(n) / SR
	sig = np.sin(2 * np.pi * hz(note - 12) * t)
	a = np.minimum(1, t / 0.05) * np.where(t > dur, np.exp(-(t - dur) / 0.08), 1)
	return sig * a


def kick():
	n = int(SR * 0.45)
	t = np.arange(n) / SR
	f = 48 + 110 * np.exp(-t * 32)
	ph = 2 * np.pi * np.cumsum(f) / SR
	return np.sin(ph) * np.exp(-t * 7.5) + 0.15 * hp(rng.normal(0, 1, n), 3000) * np.exp(-t * 120)


def clap():
	n = int(SR * 0.3)
	t = np.arange(n) / SR
	noise = bp(rng.normal(0, 1, n), 900, 5000)
	e = sum(np.exp(-np.maximum(0, t - d) * 45) * (t >= d) for d in (0, 0.011, 0.022)) * 0.5 + np.exp(-t * 18) * 0.5
	return noise * e * 0.5


def hat(open_=False):
	n = int(SR * (0.25 if open_ else 0.06))
	t = np.arange(n) / SR
	return hp(rng.normal(0, 1, n), 7000) * np.exp(-t * (14 if open_ else 70)) * 0.35


def low_hit(depth=1.0):
	"""Sub boom with a soft transient: the slam / the hero hit."""
	n = int(SR * 3.5)
	t = np.arange(n) / SR
	f = 38 + 70 * np.exp(-t * 9)
	ph = 2 * np.pi * np.cumsum(f) / SR
	body = np.sin(ph) * np.exp(-t * 1.3)
	click = lp(rng.normal(0, 1, n), 1800) * np.exp(-t * 40) * 0.35
	return (body + click) * depth


def riser(dur):
	n = int(SR * dur)
	t = np.arange(n) / SR
	out = np.zeros(n)
	chunk = SR // 50
	noise = rng.normal(0, 1, n)
	for i in range(0, n, chunk):
		k = i / n
		f0 = 300 + 5000 * k**2
		out[i : i + chunk] = bp(noise[i : i + chunk + 0], f0, min(f0 * 2.2, 18000))[: len(out[i : i + chunk])]
	return out * (t / dur) ** 2 * 0.5


# Score --------------------------------------------------------------------------------------


def score():
	mix = np.zeros((N, 2))
	breath, hero = 16.5, 16.8
	# bars 0..6 (to 16.8), but everything except the reversed swell stops at the breath
	for b, chord in enumerate(BARS):
		t0 = b * BAR
		end = min(t0 + BAR, breath)
		if t0 >= breath:
			break
		dur = end - t0
		add(mix, pad(chord, dur), t0, 0.10)
		add(mix, sub(chord[0], dur - 0.05), t0, 0.22)
		# felt keys: chord on 1 and on the "and" of 2
		for off, vel in ((0.0, 1.0), (BEAT * 1.5, 0.7)):
			if t0 + off < end:
				for k, note in enumerate(chord):
					add(mix, felt_key(note + 12, 0.9, vel), t0 + off + k * 0.012, 0.11, pan=(k - 1) * 0.25)
		# plucks: 8th-note arpeggio, one octave up
		arp = [chord[0] + 24, chord[2] + 12, chord[1] + 24, chord[2] + 24]
		for i in range(8):
			tt = t0 + i * BEAT / 2
			if tt < end:
				add(mix, pluck(arp[i % 4], 0.9 if i % 2 == 0 else 0.6), tt, 0.06, pan=0.35 if i % 2 else -0.35)
	# drums from the drop (7.20) to the breath
	beat = 7.20
	while beat < breath - 0.01:
		i = round((beat - 7.20) / BEAT)
		add(mix, kick(), beat, 0.55)
		if i % 2 == 1:
			add(mix, clap(), beat, 0.35, pan=0.05)
		add(mix, hat(), beat + BEAT / 2, 0.30, pan=0.25)
		if i % 4 == 3:
			add(mix, hat(True), beat + BEAT / 2, 0.18, pan=0.25)
		beat += BEAT
	# hits: slam (0.17), drop (7.20)
	add(mix, low_hit(0.9), 0.17, 0.55)
	add(mix, low_hit(0.6), 7.20, 0.35)
	# lift into the box landing (12.00): riser, then an open, brighter bar
	add(mix, riser(1.2), 10.8, 0.30)
	add(mix, hat(True), 12.0, 0.35)
	for k, note in enumerate(F):
		add(mix, felt_key(note + 24, 1.0, 0.8), 12.0 + k * 0.02, 0.07)
	# the breath: only a reversed swell, rising into the hit
	sw = sum(felt_key(n + 12, 0.6) for n in F)[: int(SR * 0.3)]
	pad_sw = pad(F, 0.3)[: int(SR * 0.3)]
	swell = (sw * 0.6 + pad_sw * 0.8)[::-1]
	swell *= np.linspace(0.2, 1, len(swell)) ** 2
	add(mix, swell, hero - 0.3, 0.35)
	# hero: full warm chord + low hit, ringing under the end card
	ring = DUR - hero
	add(mix, pad(F + [65], ring - 0.4), hero, 0.16)
	add(mix, sub(F[0], ring - 0.3), hero, 0.24)
	for k, note in enumerate(F + [65, 69]):
		add(mix, felt_key(note + 12, ring, 1.0), hero + k * 0.015, 0.12, pan=(k - 2) * 0.18)
	add(mix, low_hit(1.0), hero, 0.6)
	# gentle fade at the very end
	tail = int(SR * 0.8)
	mix[-tail:] *= np.linspace(1, 0, tail)[:, None] ** 1.5
	return mix


if __name__ == "__main__":
	import wave

	OUT.mkdir(parents=True, exist_ok=True)
	m = score()
	m = m / (np.abs(m).max() + 1e-9) * 0.7
	pcm = (np.clip(m, -1, 1) * 32767).astype(np.int16)
	with wave.open(str(OUT / "music_raw.wav"), "wb") as w:
		w.setnchannels(2)
		w.setsampwidth(2)
		w.setframerate(SR)
		w.writeframes(pcm.tobytes())
	print("wrote", OUT / "music_raw.wav", f"{len(m) / SR:.2f}s")
