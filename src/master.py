"""Two-pass loudness normalisation: python master.py in.wav out.wav [-14] [-1.25]"""

import json
import re
import subprocess
import sys

import imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()


def measure(path, I, TP):
	r = subprocess.run(
		[FF, "-hide_banner", "-i", path, "-af", f"loudnorm=I={I}:TP={TP}:LRA=11:print_format=json", "-f", "null", "-"],
		capture_output=True, text=True,
	)
	return json.loads(re.search(r"\{[^{}]*\}", r.stderr, re.S).group(0))


def normalise(src, dst, I=-14.0, TP=-1.25):
	m = measure(src, I, TP)
	af = (
		f"loudnorm=I={I}:TP={TP}:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
		f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true"
	)
	subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-i", src, "-af", af, "-ar", "48000", dst], check=True)
	after = measure(dst, I, TP)
	return float(after["input_i"]), float(after["input_tp"])


if __name__ == "__main__":
	args = sys.argv[1:]
	I = float(args[2]) if len(args) > 2 else -14.0
	TP = float(args[3]) if len(args) > 3 else -1.25
	i, tp = normalise(args[0], args[1], I, TP)
	print(f"{args[1]}: {i:.1f} LUFS, true peak {tp:.2f} dBTP")
