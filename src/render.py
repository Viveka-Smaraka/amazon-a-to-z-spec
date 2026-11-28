"""Render the film: python render.py 16x9|9x16 [workers]  ->  out/From-A-to-Z_<fmt>.mp4"""

import subprocess
import sys
import time
from multiprocessing import Process
from pathlib import Path

import imageio_ffmpeg

from scenes import DURATION, LAYOUTS, render_frame

FF = imageio_ffmpeg.get_ffmpeg_exe()
ROOT = Path(__file__).resolve().parent.parent
FPS = 60


def worker(fmt, start, end, path):
	L = LAYOUTS[fmt]
	enc = subprocess.Popen(
		[FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{L['W']}x{L['H']}",
		 "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p",
		 "-x264-params", "keyint=60", str(path)],
		stdin=subprocess.PIPE,
	)
	for n in range(start, end):
		enc.stdin.write(render_frame(n, fmt).tobytes())
	enc.stdin.close()
	enc.wait()


if __name__ == "__main__":
	fmt = sys.argv[1]
	workers = int(sys.argv[2]) if len(sys.argv) > 2 else 10
	total = int(round(DURATION * FPS))
	parts = ROOT / "build" / "parts" / fmt
	parts.mkdir(parents=True, exist_ok=True)
	bounds = [round(total * i / workers) for i in range(workers + 1)]
	t0 = time.time()
	procs = []
	for i in range(workers):
		p = Process(target=worker, args=(fmt, bounds[i], bounds[i + 1], parts / f"part{i:02d}.mp4"))
		p.start()
		procs.append(p)
	for p in procs:
		p.join()
		if p.exitcode:
			sys.exit(f"a worker failed ({p.exitcode})")
	print(f"{total} frames in {time.time() - t0:.0f} s", flush=True)
	lst = parts / "list.txt"
	lst.write_text("".join(f"file '{parts / f'part{i:02d}.mp4'}'\n" for i in range(workers)))
	out = ROOT / "out"
	out.mkdir(exist_ok=True)
	final = out / f"From-A-to-Z_{fmt}.mp4"
	subprocess.run(
		[FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
		 "-i", str(ROOT / "build" / "audio" / "music.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
		 "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", str(final)],
		check=True,
	)
	print("wrote", final)
