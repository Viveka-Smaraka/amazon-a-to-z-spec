# From A to Z — Amazon spec ad, built entirely in code

Spec work for a private portfolio only. Not affiliated with, sponsored or endorsed by Amazon.
Amazon and the Amazon logo are trademarks of Amazon.com, Inc. or its affiliates.

- `out/From-A-to-Z_16x9.mp4`, `out/From-A-to-Z_9x16.mp4`: masters (60 fps, music only).
- `out/*_share.mp4`: smaller copies for sending.

Rebuild (Python 3 venv in `.venv`):

    cd src
    ../.venv/bin/python music.py                                  # score -> build/audio/music_raw.wav
    ../.venv/bin/python master.py ../build/audio/music_raw.wav ../build/audio/music.wav -14 -1.45
    ../.venv/bin/python stills.py 16x9 0.2 2.4 5.8 9.7 12.4 16.9  # contact sheet
    ../.venv/bin/python render.py 16x9 10                          # or 9x16

Files: `core.py` (easing, compositing, camera), `light.py` (the one shared light line),
`assets.py` (official logo layers, measured smile path), `ui.py` (phone and app screens),
`world.py` (city, doorstep, box), `scenes.py` (the beat sheet), `music.py` (score).
The end-card signature is `SIGNATURE` in `scenes.py`. Voice-over was dropped at the owner's request.
