"""Generate a synthetic webcam scenario (JPEG frames at 4 fps) with exact ground-truth scene events.

The scene is a stylised room with a person who sways continuously (nuisance motion), plus sensor noise,
brightness flicker and JPEG compression. Ground-truth events:
    new           a semantically new state (object appears / text card / hand gesture) -> SHOULD keyframe
    revisit       return to an earlier state (card put away)                           -> should NOT keyframe
    illumination  lights dim, nothing else changes                                      -> should NOT keyframe

    .venv\\Scripts\\python.exe -m bench.make_video_scenarios
Outputs bench/scenarios/video/<name>/frame_XXXX.jpg + labels.json
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from agent.core.logging_setup import setup_logging

logger = logging.getLogger("bench.video_scenarios")
OUT_DIR = Path(__file__).resolve().parent / "scenarios" / "video"
W, H, FPS = 512, 384, 4

EVENTS = [
    {"t": 3.0, "kind": "new", "what": "red mug appears on the desk", "keywords": ["mug", "cup", "red"]},
    {"t": 6.0, "kind": "new", "what": "person holds up a white card reading OPEN 24", "keywords": ["open", "24"]},
    {"t": 9.0, "kind": "revisit", "what": "card put away (scene equals the state at 3 s)", "keywords": []},
    {"t": 12.0, "kind": "new", "what": "mug replaced by a blue book", "keywords": ["book", "blue"]},
    {"t": 15.0, "kind": "illumination", "what": "lights dim by 35%, nothing else changes", "keywords": []},
    {"t": 17.0, "kind": "new", "what": "person raises a hand showing three fingers",
     "keywords": ["three", "3", "finger", "hand"]},
]
DURATION_S = 20.0


def _font(size: int):
    try:
        return ImageFont.truetype("arialbd.ttf", size)
    except OSError:
        try:
            return ImageFont.truetype("arial.ttf", size)
        except OSError:
            return ImageFont.load_default()


def render(t: float, rng: np.random.Generator) -> bytes:
    img = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(img)
    # wall gradient + desk
    for y in range(H):
        c = int(200 - 40 * y / H)
        d.line([(0, y), (W, y)], fill=(c, c - 8, c - 20))
    d.rectangle([0, 290, W, H], fill=(120, 85, 55))
    # person sways slowly (nuisance motion, should not trigger)
    sway = int(3 * math.sin(2 * math.pi * t / 2.5))
    cx = 256 + sway
    d.rectangle([cx - 70, 200, cx + 70, 300], fill=(60, 90, 140))           # shirt
    d.ellipse([cx - 40, 110, cx + 40, 200], fill=(224, 182, 150))           # head
    d.ellipse([cx - 40, 100, cx + 40, 140], fill=(50, 35, 25))              # hair

    mug = 3.0 <= t < 12.0
    card = 6.0 <= t < 9.0
    book = t >= 12.0
    hand = t >= 17.0
    if mug:
        d.rectangle([380, 240, 430, 295], fill=(200, 30, 35))
        d.arc([418, 252, 448, 282], 270, 90, fill=(200, 30, 35), width=7)
    if book:
        d.rectangle([360, 262, 470, 292], fill=(30, 70, 190))
        d.rectangle([360, 262, 470, 268], fill=(235, 235, 235))
    if card:
        d.rectangle([90, 120, 230, 210], fill=(250, 250, 250), outline=(20, 20, 20), width=3)
        d.text((104, 140), "OPEN 24", fill=(10, 10, 10), font=_font(30))
    if hand:
        hx = cx + 110
        d.rectangle([hx, 150, hx + 46, 205], fill=(224, 182, 150))          # palm
        for i in range(3):                                                  # three raised fingers
            d.rectangle([hx + 2 + i * 15, 95, hx + 12 + i * 15, 152], fill=(224, 182, 150))
        d.rectangle([hx - 14, 165, hx, 180], fill=(224, 182, 150))          # thumb folded-ish
        d.rectangle([hx + 5, 205, hx + 40, 240], fill=(60, 90, 140))        # sleeve

    arr = np.asarray(img, dtype=np.float32)
    if t >= 15.0:
        arr *= 0.65                                                          # lights dim
    arr *= 1.0 + 0.02 * math.sin(2 * math.pi * t * 0.7)                      # flicker
    arr += rng.normal(0, 4.0, arr.shape)                                     # sensor noise
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="desk_scene")
    parser.add_argument("--time-scale", type=float, default=1.0,
                        help="stretch the timeline (e.g. 2.5 -> events 7.5 s apart, for Q&A scenarios)")
    args = parser.parse_args()
    setup_logging("video_scenarios")
    out = OUT_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    duration = DURATION_S * args.time_scale
    n = int(duration * FPS)
    total = 0
    for i in range(n):
        jpeg = render(i / FPS / args.time_scale, rng)
        (out / f"frame_{i + 1:04d}.jpg").write_bytes(jpeg)
        total += len(jpeg)
    events = [{**e, "t": round(e["t"] * args.time_scale, 2)} for e in EVENTS]
    labels = {"name": args.name, "fps": FPS, "n_frames": n, "width": W, "height": H,
              "duration_s": duration, "time_scale": args.time_scale, "events": events}
    (out / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    logger.info("Wrote %d frames to %s (avg %.1f KB/frame)", n, out, total / n / 1024)


if __name__ == "__main__":
    main()
