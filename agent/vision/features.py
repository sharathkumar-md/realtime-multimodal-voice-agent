"""Cheap per-frame features for the frame filter (CPU only, ~1-2 ms per 512px JPEG).

* JPEG decode uses libjpeg DCT scaling (Image.draft) so we never decode at full resolution.
* Frames are reduced to a 64x64 grayscale thumbnail, lightly blurred (suppresses sensor noise and
  sub-pixel jitter).
* `local_change(a, b)` is the core signal: gain-compensated (robust to lighting changes / auto-exposure)
  mean absolute difference per 8x8 block, maximum over blocks (sensitive to small local changes such as
  an object appearing, which global measures dilute). Units: gray levels 0-255.

Calibration on the synthetic desk scenario: sensor noise + flicker 0.4-4, person swaying 2-7,
object/card/hand appearing 21-61, lights dimmed 35% (gain-compensated) < 5.
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

THUMB = 64
BLOCK = 8
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


@dataclass(slots=True)
class FrameFeatures:
    gray: np.ndarray   # (64, 64) float32, blurred, 0-255
    mean: float        # mean brightness (for gain compensation)
    width: int
    height: int
    extract_ms: float


def _box_blur3(g: np.ndarray) -> np.ndarray:
    p = np.pad(g, 1, mode="edge")
    n = g.shape[0]
    return sum(p[i:i + n, j:j + n] for i in range(3) for j in range(3)) / 9.0


def extract(jpeg: bytes) -> FrameFeatures:
    t0 = time.perf_counter()
    img = Image.open(io.BytesIO(jpeg))
    width, height = img.size
    img.draft("RGB", (THUMB * 2, THUMB * 2))  # DCT-domain downscale during decode
    small = img.convert("RGB").resize((THUMB, THUMB), Image.BILINEAR)
    gray = _box_blur3(np.asarray(small, dtype=np.float32) @ _LUMA).astype(np.float32)
    return FrameFeatures(gray=gray, mean=float(gray.mean()), width=width, height=height,
                         extract_ms=(time.perf_counter() - t0) * 1000)


def shrink_jpeg(jpeg: bytes, width: int, quality: int = 85) -> bytes:
    """Downscale a JPEG to `width` px wide (smaller uploads / fewer image tokens for cloud models)."""
    img = Image.open(io.BytesIO(jpeg))
    if img.width <= width:
        return jpeg
    img.draft("RGB", (width, width))
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.resize((width, round(img.height * width / img.width)), Image.BILINEAR).save(buf, format="JPEG",
                                                                                   quality=quality)
    return buf.getvalue()


def local_change(a: FrameFeatures, b: FrameFeatures) -> tuple[float, int]:
    """(max block MAD after matching a's brightness to b, index of that block 0..63)."""
    gain = b.mean / max(a.mean, 1e-3)
    diff = np.abs(a.gray * gain - b.gray)
    n = THUMB // BLOCK
    blocks = diff.reshape(n, BLOCK, n, BLOCK).mean(axis=(1, 3)).ravel()
    idx = int(blocks.argmax())
    return float(blocks[idx]), idx
