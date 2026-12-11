"""Unit tests for the Phase 2 frame filter and visual memory (CPU only, synthetic images)."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

from agent.vision.features import extract, local_change
from agent.vision.frame_filter import FrameFilter
from agent.vision.memory import VisualMemory


def frame(objects: tuple[str, ...] = (), brightness: float = 1.0, noise_seed: int = 0, shift: int = 0) -> bytes:
    img = Image.new("RGB", (512, 384), (180, 175, 165))
    d = ImageDraw.Draw(img)
    d.ellipse([200 + shift, 100, 300 + shift, 220], fill=(220, 180, 150))  # "head"
    if "mug" in objects:
        d.rectangle([400, 250, 450, 300], fill=(200, 30, 30))
    if "card" in objects:
        d.rectangle([60, 60, 200, 150], fill=(250, 250, 250))
    arr = np.asarray(img, dtype=np.float32) * brightness
    arr += np.random.default_rng(noise_seed).normal(0, 4, arr.shape)
    buf = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def make_filter() -> FrameFilter:
    return FrameFilter(change_threshold=12, novelty_threshold=15, stable_threshold=8, max_unstable_s=1.0,
                       memory_size=8)


def test_local_change_noise_vs_object_vs_lighting():
    base = extract(frame(noise_seed=1))
    assert local_change(extract(frame(noise_seed=2)), base)[0] < 6            # sensor noise
    assert local_change(extract(frame(("mug",), noise_seed=3)), base)[0] > 25  # small object appears
    assert local_change(extract(frame(brightness=0.65, noise_seed=4)), base)[0] < 8  # lights dim


def test_filter_keyframes_on_change_rejects_noise_and_revisit():
    f = make_filter()
    seq = [frame(noise_seed=i) for i in range(4)]                     # static
    seq += [frame(("mug",), noise_seed=10 + i) for i in range(4)]       # mug appears
    seq += [frame(("mug", "card"), noise_seed=20 + i) for i in range(4)]  # card appears
    seq += [frame(("mug",), noise_seed=30 + i) for i in range(4)]       # card removed: revisit
    seq += [frame(("mug",), brightness=0.65, noise_seed=40 + i) for i in range(4)]  # lighting only
    reasons = [f.process(j, t_s=i * 0.25).reason for i, j in enumerate(seq)]
    keyframe_idx = [i for i, r in enumerate(reasons) if r in ("first", "change", "change_unstable")]
    # The change appears at frames 4 and 8; the stability rule accepts the next (settled) frame.
    assert keyframe_idx == [0, 5, 9]
    assert "seen" in reasons[12:13] or "static" in reasons[12:13]


def test_continuous_motion_still_yields_keyframe_after_max_unstable():
    f = make_filter()
    f.process(frame(noise_seed=0), t_s=0.0)
    results = []
    for i in range(1, 8):  # object present but head keeps jumping (never stable)
        d = f.process(frame(("card",), noise_seed=i, shift=(i % 2) * 40), t_s=i * 0.25)
        results.append(d.reason)
    assert "change_unstable" in results or "change" in results


def test_visual_memory_current_and_context():
    mem = VisualMemory(capacity=4)
    feats = extract(frame())
    a = mem.add_keyframe(1, 0, b"a", feats, "first")
    b = mem.add_keyframe(2, 1_000_000_000, b"b", feats, "change")
    mem.attach_description(a.keyframe_id, "gemini", "empty desk")
    mem.attach_description(b.keyframe_id, "gemini", "desk with card")
    mem.current_id = a.keyframe_id  # camera returned to the first scene
    ctx = mem.context_for_prompt(now_ns=2_000_000_000)
    assert ctx[0]["text"] == "empty desk" and ctx[0]["is_current"]
    assert ctx[1]["text"] == "desk with card" and not ctx[1]["is_current"]
    assert ctx[1]["age_s"] == 1.0
