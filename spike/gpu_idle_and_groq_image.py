"""Spike: (1) does GPU idle (clock down-scaling) slow Whisper, and does a keep-warm loop fix it?
(2) Groq qwen latency / rate limiting with a 384 px image at conversation pacing.

    .venv\\Scripts\\python.exe -m spike.gpu_idle_and_groq_image
"""
from __future__ import annotations

import base64
import io
import logging
import os
import statistics
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from dotenv import load_dotenv

from agent.core.logging_setup import setup_logging

logger = logging.getLogger("spike.gpu_idle")
ROOT = Path(__file__).resolve().parents[1]


def whisper_idle_test() -> None:
    import torch
    from faster_whisper import WhisperModel

    model = WhisperModel("base.en", device="cuda", compute_type="int8_float16")
    audio, _ = sf.read(ROOT / "bench/scenarios/audio/single_question.wav", dtype="float32")
    audio = audio[int(0.5 * 16000):int(3.0 * 16000)]

    def run() -> float:
        t0 = time.perf_counter()
        segs, _ = model.transcribe(audio, language="en", beam_size=1, without_timestamps=True,
                                   condition_on_previous_text=False)
        " ".join(s.text for s in segs)
        return (time.perf_counter() - t0) * 1000

    for _ in range(3):
        run()
    back_to_back = [run() for _ in range(5)]
    after_idle = []
    for _ in range(5):
        time.sleep(6)
        after_idle.append(run())
    stop = threading.Event()

    def keep_warm() -> None:
        x = torch.randn(256, 256, device="cuda")
        while not stop.is_set():
            (x @ x).sum().item()
            time.sleep(0.05)

    warm_results = []
    for _ in range(5):
        time.sleep(4)  # idle...
        stop.clear()
        th = threading.Thread(target=keep_warm, daemon=True)
        th.start()       # ...user starts talking: keep GPU clocks up for ~2 s
        time.sleep(2)
        warm_results.append(run())
        stop.set()
        th.join()
    for name, vals in (("back_to_back", back_to_back), ("after_6s_idle", after_idle),
                       ("idle_then_keep_warm_2s", warm_results)):
        logger.info("whisper %-24s median=%.0f ms  all=%s", name, statistics.median(vals), [round(v) for v in vals])


def groq_image_test() -> None:
    from groq import Groq
    from PIL import Image

    client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=0)
    frame = sorted((ROOT / "bench/scenarios/video/desk_scene_slow").glob("frame_*.jpg"))[70]  # card visible
    img = Image.open(frame).convert("RGB").resize((384, 288))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    lat, limited = [], 0
    for i in range(6):
        if i:
            time.sleep(7)
        t0 = time.perf_counter()
        try:
            stream = client.chat.completions.create(
                model="qwen/qwen3.8-27b", stream=True, max_tokens=60, reasoning_effort="none",
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": "In one sentence: what does the sign say?"},
                    {"type": "image_url", "image_url": {"url": url}}]}])
            first, text = None, ""
            for ch in stream:
                d = ch.choices[0].delta.content if ch.choices else None
                if d:
                    first = first or (time.perf_counter() - t0) * 1000
                    text += d
            lat.append(first)
            logger.info("groq image run %d: TTFT %.0f ms: %s", i + 1, first, text.strip())
        except Exception as exc:  # noqa: BLE001
            limited += 1
            logger.warning("groq image run %d failed: %s", i + 1, str(exc)[:160])
    if lat:
        logger.info("groq image 384px: median TTFT %.0f ms over %d ok, %d failed", statistics.median(lat), len(lat),
                    limited)


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    setup_logging("spike_gpu_idle")
    groq_image_test()
    whisper_idle_test()
