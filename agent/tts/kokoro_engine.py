"""Kokoro-82M text-to-speech, shared by all sessions, on a dedicated worker thread (GPU).

`synthesize(text)` returns 24 kHz float32 audio for one phrase. Phrases are short (the chunker flushes
the first one after ~4 words), so the first audio is ready ~1 TTS call after the first LLM tokens.
"""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from agent.core.config import Settings

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24000


class KokoroEngine:
    def __init__(self, settings: Settings) -> None:
        import torch  # noqa: F401  (CUDA DLLs on Windows before other native libs)
        from kokoro import KPipeline

        self.voice = settings.tts_voice
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
        self._last_used = 0.0
        self.lead_keep_ms = settings.tts_lead_keep_ms
        self.sentence_pause_ms = settings.tts_sentence_pause_ms
        self.clause_pause_ms = settings.tts_clause_pause_ms
        t0 = time.perf_counter()
        device = settings.tts_device
        try:
            self.pipe = KPipeline(lang_code="a", device=device, repo_id="hexgrad/Kokoro-82M")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Kokoro on %s failed (%r); falling back to CPU", device, exc)
            device = "cpu"
            self.pipe = KPipeline(lang_code="a", device="cpu", repo_id="hexgrad/Kokoro-82M")
        self.device = device
        logger.info("Kokoro loaded on %s in %.1fs (voice=%s)", device, time.perf_counter() - t0, self.voice)
        for phrase in ("Hello there.", "Sure, I can see a blue circle on the desk."):
            t1 = time.perf_counter()
            self._synth_sync(phrase)
            logger.info("Kokoro warm-up %r: %.0f ms", phrase, (time.perf_counter() - t1) * 1000)

    def _synth_sync(self, text: str) -> np.ndarray:
        parts = []
        for _gs, _ps, audio in self.pipe(text, voice=self.voice):
            if audio is None:
                continue
            parts.append(audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio, dtype=np.float32))
        audio = np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, dtype=np.float32)
        return trim_silence(audio, self.lead_keep_ms, self._trail_ms(text))

    def _trail_ms(self, text: str) -> int:
        """Natural pause after a phrase: longer after a sentence end than after a comma."""
        return self.sentence_pause_ms if text.rstrip()[-1:] in ".!?" else self.clause_pause_ms

    async def keep_warm(self) -> None:
        """Throwaway synthesis while the user is talking: after idle periods the first GPU inference is
        several times slower (measured for the ASR engine: ~400 vs ~100 ms), so pay that cost off-path."""
        if time.monotonic() - self._last_used < 3.0:
            return
        self._last_used = time.monotonic()
        _, ms = await self.synthesize("Okay.")
        logger.debug("Kokoro keep-warm %.0f ms", ms)

    async def synthesize(self, text: str) -> tuple[np.ndarray, float]:
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        audio = await loop.run_in_executor(self._executor, self._synth_sync, text)
        self._last_used = time.monotonic()
        return audio, (time.perf_counter() - t0) * 1000

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def trim_silence(audio: np.ndarray, lead_keep_ms: int, trail_keep_ms: int, sr: int = SAMPLE_RATE,
                 rel_threshold: float = 0.01) -> np.ndarray:
    """Kokoro pads every phrase with ~300-400 ms of leading and ~480 ms of trailing silence (measured). The leading
    pad delays the first *audible* sound of every reply and the pair puts ~0.8 s gaps between phrases. Keep a
    small margin, with a 5 ms fade at each cut so no click is introduced."""
    if audio.size == 0:
        return audio
    env = np.abs(audio)
    loud = np.nonzero(env > rel_threshold * env.max())[0]
    if loud.size == 0:
        return audio
    start = max(0, loud[0] - lead_keep_ms * sr // 1000)
    end = min(audio.size, loud[-1] + 1 + trail_keep_ms * sr // 1000)
    out = audio[start:end].copy()
    fade = min(out.size // 2, 5 * sr // 1000)
    if fade:
        if start > 0:
            out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        if end < audio.size:
            out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
