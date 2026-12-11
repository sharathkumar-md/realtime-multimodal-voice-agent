"""Speech recognition with speculative transcription.

WhisperEngine  - one faster-whisper model shared by all sessions; runs on a single worker thread
                 (one GPU) so the event loop never blocks.
ASRWorker      - per-session bus stage. Buffers the utterance (with pre-roll), and:
                   SpeechPaused  -> transcribe immediately (speculative) and publish Transcript(speculative)
                   SpeechResumed -> discard the speculative result (version bump)
                   SpeechEnded   -> reuse the speculative transcript if still valid (0 ms extra latency),
                                    otherwise transcribe now; publish Transcript(final)
Because nothing voiced arrives between a valid pause and the commit, the speculative transcript
covers the whole utterance, so the common case pays no ASR latency after the turn is committed.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from agent.core.bus import EventBus
from agent.core.config import Settings
from agent.core.events import AudioFrame, SpeechEnded, SpeechPaused, SpeechResumed, SpeechStarted, Transcript

logger = logging.getLogger(__name__)


class WhisperEngine:
    def __init__(self, settings: Settings) -> None:
        # Importing torch first registers its bundled CUDA DLLs (cublas/cudnn) on the DLL search path,
        # which CTranslate2 (faster-whisper) needs on Windows.
        import torch  # noqa: F401
        from faster_whisper import WhisperModel

        self.sample_rate = settings.sample_rate
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
        attempts = [(settings.asr_device, settings.asr_compute_type)]
        if settings.asr_device != "cpu":
            attempts.append(("cpu", "int8"))
        last_exc: Exception | None = None
        for device, compute_type in attempts:
            try:
                t0 = time.perf_counter()
                self.model = WhisperModel(settings.asr_model, device=device, compute_type=compute_type)
                self.device = device
                logger.info("Whisper %s loaded on %s/%s in %.1fs", settings.asr_model, device, compute_type,
                            time.perf_counter() - t0)
                self._warm_up()  # inside the try: CUDA library problems only surface on first inference
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                logger.warning("Whisper unusable on %s/%s: %s", device, compute_type, exc)
        else:
            raise RuntimeError("Could not load Whisper on any device") from last_exc

    def _warm_up(self) -> None:
        t0 = time.perf_counter()
        noise = (np.random.default_rng(0).standard_normal(self.sample_rate) * 0.01).astype(np.float32)
        self._transcribe_sync(noise)
        logger.info("Whisper warm-up done in %.0f ms", (time.perf_counter() - t0) * 1000)

    def _transcribe_sync(self, audio: np.ndarray) -> str:
        segments, _info = self.model.transcribe(
            audio, language="en", beam_size=1, vad_filter=False, without_timestamps=True,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments).strip()

    async def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        """Returns (text, wall-clock ms including executor queueing)."""
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        text = await loop.run_in_executor(self._executor, self._transcribe_sync, audio)
        return text, (time.perf_counter() - t0) * 1000

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


@dataclass
class _Speculation:
    utterance_id: int
    version: int
    n_samples: int
    task: asyncio.Task


class ASRWorker:
    def __init__(self, bus: EventBus, settings: Settings, engine: WhisperEngine) -> None:
        self.bus = bus
        self.settings = settings
        self.engine = engine
        frames_preroll = max(1, settings.asr_preroll_ms // settings.frame_ms)
        self._preroll: collections.deque[np.ndarray] = collections.deque(maxlen=frames_preroll)
        self._utterance: list[np.ndarray] | None = None
        self._utterance_id = 0
        self._version = 0
        self._spec: _Speculation | None = None
        self._partials: asyncio.Task | None = None
        self.stats = {"speculative_runs": 0, "speculative_hits": 0, "speculative_discards": 0, "final_runs": 0,
                      "partial_runs": 0}

    def _audio(self) -> np.ndarray:
        return np.concatenate(self._utterance) if self._utterance else np.zeros(0, dtype=np.float32)

    def _on_frame(self, frame: AudioFrame) -> None:
        if self._utterance is not None:
            self._utterance.append(frame.pcm)
        else:
            self._preroll.append(frame.pcm)

    def _on_start(self, ev: SpeechStarted) -> None:
        # The preroll already contains the voiced frames that triggered the start (VAD runs after ingest).
        self._utterance = list(self._preroll)
        self._preroll.clear()
        self._utterance_id = ev.utterance_id
        self._version += 1
        self._spec = None
        if self._partials is not None:
            self._partials.cancel()
        self._partials = asyncio.create_task(self._partial_loop(ev.utterance_id))

    async def _partial_loop(self, utterance_id: int) -> None:
        """Partial transcripts while the user talks (live captions + keeps the ASR engine warm).
        Stops as soon as the user pauses, so it never delays the speculative transcription."""
        await asyncio.sleep(self.settings.asr_partial_first_ms / 1000)
        while self._utterance is not None and self._utterance_id == utterance_id and self._spec is None:
            audio = self._audio()
            text, ms = await self.engine.transcribe(audio)
            if self._utterance_id != utterance_id or self._spec is not None:
                return
            self.stats["partial_runs"] += 1
            self.bus.publish(Transcript(utterance_id=utterance_id, text=text, final=False, speculative=False,
                                        reused_speculative=False, asr_ms=round(ms, 1),
                                        audio_ms=round(audio.size / self.settings.sample_rate * 1000, 1)))
            await asyncio.sleep(self.settings.asr_partial_interval_ms / 1000)

    def _on_pause(self, ev: SpeechPaused) -> None:
        if self._utterance is None or ev.utterance_id != self._utterance_id:
            return
        audio = self._audio()
        version = self._version
        self.stats["speculative_runs"] += 1
        task = asyncio.create_task(self._run_speculative(ev.utterance_id, version, audio))
        self._spec = _Speculation(ev.utterance_id, version, audio.size, task)
        logger.debug("[%s] speculative ASR started (utt=%d, %.0f ms audio)", self.bus.session_id,
                     ev.utterance_id, audio.size / self.settings.sample_rate * 1000)

    async def _run_speculative(self, utterance_id: int, version: int, audio: np.ndarray) -> tuple[str, float]:
        text, ms = await self.engine.transcribe(audio)
        if version == self._version:
            self.bus.publish(Transcript(utterance_id=utterance_id, text=text, final=False, speculative=True,
                                        reused_speculative=False, asr_ms=round(ms, 1),
                                        audio_ms=round(audio.size / self.settings.sample_rate * 1000, 1)))
        else:
            logger.debug("[%s] speculative transcript dropped (stale version)", self.bus.session_id)
        return text, ms

    def _on_resume(self, ev: SpeechResumed) -> None:
        if self._spec is not None and self._spec.utterance_id == ev.utterance_id:
            self.stats["speculative_discards"] += 1
            logger.info("[%s] speculative ASR discarded: user resumed after %d ms pause",
                        self.bus.session_id, ev.pause_ms)
        self._version += 1
        self._spec = None
        # user kept talking: resume partials (they stopped at the pause)
        if self._utterance is not None and (self._partials is None or self._partials.done()):
            self._partials = asyncio.create_task(self._partial_loop(ev.utterance_id))

    async def _on_end(self, ev: SpeechEnded) -> None:
        if self._utterance is None:
            return
        audio = self._audio()
        self._utterance = None
        if self._partials is not None:
            self._partials.cancel()
            self._partials = None
        audio_ms = round(audio.size / self.settings.sample_rate * 1000, 1)
        spec = self._spec
        self._spec = None
        t0 = time.perf_counter()
        if spec is not None and spec.version == self._version and spec.utterance_id == ev.utterance_id:
            text, spec_ms = await spec.task
            wait_ms = (time.perf_counter() - t0) * 1000
            self.stats["speculative_hits"] += 1
            logger.info("[%s] final transcript reused from speculation (waited %.1f ms after commit): %r",
                        self.bus.session_id, wait_ms, text)
            self.bus.publish(Transcript(utterance_id=ev.utterance_id, text=text, final=True, speculative=False,
                                        reused_speculative=True, asr_ms=round(wait_ms, 1), audio_ms=audio_ms))
            return
        text, ms = await self.engine.transcribe(audio)
        self.stats["final_runs"] += 1
        logger.info("[%s] final transcript (%.0f ms ASR after commit): %r", self.bus.session_id, ms, text)
        self.bus.publish(Transcript(utterance_id=ev.utterance_id, text=text, final=True, speculative=False,
                                    reused_speculative=False, asr_ms=round(ms, 1), audio_ms=audio_ms))

    async def run(self) -> None:
        sub = self.bus.subscribe("asr", AudioFrame, SpeechStarted, SpeechPaused, SpeechResumed, SpeechEnded,
                                 maxsize=self.settings.inbound_audio_queue)
        try:
            async for ev in sub:
                if isinstance(ev, AudioFrame):
                    self._on_frame(ev)
                elif isinstance(ev, SpeechStarted):
                    self._on_start(ev)
                elif isinstance(ev, SpeechPaused):
                    self._on_pause(ev)
                elif isinstance(ev, SpeechResumed):
                    self._on_resume(ev)
                elif isinstance(ev, SpeechEnded):
                    await self._on_end(ev)
        finally:
            self.bus.unsubscribe(sub)
            logger.info("[%s] ASR stats: %s", self.bus.session_id, self.stats)
