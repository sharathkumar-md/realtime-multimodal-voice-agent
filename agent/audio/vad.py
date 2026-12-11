"""Voice Activity Detection: Silero VAD (ONNX, CPU, ~0.2 ms / 32 ms window) + turn-taking state machine.

Emits on the bus:
    SpeechOnset          first voiced window while idle (~32 ms): lets playback *pause* instantly on barge-in
    SpeechOnsetRejected  the candidate died before min_speech_ms (cough, click): paused playback resumes
    SpeechStarted  after `min_speech_ms` of voiced audio (debounces clicks/coughs)
    SpeechPaused   after `speculative_silence_ms` of silence  -> speculative ASR / generation may start
    SpeechResumed  speech returned before commit             -> speculative work is discarded
    SpeechEnded    after `commit_silence_ms` of silence      -> turn committed

Hysteresis: prob >= threshold is voiced, prob < neg_threshold is silence, in between keeps state.
The pure state machine (VADStateMachine) is separate from the model so it can be unit tested.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from agent.core.bus import EventBus
from agent.core.config import Settings
from agent.core.events import (AudioFrame, SpeechEnded, SpeechOnset, SpeechOnsetRejected, SpeechPaused,
                               SpeechResumed, SpeechStarted)

logger = logging.getLogger(__name__)

WINDOW_SAMPLES_16K = 512  # Silero requires 512-sample windows at 16 kHz (32 ms)


@dataclass(frozen=True)
class VADConfig:
    window_ms: int = 32
    threshold: float = 0.5
    neg_threshold: float = 0.35
    min_speech_ms: int = 96
    speculative_silence_ms: int = 160
    commit_silence_ms: int = 320

    @classmethod
    def from_settings(cls, s: Settings) -> "VADConfig":
        return cls(threshold=s.vad_threshold, neg_threshold=s.vad_neg_threshold,
                   min_speech_ms=s.vad_min_speech_ms, speculative_silence_ms=s.vad_speculative_silence_ms,
                   commit_silence_ms=s.vad_commit_silence_ms)


class VADStateMachine:
    """Pure turn-taking logic; feed one speech probability per window."""

    def __init__(self, cfg: VADConfig) -> None:
        self.cfg = cfg
        self.speaking = False
        self.paused = False
        self.utterance_id = 0
        self._voiced_run_ms = 0
        self._candidate_start_seq = 0
        self._silence_ms = 0
        self._speech_ms = 0
        self.last_voiced_seq = 0
        self.last_voiced_t_ns = 0

    def step(self, prob: float, seq: int, t_ns: int) -> list[tuple[str, dict[str, Any]]]:
        c = self.cfg
        w = c.window_ms
        out: list[tuple[str, dict[str, Any]]] = []
        voiced = prob >= c.threshold
        silent = prob < c.neg_threshold

        if not self.speaking:
            if voiced:
                if self._voiced_run_ms == 0:
                    self._candidate_start_seq = seq
                    out.append(("onset", {"seq": seq, "prob": round(prob, 3)}))
                self._voiced_run_ms += w
                self.last_voiced_seq, self.last_voiced_t_ns = seq, t_ns
                if self._voiced_run_ms >= c.min_speech_ms:
                    self.speaking, self.paused = True, False
                    self.utterance_id += 1
                    self._silence_ms = 0
                    self._speech_ms = self._voiced_run_ms
                    out.append(("start", {"utterance_id": self.utterance_id,
                                          "start_seq": self._candidate_start_seq}))
            elif silent:
                if self._voiced_run_ms > 0:
                    out.append(("onset_rejected", {"seq": self._candidate_start_seq,
                                                   "voiced_ms": self._voiced_run_ms}))
                self._voiced_run_ms = 0
            return out

        self._speech_ms += w
        if voiced:
            self.last_voiced_seq, self.last_voiced_t_ns = seq, t_ns
            if self.paused:
                out.append(("resume", {"utterance_id": self.utterance_id, "pause_ms": self._silence_ms}))
                self.paused = False
            self._silence_ms = 0
        elif silent:
            self._silence_ms += w
            if not self.paused and self._silence_ms >= c.speculative_silence_ms:
                self.paused = True
                out.append(("pause", {"utterance_id": self.utterance_id, "last_voiced_seq": self.last_voiced_seq,
                                      "last_voiced_t_ns": self.last_voiced_t_ns,
                                      "silence_ms": self._silence_ms}))
            if self._silence_ms >= c.commit_silence_ms:
                out.append(("end", {"utterance_id": self.utterance_id, "last_voiced_seq": self.last_voiced_seq,
                                    "last_voiced_t_ns": self.last_voiced_t_ns,
                                    "speech_ms": self._speech_ms - self._silence_ms}))
                self.speaking = self.paused = False
                self._voiced_run_ms = 0
        return out


_EVENT_TYPES = {"onset": SpeechOnset, "onset_rejected": SpeechOnsetRejected, "start": SpeechStarted, "pause": SpeechPaused, "resume": SpeechResumed, "end": SpeechEnded}


def load_silero() -> Callable[[np.ndarray], float]:
    """Return a callable(window float32[512]) -> speech probability. One instance per session (stateful)."""
    import torch
    from silero_vad import load_silero_vad

    model = load_silero_vad(onnx=True)

    def predict(window: np.ndarray) -> float:
        return float(model(torch.from_numpy(window), 16000))

    return predict


class VADProcessor:
    """Bus stage: AudioFrame -> Speech* events."""

    def __init__(self, bus: EventBus, settings: Settings,
                 predictor_factory: Callable[[], Callable[[np.ndarray], float]] = load_silero) -> None:
        if settings.sample_rate != 16000:
            raise ValueError("Silero VAD stage expects 16 kHz audio")
        self.bus = bus
        self.settings = settings
        self.sm = VADStateMachine(VADConfig.from_settings(settings))
        self._predict = predictor_factory()
        self._buf = np.zeros(0, dtype=np.float32)
        self.windows = 0
        self.sub = None  # set in run(); exposes queue depth for transport stats
        logger.info("[%s] VAD ready: %s", bus.session_id, self.sm.cfg)

    def process(self, frame: AudioFrame) -> None:
        self._buf = np.concatenate((self._buf, frame.pcm)) if self._buf.size else frame.pcm
        while self._buf.size >= WINDOW_SAMPLES_16K:
            window, self._buf = self._buf[:WINDOW_SAMPLES_16K], self._buf[WINDOW_SAMPLES_16K:]
            prob = self._predict(np.ascontiguousarray(window, dtype=np.float32))
            self.windows += 1
            for kind, data in self.sm.step(prob, frame.seq, frame.t_ns):
                event = _EVENT_TYPES[kind](**data)
                log = logger.debug if kind.startswith("onset") else logger.info
                log("[%s] %s %s", self.bus.session_id, event.name,
                    {k: v for k, v in data.items() if k != "last_voiced_t_ns"})
                self.bus.publish(event)

    async def run(self) -> None:
        sub = self.bus.subscribe("vad", AudioFrame, maxsize=self.settings.inbound_audio_queue)
        self.sub = sub
        try:
            async for frame in sub:
                self.process(frame)  # type: ignore[arg-type]
        finally:
            self.bus.unsubscribe(sub)
            logger.debug("[%s] VAD stopped after %d windows", self.bus.session_id, self.windows)
