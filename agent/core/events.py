"""Typed events exchanged over the per-session EventBus.

Every event carries `t_ns` (time.monotonic_ns at creation) so the tracer can reconstruct
per-stage latencies. Events with TRACE=False (raw media) are not written to the trace.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

import numpy as np


@dataclass(kw_only=True)
class Event:
    session_id: str = ""
    t_ns: int = field(default_factory=time.monotonic_ns)

    TRACE: ClassVar[bool] = True

    @property
    def name(self) -> str:
        return type(self).__name__

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view: binary/array payloads replaced by their length."""
        out: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, (bytes, bytearray, memoryview, np.ndarray)):
                out[f"{f.name}_len"] = len(value)
            else:
                out[f.name] = value
        return out


# ----------------------------------------------------------------------------- transport / media
@dataclass(kw_only=True)
class AudioFrame(Event):
    """20 ms of mono float32 audio at settings.sample_rate."""
    TRACE: ClassVar[bool] = False
    seq: int
    client_ts_ms: int
    pcm: np.ndarray


@dataclass(kw_only=True)
class VideoFrame(Event):
    TRACE: ClassVar[bool] = False
    seq: int
    client_ts_ms: int
    jpeg: bytes


@dataclass(kw_only=True)
class ClientConnected(Event):
    resumed: bool
    reconnects: int


@dataclass(kw_only=True)
class ClientDisconnected(Event):
    reason: str


@dataclass(kw_only=True)
class TransportStats(Event):
    audio_frames: int
    video_frames: int
    audio_gaps: int
    video_gaps: int
    out_of_order: int
    bytes_in: int
    outbound_dropped: int
    reconnects: int
    rtt_ms: float | None
    audio_queue_depth: int


# ----------------------------------------------------------------------------- VAD / turn-taking
@dataclass(kw_only=True)
class SpeechOnset(Event):
    """First voiced VAD window while idle: possible start of speech (not yet debounced)."""
    seq: int
    prob: float


@dataclass(kw_only=True)
class SpeechOnsetRejected(Event):
    """The onset candidate went silent before min_speech_ms: it was a click/cough/noise."""
    seq: int
    voiced_ms: int


@dataclass(kw_only=True)
class SpeechStarted(Event):
    utterance_id: int
    start_seq: int


@dataclass(kw_only=True)
class SpeechPaused(Event):
    """Short silence inside a turn: trigger for speculative ASR / generation."""
    utterance_id: int
    last_voiced_seq: int
    last_voiced_t_ns: int
    silence_ms: int


@dataclass(kw_only=True)
class SpeechResumed(Event):
    """User kept talking after a SpeechPaused: speculative work must be discarded."""
    utterance_id: int
    pause_ms: int


@dataclass(kw_only=True)
class SpeechEnded(Event):
    """End of turn committed. last_voiced_* marks 'the moment the user finished' for TTFAB."""
    utterance_id: int
    last_voiced_seq: int
    last_voiced_t_ns: int
    speech_ms: int


# ----------------------------------------------------------------------------- vision
@dataclass(kw_only=True)
class Keyframe(Event):
    """A frame that passed both filter stages and entered the keyframe memory."""
    keyframe_id: int
    seq: int
    reason: str              # "first" | "change" | "change_unstable" | "speech_start"
    change: float            # stage A: local gain-compensated change vs reference (gray levels)
    novelty: float           # stage B: min local change vs every keyframe in memory
    filter_ms: float


@dataclass(kw_only=True)
class SceneDescription(Event):
    keyframe_id: int
    seq: int
    source: str              # "gemini" | "local"
    trigger: str             # "keyframe" | "speech_start"
    text: str
    latency_ms: float
    image_bytes: int


@dataclass(kw_only=True)
class VisionStats(Event):
    frames_in: int
    stage_a_pass: int
    keyframes: int
    descriptions: int
    describe_errors: int
    rate_limited: int
    coalesced: int           # describe requests superseded by a newer keyframe before being sent
    avg_filter_ms: float


# ----------------------------------------------------------------------------- response generation
@dataclass(kw_only=True)
class ResponseStarted(Event):
    gen_id: int
    utterance_id: int
    speculative: bool        # started at SpeechPaused, before the turn was committed
    user_text: str


@dataclass(kw_only=True)
class ResponseCommitted(Event):
    """Turn committed and this generation kept: held audio is released to the client."""
    gen_id: int
    utterance_id: int
    held_chunks: int


@dataclass(kw_only=True)
class ResponseText(Event):
    gen_id: int
    text: str                # phrase sent to TTS


@dataclass(kw_only=True)
class FirstAudio(Event):
    """First reply audio chunk handed to the transport. All *_ms are relative to the user's last voiced
    audio frame (server arrival time) = the 'user finished speaking' instant."""
    gen_id: int
    utterance_id: int
    ttfab_server_ms: float
    commit_ms: float | None          # VAD committed end of turn
    spec_start_ms: float | None      # generation started (speculative or not)
    llm_first_token_ms: float | None
    first_phrase_ms: float | None
    tts_first_audio_ms: float | None
    llm_model: str
    visual_sources: str              # e.g. "gemini:2,local:1"


@dataclass(kw_only=True)
class ResponseDone(Event):
    gen_id: int
    utterance_id: int
    text: str
    audio_ms: float
    llm_ms: float


@dataclass(kw_only=True)
class ResponseCancelled(Event):
    gen_id: int
    utterance_id: int
    reason: str              # "user_resumed" | "transcript_changed" | "barge_in" | "client_cancel" | "error"
    was_committed: bool


# ----------------------------------------------------------------------------- ASR
@dataclass(kw_only=True)
class Transcript(Event):
    utterance_id: int
    text: str
    final: bool
    speculative: bool           # produced at SpeechPaused, before the turn was committed
    reused_speculative: bool    # final transcript taken from the speculative run (zero extra ASR latency)
    asr_ms: float
    audio_ms: float


# ----------------------------------------------------------------------------- playback (barge-in)
@dataclass(kw_only=True)
class PlaybackControl(Event):
    """Server -> client: pause / resume / (flush is implied by ResponseCancelled) the reply playback."""
    gen_id: int
    action: str          # "pause" | "resume"
    reason: str          # "onset" | "onset_rejected" | "pause_timeout"
    onset_seq: int = -1
    latency_ms: float = 0.0  # onset audio frame arrival -> this control published


@dataclass(kw_only=True)
class PlaybackReport(Event):
    """Client -> server: how much of a generation's audio was actually played (after flush / at end)."""
    gen_id: int
    played_ms: float
    state: str           # "flushed" | "finished"
