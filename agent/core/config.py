"""Runtime settings. Every field can be overridden by an upper-case env var of the same name
(e.g. VAD_COMMIT_SILENCE_MS=280). Values are logged once at startup."""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, fields

logger = logging.getLogger(__name__)


def _cast(raw: str, default):
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return type(default)(raw)


@dataclass(frozen=True)
class Settings:
    # Server
    host: str = "127.0.0.1"
    port: int = 8000
    # Audio in (client sends PCM16 mono)
    sample_rate: int = 16000
    frame_ms: int = 20
    # VAD (Silero, 32 ms windows)
    vad_threshold: float = 0.5
    vad_neg_threshold: float = 0.35
    vad_min_speech_ms: int = 96          # voiced run needed to declare speech start
    vad_speculative_silence_ms: int = 96  # pause -> start speculative ASR / LLM
    vad_commit_silence_ms: int = 320     # silence -> commit end of turn
    asr_preroll_ms: int = 480            # audio kept before speech start (covers min_speech + margin)
    # ASR (faster-whisper)
    asr_model: str = "base.en"
    asr_device: str = "cuda"
    asr_compute_type: str = "int8_float16"
    # Partial transcriptions while the user speaks. Besides live captions they keep CTranslate2 warm:
    # measured on the RTX 3050, Whisper takes ~400 ms after 5 s idle vs ~100 ms when warm.
    asr_partial_first_ms: int = 300
    asr_partial_interval_ms: int = 700
    # Vision: two-stage frame filter + keyframe memory
    vision_change_threshold: float = 12.0   # stage A: local change (gray levels) vs reference frame
    vision_novelty_threshold: float = 15.0  # stage B: min local change vs every keyframe in memory
    vision_stable_threshold: float = 8.0    # frame-to-frame change below this = image has settled
    vision_max_unstable_s: float = 1.0      # accept a novel frame after this long even if still moving
    vision_keyframe_buffer: int = 8
    # Scene describer (Gemini, off the latency-critical path)
    vision_describer: str = "gemini"     # "gemini" | "none"
    # Comma-separated failover chain: on 503 (overloaded) / 429 (quota) the next model is tried.
    gemini_models: str = "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.8-flash"
    gemini_min_interval_s: float = 4.0   # global rate limit across sessions (free tier RPM)
    gemini_timeout_s: float = 10.0
    gemini_image_px: int = 384           # keyframes are downscaled to this width before upload
    describe_on_speech_start: bool = True  # refresh the description when the user starts talking
    # Local fast captioner (fallback / freshness for Gemini). Off by default: measured on the RTX 3050 it
    # contends for the GPU with the latency-critical ASR/TTS (+120 ms ASR, +225 ms TTS during a caption),
    # needs ~1 s per caption, hallucinated objects on 2/2 test frames, and adds ~1 GB RAM.
    vision_local_captioner: bool = False
    local_vlm_model: str = "HuggingFaceTB/SmolVLM-256M-Instruct"
    # Answering LLM (Groq), streaming
    llm_models: str = "qwen/qwen3.8-27b,openai/gpt-oss-20b"  # failover chain
    llm_max_tokens: int = 120
    llm_temperature: float = 0.6
    llm_first_token_timeout_s: float = 2.0
    llm_hedge_after_s: float = 0.45     # duplicate the request if no first token by then (0 = off);
                                        # 0.45 not 0.3: hedges cost free-tier tokens (200k/day)
    llm_history_turns: int = 6
    # Freshness guard: when the camera view changed and is not described yet (Gemini takes 1-8 s), attach the
    # latest frame as an image to the answer request (multimodal model), else answer from text notes.
    freshness_guard: bool = True
    llm_vision_model: str = "qwen/qwen3.8-27b"
    llm_vision_timeout_s: float = 1.5
    llm_image_px: int = 256              # ~half the image tokens of 384 px (free-tier ITPM is 7000)
    llm_vision_cooldown_s: float = 30.0  # after a 429 on image requests (free tier TPM is small)
    assistant_name: str = "Nova"
    # TTS (Kokoro)
    # Barge-in: pause playback on the first voiced VAD window, cancel on confirmed speech, resume otherwise
    barge_in_pause: bool = True
    barge_in_pause_timeout_s: float = 0.6
    tts_voice: str = "af_heart"
    tts_device: str = "cuda"
    tts_first_phrase_words: int = 4      # flush the first phrase early to cut time-to-first-audio
    tts_phrase_words: int = 14
    tts_chunk_ms: int = 200
    # Silence kept around each synthesized phrase (Kokoro pads ~350 ms before / ~480 ms after; see trim_silence)
    tts_lead_keep_ms: int = 30
    tts_sentence_pause_ms: int = 220
    tts_clause_pause_ms: int = 120              # size of audio frames sent to the client
    # Sessions / queues
    session_resume_s: float = 30.0
    inbound_audio_queue: int = 500      # 500 x 20 ms = 10 s of audio before drops
    inbound_video_queue: int = 8        # video is drop-oldest
    outbound_queue: int = 1024
    stats_interval_s: float = 2.0
    trace_dir: str = "logs/traces"

    @classmethod
    def from_env(cls) -> "Settings":
        kwargs = {}
        for f in fields(cls):
            raw = os.getenv(f.name.upper())
            if raw is None or raw == "":
                continue
            try:
                kwargs[f.name] = _cast(raw, f.default)
            except ValueError:
                logger.warning("Ignoring invalid env %s=%r (expected %s)", f.name.upper(), raw,
                               type(f.default).__name__)
        settings = cls(**kwargs)
        if kwargs:
            logger.info("Settings overridden from env: %s", sorted(kwargs))
        return settings

    def log_summary(self) -> None:
        logger.info("Settings: %s", asdict(self))
