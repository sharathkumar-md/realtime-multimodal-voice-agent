"""Session = one user conversation: its EventBus, Tracer, pipeline stages and outbound queue.

A session outlives its WebSocket: if the socket drops, the session waits `session_resume_s`
for the client to reconnect with the same session_id (conversation state, VAD/ASR state and
queued outbound messages survive), then shuts down.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from agent.audio.asr import ASRWorker, WhisperEngine
from agent.audio.vad import VADProcessor
from agent.core.bus import EventBus
from agent.core.config import Settings
from agent.core.events import (AudioFrame, ClientConnected, ClientDisconnected, FirstAudio, Keyframe,
                               PlaybackControl, PlaybackReport, ResponseCancelled, ResponseCommitted, ResponseDone, ResponseStarted, ResponseText,
                               SceneDescription, SpeechEnded, SpeechPaused, SpeechResumed, SpeechStarted,
                               Transcript, TransportStats, VideoFrame, VisionStats)
from agent.core.tracer import Tracer
from agent.core.turn_manager import TurnManager
from agent.llm.context import Conversation
from agent.llm.groq_llm import GroqLLM
from agent.transport.protocol import Frame, MsgType, pack, pack_json
from agent.tts.kokoro_engine import KokoroEngine
from agent.vision.describer import GeminiVision, SceneDescriber
from agent.vision.frame_filter import VisionStage
from agent.vision.local_captioner import LocalDescriber, LocalVLM
from agent.vision.memory import VisualMemory

logger = logging.getLogger(__name__)

MAX_CONCEALED_FRAMES = 50  # conceal audio gaps up to 1 s

# Events forwarded to the browser for UI / client-side metrics.
CLIENT_EVENTS = (SpeechStarted, SpeechPaused, SpeechResumed, SpeechEnded, Transcript, TransportStats,
                 Keyframe, SceneDescription, VisionStats, ResponseStarted, ResponseCommitted, ResponseText,
                 FirstAudio, ResponseDone, ResponseCancelled, PlaybackControl)


@dataclass
class Services:
    """Process-wide shared engines (models are loaded once, used by every session)."""
    settings: Settings
    whisper: WhisperEngine
    gemini: GeminiVision | None = None
    local_vlm: LocalVLM | None = None
    llm: GroqLLM | None = None
    tts: KokoroEngine | None = None


@dataclass
class _SeqTracker:
    expected: int | None = None
    gaps: int = 0
    out_of_order: int = 0

    def observe(self, seq: int) -> int:
        """Returns number of missing frames before this one."""
        missing = 0
        if self.expected is not None:
            if seq > self.expected:
                missing = seq - self.expected
                self.gaps += missing
            elif seq < self.expected:
                self.out_of_order += 1
                return 0
        self.expected = seq + 1
        return missing


@dataclass
class _Counters:
    audio_frames: int = 0
    video_frames: int = 0
    bytes_in: int = 0
    outbound_dropped: int = 0
    reconnects: int = 0
    rtt_ms: float | None = None
    audio_seq: _SeqTracker = field(default_factory=_SeqTracker)
    video_seq: _SeqTracker = field(default_factory=_SeqTracker)


class Session:
    def __init__(self, session_id: str, services: Services) -> None:
        settings = services.settings
        self.id = session_id
        self.settings = settings
        self.tracer = Tracer(session_id, settings.trace_dir)
        self.bus = EventBus(session_id, self.tracer)
        self.outbound: asyncio.Queue[bytes] = asyncio.Queue(settings.outbound_queue)
        self.counters = _Counters()
        self._out_seq = 0
        self._tts_seq = 0
        self._tasks: list[asyncio.Task] = []
        self._vad = VADProcessor(self.bus, settings)
        self._asr = ASRWorker(self.bus, settings, services.whisper)
        self.visual_memory = VisualMemory(settings.vision_keyframe_buffer)
        self._vision = VisionStage(self.bus, settings, self.visual_memory)
        self._describer = (SceneDescriber(self.bus, settings, self.visual_memory, services.gemini)
                           if services.gemini is not None else None)
        self._local = (LocalDescriber(self.bus, self.visual_memory, services.local_vlm)
                       if services.local_vlm is not None else None)
        self.conversation = Conversation(settings.assistant_name, settings.llm_history_turns)
        self._turns = (TurnManager(self.bus, settings, services.llm, services.tts, self.visual_memory,
                                   self.conversation, self.send_tts)
                       if services.llm is not None and services.tts is not None else None)
        self.attached = False
        self.closed = False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        stages = [("vad", self._vad.run()), ("asr", self._asr.run()), ("vision", self._vision.run()),
                  ("forward", self._forward_events()), ("stats", self._stats_loop())]
        for name, stage in (("describer", self._describer), ("local-describer", self._local),
                            ("turns", self._turns)):
            if stage is not None:
                stages.append((name, stage.run()))
            else:
                logger.warning("[%s] stage %s disabled (service unavailable)", self.id, name)
        for name, coro in stages:
            task = asyncio.create_task(coro, name=f"{self.id}:{name}")
            task.add_done_callback(self._on_task_done)
            self._tasks.append(task)
        logger.info("[%s] session started", self.id)

    def _on_task_done(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("[%s] stage %s crashed: %r", self.id, task.get_name(), exc, exc_info=exc)

    def on_attach(self, resumed: bool) -> None:
        self.attached = True
        if resumed:
            self.counters.reconnects += 1
        self.bus.publish(ClientConnected(resumed=resumed, reconnects=self.counters.reconnects))

    def on_detach(self, reason: str) -> None:
        self.attached = False
        self.bus.publish(ClientDisconnected(reason=reason))

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self.tracer.close()
        logger.info("[%s] session closed", self.id)

    # ------------------------------------------------------------------ inbound
    def on_audio(self, frame: Frame) -> None:
        c = self.counters
        missing = c.audio_seq.observe(frame.seq)
        if missing:
            # Loss concealment: fill short gaps with silence so the audio timeline (and VAD timing) stays
            # aligned with seq numbers. Long gaps are not filled (session effectively restarted).
            fill = min(missing, MAX_CONCEALED_FRAMES)
            logger.warning("[%s] audio gap: %d frame(s) missing before seq %d; concealing %d with silence",
                           self.id, missing, frame.seq, fill)
            silence = np.zeros(self.settings.sample_rate * self.settings.frame_ms // 1000, dtype=np.float32)
            for k in range(fill, 0, -1):
                self.bus.publish(AudioFrame(seq=frame.seq - k, client_ts_ms=frame.ts_ms, pcm=silence))
        c.audio_frames += 1
        c.bytes_in += len(frame.payload)
        pcm = np.frombuffer(frame.payload, dtype="<i2").astype(np.float32) / 32768.0
        self.bus.publish(AudioFrame(seq=frame.seq, client_ts_ms=frame.ts_ms, pcm=pcm))

    def on_video(self, frame: Frame) -> None:
        c = self.counters
        missing = c.video_seq.observe(frame.seq)
        if missing:
            logger.debug("[%s] video gap: %d frame(s) before seq %d (client-side skips)", self.id, missing,
                         frame.seq)
        c.video_frames += 1
        c.bytes_in += len(frame.payload)
        self.bus.publish(VideoFrame(seq=frame.seq, client_ts_ms=frame.ts_ms, jpeg=frame.payload))

    def on_control(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "ping":
            self.send_event("pong", {"t_client": msg.get("t_client"), "t_server_ms": time.time() * 1000})
        elif kind == "rtt":
            self.counters.rtt_ms = float(msg.get("rtt_ms", 0.0))
        elif kind == "client_stats":
            self.tracer.mark("client_stats", **{k: v for k, v in msg.items() if k != "type"})
        elif kind == "playback":
            try:
                self.bus.publish(PlaybackReport(session_id=self.id, gen_id=int(msg["gen_id"]),
                                                played_ms=float(msg["played_ms"]), state=str(msg.get("state", ""))))
            except (KeyError, TypeError, ValueError):
                logger.warning("[%s] malformed playback report: %s", self.id, msg)
        else:
            logger.debug("[%s] unhandled control message: %s", self.id, kind)

    # ------------------------------------------------------------------ outbound
    def _enqueue(self, data: bytes, droppable: bool) -> None:
        try:
            self.outbound.put_nowait(data)
        except asyncio.QueueFull:
            if not droppable:
                # Never drop audio: make room by discarding the oldest message.
                try:
                    self.outbound.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                self.outbound.put_nowait(data)
            self.counters.outbound_dropped += 1
            if self.counters.outbound_dropped in (1, 10, 100) or self.counters.outbound_dropped % 1000 == 0:
                logger.warning("[%s] outbound queue full, %d messages dropped", self.id,
                               self.counters.outbound_dropped)

    def send_tts(self, payload: bytes) -> None:
        """Reply audio (u32 gen_id + PCM16 @ 24 kHz). Never dropped."""
        self._tts_seq += 1
        self._enqueue(pack(MsgType.TTS_AUDIO, self._tts_seq, payload), droppable=False)

    def send_event(self, kind: str, data: dict) -> None:
        self._out_seq += 1
        self._enqueue(pack_json(MsgType.EVENT, self._out_seq, {"type": kind, **data}), droppable=True)

    async def _forward_events(self) -> None:
        sub = self.bus.subscribe("client-forward", *CLIENT_EVENTS, maxsize=512, drop_oldest=True)
        async for ev in sub:
            data = ev.to_dict()
            data.pop("session_id", None)
            self.send_event(ev.name, data)

    async def _stats_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.stats_interval_s)
            c = self.counters
            self.bus.publish(TransportStats(
                audio_frames=c.audio_frames, video_frames=c.video_frames, audio_gaps=c.audio_seq.gaps,
                video_gaps=c.video_seq.gaps,
                out_of_order=c.audio_seq.out_of_order + c.video_seq.out_of_order, bytes_in=c.bytes_in,
                outbound_dropped=c.outbound_dropped, reconnects=c.reconnects, rtt_ms=c.rtt_ms,
                audio_queue_depth=self._vad.sub.queue.qsize() if self._vad.sub else 0,
            ))
            v, d, loc = self._vision, self._describer, self._local
            self.bus.publish(VisionStats(
                frames_in=v.frames_in, stage_a_pass=v.stage_a_pass, keyframes=v.keyframes,
                descriptions=(d.descriptions if d else 0) + (loc.descriptions if loc else 0),
                describe_errors=d.errors if d else 0,
                rate_limited=d.rate_limited if d else 0, coalesced=d.coalesced if d else 0,
                avg_filter_ms=round(v.avg_filter_ms, 2),
            ))


class SessionManager:
    def __init__(self, services: Services) -> None:
        self.services = services
        self.settings = services.settings
        self._sessions: dict[str, Session] = {}
        self._expiry: dict[str, asyncio.Task] = {}
        self._owner: dict[str, object] = {}

    def attach(self, requested_id: str | None, owner: object) -> tuple[Session, bool]:
        """Resume an existing session or create a new one. `owner` identifies the WebSocket."""
        if requested_id and requested_id in self._sessions and not self._sessions[requested_id].closed:
            session = self._sessions[requested_id]
            expiry = self._expiry.pop(requested_id, None)
            if expiry:
                expiry.cancel()
            self._owner[requested_id] = owner
            session.on_attach(resumed=True)
            logger.info("[%s] session resumed (reconnect #%d)", requested_id, session.counters.reconnects)
            return session, True
        if requested_id:
            logger.info("Requested session %s unknown/expired; creating a new one", requested_id)
        session_id = uuid.uuid4().hex[:12]
        session = Session(session_id, self.services)
        self._sessions[session_id] = session
        self._owner[session_id] = owner
        session.start()
        session.on_attach(resumed=False)
        return session, False

    def detach(self, session: Session, owner: object, reason: str) -> None:
        if self._owner.get(session.id) is not owner:
            logger.debug("[%s] stale socket detached (already replaced)", session.id)
            return
        self._owner.pop(session.id, None)
        session.on_detach(reason)
        logger.info("[%s] client detached (%s); keeping session %.0fs for resume", session.id, reason,
                    self.settings.session_resume_s)
        self._expiry[session.id] = asyncio.create_task(self._expire(session))

    def is_owner(self, session: Session, owner: object) -> bool:
        return self._owner.get(session.id) is owner

    async def _expire(self, session: Session) -> None:
        try:
            await asyncio.sleep(self.settings.session_resume_s)
        except asyncio.CancelledError:
            return
        self._expiry.pop(session.id, None)
        self._sessions.pop(session.id, None)
        logger.info("[%s] resume window elapsed; closing session", session.id)
        await session.close()

    async def close_all(self) -> None:
        for task in self._expiry.values():
            task.cancel()
        await asyncio.gather(*(s.close() for s in self._sessions.values()), return_exceptions=True)
        self._sessions.clear()
