"""Dynamic visual buffering: decide which webcam frames carry new information.

Per frame (~1-2 ms CPU), using the local, gain-compensated change score from features.local_change:
  Stage A  change    : changed vs the last reference frame?            (rejects static scene, noise,
                                                                         flicker, lighting changes)
  Stage B  novelty   : different from EVERY keyframe in memory?         (rejects re-visits, e.g. a card
                                                                         put away -> earlier state;
                                                                         keeps memory diverse, cf. KTV)
  Stability          : promote the candidate once the image settles     (avoids motion-blurred frames;
                       (change vs previous frame < stable threshold),    bounded by max_unstable_s so
                       or after max_unstable_s of continuous motion       continuous motion still yields one)
Only keyframes are described by the (expensive, rate-limited) VLM; the answering model receives their
short text descriptions instead of images.

FrameFilter is pure (offline-testable, used by bench/eval_vision.py); VisionStage wires it to the bus.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import time
from dataclasses import dataclass

from agent.core.bus import EventBus
from agent.core.config import Settings
from agent.core.events import Keyframe, SpeechStarted, VideoFrame
from agent.vision.features import FrameFeatures, extract, local_change
from agent.vision.memory import VisualMemory

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FilterDecision:
    features: FrameFeatures
    passed_a: bool
    keyframe: bool
    reason: str          # first | static | seen | pending | change | change_unstable
    change: float        # stage A score vs reference
    novelty: float       # stage B score: min local change vs memory
    filter_ms: float
    match: FrameFeatures | None = None  # memory entry matching the current view (when "seen")


class FrameFilter:
    def __init__(self, change_threshold: float, novelty_threshold: float, stable_threshold: float,
                 max_unstable_s: float, memory_size: int) -> None:
        self.change_threshold = change_threshold
        self.novelty_threshold = novelty_threshold
        self.stable_threshold = stable_threshold
        self.max_unstable_s = max_unstable_s
        self._ref: FrameFeatures | None = None      # last frame that passed stage A
        self._prev: FrameFeatures | None = None     # previous frame (stability check)
        self._pending_since: float | None = None    # time a novel-but-unstable candidate appeared
        self._pending_change = 0.0
        self._memory: collections.deque[FrameFeatures] = collections.deque(maxlen=memory_size)

    def changed(self, a: FrameFeatures, b: FrameFeatures) -> tuple[bool, float]:
        score, _ = local_change(a, b)
        return score >= self.change_threshold, score

    def _novelty(self, f: FrameFeatures) -> tuple[float, FrameFeatures]:
        scores = [(local_change(f, m)[0], m) for m in self._memory]
        return min(scores, key=lambda x: x[0])

    def remember(self, f: FrameFeatures) -> None:
        """Add an externally promoted keyframe (e.g. speech-start refresh) to the novelty memory."""
        if not any(m is f for m in self._memory):
            self._memory.append(f)

    def process(self, jpeg: bytes, t_s: float | None = None) -> FilterDecision:
        t0 = time.perf_counter()
        now = time.monotonic() if t_s is None else t_s
        f = extract(jpeg)
        prev, self._prev = self._prev, f

        def done(**kw) -> FilterDecision:
            return FilterDecision(features=f, filter_ms=(time.perf_counter() - t0) * 1000, **kw)

        if self._ref is None:
            self._ref = f
            self._memory.append(f)
            return done(passed_a=True, keyframe=True, reason="first", change=255.0, novelty=255.0)

        if self._pending_since is None:
            passed_a, change = self.changed(f, self._ref)
            if not passed_a:
                return done(passed_a=False, keyframe=False, reason="static", change=round(change, 2), novelty=0.0)
            self._pending_change = change
        else:
            change = self._pending_change  # already in a pending change: report the triggering score
        self._ref = f  # update even if B rejects: the same change is not re-tested every frame

        novelty, match = self._novelty(f)
        if novelty < self.novelty_threshold:
            self._pending_since = None
            return done(passed_a=True, keyframe=False, reason="seen", change=round(change, 2),
                        novelty=round(novelty, 2), match=match)

        stable = prev is not None and local_change(f, prev)[0] < self.stable_threshold
        if not stable:
            if self._pending_since is None:
                self._pending_since = now
            if now - self._pending_since < self.max_unstable_s:
                return done(passed_a=True, keyframe=False, reason="pending", change=round(change, 2),
                            novelty=round(novelty, 2))
        reason = "change" if stable else "change_unstable"
        self._pending_since = None
        self._memory.append(f)
        return done(passed_a=True, keyframe=True, reason=reason, change=round(change, 2), novelty=round(novelty, 2))


class VisionStage:
    """Bus stage: VideoFrame -> (latest frame in VisualMemory) + Keyframe events."""

    def __init__(self, bus: EventBus, settings: Settings, memory: VisualMemory) -> None:
        self.bus = bus
        self.settings = settings
        self.memory = memory
        self.filter = FrameFilter(settings.vision_change_threshold, settings.vision_novelty_threshold,
                                  settings.vision_stable_threshold, settings.vision_max_unstable_s,
                                  settings.vision_keyframe_buffer)
        self.frames_in = 0
        self.stage_a_pass = 0
        self.keyframes = 0
        self._filter_ms_total = 0.0

    @property
    def avg_filter_ms(self) -> float:
        return self._filter_ms_total / self.frames_in if self.frames_in else 0.0

    def process(self, frame: VideoFrame) -> None:
        try:
            d = self.filter.process(frame.jpeg)
        except Exception as exc:  # noqa: BLE001  (corrupt JPEG from client must not kill the stage)
            logger.warning("[%s] undecodable video frame seq=%d: %s", self.bus.session_id, frame.seq, exc)
            return
        self.frames_in += 1
        self._filter_ms_total += d.filter_ms
        self.memory.set_latest(frame.seq, frame.t_ns, frame.jpeg, d.features)
        self.memory.pending_change = d.reason == "pending"
        if d.passed_a:
            self.stage_a_pass += 1
        if not d.keyframe:
            if d.reason == "seen" and d.match is not None:
                rec = self.memory.find_by_features(d.match)
                if rec is not None and self.memory.current_id != rec.keyframe_id:
                    self.memory.current_id = rec.keyframe_id
                    logger.info("[%s] frame %d returned to known scene (keyframe #%d, novelty=%.1f)",
                                self.bus.session_id, frame.seq, rec.keyframe_id, d.novelty)
            return
        self.keyframes += 1
        rec = self.memory.add_keyframe(frame.seq, frame.t_ns, frame.jpeg, d.features, d.reason)
        logger.info("[%s] keyframe #%d (seq=%d, %s, change=%.1f, novelty=%.1f, %.1f ms)", self.bus.session_id,
                    rec.keyframe_id, frame.seq, d.reason, d.change, d.novelty, d.filter_ms)
        self.bus.publish(Keyframe(keyframe_id=rec.keyframe_id, seq=frame.seq, reason=d.reason,
                                  change=d.change, novelty=d.novelty, filter_ms=round(d.filter_ms, 2)))

    def on_speech_start(self) -> None:
        """User started talking: if the camera view differs from the current keyframe (e.g. a change still
        waiting for the stability rule), promote the latest frame now so describers start immediately and
        a description is ready by the end of the turn."""
        latest = self.memory.latest
        if latest is None or not self.settings.describe_on_speech_start:
            return
        current = self.memory.get(self.memory.current_id) if self.memory.current_id else None
        if current is not None and not self.filter.changed(latest.features, current.features)[0]:
            return
        rec = self.memory.promote_latest("speech_start")
        if rec is None:
            return
        self.filter.remember(rec.features)
        self.keyframes += 1
        logger.info("[%s] speech start: view changed, promoted frame seq=%d to keyframe #%d",
                    self.bus.session_id, rec.seq, rec.keyframe_id)
        self.bus.publish(Keyframe(keyframe_id=rec.keyframe_id, seq=rec.seq, reason="speech_start",
                                  change=0.0, novelty=0.0, filter_ms=0.0))

    async def _speech_loop(self) -> None:
        sub = self.bus.subscribe("vision-speech", SpeechStarted, maxsize=16)
        try:
            async for _ in sub:
                self.on_speech_start()
        finally:
            self.bus.unsubscribe(sub)

    async def run(self) -> None:
        sub = self.bus.subscribe("vision", VideoFrame, maxsize=self.settings.inbound_video_queue, drop_oldest=True)
        speech = asyncio.create_task(self._speech_loop())
        try:
            async for frame in sub:
                self.process(frame)  # type: ignore[arg-type]
        finally:
            speech.cancel()
            self.bus.unsubscribe(sub)
            logger.info("[%s] vision stats: frames=%d stageA=%d keyframes=%d avg=%.2fms dropped=%d",
                        self.bus.session_id, self.frames_in, self.stage_a_pass, self.keyframes,
                        self.avg_filter_ms, sub.dropped)
