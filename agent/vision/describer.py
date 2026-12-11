"""Scene describer: turns keyframes into short text descriptions with Gemini, OFF the latency-critical path.

* GeminiVision is shared by all sessions and enforces one global rate limit (free-tier RPM is per key).
* SceneDescriber (per session) keeps at most one pending request, latest-wins: if newer keyframes arrive
  while waiting for a rate-limit slot, older ones are skipped (counted as 'coalesced').
* When the user starts speaking and the camera changed since the last description, the latest frame
  is promoted to a keyframe and described with priority, so a fresh description is usually ready by the
  time the turn ends (Gemini ~1 s vs typical utterance 1.5-4 s).
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from agent.core.bus import EventBus
from agent.core.config import Settings
from agent.core.events import Keyframe, SceneDescription
from agent.vision.features import shrink_jpeg
from agent.vision.memory import VisualMemory

logger = logging.getLogger(__name__)

DESCRIBE_PROMPT = (
    "You are the eyes of a real-time voice assistant. Describe this webcam frame for someone who cannot "
    "see it, in at most 45 words of plain sentences. Mention: people (pose, gestures, what they hold or "
    "point at), the most salient objects with colours, counts where relevant (e.g. fingers raised), and "
    "any readable text verbatim in quotes. No preamble, no speculation."
)


class RateLimited(Exception):
    pass


class RateLimiter:
    def __init__(self, min_interval_s: float) -> None:
        self.min_interval_s = min_interval_s
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> float:
        """Wait for the next slot; returns seconds waited."""
        async with self._lock:
            wait = self._next - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._next = time.monotonic() + self.min_interval_s
            return max(0.0, wait)

    def penalize(self, seconds: float) -> None:
        self._next = max(self._next, time.monotonic() + seconds)


class GeminiVision:
    def __init__(self, api_key: str, settings: Settings) -> None:
        from google import genai
        from google.genai import types

        self._types = types
        self.client = genai.Client(api_key=api_key)
        self.models = [m.strip() for m in settings.gemini_models.split(",") if m.strip()]
        self._model_idx = 0
        self.failovers = 0
        self.timeout_s = settings.gemini_timeout_s
        self.image_px = settings.gemini_image_px
        self.limiter = RateLimiter(settings.gemini_min_interval_s)
        self._thinking = [
            ("thinking_level=MINIMAL", lambda: types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)),
            ("thinking_budget=0", lambda: types.ThinkingConfig(thinking_budget=0)),
            ("none", lambda: None),
        ]
        self._thinking_idx = 0
        self._penalty_s = 15.0
        logger.info("GeminiVision ready: models=%s, min interval %.1fs", self.models, settings.gemini_min_interval_s)

    @property
    def model(self) -> str:
        return self.models[self._model_idx]

    def _failover(self, reason: str) -> bool:
        """Switch to the next model in the chain; False when the whole chain was tried."""
        self.failovers += 1
        old = self.model
        self._model_idx = (self._model_idx + 1) % len(self.models)
        logger.warning("Gemini %s on %s -> failing over to %s", reason, old, self.model)
        return self._model_idx != 0

    async def warm_up(self) -> None:
        """One tiny request at startup: validates the model chain and avoids a slow first real call."""
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (128, 128, 128)).save(buf, format="JPEG")
        try:
            await self.limiter.acquire()
            _, ms = await self.describe(buf.getvalue())
            logger.info("Gemini warm-up OK on %s (%.0f ms)", self.model, ms)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gemini warm-up failed: %r", exc)

    def _shrink(self, jpeg: bytes) -> bytes:
        return shrink_jpeg(jpeg, self.image_px)

    async def describe(self, jpeg: bytes) -> tuple[str, float]:
        """One description; caller must have acquired a rate-limit slot. Returns (text, ms).
        Overload (503) / quota (429) fail over through the model chain within the same slot; if every
        model fails, the limiter is penalised and RateLimited is raised."""
        types = self._types
        jpeg = self._shrink(jpeg)
        tried = 0
        while True:
            label, make = self._thinking[self._thinking_idx]
            cfg = {"max_output_tokens": 120, "temperature": 0.2}
            thinking = make()
            if thinking is not None:
                cfg["thinking_config"] = thinking
            t0 = time.perf_counter()
            try:
                resp = await asyncio.wait_for(
                    self.client.aio.models.generate_content(
                        model=self.model,
                        contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), DESCRIBE_PROMPT],
                        config=types.GenerateContentConfig(**cfg),
                    ),
                    timeout=self.timeout_s,
                )
            except Exception as exc:  # noqa: BLE001
                msg = str(exc)
                if msg.startswith("400") and self._thinking_idx < len(self._thinking) - 1:
                    logger.warning("Gemini rejected %s; falling back to %s", label,
                                   self._thinking[self._thinking_idx + 1][0])
                    self._thinking_idx += 1
                    continue
                if msg.startswith(("429", "503", "404")):
                    tried += 1
                    self._failover(msg[:3])
                    if tried < len(self.models):
                        continue
                    # every model in the chain failed: back off before the next attempt
                    self.limiter.penalize(self._penalty_s if msg.startswith("429") else 3.0)
                    logger.warning("Gemini chain exhausted (%s); backing off", msg[:3])
                    if msg.startswith("429"):
                        self._penalty_s = min(self._penalty_s * 2, 120.0)
                    raise RateLimited(msg[:120]) from exc
                raise
            self._penalty_s = 15.0
            text = (resp.text or "").strip().replace("\n", " ")
            return text, (time.perf_counter() - t0) * 1000


@dataclass
class _Request:
    keyframe_id: int
    trigger: str


class SceneDescriber:
    def __init__(self, bus: EventBus, settings: Settings, memory: VisualMemory, gemini: GeminiVision) -> None:
        self.bus = bus
        self.settings = settings
        self.memory = memory
        self.gemini = gemini
        self._pending: _Request | None = None
        self._in_flight: int | None = None
        self._wake = asyncio.Event()
        self.descriptions = 0
        self.errors = 0
        self.rate_limited = 0
        self.coalesced = 0

    def _request(self, req: _Request) -> None:
        if self._pending is not None:
            if self._pending.trigger == "speech_start" and req.trigger == "keyframe":
                # keep the priority request but move it to the newer frame
                req = _Request(req.keyframe_id, "speech_start")
            self.coalesced += 1
        self._pending = req
        self._wake.set()

    async def _listen(self) -> None:
        sub = self.bus.subscribe("describer", Keyframe, maxsize=64, drop_oldest=True)
        try:
            async for ev in sub:
                trigger = "speech_start" if ev.reason == "speech_start" else "keyframe"  # type: ignore[attr-defined]
                self._request(_Request(ev.keyframe_id, trigger))  # type: ignore[attr-defined]
        finally:
            self.bus.unsubscribe(sub)

    async def _work(self) -> None:
        while True:
            await self._wake.wait()
            waited = await self.gemini.limiter.acquire()
            req, self._pending = self._pending, None
            self._wake.clear()
            if req is None:
                continue
            rec = self.memory.get(req.keyframe_id)
            if rec is None:
                logger.debug("[%s] keyframe %d evicted before description", self.bus.session_id, req.keyframe_id)
                continue
            self._in_flight = rec.keyframe_id
            try:
                text, ms = await self.gemini.describe(rec.jpeg)
            except (RateLimited, asyncio.TimeoutError) as exc:
                if isinstance(exc, RateLimited):
                    self.rate_limited += 1
                else:
                    self.errors += 1
                logger.warning("[%s] describe of keyframe %d failed transiently (%r); retrying unless superseded",
                               self.bus.session_id, req.keyframe_id, exc)
                if self._pending is None:  # nothing newer queued: retry this one at the next slot
                    self._request(req)
                continue
            except Exception as exc:  # noqa: BLE001
                self.errors += 1
                logger.error("[%s] describe failed for keyframe %d: %r", self.bus.session_id, req.keyframe_id, exc)
                continue
            finally:
                self._in_flight = None
            self.descriptions += 1
            self.memory.attach_description(rec.keyframe_id, "gemini", text)
            logger.info("[%s] described keyframe #%d (%s, %.0f ms, waited %.1fs for slot): %s",
                        self.bus.session_id, rec.keyframe_id, req.trigger, ms, waited, text)
            self.bus.publish(SceneDescription(keyframe_id=rec.keyframe_id, seq=rec.seq, source="gemini",
                                              trigger=req.trigger, text=text, latency_ms=round(ms, 1),
                                              image_bytes=len(rec.jpeg)))

    async def run(self) -> None:
        await asyncio.gather(self._listen(), self._work())
