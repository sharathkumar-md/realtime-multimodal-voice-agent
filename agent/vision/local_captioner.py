"""Local fast captioner (SmolVLM-256M on the GPU, ~250 ms per frame).

Runs on every keyframe right away, so the visual context is never more than ~0.5 s behind the camera
even when Gemini is slow (2-8 s on the free tier) or unavailable (503). Gemini's richer description
replaces it in the prompt once it arrives (VisualMemory prefers source "gemini").
"""
from __future__ import annotations

import asyncio
import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from agent.core.bus import EventBus
from agent.core.config import Settings
from agent.core.events import Keyframe, SceneDescription
from agent.vision.memory import VisualMemory

logger = logging.getLogger(__name__)

CAPTION_PROMPT = ("Describe this image in one short sentence: the person, what they hold or show, "
                  "salient objects with colours, and any visible text.")


class LocalVLM:
    def __init__(self, settings: Settings) -> None:
        import torch
        from PIL import Image  # noqa: F401
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-vlm")
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(settings.local_vlm_model)
        if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor,
                                                                   "do_image_splitting"):
            self.processor.image_processor.do_image_splitting = False  # 1 tile: ~64 visual tokens
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(settings.local_vlm_model, dtype=dtype).to(device)
        self.model.eval()
        self.device, self.dtype = device, dtype
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": CAPTION_PROMPT}]}]
        self.prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        logger.info("Local VLM %s loaded on %s in %.1fs", settings.local_vlm_model, device, time.perf_counter() - t0)
        from PIL import Image as _Image

        buf = io.BytesIO()
        _Image.new("RGB", (512, 384), (120, 120, 120)).save(buf, format="JPEG")
        t1 = time.perf_counter()
        self._caption_sync(buf.getvalue())
        logger.info("Local VLM warm-up %.0f ms", (time.perf_counter() - t1) * 1000)

    def _caption_sync(self, jpeg: bytes) -> str:
        from PIL import Image

        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        inputs = self.processor(text=self.prompt, images=[image], return_tensors="pt").to(self.device, self.dtype)
        with self._torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=40, do_sample=False)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return text.strip().replace("\n", " ")

    async def caption(self, jpeg: bytes) -> tuple[str, float]:
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        text = await loop.run_in_executor(self._executor, self._caption_sync, jpeg)
        return text, (time.perf_counter() - t0) * 1000

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


class LocalDescriber:
    """Per-session: caption the newest keyframe (latest-wins), attach as source 'local'."""

    def __init__(self, bus: EventBus, memory: VisualMemory, vlm: LocalVLM) -> None:
        self.bus = bus
        self.memory = memory
        self.vlm = vlm
        self._pending: Keyframe | None = None
        self._wake = asyncio.Event()
        self.descriptions = 0
        self.coalesced = 0

    async def _listen(self) -> None:
        sub = self.bus.subscribe("local-describer", Keyframe, maxsize=32, drop_oldest=True)
        try:
            async for ev in sub:
                if self._pending is not None:
                    self.coalesced += 1
                self._pending = ev  # type: ignore[assignment]
                self._wake.set()
        finally:
            self.bus.unsubscribe(sub)

    async def _work(self) -> None:
        while True:
            await self._wake.wait()
            ev, self._pending = self._pending, None
            self._wake.clear()
            if ev is None:
                continue
            rec = self.memory.get(ev.keyframe_id)
            if rec is None:
                continue
            try:
                text, ms = await self.vlm.caption(rec.jpeg)
            except Exception as exc:  # noqa: BLE001
                logger.error("[%s] local caption failed: %r", self.bus.session_id, exc)
                continue
            self.descriptions += 1
            self.memory.attach_description(rec.keyframe_id, "local", text)
            logger.info("[%s] local caption keyframe #%d (%.0f ms): %s", self.bus.session_id, rec.keyframe_id, ms,
                        text)
            self.bus.publish(SceneDescription(keyframe_id=rec.keyframe_id, seq=rec.seq, source="local",
                                              trigger=ev.reason, text=text, latency_ms=round(ms, 1),
                                              image_bytes=len(rec.jpeg)))

    async def run(self) -> None:
        await asyncio.gather(self._listen(), self._work())
