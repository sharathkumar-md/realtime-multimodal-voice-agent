"""Bounded visual memory: the latest frame + a ring buffer of keyframes and their text descriptions.

The answering model never receives raw frames. At turn time it receives `context_for_prompt()`:
a few timestamped text descriptions (tens of tokens each) instead of images (hundreds of tokens each).
"""
from __future__ import annotations

import collections
import logging
import time
from dataclasses import dataclass, field

from agent.vision.features import FrameFeatures

logger = logging.getLogger(__name__)


@dataclass
class FrameRecord:
    seq: int
    t_ns: int
    jpeg: bytes
    features: FrameFeatures


@dataclass
class KeyframeRecord(FrameRecord):
    keyframe_id: int = 0
    reason: str = ""
    descriptions: dict[str, tuple[str, int]] = field(default_factory=dict)  # source -> (text, t_ns)


class VisualMemory:
    def __init__(self, capacity: int) -> None:
        self.latest: FrameRecord | None = None
        self.keyframes: collections.deque[KeyframeRecord] = collections.deque(maxlen=capacity)
        self._next_id = 1
        self.current_id: int | None = None  # keyframe that matches what the camera shows now
        self.pending_change = False         # filter saw a novel view that is still settling (not a keyframe yet)

    def set_latest(self, seq: int, t_ns: int, jpeg: bytes, features: FrameFeatures) -> None:
        self.latest = FrameRecord(seq, t_ns, jpeg, features)

    def add_keyframe(self, seq: int, t_ns: int, jpeg: bytes, features: FrameFeatures,
                     reason: str) -> KeyframeRecord:
        rec = KeyframeRecord(seq, t_ns, jpeg, features, keyframe_id=self._next_id, reason=reason)
        self._next_id += 1
        self.keyframes.append(rec)
        self.current_id = rec.keyframe_id
        return rec

    def find_by_features(self, features: FrameFeatures) -> KeyframeRecord | None:
        return next((k for k in self.keyframes if k.features is features), None)

    def promote_latest(self, reason: str) -> KeyframeRecord | None:
        """Make the latest frame a keyframe (if it is not already the newest keyframe)."""
        if self.latest is None:
            return None
        if self.keyframes and self.keyframes[-1].seq == self.latest.seq:
            return self.keyframes[-1]
        lt = self.latest
        return self.add_keyframe(lt.seq, lt.t_ns, lt.jpeg, lt.features, reason)

    def get(self, keyframe_id: int) -> KeyframeRecord | None:
        return next((k for k in self.keyframes if k.keyframe_id == keyframe_id), None)

    def attach_description(self, keyframe_id: int, source: str, text: str) -> None:
        rec = self.get(keyframe_id)
        if rec is None:
            logger.debug("description for evicted keyframe %d dropped", keyframe_id)
            return
        rec.descriptions[source] = (text, time.monotonic_ns())

    def last_described(self) -> KeyframeRecord | None:
        return next((k for k in reversed(self.keyframes) if k.descriptions), None)

    def context_for_prompt(self, now_ns: int | None = None, max_items: int = 3) -> list[dict]:
        """Described keyframes for the prompt, the one matching the current view first (is_current=True),
        then the rest newest-first: [{"keyframe_id", "age_s", "source", "text", "is_current"}]."""
        now_ns = now_ns or time.monotonic_ns()
        ordered = sorted(self.keyframes, key=lambda k: (k.keyframe_id != self.current_id, -k.keyframe_id))
        out = []
        for k in ordered:
            if not k.descriptions:
                continue
            source = "gemini" if "gemini" in k.descriptions else next(iter(k.descriptions))
            out.append({"keyframe_id": k.keyframe_id, "age_s": round((now_ns - k.t_ns) / 1e9, 1),
                        "source": source, "text": k.descriptions[source][0],
                        "is_current": k.keyframe_id == self.current_id})
            if len(out) >= max_items:
                break
        return out

    def current_view_described(self) -> bool:
        """False when what the camera shows now has no description yet (new keyframe still being described,
        or a change still settling): the answer would otherwise rely on stale notes."""
        if self.pending_change:
            return False
        cur = self.get(self.current_id) if self.current_id else None
        return cur is not None and bool(cur.descriptions)

    def undescribed_change_since_ns(self) -> int | None:
        """t_ns of the oldest keyframe newer than the last described one (None if all described)."""
        last = self.last_described()
        newer = [k for k in self.keyframes if last is None or k.keyframe_id > last.keyframe_id]
        newer = [k for k in newer if not k.descriptions]
        return newer[0].t_ns if newer else None
