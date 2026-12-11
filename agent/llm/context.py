"""Conversation state and prompt construction.

The model never sees images: visual context arrives as a few timestamped text descriptions from
VisualMemory (tens of tokens each), which keeps prefill tiny and time-to-first-token low.
History stores what the assistant actually *said* (Phase 4 truncates it at the barge-in point).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are {name}, a real-time voice assistant that can see the user through their webcam. "
    "Your replies are spoken aloud, so: answer in one or two short sentences, put the direct answer first, "
    "no lists, no markdown, no emojis, no stage directions. "
    "Use the camera notes when the user asks about what they are showing, doing, wearing or holding, or "
    "about their surroundings. Speak as if you see it yourself; never mention notes, frames or descriptions. "
    "The note marked NOW is what is visible right now; earlier notes describe what was visible before. "
    "If something is absent from the NOW note, it is not visible now: say so plainly (for example "
    "'No, your hands are empty now'). If the user names an object and the NOW note describes something "
    "that plausibly matches (a blue box when they say book), treat it as that object and answer. "
    "Only when the notes cannot settle the question (too small, unreadable, not described), say briefly "
    "that you cannot quite see it and ask them to hold it closer."
)


_VISUAL = re.compile(
    r"\b(see|seeing|look|looks|looking|show|showing|holding|hold|wear|wearing|colou?r|read|say|says|sign|"
    r"what('?s| is| are)? (this|that|these|those|on|in|behind)|which|how many|count|fingers?|hand|hands|"
    r"desk|table|room|behind|front|camera|picture|screen|object|thing|item|put|placed|still)\b", re.I)


def is_visual_question(text: str) -> bool:
    """Cheap check: does the utterance plausibly need the live camera view?"""
    return bool(_VISUAL.search(text))


@dataclass
class Turn:
    user: str
    assistant: str


def heard_text(spans: list[tuple[str, int, int]], played_samples: int) -> str:
    """What the user actually heard: whole phrases fully played, plus the played fraction of the phrase that
    was cut off (word-proportional), marked as interrupted. spans = (phrase, start_sample, end_sample)."""
    out: list[str] = []
    for text, start, end in spans:
        if played_samples >= end:
            out.append(text)
            continue
        if played_samples > start:
            words = text.split()
            k = int(len(words) * (played_samples - start) / max(1, end - start))
            if k:
                out.append(" ".join(words[:k]))
        break
    heard = " ".join(out).strip()
    return f"{heard}... (interrupted by the user)" if heard else "(interrupted by the user before speaking)"


class Conversation:
    def __init__(self, assistant_name: str, max_turns: int) -> None:
        self.system = SYSTEM_PROMPT.format(name=assistant_name)
        self.max_turns = max_turns
        self.turns: list[Turn] = []

    def add_turn(self, user: str, assistant_spoken: str) -> Turn:
        turn = Turn(user, assistant_spoken)
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]
        return turn

    @staticmethod
    def format_visual(visual: list[dict], pending_change_s: float | None) -> str:
        if not visual and pending_change_s is None:
            return "Camera notes: nothing visible yet."
        lines = ["Camera notes:"]
        if pending_change_s is not None:
            lines.append(f"- The view changed {pending_change_s:.1f}s ago and is not described yet.")
        for v in visual:
            tag = "NOW" if v.get("is_current") else f"{v['age_s']:.0f}s ago"
            lines.append(f"- [{tag}] {v['text']}")
        return "\n".join(lines)

    def build_messages(self, user_text: str, visual: list[dict], pending_change_s: float | None,
                       image_data_url: str | None = None) -> list[dict]:
        msgs: list[dict] = [{"role": "system", "content": self.system}]
        for t in self.turns:
            msgs.append({"role": "user", "content": t.user})
            if t.assistant:
                msgs.append({"role": "assistant", "content": t.assistant})
        notes = self.format_visual(visual, pending_change_s)
        if image_data_url:
            notes += "\nThe attached image is the live camera view right now; it overrides older notes."
        msgs.append({"role": "system", "content": notes})
        if image_data_url:
            msgs.append({"role": "user", "content": [{"type": "text", "text": user_text},
                                                     {"type": "image_url", "image_url": {"url": image_data_url}}]})
        else:
            msgs.append({"role": "user", "content": user_text})
        return msgs
