"""Phase 4: barge-in fast path (pause on onset, cancel on confirm, resume on false onset) and history
truncation to what the user actually heard. Drives the real TurnManager with fake LLM / TTS engines."""
from __future__ import annotations

import asyncio
import time

import numpy as np

from agent.core.bus import EventBus
from agent.core.config import Settings
from agent.core.events import (PlaybackControl, PlaybackReport, ResponseCancelled, ResponseDone, SpeechEnded,
                               SpeechOnset, SpeechOnsetRejected, SpeechStarted, Transcript)
from agent.core.turn_manager import TurnManager
from agent.llm.context import Conversation, heard_text

ANSWER = "Once upon a time, there was a cat. It loved fish very much and slept all day."
PHRASE_S = 0.5  # every fake phrase synthesizes to 0.5 s of audio


class FakeLLM:
    last_rate_limited = 0.0

    async def preconnect(self):
        return None

    async def stream(self, messages, model_out=None, **kwargs):
        if model_out is not None:
            model_out.append("fake")
        for word in ANSWER.split(" "):
            yield word + " "


class FakeTTS:
    async def keep_warm(self):
        return None

    async def synthesize(self, text):
        return np.zeros(int(PHRASE_S * 24000), dtype=np.float32), 1.0


class FakeMemory:
    latest = None

    def context_for_prompt(self, *a, **k):
        return []

    def undescribed_change_since_ns(self):
        return None

    def current_view_described(self):
        return True


async def _next(sub, kind, timeout=2.0):
    while True:
        ev = await asyncio.wait_for(sub.get(), timeout)
        if isinstance(ev, kind):
            return ev


async def _answered_turn():
    bus = EventBus("test")
    conv = Conversation("Nova", 6)
    sent: list[bytes] = []
    tm = TurnManager(bus, Settings(), FakeLLM(), FakeTTS(), FakeMemory(), conv, sent.append)
    task = asyncio.create_task(tm.run())
    sub = bus.subscribe("test", PlaybackControl, ResponseCancelled, ResponseDone)
    await asyncio.sleep(0)
    now = time.monotonic_ns()
    bus.publish(SpeechEnded(utterance_id=1, last_voiced_seq=10, last_voiced_t_ns=now, speech_ms=800))
    bus.publish(Transcript(utterance_id=1, text="Tell me a story", final=True, speculative=False,
                           reused_speculative=False, asr_ms=1.0, audio_ms=800.0))
    done = await _next(sub, ResponseDone)
    return bus, tm, conv, sub, task, done, sent


def test_false_onset_pauses_then_resumes():
    async def run():
        bus, tm, conv, sub, task, done, sent = await _answered_turn()
        assert sent, "reply audio was sent"
        bus.publish(SpeechOnset(seq=50, prob=0.8))
        pause = await _next(sub, PlaybackControl)
        assert (pause.action, pause.gen_id) == ("pause", done.gen_id)
        bus.publish(SpeechOnsetRejected(seq=50, voiced_ms=64))
        resume = await _next(sub, PlaybackControl)
        assert resume.action == "resume" and resume.reason == "onset_rejected"
        assert tm.stats["false_onsets"] == 1 and tm.stats["barge_in"] == 0
        task.cancel()

    asyncio.run(run())


def test_confirmed_barge_in_cancels_and_truncates_history():
    async def run():
        bus, tm, conv, sub, task, done, sent = await _answered_turn()
        bus.publish(SpeechOnset(seq=50, prob=0.9))
        assert (await _next(sub, PlaybackControl)).action == "pause"
        bus.publish(SpeechStarted(utterance_id=2, start_seq=50))
        cancelled = await _next(sub, ResponseCancelled)
        assert cancelled.gen_id == done.gen_id and cancelled.reason == "barge_in"
        # client flushed after 0.75 s of playback: first phrase whole, half of the second
        bus.publish(PlaybackReport(gen_id=done.gen_id, played_ms=750, state="flushed"))
        await asyncio.sleep(0.05)
        heard = conv.turns[-1].assistant
        assert heard.startswith("Once upon a time,") and "interrupted" in heard
        assert "slept all day" not in heard
        task.cancel()

    asyncio.run(run())


def test_pause_timeout_resumes_when_vad_hovers():
    async def run():
        bus, tm, conv, sub, task, done, sent = await _answered_turn()
        bus.publish(SpeechOnset(seq=50, prob=0.6))
        assert (await _next(sub, PlaybackControl)).action == "pause"
        resume = await _next(sub, PlaybackControl, timeout=2.0)  # no confirm / reject arrives
        assert resume.action == "resume" and resume.reason == "pause_timeout"
        task.cancel()

    asyncio.run(run())


def test_no_pause_when_assistant_silent():
    async def run():
        bus = EventBus("test")
        tm = TurnManager(bus, Settings(), FakeLLM(), FakeTTS(), FakeMemory(), Conversation("Nova", 6), lambda b: None)
        task = asyncio.create_task(tm.run())
        sub = bus.subscribe("test", PlaybackControl)
        await asyncio.sleep(0)
        bus.publish(SpeechOnset(seq=1, prob=0.9))
        await asyncio.sleep(0.05)
        assert sub.queue.empty()
        assert tm.stats["onset_pauses"] == 0
        task.cancel()

    asyncio.run(run())


def test_heard_text_spans():
    spans = [("Once upon a time,", 0, 100), ("there was a cat.", 100, 300)]
    assert heard_text(spans, 300) == "Once upon a time, there was a cat.... (interrupted by the user)"
    assert heard_text(spans, 0) == "(interrupted by the user before speaking)"
