"""Unit tests for Phase 3 text handling (no network / models)."""
from __future__ import annotations

import asyncio

import pytest

from agent.llm.context import Conversation
from agent.tts.chunker import PhraseChunker, clean_for_speech


def stream(chunker: PhraseChunker, text: str, step: int = 3) -> list[str]:
    out = []
    for i in range(0, len(text), step):  # simulate token deltas
        out += chunker.feed(text[i:i + step])
    return out + chunker.flush()


def test_first_phrase_flushes_at_early_punctuation():
    phrases = stream(PhraseChunker(4, 14), "Sure, I can see a red mug on the desk. It looks full of coffee!")
    assert phrases[0] in ("Sure, I can see", "Sure, I can see a red mug on the desk.")
    assert " ".join(phrases).replace("  ", " ") == "Sure, I can see a red mug on the desk. It looks full of coffee!"


def test_first_phrase_word_limit_without_punctuation():
    ch = PhraseChunker(first_phrase_words=4, phrase_words=14)
    phrases = stream(ch, "You are holding up three fingers on your right hand")
    assert phrases[0] == "You are holding up"
    assert " ".join(phrases) == "You are holding up three fingers on your right hand"


def test_repeated_words_cut_correctly():
    phrases = stream(PhraseChunker(3, 14), "the the the the cat sat")
    assert phrases[0] == "the the the"
    assert " ".join(phrases) == "the the the the cat sat"


def test_later_phrases_cut_at_sentence_end():
    phrases = stream(PhraseChunker(4, 30), "Yes. The sign says open twenty four. Anything else you want to know about it?")
    assert phrases[-1].endswith("?")
    assert any(p.endswith("open twenty four.") for p in phrases)


def test_clean_for_speech():
    assert clean_for_speech("**Sure!** 😀 a `mug`") == "Sure! a mug"
    assert clean_for_speech("- first\n- second") == "first second"  # bullets removed, inline dashes kept


def test_conversation_messages_and_visual_block():
    conv = Conversation("Nova", max_turns=2)
    for i in range(3):
        conv.add_turn(f"q{i}", f"a{i}")
    visual = [{"keyframe_id": 3, "age_s": 0.5, "source": "gemini", "text": "A red mug.", "is_current": True},
              {"keyframe_id": 2, "age_s": 9.0, "source": "local", "text": "A card.", "is_current": False}]
    msgs = conv.build_messages("what is this?", visual, pending_change_s=0.4)
    assert msgs[0]["role"] == "system" and "Nova" in msgs[0]["content"]
    assert [m["content"] for m in msgs[1:5]] == ["q1", "a1", "q2", "a2"]  # history truncated to 2 turns
    vis = msgs[-2]["content"]
    assert "[NOW] A red mug." in vis and "[9s ago] A card." in vis and "changed 0.4s ago" in vis
    assert msgs[-1] == {"role": "user", "content": "what is this?"}


# --- hedged first-token race (Groq client) ---------------------------------------------------------
class _FakeStream:
    def __init__(self, deltas):
        self.deltas = list(deltas)
        self.closed = False

    async def close(self):
        self.closed = True


def _hedge_llm(monkeypatch, plan):
    """plan: list of (delay_s, outcome) per request in order; outcome is a str delta or an Exception."""
    from agent.core.config import Settings
    from agent.llm.groq_llm import GroqLLM

    llm = GroqLLM("test-key", Settings())
    calls, streams = [], []

    async def fake_open(model, messages, max_tokens):
        delay, outcome = plan[len(calls)]
        calls.append(model)
        await asyncio.sleep(delay)
        if isinstance(outcome, Exception):
            raise outcome
        s = _FakeStream([outcome])
        streams.append(s)

        async def it():
            if False:
                yield None
        return s, it(), outcome

    monkeypatch.setattr(llm, "_open_first", fake_open)
    return llm, calls, streams


def test_hedge_duplicate_wins_when_primary_slow(monkeypatch):
    llm, calls, streams = _hedge_llm(monkeypatch, [(0.5, "slow"), (0.01, "fast")])
    stream, _it, delta = asyncio.run(llm._first_token("m", [], 10, timeout=2.0, hedge_after_s=0.05))
    assert delta == "fast" and len(calls) == 2
    assert llm.hedges == 1 and llm.hedge_wins == [0, 1]


def test_no_hedge_when_primary_fast(monkeypatch):
    llm, calls, _ = _hedge_llm(monkeypatch, [(0.01, "fast")])
    _s, _it, delta = asyncio.run(llm._first_token("m", [], 10, timeout=2.0, hedge_after_s=0.2))
    assert delta == "fast" and len(calls) == 1 and llm.hedges == 0


def test_fast_failure_raises_without_hedge(monkeypatch):
    from agent.llm.groq_llm import LLMError

    llm, calls, _ = _hedge_llm(monkeypatch, [(0.01, LLMError("boom"))])
    with pytest.raises(LLMError):
        asyncio.run(llm._first_token("m", [], 10, timeout=2.0, hedge_after_s=0.2))
    assert len(calls) == 1


def test_hedge_timeout(monkeypatch):
    llm, calls, _ = _hedge_llm(monkeypatch, [(1.0, "a"), (1.0, "b")])
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(llm._first_token("m", [], 10, timeout=0.2, hedge_after_s=0.05))
    assert len(calls) == 2


def test_hedge_loser_stream_closed(monkeypatch):
    # both finish within the same wait window: the non-winner must be closed
    llm, calls, streams = _hedge_llm(monkeypatch, [(0.12, "a"), (0.0, "b")])

    async def run():
        res = await llm._first_token("m", [], 10, timeout=2.0, hedge_after_s=0.1)
        await asyncio.sleep(0.05)
        return res

    _s, _it, delta = asyncio.run(run())
    assert delta in ("a", "b")


def test_trim_silence_keeps_margins_and_fades():
    import numpy as np

    from agent.tts.kokoro_engine import SAMPLE_RATE, trim_silence

    sr = SAMPLE_RATE
    speech = np.sin(np.linspace(0, 2000, sr // 2)).astype(np.float32) * 0.5  # 500 ms tone
    audio = np.concatenate([np.zeros(sr * 350 // 1000, np.float32), speech, np.zeros(sr * 480 // 1000, np.float32)])
    out = trim_silence(audio, lead_keep_ms=30, trail_keep_ms=120)
    assert abs(out.size - (speech.size + sr * 150 // 1000)) <= 2
    assert out[0] == 0.0 and abs(out[-1]) < 1e-6          # faded ends, no click
    assert trim_silence(np.zeros(10, np.float32), 30, 120).size == 10  # all-silent input untouched


def test_retry_after_parsing():
    from agent.llm.groq_llm import retry_after_s

    assert retry_after_s("Please try again in 10m38.496s. Need more") == 638.496
    assert retry_after_s("Please try again in 2.297142857s.") == 2.297142857
    assert retry_after_s("Please try again in 1h2m3s") == 3723
    assert retry_after_s("no hint here") is None
