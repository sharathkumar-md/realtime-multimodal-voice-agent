"""Unit tests for Phase 1 building blocks (no models / network needed)."""
from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from agent.audio.vad import VADConfig, VADStateMachine
from agent.core.bus import EventBus
from agent.core.events import SpeechStarted, Transcript
from agent.session import _SeqTracker
from agent.transport.protocol import HEADER_SIZE, MsgType, ProtocolError, pack, pack_json, unpack


# ----------------------------------------------------------------------------- protocol
def test_protocol_roundtrip_binary():
    payload = np.arange(320, dtype="<i2").tobytes()
    frame = unpack(pack(MsgType.AUDIO, 42, payload, ts_ms=1234567890123))
    assert frame.type is MsgType.AUDIO and frame.seq == 42 and frame.ts_ms == 1234567890123
    assert frame.payload == payload


def test_protocol_json_and_errors():
    frame = unpack(pack_json(MsgType.CONTROL, 1, {"type": "hello", "session_id": None}))
    assert frame.json() == {"type": "hello", "session_id": None}
    with pytest.raises(ProtocolError):
        unpack(b"\x01\x00")
    with pytest.raises(ProtocolError):
        unpack(bytes([0x7F]) + b"\x00" * (HEADER_SIZE - 1))
    with pytest.raises(ProtocolError):
        unpack(pack(MsgType.CONTROL, 1, b"not json")).json()


def test_seq_wraps_to_u32():
    assert unpack(pack(MsgType.AUDIO, 2**32 + 5, b"")).seq == 5


# ----------------------------------------------------------------------------- VAD state machine
CFG = VADConfig(window_ms=32, threshold=0.5, neg_threshold=0.35, min_speech_ms=96,
                speculative_silence_ms=160, commit_silence_ms=320)


def feed(sm: VADStateMachine, probs: list[float]) -> list[str]:
    kinds = []
    for i, p in enumerate(probs):
        kinds += [k for k, _ in sm.step(p, seq=i, t_ns=i) if not k.startswith("onset")]
    return kinds


def test_vad_start_pause_end():
    sm = VADStateMachine(CFG)
    # 3 voiced windows (96 ms) -> start; 10 silent windows (320 ms) -> pause at 5, end at 10
    kinds = feed(sm, [0.9] * 3 + [0.1] * 10)
    assert kinds == ["start", "pause", "end"]
    assert sm.last_voiced_seq == 2 and not sm.speaking


def test_vad_short_blip_ignored():
    sm = VADStateMachine(CFG)
    assert feed(sm, [0.9, 0.9, 0.1, 0.9, 0.9, 0.1] + [0.1] * 12) == []


def test_vad_pause_then_resume_then_end():
    sm = VADStateMachine(CFG)
    probs = [0.9] * 4 + [0.1] * 6 + [0.9] * 4 + [0.1] * 10  # 192 ms pause (> spec, < commit)
    assert feed(sm, probs) == ["start", "pause", "resume", "pause", "end"]
    assert sm.utterance_id == 1


def test_vad_hysteresis_band_keeps_state():
    sm = VADStateMachine(CFG)
    # probabilities between neg_threshold and threshold neither start silence nor end speech
    assert feed(sm, [0.9] * 3 + [0.4] * 20) == ["start"]
    assert sm.speaking


# ----------------------------------------------------------------------------- seq tracker
def test_seq_tracker_gaps_and_reorder():
    t = _SeqTracker()
    assert [t.observe(s) for s in (1, 2, 5, 4, 6)] == [0, 0, 2, 0, 0]
    assert t.gaps == 2 and t.out_of_order == 1


# ----------------------------------------------------------------------------- bus
def test_bus_routing_and_drop_policies():
    async def scenario():
        bus = EventBus("t")
        speech = bus.subscribe("speech", SpeechStarted, maxsize=2)
        latest = bus.subscribe("latest", SpeechStarted, maxsize=1, drop_oldest=True)
        text = bus.subscribe("text", Transcript)
        for i in range(3):
            bus.publish(SpeechStarted(utterance_id=i, start_seq=i))
        assert text.queue.qsize() == 0
        assert [ (await speech.get()).utterance_id for _ in range(2)] == [0, 1]  # newest dropped
        assert speech.dropped == 1
        assert (await latest.get()).utterance_id == 2                          # oldest dropped
        assert json.dumps(SpeechStarted(utterance_id=1, start_seq=0).to_dict())

    asyncio.run(scenario())


def test_vad_onset_and_rejection():
    sm = VADStateMachine(VADConfig())
    out = []
    for i, p in enumerate([0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.9, 0.1]):
        out += [k for k, _ in sm.step(p, seq=i, t_ns=i)]
    # click (2 windows = 64 ms < 96 ms) -> onset then rejected; real speech -> onset then start
    assert out == ["onset", "onset_rejected", "onset", "start"]
