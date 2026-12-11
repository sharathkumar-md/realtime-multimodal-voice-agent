"""Binary WebSocket framing shared by server, browser client and replay harness.

Frame = 13-byte little-endian header + payload:
    u8  type     (MsgType)
    u32 seq      (per-type, per-direction sequence number; detects gaps across reconnects)
    u64 ts_ms    (sender wall-clock ms; informational, latency uses receiver-side clocks)
Payloads:
    AUDIO      PCM16LE mono @ 16 kHz, normally 20 ms (320 samples)
    VIDEO      JPEG bytes
    CONTROL    UTF-8 JSON {"type": "hello"|"ping"|"client_stats"|"cancel"|..., ...}
    TTS_AUDIO  PCM16LE mono @ 24 kHz
    EVENT      UTF-8 JSON {"type": <event name>, ...}
"""
from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

HEADER = struct.Struct("<BIQ")
HEADER_SIZE = HEADER.size  # 13
PROTOCOL_VERSION = 1


class MsgType(IntEnum):
    AUDIO = 0x01
    VIDEO = 0x02
    CONTROL = 0x03
    TTS_AUDIO = 0x11
    EVENT = 0x12


class ProtocolError(ValueError):
    pass


@dataclass(slots=True)
class Frame:
    type: MsgType
    seq: int
    ts_ms: int
    payload: bytes

    def json(self) -> dict[str, Any]:
        try:
            obj = json.loads(self.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolError(f"invalid JSON payload in {self.type.name} frame: {exc}") from exc
        if not isinstance(obj, dict):
            raise ProtocolError("JSON payload must be an object")
        return obj


def now_ms() -> int:
    return int(time.time() * 1000)


def pack(msg_type: MsgType, seq: int, payload: bytes, ts_ms: int | None = None) -> bytes:
    return HEADER.pack(int(msg_type), seq & 0xFFFFFFFF, now_ms() if ts_ms is None else ts_ms) + payload


def pack_json(msg_type: MsgType, seq: int, obj: dict[str, Any]) -> bytes:
    return pack(msg_type, seq, json.dumps(obj, separators=(",", ":"), default=str).encode("utf-8"))


def unpack(data: bytes) -> Frame:
    if len(data) < HEADER_SIZE:
        raise ProtocolError(f"frame too short: {len(data)} bytes")
    type_id, seq, ts_ms = HEADER.unpack_from(data)
    try:
        msg_type = MsgType(type_id)
    except ValueError as exc:
        raise ProtocolError(f"unknown message type 0x{type_id:02x}") from exc
    return Frame(msg_type, seq, ts_ms, bytes(data[HEADER_SIZE:]))
