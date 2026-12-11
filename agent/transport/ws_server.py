"""WebSocket transport: handshake, demultiplexing of inbound frames, and the outbound writer.

Handshake: first frame must be CONTROL {"type":"hello", "session_id"?: str, "protocol": 1}.
Server answers EVENT {"type":"welcome", "session_id", "resumed", ...}. A client that reconnects
with its session_id resumes the same session (see SessionManager).
"""
from __future__ import annotations

import asyncio
import logging
import time

from fastapi import WebSocket, WebSocketDisconnect

from agent.session import Session, SessionManager
from agent.transport.protocol import PROTOCOL_VERSION, MsgType, ProtocolError, unpack

logger = logging.getLogger(__name__)

HELLO_TIMEOUT_S = 5.0


async def _writer(ws: WebSocket, session: Session, manager: SessionManager, owner: object) -> None:
    while True:
        data = await session.outbound.get()
        if not manager.is_owner(session, owner):
            # Socket was replaced by a newer connection; put the message back for the new writer.
            session.outbound.put_nowait(data)
            return
        await ws.send_bytes(data)


async def handle_websocket(ws: WebSocket, manager: SessionManager) -> None:
    await ws.accept()
    peer = f"{ws.client.host}:{ws.client.port}" if ws.client else "?"
    owner = object()
    try:
        raw = await asyncio.wait_for(ws.receive_bytes(), timeout=HELLO_TIMEOUT_S)
        hello_frame = unpack(raw)
        hello = hello_frame.json() if hello_frame.type == MsgType.CONTROL else {}
        if hello.get("type") != "hello":
            raise ProtocolError("first frame must be CONTROL hello")
    except (asyncio.TimeoutError, ProtocolError, WebSocketDisconnect, KeyError, RuntimeError) as exc:
        logger.warning("Rejected connection from %s during handshake: %r", peer, exc)
        try:
            await ws.close(code=1002)
        except RuntimeError:
            pass
        return

    session, resumed = manager.attach(hello.get("session_id"), owner)
    logger.info("[%s] WebSocket attached from %s (resumed=%s, client=%s)", session.id, peer, resumed,
                hello.get("client"))
    session.send_event("welcome", {
        "session_id": session.id, "resumed": resumed, "protocol": PROTOCOL_VERSION,
        "server_time_ms": time.time() * 1000, "sample_rate": session.settings.sample_rate,
        "frame_ms": session.settings.frame_ms,
    })
    writer = asyncio.create_task(_writer(ws, session, manager, owner), name=f"{session.id}:ws-writer")
    reason = "closed"
    bad_frames = 0
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                reason = f"client closed (code={message.get('code')})"
                break
            if not manager.is_owner(session, owner):
                reason = "replaced by newer connection"
                logger.info("[%s] closing superseded socket from %s", session.id, peer)
                await ws.close(code=4000)
                break
            data = message.get("bytes")
            if data is None:
                logger.debug("[%s] ignoring text frame", session.id)
                continue
            try:
                frame = unpack(data)
                if frame.type == MsgType.AUDIO:
                    session.on_audio(frame)
                elif frame.type == MsgType.VIDEO:
                    session.on_video(frame)
                elif frame.type == MsgType.CONTROL:
                    session.on_control(frame.json())
                else:
                    raise ProtocolError(f"unexpected client frame type {frame.type.name}")
            except ProtocolError as exc:
                bad_frames += 1
                logger.warning("[%s] bad frame #%d: %s", session.id, bad_frames, exc)
                if bad_frames > 50:
                    reason = "too many protocol errors"
                    await ws.close(code=1002)
                    break
    except WebSocketDisconnect as exc:
        reason = f"disconnect (code={exc.code})"
    except Exception as exc:  # noqa: BLE001
        reason = f"error: {exc!r}"
        logger.exception("[%s] WebSocket handler error", session.id)
    finally:
        writer.cancel()
        await asyncio.gather(writer, return_exceptions=True)
        manager.detach(session, owner, reason)
