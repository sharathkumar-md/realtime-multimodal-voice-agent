"""Headless replay client: streams a WAV scenario to the agent over the real WebSocket protocol in
real time (20 ms frames) and measures what the server reports.

Per committed turn it records:
  * eot_detect_ms   client-measured: SpeechEnded received - send time of the last voiced frame
  * boundary_err_ms server's last voiced frame vs ground-truth speech end (from scenario labels)
  * transcript, whether the speculative ASR result was reused
Robustness option --drop-at S closes the socket S seconds in and reconnects with the same session id.

    .venv\\Scripts\\python.exe -m bench.replay bench/scenarios/audio/single_question.wav
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

from agent.core.logging_setup import setup_logging
from agent.transport.protocol import MsgType, pack, pack_json, unpack

logger = logging.getLogger("bench.replay")
FRAME_MS = 20
AUDIBLE_PCM = 330  # ~ -40 dBFS: first sample above this counts as "audible"


class ReplayClient:
    def __init__(self, url: str) -> None:
        self.url = url
        self.session_id: str | None = None
        self.ws = None
        self.send_times: dict[int, float] = {}   # audio seq -> perf_counter
        self.events: list[tuple[float, dict]] = []
        self.control_seq = 0
        self.resumed_flags: list[bool] = []
        self._reader: asyncio.Task | None = None
        self.first_audio: dict[int, float] = {}   # gen_id -> perf_counter of first TTS frame
        self.audio_bytes: dict[int, int] = {}
        self.audible_offset_ms: dict[int, float] = {}  # gen -> ms of audio before the first audible sample
        # simulated real-time player (like the browser worklet): pause intervals per generation
        self.paused_at: dict[int, float] = {}
        self.paused_total: dict[int, float] = {}
        self.played_reports: dict[int, float] = {}

    def played_ms(self, gen: int, now: float) -> float:
        """Audio of `gen` a real-time player would have output by `now` (received audio, minus pauses)."""
        t0 = self.first_audio.get(gen)
        if t0 is None:
            return 0.0
        paused = self.paused_total.get(gen, 0.0) + (now - self.paused_at[gen] if gen in self.paused_at else 0.0)
        received_ms = self.audio_bytes.get(gen, 0) / 2 / 24000 * 1000
        return max(0.0, min(received_ms, (now - t0 - paused) * 1000))

    async def send_control(self, obj: dict) -> None:
        self.control_seq += 1
        await self.ws.send(pack_json(MsgType.CONTROL, self.control_seq, obj))

    async def connect(self) -> None:
        self.ws = await websockets.connect(self.url, max_size=8 * 1024 * 1024)
        self.control_seq += 1
        await self.ws.send(pack_json(MsgType.CONTROL, self.control_seq,
                                     {"type": "hello", "protocol": 1, "session_id": self.session_id,
                                      "client": "bench.replay"}))
        self._reader = asyncio.create_task(self._read())
        for _ in range(100):  # wait for welcome
            if any(e.get("type") == "welcome" for _, e in self.events[-5:]):
                break
            await asyncio.sleep(0.02)

    async def disconnect(self) -> None:
        if self.ws is not None:
            await self.ws.close()
        if self._reader:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)

    async def _read(self) -> None:
        try:
            async for raw in self.ws:
                t = time.perf_counter()
                frame = unpack(raw)
                if frame.type == MsgType.TTS_AUDIO:
                    gen = int.from_bytes(frame.payload[:4], "little")
                    self.first_audio.setdefault(gen, t)
                    before = self.audio_bytes.get(gen, 0) // 2
                    if gen not in self.audible_offset_ms:
                        pcm = np.frombuffer(frame.payload[4:], dtype="<i2")
                        loud = np.nonzero(np.abs(pcm.astype(np.int32)) > AUDIBLE_PCM)[0]
                        if loud.size:  # playback position (from first byte) of the first audible sample
                            self.audible_offset_ms[gen] = (before + int(loud[0])) / 24000 * 1000
                    self.audio_bytes[gen] = self.audio_bytes.get(gen, 0) + len(frame.payload) - 4
                    continue
                if frame.type != MsgType.EVENT:
                    continue
                ev = frame.json()
                self.events.append((t, ev))
                if ev.get("type") == "welcome":
                    self.session_id = ev["session_id"]
                    self.resumed_flags.append(ev["resumed"])
                    logger.info("welcome: session=%s resumed=%s", ev["session_id"], ev["resumed"])
                elif ev.get("type") in ("SpeechStarted", "SpeechPaused", "SpeechResumed", "SpeechEnded"):
                    logger.info("%s %s", ev["type"], {k: ev[k] for k in ev if k in ("utterance_id", "silence_ms",
                                                                                       "pause_ms", "speech_ms")})
                elif ev.get("type") == "Transcript":
                    logger.info("Transcript final=%s spec=%s reused=%s asr_ms=%s: %r", ev["final"],
                                ev["speculative"], ev["reused_speculative"], ev["asr_ms"], ev["text"])
                elif ev.get("type") == "FirstAudio":
                    logger.info("FirstAudio gen=%s server_ttfab=%s ms (llm_ft=%s phrase=%s tts=%s commit=%s) %s",
                                ev["gen_id"], ev["ttfab_server_ms"], ev["llm_first_token_ms"],
                                ev["first_phrase_ms"], ev["tts_first_audio_ms"], ev["commit_ms"], ev["llm_model"])
                elif ev.get("type") == "ResponseDone":
                    logger.info("Answer gen=%s: %r", ev["gen_id"], ev["text"])
                elif ev.get("type") == "PlaybackControl":
                    gen = ev["gen_id"]
                    if ev["action"] == "pause":
                        self.paused_at.setdefault(gen, t)
                    elif gen in self.paused_at:
                        self.paused_total[gen] = self.paused_total.get(gen, 0.0) + t - self.paused_at.pop(gen)
                    logger.info("Playback %s gen=%s (%s)", ev["action"], gen, ev["reason"])
                elif ev.get("type") == "ResponseCancelled":
                    gen = ev["gen_id"]
                    logger.info("Cancelled gen=%s (%s)", gen, ev["reason"])
                    if ev.get("was_committed") and gen in self.first_audio:
                        played = self.played_ms(gen, t)
                        self.played_reports[gen] = played
                        await self.send_control({"type": "playback", "gen_id": gen, "played_ms": played,
                                                 "state": "flushed"})
        except websockets.ConnectionClosed:
            logger.debug("reader: connection closed")

    async def stream(self, pcm16: np.ndarray, drop_at_s: float | None, reconnect_after_s: float) -> None:
        samples = 16000 * FRAME_MS // 1000
        n_frames = len(pcm16) // samples
        start = time.perf_counter()
        dropped = False
        offline_until = None
        for i in range(n_frames):
            target = start + i * FRAME_MS / 1000
            delay = target - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            seq = i + 1
            if drop_at_s is not None and not dropped and i * FRAME_MS / 1000 >= drop_at_s:
                logger.warning("simulating network drop at %.2fs", i * FRAME_MS / 1000)
                await self.disconnect()
                dropped = True
                offline_until = time.perf_counter() + reconnect_after_s
            if offline_until is not None:
                if time.perf_counter() < offline_until:
                    continue  # frames produced while offline are lost (server should count a gap)
                offline_until = None
                await self.connect()
            payload = pcm16[i * samples:(i + 1) * samples].tobytes()
            await self.ws.send(pack(MsgType.AUDIO, seq, payload))
            self.send_times[seq] = time.perf_counter()
        logger.info("streamed %d frames (%.2fs) in %.2fs wall", n_frames, n_frames * FRAME_MS / 1000,
                    time.perf_counter() - start)

    async def stream_video(self, frames: list[bytes], fps: float) -> None:
        """Send JPEG frames in real time alongside the audio (skips while disconnected, like the browser)."""
        start = time.perf_counter()
        sent = 0
        for i, jpeg in enumerate(frames):
            delay = start + i / fps - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            if self.ws is None or self.ws.state.name != "OPEN":
                continue
            try:
                await self.ws.send(pack(MsgType.VIDEO, i + 1, jpeg))
                sent += 1
            except websockets.ConnectionClosed:
                continue
        logger.info("streamed %d/%d video frames", sent, len(frames))


def analyse(client: ReplayClient, labels: dict | None) -> dict:
    ends = [(t, e) for t, e in client.events if e.get("type") == "SpeechEnded"]
    finals = [e for _, e in client.events if e.get("type") == "Transcript" and e.get("final")]
    stats = [e for _, e in client.events if e.get("type") == "TransportStats"]
    turns = []
    for t_recv, ev in ends:
        sent = client.send_times.get(ev["last_voiced_seq"])
        turn = {"utterance_id": ev["utterance_id"], "speech_ms": ev["speech_ms"],
                "eot_detect_ms": round((t_recv - sent) * 1000, 1) if sent else None}
        # Server's last voiced frame end time on the audio timeline vs ground truth segment ends.
        voiced_end_s = ev["last_voiced_seq"] * FRAME_MS / 1000
        turn["voiced_end_s"] = round(voiced_end_s, 2)
        if labels:
            gt_ends = [s["end_s"] for s in labels["speech_segments"]]
            nearest = min(gt_ends, key=lambda g: abs(g - voiced_end_s))
            turn["boundary_err_ms"] = round((voiced_end_s - nearest) * 1000, 1)
        tr = next((f for f in finals if f["utterance_id"] == ev["utterance_id"]), None)
        if tr:
            turn.update(transcript=tr["text"], reused_speculative=tr["reused_speculative"],
                        asr_after_commit_ms=tr["asr_ms"])
        # Response: the generation that produced audio for this utterance
        fa = next((e for _, e in client.events if e.get("type") == "FirstAudio"
                   and e["utterance_id"] == ev["utterance_id"]), None)
        if fa:
            gen = fa["gen_id"]
            t_audio = client.first_audio.get(gen)
            turn["ttfab_client_ms"] = round((t_audio - sent) * 1000, 1) if (t_audio and sent) else None
            off = client.audible_offset_ms.get(gen)
            turn["ttfa_audible_ms"] = round(turn["ttfab_client_ms"] + off, 1)                 if (turn["ttfab_client_ms"] is not None and off is not None) else None
            turn["ttfab_server_ms"] = fa["ttfab_server_ms"]
            turn["breakdown_ms"] = {k: fa[k] for k in ("spec_start_ms", "llm_first_token_ms", "first_phrase_ms",
                                                      "tts_first_audio_ms", "commit_ms")}
            turn["llm_model"] = fa["llm_model"]
            turn["visual_sources"] = fa["visual_sources"]
            done = next((e for _, e in client.events if e.get("type") == "ResponseDone" and e["gen_id"] == gen), None)
            turn["answer"] = done["text"] if done else None
            turn["answer_audio_s"] = round(client.audio_bytes.get(gen, 0) / 2 / 24000, 2)
        turns.append(turn)
    keyframes = [e for _, e in client.events if e.get("type") == "Keyframe"]
    descriptions = [e for _, e in client.events if e.get("type") == "SceneDescription"]
    vstats = [e for _, e in client.events if e.get("type") == "VisionStats"]
    # Barge-in: every playback pause, its latency from the onset audio frame, and how it ended
    barge_ins = []
    for t_recv, ev in client.events:
        if ev.get("type") != "PlaybackControl" or ev["action"] != "pause":
            continue
        sent = client.send_times.get(ev["onset_seq"])
        after = [(t, e) for t, e in client.events if t >= t_recv and e.get("gen_id") == ev["gen_id"]
                 and (e.get("type") == "ResponseCancelled" or
                      (e.get("type") == "PlaybackControl" and e["action"] == "resume"))]
        outcome, t_end = (None, None)
        if after:
            t_end, e_end = after[0]
            outcome = "cancelled" if e_end["type"] == "ResponseCancelled" else "resumed"
        onset_s = ev["onset_seq"] * FRAME_MS / 1000
        # Latency is measured from the labelled start of the sound, not from the frame on which the VAD fired:
        #   (pause received - send time of the triggering frame)            pipeline: transport + VAD + server
        # + (audio time at which that frame is fully captured - sound start) what a live microphone adds
        # (frame seq k holds audio [(k-1)*20, k*20) ms and a mic can only deliver it at k*20 ms).
        seg = next((x for x in (labels or {}).get("speech_segments", [])
                    if x["start_s"] - 0.1 <= onset_s <= x["start_s"] + 0.6), None)
        ref = None
        if seg is not None and sent:
            capture_wait_s = ev["onset_seq"] * FRAME_MS / 1000 - seg["start_s"]
            ref = sent - capture_wait_s
        barge_ins.append({
            "gen_id": ev["gen_id"], "onset_seq": ev["onset_seq"], "onset_s": round(onset_s, 2),
            "label_start_s": seg["start_s"] if seg else None,
            "vad_fire_ms": round((t_recv - sent) * 1000, 1) if sent else None,  # VAD-firing frame -> pause recv
            "pause_ms": round((t_recv - ref) * 1000, 1) if ref else None,       # speech start -> pause received
            "server_ms": ev["latency_ms"], "outcome": outcome,
            "cancel_ms": round((t_end - ref) * 1000, 1) if (ref and outcome == "cancelled") else None,
            "heard_ms": round(client.played_reports.get(ev["gen_id"], 0), 0) if outcome == "cancelled" else None,
        })
    result = {"session_id": client.session_id, "barge_ins": barge_ins, "resumed_flags": client.resumed_flags, "turns": turns,
              "keyframes": [{k: e[k] for k in ("keyframe_id", "seq", "reason", "change", "novelty")}
                            for e in keyframes],
              "descriptions": [{k: e[k] for k in ("keyframe_id", "trigger", "latency_ms", "text")}
                               for e in descriptions],
              "last_vision_stats": vstats[-1] if vstats else None,
              "n_turns": len(turns), "expected_turns": labels.get("expected_turns") if labels else None,
              "speculative_discards": sum(1 for _, e in client.events if e.get("type") == "SpeechResumed"),
              "cancelled_generations": [{"gen_id": e["gen_id"], "reason": e["reason"]}
                                        for _, e in client.events if e.get("type") == "ResponseCancelled"],
              "last_transport_stats": stats[-1] if stats else None}
    return result


async def run(args: argparse.Namespace) -> dict:
    audio, sr = sf.read(args.wav, dtype="int16")
    if sr != 16000:
        raise SystemExit(f"{args.wav}: expected 16 kHz, got {sr}")
    if audio.ndim > 1:
        audio = audio[:, 0]
    labels_path = Path(args.wav).with_suffix(".json")
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else None

    tasks = []
    if args.video_dir:
        vdir = Path(args.video_dir)
        frames = [p.read_bytes() for p in sorted(vdir.glob("frame_*.jpg"))]
        vlabels = json.loads((vdir / "labels.json").read_text())
        # pad audio with silence so the session lasts as long as the video
        pad = int(vlabels["duration_s"] * 16000) - len(audio)
        if pad > 0:
            audio = np.concatenate([audio, np.zeros(pad, dtype=audio.dtype)])
    client = ReplayClient(args.url)
    await client.connect()
    if args.video_dir:
        tasks.append(asyncio.create_task(client.stream_video(frames, vlabels["fps"])))
    await client.stream(audio.astype("<i2"), args.drop_at, args.reconnect_after)
    await asyncio.gather(*tasks)
    await asyncio.sleep(args.tail_s)  # let final events / stats arrive
    await client.disconnect()
    return analyse(client, labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wav")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--drop-at", type=float, default=None, help="simulate a network drop at this second")
    parser.add_argument("--reconnect-after", type=float, default=0.5)
    parser.add_argument("--tail-s", type=float, default=2.5)
    parser.add_argument("--video-dir", default=None, help="stream JPEG frames from a video scenario directory")
    parser.add_argument("--out", default=None, help="write JSON result here")
    args = parser.parse_args()
    setup_logging("replay")
    result = asyncio.run(run(args))
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        logger.info("result written to %s", args.out)
    print(text)  # intentional CLI output


if __name__ == "__main__":
    main()
