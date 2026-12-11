// Browser client: captures mic (16 kHz PCM16, 20 ms frames) + camera (JPEG, 4 fps) and streams them over
// one WebSocket using the binary protocol in agent/transport/protocol.py. Handles reconnect-with-resume,
// ping/RTT, client-side video backpressure, and shows server events.
"use strict";

// ----------------------------------------------------------------------------- logging
const LOG_LEVELS = { debug: 10, info: 20, warn: 30, error: 40 };
const log = (() => {
  const minLevel = LOG_LEVELS[new URLSearchParams(location.search).get("log") || "info"];
  const el = () => document.getElementById("log");
  function write(level, ...args) {
    if (LOG_LEVELS[level] < minLevel) return;
    const ts = new Date().toISOString().slice(11, 23);
    const text = args.map(a => (typeof a === "string" ? a : JSON.stringify(a))).join(" ");
    (console[level] || console.log)(`${ts} | ${level.toUpperCase()} | ${text}`);
    const box = el();
    if (box) {
      const line = document.createElement("div");
      line.className = level;
      line.textContent = `${ts} ${level.toUpperCase().padEnd(5)} ${text}`;
      box.appendChild(line);
      while (box.childNodes.length > 400) box.removeChild(box.firstChild);
      box.scrollTop = box.scrollHeight;
    }
  }
  return { debug: (...a) => write("debug", ...a), info: (...a) => write("info", ...a),
           warn: (...a) => write("warn", ...a), error: (...a) => write("error", ...a) };
})();

// ----------------------------------------------------------------------------- protocol
const MsgType = { AUDIO: 0x01, VIDEO: 0x02, CONTROL: 0x03, TTS_AUDIO: 0x11, EVENT: 0x12 };
const HEADER_SIZE = 13;
const enc = new TextEncoder(), dec = new TextDecoder();

function packFrame(type, seq, payloadBytes) {
  const buf = new Uint8Array(HEADER_SIZE + payloadBytes.byteLength);
  const dv = new DataView(buf.buffer);
  dv.setUint8(0, type);
  dv.setUint32(1, seq >>> 0, true);
  dv.setBigUint64(5, BigInt(Date.now()), true);
  buf.set(new Uint8Array(payloadBytes instanceof ArrayBuffer ? payloadBytes : payloadBytes.buffer,
                         payloadBytes.byteOffset || 0, payloadBytes.byteLength), HEADER_SIZE);
  return buf.buffer;
}

function unpackFrame(arrayBuffer) {
  const dv = new DataView(arrayBuffer);
  return { type: dv.getUint8(0), seq: dv.getUint32(1, true), tsMs: Number(dv.getBigUint64(5, true)),
           payload: new Uint8Array(arrayBuffer, HEADER_SIZE) };
}

// ----------------------------------------------------------------------------- config
const CFG = {
  sampleRate: 16000, frameMs: 20, videoFps: 4, videoWidth: 512, jpegQuality: 0.7,
  videoMaxBufferedBytes: 256 * 1024,  // skip video frames when the socket is congested (audio never skipped)
  pingIntervalMs: 1000, reconnectBaseMs: 250, reconnectMaxMs: 5000,
  audioSendTimesKept: 3000,            // seq -> send time, for client-side latency measurement (60 s)
};

// ----------------------------------------------------------------------------- connection
class Connection {
  constructor(onEvent) {
    this.onEvent = onEvent;
    this.ws = null;
    this.sessionId = null;
    this.seq = { audio: 0, video: 0, control: 0 };
    this.reconnects = 0;
    this.attempt = 0;
    this.wanted = false;
    this.pingTimer = null;
    this.audioSendTimes = new Map();  // seq -> performance.now()
  }

  get open() { return this.ws && this.ws.readyState === WebSocket.OPEN; }

  connect() {
    this.wanted = true;
    const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
    log.info(`connecting to ${url} (attempt ${this.attempt + 1})`);
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    ws.onopen = () => {
      this.attempt = 0;
      this.sendControl({ type: "hello", protocol: 1, session_id: this.sessionId, client: navigator.userAgent });
      this.pingTimer = setInterval(() => this.sendControl({ type: "ping", t_client: performance.now() }),
                                   CFG.pingIntervalMs);
      setBadge("connBadge", "connected", "ok");
    };
    ws.onmessage = (msg) => this._onMessage(msg.data);
    ws.onerror = () => log.warn("websocket error");
    ws.onclose = (e) => {
      clearInterval(this.pingTimer);
      setBadge("connBadge", "disconnected", "bad");
      if (!this.wanted) { log.info("connection closed"); return; }
      const delay = Math.min(CFG.reconnectMaxMs, CFG.reconnectBaseMs * 2 ** this.attempt++);
      this.reconnects++;
      log.warn(`connection lost (code ${e.code}); reconnecting in ${delay} ms with session ${this.sessionId}`);
      setText("sReconnects", this.reconnects);
      setTimeout(() => this.wanted && this.connect(), delay);
    };
  }

  close() {
    this.wanted = false;
    clearInterval(this.pingTimer);
    if (this.ws) this.ws.close(1000);
  }

  _onMessage(data) {
    const f = unpackFrame(data);
    if (f.type === MsgType.EVENT) {
      const ev = JSON.parse(dec.decode(f.payload));
      if (ev.type === "welcome") {
        this.sessionId = ev.session_id;
        log.info(`session ${ev.session_id} ${ev.resumed ? "RESUMED" : "created"}`);
        setText("sSession", ev.session_id);
      } else if (ev.type === "pong") {
        const rtt = performance.now() - ev.t_client;
        setText("sRtt", `${rtt.toFixed(1)} ms`);
        this.sendControl({ type: "rtt", rtt_ms: rtt });
      }
      this.onEvent(ev);
    } else if (f.type === MsgType.TTS_AUDIO) {
      this.onEvent({ type: "_tts_audio", seq: f.seq, payload: f.payload });
    }
  }

  sendControl(obj) {
    if (!this.open) return false;
    this.ws.send(packFrame(MsgType.CONTROL, ++this.seq.control, enc.encode(JSON.stringify(obj))));
    return true;
  }

  sendAudio(int16Buffer) {
    const seq = ++this.seq.audio;  // seq advances even when offline: server sees the gap
    if (!this.open) return false;
    this.ws.send(packFrame(MsgType.AUDIO, seq, int16Buffer));
    this.audioSendTimes.set(seq, performance.now());
    if (this.audioSendTimes.size > CFG.audioSendTimesKept) {
      this.audioSendTimes.delete(this.audioSendTimes.keys().next().value);
    }
    return true;
  }

  // Returns the frame's seq when sent, 0 when skipped (offline or congested).
  sendVideo(jpegBuffer) {
    const seq = ++this.seq.video;
    if (!this.open || this.ws.bufferedAmount > CFG.videoMaxBufferedBytes) return 0;
    this.ws.send(packFrame(MsgType.VIDEO, seq, jpegBuffer));
    return seq;
  }
}

// ----------------------------------------------------------------------------- capture
class Capture {
  constructor(conn) {
    this.conn = conn;
    this.stream = null;
    this.audioCtx = null;
    this.videoTimer = null;
    this.counts = { audio: 0, video: 0, videoSkipped: 0 };
  }

  async start(withVideo) {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: withVideo ? { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } } : false,
    });
    log.info("media acquired", { audio: true, video: withVideo });

    this.audioCtx = new AudioContext({ sampleRate: CFG.sampleRate, latencyHint: "interactive" });
    setText("sRate", `${this.audioCtx.sampleRate} Hz`);
    if (this.audioCtx.sampleRate !== CFG.sampleRate) {
      log.error(`browser ignored 16 kHz request (got ${this.audioCtx.sampleRate}); use Chrome/Edge`);
    }
    await this.audioCtx.audioWorklet.addModule("/static/capture-worklet.js");
    const src = this.audioCtx.createMediaStreamSource(this.stream);
    const node = new AudioWorkletNode(this.audioCtx, "capture-processor",
      { processorOptions: { frameSamples: CFG.sampleRate * CFG.frameMs / 1000 } });
    node.port.onmessage = (e) => {
      if (this.conn.sendAudio(e.data)) { this.counts.audio++; }
    };
    src.connect(node);  // not connected to destination: we never play the mic back

    if (withVideo) {
      const video = document.getElementById("preview");
      video.srcObject = this.stream;
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d");
      this.videoTimer = setInterval(() => {
        if (!video.videoWidth) return;
        canvas.width = CFG.videoWidth;
        canvas.height = Math.round(CFG.videoWidth * video.videoHeight / video.videoWidth);
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        canvas.toBlob(async (blob) => {
          if (!blob) return;
          const seq = this.conn.sendVideo(await blob.arrayBuffer());
          if (seq) { this.counts.video++; rememberFrame(seq, blob); }
          else this.counts.videoSkipped++;
        }, "image/jpeg", CFG.jpegQuality);
      }, 1000 / CFG.videoFps);
    }
    this.statsTimer = setInterval(() => {
      setText("sAudio", this.counts.audio);
      setText("sVideo", `${this.counts.video} / ${this.counts.videoSkipped}`);
      this.conn.sendControl({ type: "client_stats", ...this.counts, reconnects: this.conn.reconnects });
    }, 2000);
  }

  stop() {
    clearInterval(this.videoTimer);
    clearInterval(this.statsTimer);
    if (this.stream) this.stream.getTracks().forEach(t => t.stop());
    if (this.audioCtx) this.audioCtx.close();
    log.info("capture stopped", this.counts);
  }
}

// ----------------------------------------------------------------------------- playback
// Separate 24 kHz AudioContext for reply audio. Frames carry their generation id; frames of cancelled
// generations are dropped, and a cancel flushes the worklet queue immediately.
class Player {
  constructor() {
    this.ctx = null;
    this.node = null;
    this.cancelledGens = new Set();
    this.onStarted = () => {};
    this.onFlushed = () => {};
  }

  async init() {
    this.ctx = new AudioContext({ sampleRate: 24000, latencyHint: "interactive" });
    await this.ctx.audioWorklet.addModule("/static/player-worklet.js");
    this.node = new AudioWorkletNode(this.ctx, "player-processor", { outputChannelCount: [1] });
    this.node.connect(this.ctx.destination);
    this.node.port.onmessage = (e) => {
      if (e.data.type === "started") this.onStarted(e.data.gen);
      else if (e.data.type === "flushed") this.onFlushed(e.data.gen, e.data.playedSamples);
    };
    log.info(`player ready (${this.ctx.sampleRate} Hz, base latency ${(this.ctx.baseLatency * 1000).toFixed(1)} ms)`);
  }

  push(payload) {
    const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    const gen = dv.getUint32(0, true);
    if (this.cancelledGens.has(gen) || !this.node) return gen;
    const pcm = new Int16Array(payload.buffer.slice(payload.byteOffset + 4, payload.byteOffset + payload.byteLength));
    const f32 = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) f32[i] = pcm[i] / 32768;
    this.node.port.postMessage({ type: "chunk", gen, samples: f32 }, [f32.buffer]);
    return gen;
  }

  cancel(gen) {
    this.cancelledGens.add(gen);
    if (this.node) this.node.port.postMessage({ type: "flush", gen });
  }

  pause() { if (this.node) this.node.port.postMessage({ type: "pause" }); }
  resume() { if (this.node) this.node.port.postMessage({ type: "resume" }); }

  // Time from posting a message to sound leaving the speakers (render quantum + device latency).
  outputLatencyMs() { return this.ctx ? ((this.ctx.outputLatency || 0) + (this.ctx.baseLatency || 0)) * 1000 : 0; }

  close() { if (this.ctx) this.ctx.close(); }
}

// ----------------------------------------------------------------------------- UI
function setText(id, v) { const el = document.getElementById(id); if (el) el.textContent = v; }
function setBadge(id, text, cls) { const el = document.getElementById(id); el.textContent = text; el.className = `badge ${cls || ""}`; }

function addTranscript(text, cls) {
  const box = document.getElementById("transcript");
  const div = document.createElement("div");
  div.className = `msg ${cls}`;
  div.textContent = text;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return div;
}

let conn = null, capture = null, specLine = null, player = null;
// Client-side TTFAB bookkeeping: utterance -> last voiced audio seq; gen -> utterance; gen -> first-audio flag
const utterLastVoicedSeq = new Map(), genUtterance = new Map(), genFirstAudio = new Set(), genText = new Map();
const ttfabSamples = [], bargeInSamples = [];

function onTtsAudio(payload) {
  const gen = player.push(payload);
  if (genFirstAudio.has(gen)) return;
  genFirstAudio.add(gen);
  const utt = genUtterance.get(gen);
  const sent = conn.audioSendTimes.get(utterLastVoicedSeq.get(utt));
  if (sent !== undefined) {
    const ms = performance.now() - sent;
    ttfabSamples.push(ms);
    const sorted = [...ttfabSamples].sort((a, b) => a - b);
    const p50 = sorted[Math.floor((sorted.length - 1) / 2)];
    setText("sTtfab", `${ms.toFixed(0)} ms (p50 ${p50.toFixed(0)}, n=${sorted.length})`);
    log.info(`TTFAB (client, first byte received): ${ms.toFixed(0)} ms for gen ${gen}`);
  }
}

function assistantLine(gen) {
  let div = genText.get(gen);
  if (!div) { div = addTranscript("", "assistant"); genText.set(gen, div); }
  return div;
}

// Recently sent video frames (seq -> Blob) so keyframes chosen by the server can be shown as thumbnails.
const sentFrames = new Map();
function rememberFrame(seq, blob) {
  sentFrames.set(seq, blob);
  if (sentFrames.size > 60) sentFrames.delete(sentFrames.keys().next().value);
}

function addKeyframeThumb(ev) {
  const blob = sentFrames.get(ev.seq);
  if (!blob) return;
  const strip = document.getElementById("keyframes");
  const img = document.createElement("img");
  img.src = URL.createObjectURL(blob);
  img.id = `kf-${ev.keyframe_id}`;
  img.title = `#${ev.keyframe_id} ${ev.reason} change=${ev.change} novelty=${ev.novelty}`;
  strip.appendChild(img);
  while (strip.childNodes.length > 8) {
    URL.revokeObjectURL(strip.firstChild.src);
    strip.removeChild(strip.firstChild);
  }
}

function onServerEvent(ev) {
  switch (ev.type) {
    case "SpeechStarted": setBadge("vadBadge", "speaking", "speech"); log.debug(ev); break;
    case "SpeechPaused": setBadge("vadBadge", "pause…", "warn"); log.debug(ev); break;
    case "SpeechResumed": setBadge("vadBadge", "speaking", "speech"); log.info(`resumed after ${ev.pause_ms} ms pause`); break;
    case "SpeechEnded": {
      setBadge("vadBadge", "turn ended", "ok");
      utterLastVoicedSeq.set(ev.utterance_id, ev.last_voiced_seq);
      const sent = conn.audioSendTimes.get(ev.last_voiced_seq);
      if (sent !== undefined) {
        const ms = performance.now() - sent;
        setText("sEot", `${ms.toFixed(0)} ms`);
        log.info(`end of turn detected ${ms.toFixed(0)} ms after last voiced frame was sent`);
      }
      break;
    }
    case "Transcript":
      if (ev.speculative) {
        if (specLine) specLine.remove();
        specLine = addTranscript(`${ev.text} (speculative, ${ev.asr_ms} ms)`, "spec");
      } else if (ev.final) {
        if (specLine) { specLine.remove(); specLine = null; }
        addTranscript(ev.text, "user");
        log.info(`transcript (${ev.reused_speculative ? "reused speculation" : "fresh ASR"}, +${ev.asr_ms} ms after commit)`);
      }
      break;
    case "TransportStats": setText("sGaps", ev.audio_gaps); break;
    case "Keyframe":
      addKeyframeThumb(ev);
      log.info(`keyframe #${ev.keyframe_id} (${ev.reason}, novelty ${ev.novelty}, ${ev.filter_ms} ms)`);
      break;
    case "SceneDescription": {
      setText("sceneText", ev.text);
      setText("sceneMeta", `keyframe #${ev.keyframe_id} · ${ev.trigger} · ${ev.latency_ms.toFixed(0)} ms`);
      const thumb = document.getElementById(`kf-${ev.keyframe_id}`);
      if (thumb) thumb.classList.add("described");
      break;
    }
    case "VisionStats": {
      const kept = ev.frames_in ? (100 * ev.keyframes / ev.frames_in).toFixed(1) : "0";
      setText("sVision", `${ev.frames_in} → ${ev.stage_a_pass} → ${ev.keyframes} (${kept}%) → ${ev.descriptions}`);
      break;
    }
    case "ResponseStarted":
      genUtterance.set(ev.gen_id, ev.utterance_id);
      log.debug(`gen ${ev.gen_id} started (${ev.speculative ? "speculative" : "committed"})`);
      break;
    case "ResponseCommitted": log.debug(`gen ${ev.gen_id} committed (${ev.held_chunks} held chunks released)`); break;
    case "ResponseText": {
      const div = assistantLine(ev.gen_id);
      div.textContent = (div.textContent + " " + ev.text).trim();
      break;
    }
    case "FirstAudio":
      setText("sTtfabServer", `${ev.ttfab_server_ms.toFixed(0)} ms (llm ${ev.llm_first_token_ms} · tts ${ev.tts_first_audio_ms})`);
      log.info(`server TTFAB ${ev.ttfab_server_ms} ms: start ${ev.spec_start_ms} · llm first token ${ev.llm_first_token_ms} · first phrase ${ev.first_phrase_ms} · tts ${ev.tts_first_audio_ms} · commit ${ev.commit_ms} [${ev.llm_model}]`);
      break;
    case "PlaybackControl": {
      if (!player) break;
      if (ev.action === "pause") {
        player.pause();
        const sent = conn.audioSendTimes.get(ev.onset_seq);
        if (sent !== undefined) {
          const ms = performance.now() - sent;
          bargeInSamples.push(ms);
          const sorted = [...bargeInSamples].sort((a, b) => a - b);
          const p50 = sorted[Math.floor((sorted.length - 1) / 2)];
          setText("sBargeIn", `${ms.toFixed(0)} ms + ${player.outputLatencyMs().toFixed(0)} ms output (p50 ${p50.toFixed(0)}, n=${sorted.length})`);
          log.info(`barge-in: onset frame ${ev.onset_seq} -> playback paused in ${ms.toFixed(0)} ms (server ${ev.latency_ms} ms)`);
        }
      } else {
        player.resume();
        log.info(`false barge-in (${ev.reason}): playback resumed`);
      }
      break;
    }
    case "ResponseCancelled":
      player && player.cancel(ev.gen_id);
      if (genText.has(ev.gen_id)) genText.get(ev.gen_id).classList.add("cancelled");
      log.info(`gen ${ev.gen_id} cancelled: ${ev.reason}`);
      break;
    case "ResponseDone": log.debug(`gen ${ev.gen_id} done (${ev.audio_ms} ms audio)`); break;
    case "_tts_audio": onTtsAudio(ev.payload); break;
    case "welcome": case "pong": break;
    default: log.debug("event", ev);
  }
}

document.getElementById("startBtn").onclick = async () => {
  document.getElementById("startBtn").disabled = true;
  try {
    player = new Player();
    await player.init();  // must happen inside the click handler (browser autoplay policy)
    conn = new Connection(onServerEvent);
    // After a barge-in flush, tell the server how much of the reply was actually heard (history truncation).
    player.onFlushed = (gen, playedSamples) => {
      const playedMs = playedSamples / player.ctx.sampleRate * 1000;
      conn.sendControl({ type: "playback", gen_id: gen, played_ms: playedMs, state: "flushed" });
      log.info(`gen ${gen} flushed after ${playedMs.toFixed(0)} ms heard`);
    };
    conn.connect();
    capture = new Capture(conn);
    await capture.start(document.getElementById("videoToggle").checked);
    document.getElementById("stopBtn").disabled = false;
  } catch (err) {
    log.error(`start failed: ${err}`);
    document.getElementById("startBtn").disabled = false;
  }
};

document.getElementById("stopBtn").onclick = () => {
  capture && capture.stop();
  conn && conn.close();
  player && player.close();
  document.getElementById("stopBtn").disabled = true;
  document.getElementById("startBtn").disabled = false;
  setBadge("vadBadge", "idle");
};

log.info("client loaded; press Start");
