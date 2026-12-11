# Real-Time Multimodal Voice Agent — Plan

Topcoder "Advanced AI & Autonomous Enterprise". Submission closes **15 Dec 2026, 17:54 IST**.
Targets: TTFAB < 500 ms (end of user speech → first reply audio byte), barge-in cancel < 150 ms.

## 1. Hardware constraints (measured)

| Item | Value | Consequence |
|---|---|---|
| GPU | RTX 3050 Laptop, **4 GB VRAM**, 30 W | Only sub-1B VLMs fit next to ASR + TTS. No 7B models, no vLLM. |
| CPU / RAM | Ryzen 5 5600H (6C/12T), 15 GB | VAD, frame filtering and possibly ASR run on CPU. |
| OS | Windows 11, WSL2 Ubuntu (stopped), Python 3.11 | Develop natively; ship Docker for reviewers. |
| Docker | **Not installed** | Install Docker Desktop (WSL2 backend, GPU support) on day 1. |

VRAM budget (target ≤ 3.3 GB):

| Component | Model | Device | ~VRAM |
|---|---|---|---|
| VAD | Silero VAD (ONNX) | CPU | 0 |
| ASR | Moonshine v2 base, or faster-whisper `base.en` int8 | CPU / GPU | 0–0.4 GB |
| VLM | SmolVLM-500M or FastVLM-0.5B (fp16) | GPU | 1.2–1.6 GB |
| TTS | Kokoro-82M | GPU (CPU fallback) | ~0.4 GB |
| Frame embedder (optional) | Tiny CLIP/SigLIP, or reuse the VLM vision tower | GPU | shared |

**Inference backend decision (made on day 1, from measurements):**
- **Local mode (default if it beats the budget):** everything on-device, no network RTT, and vision encoding can be precomputed off the critical path (see 3.3).
- **Cloud-VLM mode:** Gemini Flash or Groq vision model for better answers; ASR and TTS stay local. Costs network RTT from India of about 100–250 ms.
- Both sit behind one `VLMBackend` interface. The report benchmarks both: a fast local mode and a smart cloud mode.

## 1b. Spike results (10 Dec, measured on this machine), locked decisions

| Component | Median | p90 | Accuracy | Verdict |
|---|---|---|---|---|
| Silero VAD, 32 ms chunk (CPU) | 0.2 ms | 0.3 ms | — | ✅ use |
| faster-whisper base.en, 3.8 s utterance (GPU) | 130 ms | 158 ms | exact transcript | ✅ use; run speculatively during the pause |
| Kokoro-82M, first chunk, 7-word phrase (GPU) | 135 ms | 143 ms | — | ✅ use; make the first phrase 2–4 words |
| Gemini 3.5-flash-lite, image, streaming | 975 ms | 3,416 ms | 10/10 | ❌ too slow for the timed path → **background "eyes"** |
| Groq qwen3.8-27b, **image** (free tier) | 642 ms | 2,134 ms | 15/15 | ❌ slow and rate-limited (14 throttled requests in 15 runs) |
| **Groq qwen3.8-27b, text + scene description** | **82 ms** | 268 ms | 14/15 | ✅ **answering model (timed path)** |
| Groq gpt-oss-20b / 120b, text | 386 / 397 ms | 476 / 449 ms | 10/10 | ⚠️ backup |
| SmolVLM-256M / 500M local (incl. 114 ms CPU preprocess) | 241 / 250 ms | 265 / 353 ms | partial (missed colour) | ⚠️ offline fallback, fresh-frame captioner |

Gemini 3.1-flash-lite and 3.8-flash returned 503 (overloaded) and 3.5-flash returned 429 (free-tier quota), so they're excluded for now. The default Groq scout model doesn't exist on this key.

**Locked architecture: decouple seeing from answering.**
- **Eyes, off the timed path:** keyframes from the Phase 2 filter go to Gemini 3.5-flash-lite, which returns a rich scene description with a timestamp. The keyframe budget (≤ 1 request per ~4 s) respects free-tier RPM limits, and that budget is also part of the Phase 2 story. Local SmolVLM captions the freshest keyframe as a low-lag complement.
- **Answering, on the timed path:** the transcript, conversation history and latest scene descriptions (text) go to Groq qwen3.8-27b in streaming mode with `reasoning_effort=none`. The output flows through the phrase chunker to Kokoro.
- **Fallbacks:** if Groq errors or times out, gpt-oss-20b answers. In offline mode the local SmolVLM answers.

Revised budget: EOT 150 + residual ASR ~20 + Groq TTFT 82 (p90 268) + Kokoro first phrase ~100 + transport ~20 ≈ **370 ms p50** (p90 ≈ 560 → mitigate with speculative start and pre-warmed connections).

Free-tier caveat: Groq and Gemini rate limits must be handled explicitly in the agent. Disable SDK auto-retry (it silently waited 18 s), back off visibly, and log every 429.

## 1c. Progress log
- **Phase 1 done (10 Dec).**
  - 4/4 scenarios correct.
  - EOT detect ≈ 325 ms, which is the 320 ms commit window by design.
  - Speculative ASR reused 7/7 turns; 6/7 added 0 ms after commit, the cold first request 112 ms.
  - Reconnect and resume verified, with gap concealment.
  - Reports: `reports/phase1/`.
- **Phase 2 done (10 Dec).**
  - Local gain-compensated block-change filter + novelty-vs-memory + stability wait.
  - Synthetic desk scene: recall 1.0, 0 false keyframes, 2/2 nuisance events rejected (revisit, lighting), 5/80 frames kept (−93.8%), ~1.3 ms/frame CPU.
  - Gemini keyword retention 5/5 offline.
  - E2E: 5/5 keyframes found live; 4/5 described, with the last lost to free-tier 503s across all 3 Gemini models. Gemini latency was 2.3–7.9 s in that run.
  - **Implication for Phase 3:** add a local fast captioner fallback (SmolVLM-256M, ~250 ms) for when Gemini is stale or unavailable.
- **Phase 3 working end-to-end (10 Dec); latency tuning in progress.**
  - Pipeline: VAD pause → speculative ASR → speculative Groq stream (held) → commit → phrase chunker → Kokoro → binary PCM → browser AudioWorklet. Benchmark: `bench/run_benchmark.py`, reports in `reports/phase3/`.
  - **Visual-verbal accuracy** on `desk_qa` (6 timed questions on a 50 s synthetic video): 1/5 → 3/5 → 11/15 → **15/15** (3 runs, keyword-scored) after these fixes:
    - Freshness guard: when the current view isn't described yet, the live frame is attached (256 px) to the Groq request, only for questions that look visual.
    - Prompt: absence in the NOW note means "not visible now"; a plausible match counts as the named object.
    - Failover on empty completions.
  - **Measured findings and fixes:**
    - **GPU idle penalty:** Whisper takes ~400 ms after 5 s idle vs ~100 ms warm. Fix: partial transcripts while the user talks keep it warm, which also gives live captions. Generation-start p50 went from 453 to ~250 ms after the last voiced frame.
    - **SmolVLM local captioner disabled by default:** it contended with ASR/TTS on the 3050 (+120 / +225 ms), took ~1 s per caption and hallucinated objects.
    - **Groq first-token time is heavy-tailed:** qwen ranges 82–960 ms for the same prompt; gpt-oss-20b has a ~426 ms median because of reasoning. Fix: a hedged duplicate request after 300 ms; the first token wins and the loser is closed.
    - **Groq free tier limits:** qwen has 7k input tokens/min and **200k tokens/day**. The day's benchmarking exhausted the daily cap; 429s then fell back to gpt-oss, which inflates TTFAB. Benchmarks must be budgeted, or the tier upgraded.
    - Fixed: a mid-answer stream error used to fail over and repeat speech. Stale keep-alive connections now get one fresh retry.
  - **TTFAB so far** (client, 33 turns × 3 runs, quota partly exhausted): p50 674–816 ms. The best single run had a p50 of 535 ms and a minimum of 461 ms. The structural budget is ~250 ms to generation start, then LLM first token (~100 ms when Groq is healthy), then ~140 ms Kokoro first phrase. **Not yet under 500 ms at p50.**
  - **Groq tier decision (11 Dec):** the user stays on the free tier. Budget LLM tokens: small benchmark runs, no repeated full sweeps, and record the quota state alongside the numbers.
- **Latency tuning pass (11 Dec).**
  - **Kokoro silence:** every phrase carries ~300–400 ms of leading and ~480 ms of trailing silence. That delays the first *audible* sound by ~350 ms and leaves ~0.8 s gaps between phrases.
    - Fix: trim to 30 ms lead and 120/220 ms trail (clause/sentence), with 5 ms fades.
    - New metric: "first audible sample".
  - **Kokoro cost by phrase length:** 95 ms (1 word), 106 ms (4), 163 ms (9). Mostly fixed overhead, so a shorter first phrase isn't worth the worse intonation.
  - **Speculative silence lowered to 128 ms** (from 160): generation start p50 is now 234 ms.
  - **Free-tier budget:** qwen averages ~805 tokens per request (images ~2,400). The 200k/day cap is a rolling window, i.e. ~8k tokens/hour sustained, so a full 3-run benchmark (~40k tokens) needs ~5 h of refill.
    - The tuned run hit the cap: 28/33 turns went to gpt-oss (p50 775 ms); **the 5 qwen turns had a p50 of 495 ms.**
    - Fixes: rate-limited models are skipped until their "try again in" time, and the hedge moved from 300 to 450 ms (it had duplicated 19/33 requests).
  - **Next:** rerun the full benchmark only after ≥5 h without LLM use, so the published numbers reflect the healthy path. Also report the quota-exhausted run as a degraded mode.
- **TTS stage investigation (11 Dec, 03:00).** In the pipeline, the first phrase takes 172 ms vs 117 ms back-to-back.
  - G2P (CPU) is 2.3 ms, so ~110 ms is GPU model time, which is clock-sensitive: 223 ms after 2 s idle, ~132 ms right after ASR activity (the realistic case).
  - Tested a throwaway Kokoro synthesis at the pause, and a background fp16 matmul "clock keeper": 124–147 ms, within the ±15 ms noise.
  - **Not adopted.** Kokoro on the 3050 sits at ~130 ms per first phrase. The rest is CPU contention in the full server.
  - A streaming TTS (audio before the phrase finishes) is the real fix: future work.
- **Deadline corrected by the user: 11 Dec 23:59 IST** (not 15 Dec).
- **Reproducibility (11 Dec).** Added README, Dockerfile, docker-compose (GPU) and `requirements.lock.txt` (exact versions). **The Docker image is not built yet: C: has only 8.7 GB free and the CUDA image needs ~8–10 GB.**
  - Build attempt (11 Dec) with 14.4 GB free on C: pip's unpack of torch 2.11 + the full CUDA 12.8 stack drove C: down to 0.1 GB. The disk watchdog stopped the build and BuildKit released its temp space (C: back to 3.2 GB).
  - Docker's `docker_data.vhdx` on C: stays at 10.2 GB although it holds no images, containers or volumes.
  - **Needed:** move Docker Desktop's disk image location to E: (175 GB free), then rebuild.
  - **Done (11 Dec):** the Docker disk location was moved to `E:\DockerW` (the old disk files were moved to `E:\DockerW\old-c-wsl-backup`, not deleted).
    - Image built: 12.6 GB in 433 s.
    - In the container: 32/32 tests pass; torch and CTranslate2 both see the 3050.
    - `compose up` is healthy in 64 s; one replayed question was answered correctly with 504 ms server TTFAB.
    - Note: `.wslconfig` gives the VM 2 cores, so Kokoro warm-up is slower in the container (717 ms vs ~300 ms native); this didn't show up in the measured turn.
- **Phase 4 barge-in done (11 Dec).**
  - Design: **pause on onset → cancel on confirm → resume on false alarm.**
    - The VAD emits `SpeechOnset` on the first voiced 32 ms window. If the assistant is audible, the server sends `PlaybackControl(pause)` and the worklet outputs silence from the next render quantum.
    - `SpeechStarted` (96 ms of speech) confirms: `ResponseCancelled`, then the client flushes.
    - `SpeechOnsetRejected` or a 0.6 s hover timeout sends `PlaybackControl(resume)`.
    - The client reports the played position (`playback` control). History keeps **only what was heard**, word-proportional within the cut phrase, plus "(interrupted by the user)".
  - Results (`reports/phase4/phase4_bargein.md`, 3 runs of `barge_in`). Latency is measured from the labelled start of the interrupting sound, including mic frame capture:
    - **Audible stop (pause received):** p50 **52 ms**, max 63 ms.
    - **Full cancel + flush:** p50 **131 ms**, max 143 ms.
    - Interruptions: 6/6 stopped the reply. The follow-up question was answered correctly 3/3.
    - False-alarm probes: **0/6 cancelled**. A 60 ms "hm" blip paused ~60 ms and resumed; a 400 ms noise burst never paused.
  - Not covered by the replay: browser output latency (`AudioContext.outputLatency`, shown in the UI) and acoustic echo. `echoCancellation: true` is requested, but use **headphones for the demo**.

## 2. Architecture

```
Browser (client)                               Server (Python, FastAPI + asyncio)
 mic 16 kHz PCM16, 20 ms frames ─┐            ┌─ AudioIngest ─► VAD ─► TurnDetector ─┐
 webcam JPEG 512 px @ 4 fps ─────┼─ WS bin ──►│                  │ (speculative EOT) │
 client VAD (barge-in fast path) │  seq, ts,  │                  ▼                   ▼
 AudioWorklet player ◄───────────┘  heartbeat │            StreamingASR        TurnManager FSM
                                              ├─ VideoIngest ─► VisionBuffer      │
                                              │   (dedupe ► keyframes ► pre-encode)│
                                              │                  └──► VLM stream ◄─┘
                                              │                         │ tokens
                                              │                   PhraseChunker
                                              │                         │
                                              └◄──── audio chunks ◄─ StreamingTTS
                         every event → Tracer (monotonic ns) → metrics JSONL → bench reports
```

- **Event bus:** typed events (`SpeechStart`, `SpeechEnd`, `PartialTranscript`, `Keyframe`, `TurnCommitted`, `Token`, `AudioChunk`, `Cancel`, …) on bounded `asyncio.Queue`s. Each stage runs as its own task and stages never call each other directly. This is the "decoupling" the architecture score asks for.
- **TurnManager FSM:** `LISTENING → SPECULATING → THINKING → SPEAKING → (INTERRUPTED → LISTENING)`.
- **`generation_id`:** every response carries an id. When a turn is cancelled the id is bumped, and stale tokens and audio are dropped everywhere, including on the client.
- **Heavy inference** runs in a dedicated worker thread or process so it never blocks the event loop.

## 3. Phase design, with grounding in the literature

### Phase 1: transport and VAD (15 pts)
- **WebSocket with binary framing:** `[type u8][seq u32][ts_ms u64][payload]`, plus heartbeat or ping, auto-reconnect with session resume, and bounded queues with drop-oldest for video (never for audio). Jitter and loss metrics go to the tracer. WebRTC through aiortc is a stretch goal only.
- **Browser capture:** `getUserMedia` with `echoCancellation`, `noiseSuppression` and `autoGainControl` on. Required, otherwise the agent's own TTS triggers barge-in.
- **Server VAD:** Silero VAD on 32 ms windows, with tuned onset and offset thresholds, a minimum speech length and a hangover period.
- **VAD precision:** frame-level precision, recall and F1, plus onset and offset error in ms, measured on about 20 hand-labeled clips. Clips include noise, a fan, keyboard sounds and TTS echo.

### Phase 2: dynamic visual buffering and token optimisation (15 pts)
Cascade, cheapest test first:
1. **Client:** capture at 4 fps, downscale to 512 px.
2. **Server stage A (≈0.2 ms):** dHash or pHash Hamming distance on a 64×64 grayscale thumbnail. Near-duplicate frames are dropped. Codec-guided selection (2611.36681) shows that cheap low-level signals remove most redundancy.
3. **Server stage B (only when A passes):** embedding cosine distance with a small vision encoder. The frame becomes a keyframe if it is novel against the ring buffer, in the same spirit as KTV's clustering and diversity selection (2602.03615) and StreamViT-Prune's "temporally novel" tokens (2612.05508).
4. **Bounded keyframe memory:** a ring buffer of N=8 keyframes plus timestamps (KeyRec 2609.32182; "From Overhead to Memory" 2611.41777, which attaches timestamps to evidence).
5. **At turn time:** send the **latest frame plus the K≤2 most novel keyframes since the last turn**, at low resolution. Older keyframes become one-line text captions produced in the background while idle. Images cost hundreds of tokens; captions cost about 15.

**Metrics:**
- frames captured → frames kept → keyframes → image tokens per turn;
- compute saved versus send-every-frame and fixed-1-fps baselines;
- retention accuracy: on scripted clips with known scene changes, can the agent answer "what did I just hold up?"

### Phase 3: pipelined streaming inference, VLM + TTS (25 pts)

Latency budget (local mode):

| Stage | Target |
|---|---|
| Endpoint decision after last voiced frame | 150–200 ms (speculative) |
| ASR final | ≤ 50 ms (streaming partials already exist) |
| VLM prefill (text only; image pre-encoded) + first tokens | 80–150 ms |
| Phrase chunk (first ~4–6 words or a punctuation mark) | ~40 ms |
| TTS first chunk (Kokoro, short phrase) | 50–100 ms |
| WS send and client play | ~10 ms |
| **Total** | **≈ 380–550 ms → push p50 < 450 ms** |

Techniques:
- **Speculative end-of-turn:** begin ASR finalisation and VLM generation as soon as a short pause is detected, and discard if speech resumes. Endpoint Anticipation (2606.13450) reports about 505 ms average saving for about 28% extra compute. Voice-Light (2609.20995) uses causal turn-taking plus speculative generation in a cascaded agent, the same shape as ours. The Speculative End-Turn Detector (2503.23439) uses a tiny GRU EOT classifier that runs in under 1 ms, which gives a semantic plus acoustic endpoint score.
- **Visual pre-encoding while the user speaks:** run the VLM vision tower on new keyframes as they arrive and cache the embeddings. At turn commit only text tokens need prefill. This idea comes from STC's ViT caching and pruning (2512.00891).
- **Streaming ASR with partial hypotheses:** LocalAgreement as in Whisper-Streaming (Macháček et al. 2023), or Moonshine v2 streaming encoder (2602.12241).
- **Streaming text to speech:** flush the first phrase early with a small first chunk and larger later chunks, as in SpeakStream (2505.19206), VoXtream (2509.15969) and SyncSpeech (2502.11094).
- **Warm-up and keep-alive:** load all models at startup, run dummy inference, pin CUDA graphs where possible.
- **Visual-verbal accuracy:** about 20 scripted scenarios, such as holding up an object, showing a number of fingers, or reading text. Answers are checked against keywords, with an optional LLM judge.

### Phase 4: barge-in and final optimisation (15 pts)
- **Fast path, client:** client-side Silero (vad-web, ONNX in the browser) detects onset while the agent is speaking. It **stops the AudioWorklet immediately** (≤ 50 ms) and sends `Cancel{generation_id}`.
- **Server path:** a cancel event triggers `task.cancel()` on the VLM and TTS tasks, the queues are emptied and `generation_id` is bumped. The VLM loop checks a cancel flag every token.
- **Partial-utterance context:** conversation history records **only what was actually spoken** (truncated at the interruption point), as in EchoChain (2604.16456), Continue/Adapt/Yield (2609.13117) and the Full-Duplex-Bench v1.5 stop latency definition (2507.23159).
- **False barge-in guard:** require ≥ 120 ms of voiced audio plus AEC. Backchannels such as "mm-hm" can be ignored as a stretch goal.

**Metrics** (following Full-Duplex-Bench v1.5):
- **stop latency:** user speech onset to playback silent;
- **server-cancel latency:** cancel received to tasks idle;
- **false barge-in rate.**

## 4. Benchmarking and reproducibility (15 + 15 pts)
- **Tracer:** every event is logged as `{t_ns, turn_id, gen_id, stage, event}` to JSONL.
- **`bench/replay.py`:** a headless client streams recorded WAV and MP4 scenarios over the real WebSocket N times (N ≥ 30). It measures TTFAB at the **client** and reports two clock definitions:
  1. from the last voiced frame;
  2. from VAD end-of-turn confirmation.
- **Reports:** p50, p90 and p99 tables, a per-stage waterfall chart, a CDF plot, frame-filter stats and barge-in latencies, written to `reports/`.
- **Setup:** `docker compose up` (GPU profile plus a CPU-only fallback profile), `make bench` and `make demo`. Model weights download on first run.
- **README:** architecture diagram, quickstart, configuration, metrics glossary and results table.

## 5. Repo layout
```
agent/
  transport/ (ws_server, protocol)
  audio/     (vad, asr, turn_detector)
  vision/    (frame_filter, keyframe_buffer, pre_encoder)
  llm/       (backend_base, local_vlm, cloud_vlm, context)
  tts/       (kokoro_stream, chunker)
  core/      (bus, events, turn_manager, tracer)
  main.py
client/      (index.html, capture.js, player-worklet.js, vad-web)
bench/       (replay.py, scenarios/, eval_visual.py, analyze.py)
reports/     (generated)
docker/      (Dockerfile, compose.yml)
README.md  REPORT.md
```

## 6. Schedule (IST)
| Day | Work | Exit criterion |
|---|---|---|
| **Thu 10 Dec** | Install Docker. **Model spike:** measure TTFT, TTFB and VRAM for SmolVLM-500M, FastVLM-0.5B, Moondream2-int4, Kokoro, Moonshine and faster-whisper on the 3050. Choose a local or cloud VLM. | Numbers table |
| **Fri 11 Dec** | Phase 1: event bus, tracer, WS protocol, browser capture, Silero VAD, ASR. Phase 2: frame filter and keyframe buffer. | Speaking shows transcripts and keyframes stream live |
| **Sat 12 Dec** | Phase 3: VLM streaming, chunker, Kokoro streaming, client player, speculative EOT, visual pre-encode. | End-to-end voice reply, TTFAB measured |
| **Sun 13 Dec** | Phase 4: barge-in on both paths. Replay harness, scenarios, eval. Optimisation pass. | Every metric produced by `make bench` |
| **Mon 14 Dec** | Docker compose, README, REPORT.md with charts, demo video recording. | Clean-machine reproduce |
| **Tue 15 Dec** | Buffer, then submit **before 17:54**. | Submitted |

## 7. Risks
- **4 GB VRAM out-of-memory:** keep ASR on CPU and TTS on CPU as a fallback, and use a quantized VLM.
- **Tiny VLM answer quality:** cloud-VLM mode. The report shows the latency versus accuracy trade-off.
- **Windows audio and GPU in Docker:** audio stays in the browser so the container only needs the GPU. Test Docker GPU on day 1.
- **TTFAB definition ambiguity:** ask in the forum and report both definitions.

## 8. References
- Endpoint Anticipation for Low-Latency Spoken Dialogue — arXiv 2606.13450
- Voice-Light: Full-Duplex Cascaded Voice Agent with Causal Turn-Taking and Speculative Generation — arXiv 2609.20995
- Speculative End-Turn Detector for Efficient Speech Chatbot Assistant — arXiv 2503.23439 (ACL 2026)
- Full-Duplex-Bench — arXiv 2503.04721; v1.5 (overlap, stop latency) — arXiv 2507.23159
- EchoChain: Full-Duplex Benchmark for State-Update Reasoning Under Interruptions — arXiv 2604.16456
- Continue, Adapt, or Yield: In-Turn Adaptation to Overlapping Speech — arXiv 2609.13117
- STC: Accelerating Streaming Video LLMs via Hierarchical Token Compression — arXiv 2512.00891
- KTV: Keyframes and Key Tokens Selection for Training-Free Video LLMs — arXiv 2602.03615
- StreamViT-Prune — arXiv 2612.05508; KeyRec — arXiv 2609.32182; Codec-guided frame selection — arXiv 2611.36681; From Overhead to Memory — arXiv 2611.41777; rLiVS — arXiv 2510.17364
- SmolVLM — arXiv 2504.05299; FastVLM — arXiv 2412.13303
- Moonshine v2 streaming ASR — arXiv 2602.12241; Whisper-Streaming (LocalAgreement) — Macháček et al., 2023
- VoXtream — arXiv 2509.15969; SpeakStream — arXiv 2505.19206; SyncSpeech — arXiv 2502.11094
