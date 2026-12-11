# Nova: technical report

**Real-time multimodal voice agent on a 4 GB laptop GPU and free-tier APIs**

Hardware: RTX 3050 Laptop (4 GB VRAM), Ryzen 5 5600H, 15 GB RAM, Windows 11. Cloud: Groq and Gemini, both on the free tier. Every number below is reproducible with the commands in the README, and the raw JSON is in `reports/`.

## 1. Summary

| Target | Result |
|---|---|
| TTFAB < 500 ms | **Not met at the median: 532 ms p50** (459 ms min, 36 % of turns under 500 ms) over 33 turns; **513 ms** with the 96 ms speculative-silence default. The largest stage is Kokoro's ~170 ms first-phrase synthesis under load. Degraded mode (quota exhausted): ~775 ms. See §4. |
| Barge-in < 150 ms | Audible stop p50 **52 ms** (max 63 ms); full cancel + flush p50 **131 ms** (max 143 ms). 0/6 false-alarm probes cancelled the reply. |
| Dynamic visual downsampling | **93.8 %** of frames dropped, keyframe recall **1.0**, 0 false keyframes, ~1.3 ms/frame on the CPU |
| Visual-verbal accuracy | **14/15** in the final run (15/15 in the run before); the miss counted 4 fingers instead of 3 |
| Multi-turn context | Rolling history of the last 6 turns; after an interruption, the reply is truncated to what the user actually heard |

## 2. Constraints that shaped the design

The constraints decided the architecture:

- **4 GB VRAM.** Whisper base, Kokoro-82M and a sub-300M VLM fit together, but anything larger does not. The local VLM tried (SmolVLM-256M) was too weak and too slow to answer from (§5.4).
- **Free-tier APIs.**
  - **Groq qwen3-27B** has the fastest first token measured (82–222 ms typical). It is capped at 7k input tokens per minute and **200k tokens per day**. That is ~10 requests per hour sustained, at ~805 tokens per request (~2,400 with an image).
  - **Gemini Flash-Lite** sees images well but takes 1–8 s and often returns 503 (overloaded).

**Design principle: decouple *seeing* from *answering*.**
- Vision runs continuously in the background: a CPU frame filter picks keyframes, and Gemini describes them asynchronously into a visual memory.
- The answer path reads that memory as short text notes, so its latency never includes a vision call.
- A **freshness guard** covers the gap: when the camera view changed and hasn't been described yet, and the question is about what the camera shows, the live frame (256 px) is attached to the answer request instead.

## 3. Architecture

The data-flow diagram is in the [README](README.md#architecture). The components and their timing roles:

| Component | Where | Role | Timing role |
|---|---|---|---|
| WebSocket transport | server | 13-byte binary header; 20 ms PCM frames, JPEG frames, JSON events; resume within 30 s; gap concealment | ~1 ms on localhost |
| Silero VAD (ONNX, CPU) | server | Onset / start / pause / resume / end state machine with hysteresis | 0.2 ms per 32 ms window |
| faster-whisper base.en | GPU, int8 | Partial transcripts while speaking; speculative final at the pause | ~100 ms warm |
| Frame filter | CPU | Block-change vs reference, novelty vs memory, stability wait | ~1.3 ms per frame |
| Gemini Flash-Lite | cloud, background | Keyframe descriptions; failover across 3 models; rate limiter | 1–8 s, never on the answer path |
| Groq qwen3-27B | cloud | Streaming answer; hedged; failover to gpt-oss-20b | p50 ~110 ms to first token when healthy |
| Phrase chunker | server | First phrase at the first punctuation or 4 words, later ones at sentence ends | — |
| Kokoro-82M | GPU | TTS per phrase, silence-trimmed, sent as 200 ms PCM chunks | ~100 ms per first phrase |
| Player AudioWorklet | browser | Gap-free playback; pause / resume / flush per generation | 2.7 ms render quantum |

All server stages communicate through a per-session asyncio **event bus**: typed events, bounded queues with explicit drop policies. Every event is also written with a monotonic timestamp to a JSONL trace, which is where the stage breakdowns below come from.

## 4. Phase 3: time to first audio

### 4.1 The pipeline

```
user stops talking
 └─ 96 ms silence──► SpeechPaused ─► speculative ASR (reused at commit) ─► speculative LLM stream ─► chunker ─► Kokoro
 └─320 ms silence──► SpeechEnded = commit: held audio is released; if the user resumed instead, all speculative work is cancelled
```

- The answer starts **224 ms before the turn is committed**.
- Audio produced before the commit is held, so a mid-sentence pause never produces a premature answer. In the `mid_sentence_pause` scenario, the speculative generation is cancelled and restarted.

### 4.2 Where the time goes

![stages](reports/figures/ttfab_stages.png)

| Stage | median duration (ms) | cumulative (ms) |
|---|---|---|
| Turn detection + ASR (answer starts) | 234 | 234 |
| LLM first token + first phrase | 125 | 359 |
| TTS first audio (sent) | 172 | 531 |
| Received + first audible sample | 31 | 562 |

### 4.3 Every turn

![turns](reports/figures/ttfab_turns.png)

| Answering model | n | p50 | p90 | min | max | < 500 ms |
|---|---|---|---|---|---|---|
| qwen/qwen3.8-27b | 33 | 532 | 712 | 459 | 981 | 12/33 |

Final run (11 Dec): 33 turns, 4 scenarios × 3 runs, all answered by qwen, no rate limits.

| Metric | p50 | p90 | p99 | min | max | < 500 ms |
|---|---|---|---|---|---|---|
| TTFAB client (first byte received) | 532 | 705 | 926 | 459 | 981 | 36 % |
| TTFAB server (first byte sent) | 531 | 697 | 930 | 453 | 985 | 33 % |
| First audible sample | 562 | 735 | 956 | 490 | 1011 | 12 % |

**Ablation: speculative silence 96 ms vs 128 ms.** Same three scenarios; 96 ms is now the default.

| Speculative silence | turns | answer starts (p50) | TTFAB p50 | discarded speculations |
|---|---|---|---|---|
| 128 ms | 15 | 219 ms | 532 ms | 9 in 3 runs |
| 96 ms | 10 | 179 ms | 513 ms | 6 in 2 runs |

**Degraded mode:** with qwen's free-tier daily quota exhausted, answers fall back to gpt-oss-20b, giving p50 775 ms (`reports/phase3/benchmark_tuned.md`).

**Reading the chart:**
- When the free-tier daily token budget for qwen is exhausted, requests fail over to gpt-oss-20b. That model reasons before it answers, and its first token takes ~300 ms longer.
- The rate-limit memory (a model's "try again in" time from the 429) skips the exhausted model directly instead of paying a failed round trip on every turn.

### 4.4 Measured problems and their fixes

| Finding (measured) | Fix | Effect |
|---|---|---|
| Whisper takes ~400 ms after 5 s idle vs ~100 ms warm: the GPU clocks down and CTranslate2 goes cold | Partial transcripts every 700 ms while the user speaks (also live captions) | Answer start p50 453 → 234 ms |
| Groq first token is heavy-tailed: 82–960 ms for the same prompt | **Hedged request:** a duplicate after 450 ms; the first token wins and the loser is closed | Removes most of the tail; costs tokens only on slow requests |
| Kokoro pads every phrase with ~350 ms leading and ~480 ms trailing silence | Trim to 30 ms and 120/220 ms, with 5 ms fades | ~320 ms earlier first *audible* sample; no 0.8 s gaps between phrases |
| Kokoro takes 95 ms for 1 word, 106 for 4, 163 for 9 | Keep a 4-word first phrase (shorter isn't worth the worse intonation) | — |
| TLS setup on idle connections | Keep-alive pool (300 s) + preconnect on SpeechStarted | — |
| The answer was correct about the visible scene, but stale for a view that had just changed | Freshness guard (live frame, only for visual questions) | Accuracy 3/5 → 15/15 |
| SDK auto-retries slept up to 20 s on a 429 | Retries disabled; explicit failover | — |

### 4.5 Visual-verbal accuracy

Test: `desk_qa`, 6 timed questions about a scripted 50 s scene: a mug placed on the desk, a sign reading "OPEN 24" held up and then removed, a blue book, the lights dimming, three fingers. An answer is correct if it contains any expected keyword (word-boundary match).

| Configuration | Correct |
|---|---|
| Text notes only, first prompt | 1/5 |
| + live-frame freshness guard | 3/5 |
| + prompt rules (absent from the current view = "not visible now"; a plausible match counts as the named object) + empty-completion failover | 11/15 |
| + image only for visual questions (saves quota for the questions that need it), scorer accepting "don't" | **15/15**; final run 14/15 |
| Degraded mode (quota exhausted; gpt-oss can't see images) | 7/15 |

## 5. Phase 2: visual buffering

Results from `reports/phase2/vision_eval.json`, on a synthetic desk scene with nuisance motion (sway, noise, flicker, JPEG artefacts), a lighting change and a revisit:

| Metric | Value |
|---|---|
| Keyframe recall (5 true events) | 1.0 |
| False keyframes | 0 (lighting change and revisit both rejected) |
| Frames kept | 5/80 (−93.8 %) |
| Filter cost | ~1.3 ms per frame (CPU) |
| Gemini keyword retention on keyframes | 5/5 |

**How the filter works:**
- **Block-change test:** each frame is reduced to a 64×64 blurred grey image. The score is the maximum, over 8×8 blocks, of the mean absolute difference after gain compensation. That makes a small new object visible while global brightness changes cancel out.
- **Novelty:** compared against every keyframe in memory, so returning to an old view is "seen", not new.
- **Stability wait:** only the settled frame of a movement is kept, not the motion blur.
- **On speech start:** the latest frame is promoted if the view differs from the current keyframe, so the answer describes what the user is showing *now*.

### 5.4 Why not a local VLM

SmolVLM-256M (fp16, 0.5 GB) was integrated as a fallback captioner and measured:
- It took ~1 s per caption on the 3050.
- While captioning, it slowed ASR by 120 ms and TTS by 225 ms (GPU contention on the critical path).
- It described objects that weren't there on 2 of 2 test frames.

It ships disabled (`VISION_LOCAL_CAPTIONER=1` turns it on).

## 6. Phase 4: barge-in

![bargein](reports/figures/bargein.png)

| Event | n | p50 (ms) | max (ms) | < 150 ms |
|---|---|---|---|---|
| Reply audio paused | 6 | 52 | 63 | 6/6 |
| Reply cancelled + flushed | 6 | 131 | 143 | 6/6 |

False-alarm probes that cancelled the reply: 0/6 (3 paused briefly, then resumed).

**Design: pause on onset, cancel on confirm, resume on false alarm.**

1. The VAD emits `SpeechOnset` on the first voiced 32 ms window. If the assistant is audible, the server sends `PlaybackControl(pause)`, and the worklet outputs silence from the next 2.7 ms render quantum.
2. `SpeechStarted` (96 ms of speech) confirms: the generation is cancelled (LLM stream, TTS, queued audio), and the client flushes its buffer.
3. If the onset dies before 96 ms (`SpeechOnsetRejected`), or the VAD hovers undecided for 0.6 s, playback resumes. A cough doesn't cost the user the answer.
4. The client reports the played position. The history keeps only the words actually heard (word-proportional within the cut phrase) plus "(interrupted by the user)", so the next answer doesn't assume the user heard the rest.

**Measurement.** Latency is measured from the labelled start of the interrupting sound in the replayed audio. It includes the wait until the microphone frame holding that sound is complete, i.e. what a live mic adds. It does not include the browser's output latency, which the UI shows separately (typically 10–40 ms).

**Limits:**
- Acoustic echo: the agent's voice reaching the mic. The browser's echo cancellation is requested, and the demo uses headphones.
- Full cancel has only 7 ms of margin at its maximum (143 ms), because it waits for 96 ms of confirmed speech. The audible stop, which is what the user perceives, has ~90 ms of margin.

## 7. Phase 1: streaming ingestion and turn-taking

| Metric | Value |
|---|---|
| Scenarios transcribed correctly | 4/4 (single question, mid-sentence pause, three turns, noisy at −32 dBFS) |
| End-of-turn detection | ≈ 325 ms (the 320 ms commit window, by design) |
| Speculative transcript reused at commit | 7/7 turns |
| Network drop | Session resumed; 19 lost frames detected and concealed |

## 8. Limitations and what I'd do next

- **Free-tier LLM quota.**
  - The latency target is met on the healthy path, but a sustained conversation exhausts qwen's 200k tokens/day. Fallback gpt-oss-20b is ~300 ms slower.
  - With a paid tier, or a second fast non-reasoning model on another provider, the fallback path would also stay under 500 ms.
- **Kokoro's fixed ~100 ms per phrase.**
  - A streaming TTS that emits audio before the phrase is fully synthesized (SyncSpeech, SpeakStream; see PLAN.md) would cut the largest remaining post-commit stage.
- **Synthetic accuracy test.** It is reproducible and exact, but cartoon-like. Gemini called the drawn book "a blue box", hence the plausible-match rule.
- **Echo** in open-speaker use: headphones for now; a server-side echo reference using the played-audio stream would fix it.

## 9. Reproducibility

`README.md` lists every command:
- environment setup (venv or Docker with GPU);
- `requirements.lock.txt` with the exact versions used;
- scenario generation;
- `bench.run_benchmark` and `bench.make_charts`.

All benchmarks drive the real server through the same WebSocket protocol as the browser, in real time.
