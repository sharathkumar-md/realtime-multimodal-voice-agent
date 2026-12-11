# Nova: a real-time multimodal voice agent

Nova is a voice agent you can talk to while it watches you through your webcam. It listens continuously, sees what you show it, starts answering before you have finished your last word, and stops the moment you interrupt.

It runs on a 4 GB laptop GPU (RTX 3050) plus two free-tier cloud APIs.

**Demo video and PDF report:** [Google Drive folder](https://drive.google.com/drive/folders/12V8rVVjqKJIE3ITsT6zbuEK6kh8NjhX1?usp=drive_link)

| Requirement | How it is met | Measured |
|---|---|---|
| Continuous video + audio over a socket | Binary WebSocket protocol: 20 ms PCM frames, JPEG frames, typed events | Reconnect with session resume, sequence-gap concealment |
| VAD + turn-taking | Silero VAD state machine: onset, start, pause, resume, end, with speculative ASR at the pause | End-of-turn detection ≈ 325 ms (by design) |
| Dynamic visual downsampling | Block-change filter, novelty against keyframe memory, stability wait | 93.8 % of frames dropped, keyframe recall 1.0, 0 false keyframes |
| Streaming VLM reasoning + streaming TTS, TTFAB < 500 ms | Speculative LLM stream (held until commit), phrase chunking, Kokoro, AudioWorklet playback | See [Results](#results) |
| Barge-in < 150 ms | Pause on the first voiced 32 ms window, cancel on confirmed speech, resume on false alarm | Audible stop p50 **52 ms**; full cancel p50 **131 ms** |
| Multi-turn context | History stores what the user *heard*, truncated at the interruption point | — |

## Architecture

```mermaid
flowchart LR
  subgraph Browser
    MIC[Mic 16 kHz<br/>AudioWorklet] --> WS
    CAM[Webcam 4 fps JPEG] --> WS
    WS((WebSocket<br/>binary frames)) --> PLAY[Player AudioWorklet<br/>pause / resume / flush]
  end
  subgraph Server["Server (FastAPI, asyncio event bus per session)"]
    WS --> VAD[Silero VAD<br/>onset/start/pause/end]
    VAD --> ASR[faster-whisper base.en<br/>partials + speculative final]
    WS --> VF[Frame filter<br/>change + novelty + stability]
    VF --> MEM[(Visual memory<br/>keyframes + descriptions)]
    VF -- keyframe --> GEM[Gemini Flash-Lite<br/>background describer]
    GEM --> MEM
    ASR --> TM[Turn manager<br/>speculative generation, commit, barge-in]
    VAD --> TM
    MEM --> TM
    TM --> LLM[Groq qwen3 27B stream<br/>hedged, failover]
    LLM --> CH[Phrase chunker]
    CH --> TTS[Kokoro-82M TTS<br/>silence-trimmed]
    TTS --> WS
  end
```

**Key idea: decouple *seeing* from *answering*.**

- **Seeing runs in the background.** A cheap local filter selects the few frames that matter. Gemini describes each one asynchronously (1–8 s on the free tier), and the descriptions go into a visual memory.
- **Answering reads that memory.** The answer path sends text-only notes to a fast LLM, so the time to first audio doesn't depend on vision latency.
- **Freshness guard:** when the view has changed and has no description yet, and the question is visual, the live frame (256 px) is attached to the LLM request instead.

**Latency techniques, all measured:**

| Technique | What it does | Measured effect |
|---|---|---|
| **Speculative turn-taking** | After a 96 ms pause, ASR and the LLM start. Their audio is *held* until the turn commits at 320 ms, and discarded if the user resumes. | ASR result is reused at commit, 0 ms extra |
| **Warm engines** | Partial transcripts while the user speaks keep Whisper warm; a throwaway Kokoro synthesis at speech start keeps the TTS warm. | Whisper ~400 ms → ~100 ms on the 3050 |
| **Hedged LLM requests** | If no first token arrives within 450 ms, a duplicate request is sent and the first to answer wins. | Cuts the heavy tail of the LLM's first-token time |
| **Keep-alive pool and preconnect** | The connection to Groq is warmed when speech starts. | Removes per-turn connection setup |
| **Rate-limit memory** | A model that returned 429 is skipped until its "try again in" time. | No wasted round trip per turn |
| **Short first phrase** | The first phrase is flushed at the first punctuation or after 4 words. | First audio sooner |
| **TTS silence trimming** | Kokoro pads ~350 ms before and ~480 ms after each phrase; it's trimmed to 30 ms and 120/220 ms. | First audible sample sooner, natural gaps between phrases |

**Barge-in:**
- `SpeechOnset` (first voiced window) → `PlaybackControl(pause)`: the worklet outputs silence on the next render quantum.
- `SpeechStarted` (96 ms of speech) → `ResponseCancelled`: the client flushes its buffer and reports how much was played, and the history is cut to what was heard.
- `SpeechOnsetRejected` or a 0.6 s timeout → `PlaybackControl(resume)`.

## Quick start (Windows / Linux, Python 3.11, NVIDIA GPU)

```bash
python -m venv .venv
.venv\Scripts\activate              # Linux: source .venv/bin/activate
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.lock.txt   # exact versions used for the results (requirements.txt = loose)
# Kokoro's English G2P needs spaCy's small model (its GitHub download fails on some networks):
curl -L -o en_core_web_sm-3.7.1-py3-none-any.whl https://huggingface.co/spacy/en_core_web_sm/resolve/main/en_core_web_sm-any-py3-none-any.whl
pip install en_core_web_sm-3.7.1-py3-none-any.whl
copy .env.example .env              # add GEMINI_API_KEY and GROQ_API_KEY (both free tier)
python -m agent.main                # first start downloads Whisper + Kokoro weights
```

Open <http://127.0.0.1:8000>, click **Start**, allow the camera and microphone, and talk. **Use headphones:** the browser's echo cancellation does not reliably remove the agent's own voice. Without headphones, the mic can pick it up and trigger a false barge-in.

The page shows the live transcript, the keyframes and their descriptions, and these metrics: time to first audio on the client and on the server (with the stage breakdown) and barge-in latency.

### Docker (GPU)

```bash
docker compose up --build           # needs the NVIDIA Container Toolkit (Docker Desktop + WSL2 on Windows)
```

The image is **12.6 GB**: the CUDA 12.8 build of torch with its cuDNN/cuBLAS wheels, which CTranslate2 reuses. Building it needs ~15 GB of temporary space on the drive that holds Docker's data. On Windows, point Docker Desktop at a large drive first: Settings → Resources → Advanced → Disk image location.

Verified on 11 Dec on the RTX 3050:
- `docker run --rm --gpus all nova-voice-agent python -m pytest -q` → 32 passed;
- `docker compose up` → healthy after 64 s, including the first model download;
- one replayed question answered correctly, with 504 ms server TTFAB.

Model weights are cached in the `hf-cache` volume, and logs and traces are written to `./logs`. Docker Desktop's VM gets the CPU cores set in `%USERPROFILE%\.wslconfig`. Kokoro's text-to-phoneme step runs on the CPU, so give it at least 4 cores for the lowest latency.

## Reproducing the measurements

All benchmarks replay recorded audio and video through the **same WebSocket protocol as the browser**, in real time, against a running server:

```bash
python -m pytest -q                                            # 32 unit tests (VAD, filter, chunker, hedging, barge-in, ...)
python -m bench.make_audio_scenarios                           # Kokoro-voiced test utterances + labels
python -m bench.make_video_scenarios                           # synthetic desk scene (20 s)
python -m bench.make_video_scenarios --name desk_scene_slow --time-scale 2.5
python -m bench.eval_vision                                    # Phase 2: frame filter recall / reduction / ablations
python -m bench.run_benchmark --runs 3                         # Phase 3: TTFAB p50/p90/p99 + visual-verbal accuracy
python -m bench.run_benchmark --scenarios barge_in --runs 3 --out-dir reports/phase4 --tag phase4_bargein
python -m bench.replay bench/scenarios/audio/three_turns.wav --drop-at 3.0   # network drop + session resume
```

Every session also writes a JSONL trace (`logs/traces/`) with monotonic timestamps for every pipeline event.

**Metric definitions:**

| Metric | Definition |
|---|---|
| **TTFAB (client)** | First reply-audio frame received, minus the send time of the user's **last voiced audio frame**. This is the frame the VAD reports as `last_voiced_seq`. |
| **TTFAB (server)** | The same interval on the server clock: arrival of the last voiced frame to the first reply frame handed to the transport. |
| **First audible** | TTFAB (client) plus the audio before the first sample above −40 dBFS. |
| **Barge-in latency** | From the labelled start of the interrupting sound, including the wait for the mic frame to be captured. Two moments are measured: the *pause* is received (audio stops) and the *cancel* is received (reply discarded, buffer flushed). |
| **Visual-verbal accuracy** | 6 timed questions about events in a scripted video (an object appears, a sign is held, it's removed, colour, finger count). An answer is correct if it contains any expected keyword (word-boundary match). |

## Results

<!-- RESULTS:START -->
Measured on 11 Dec on an RTX 3050 Laptop (4 GB) with Groq and Gemini free-tier keys. All answers came from qwen; there were no rate-limit fallbacks. Full tables: `reports/phase*/`. Charts: `reports/figures/`.

| | Result | Source |
|---|---|---|
| **TTFAB, first byte (client)** | p50 **532 ms**, p90 705 ms, min 459 ms; 36 % of turns under 500 ms (33 turns × 4 scenarios × 3 runs, 128 ms speculative silence) | `reports/phase3/benchmark_final.md` |
| TTFAB with the 96 ms speculative silence (current default) | p50 **513 ms** on the same scenarios (10 turns, vs 532 ms at 128 ms); discard rate unchanged | `reports/phase3/spec96.md` |
| First *audible* sample | p50 562 ms (after trimming Kokoro's ~350 ms leading silence) | `reports/phase3/benchmark_final.md` |
| Stage medians | answer starts 234 ms → LLM first token +110 → first phrase +15 → TTS first audio +172 | `reports/figures/tables.md` |
| Visual-verbal accuracy | **14/15** scripted visual questions (miss: counted 4 fingers instead of 3) | `reports/phase3/benchmark_final.md` |
| Barge-in, audible stop | p50 **52 ms**, max 63 ms (6/6 interruptions) | `reports/phase4/phase4_bargein.md` |
| Barge-in, full cancel | p50 **131 ms**, max 143 ms | same |
| False barge-in | 0/6 (60 ms blip, 400 ms noise) | same |
| Frame filter | recall 1.0, 0 false keyframes, 93.8 % of frames dropped, ~1.3 ms/frame | `reports/phase2/` |

**On the 500 ms target:**
- The median sits just above it: 513–532 ms to first byte.
- The remaining cost is dominated by Kokoro's ~110 ms GPU time per first phrase, which rises to ~170 ms under pipeline load. Measured warm-up tricks didn't help (see `PLAN.md`).
- A streaming TTS that emits audio before the phrase is complete is the next step.
- When the Groq free-tier daily quota is exhausted, answers fall back to gpt-oss-20b (p50 ~775 ms).
<!-- RESULTS:END -->

## Configuration

Every field of `agent/core/config.py:Settings` can be overridden with an upper-case environment variable (for example `VAD_COMMIT_SILENCE_MS=400`). The most relevant ones:

| Variable | Default | Meaning |
|---|---|---|
| `VAD_SPECULATIVE_SILENCE_MS` / `VAD_COMMIT_SILENCE_MS` | 96 / 320 | Pause length that starts speculative work, and that ends the turn |
| `LLM_MODELS` | `qwen/qwen3.8-27b,openai/gpt-oss-20b` | Failover chain |
| `LLM_HEDGE_AFTER_S` | 0.45 | Send a duplicate LLM request if no first token by then (0 = off) |
| `FRESHNESS_GUARD` | true | Attach the live frame when the current view isn't described yet |
| `GEMINI_MODELS` / `GEMINI_MIN_INTERVAL_S` | 3.5/3.1 flash-lite, 3.8 flash / 4.0 | Describer failover chain and rate limit |
| `BARGE_IN_PAUSE` / `BARGE_IN_PAUSE_TIMEOUT_S` | true / 0.6 | Pause-on-onset fast path |
| `VISION_LOCAL_CAPTIONER` | false | SmolVLM-256M local fallback (contends for the GPU; see below) |
| `TTS_VOICE` | af_heart | Kokoro voice |

**Live use with natural speech:** people pause mid-sentence more than the scripted benchmark voice does. For live conversation, start the server with `VAD_COMMIT_SILENCE_MS=550` (as in the demo video). Otherwise a hesitation can end the turn early. The answer is still prepared speculatively during the pause, so the extra latency is small.

## Repository layout

```
agent/            server
  transport/      binary protocol + WebSocket handler (handshake, resume, backpressure)
  core/           config, typed events, per-session event bus, JSONL tracer, turn manager, logging
  audio/          Silero VAD state machine, Whisper ASR worker (partials, speculation)
  vision/         frame features + filter, visual memory, Gemini describer, optional SmolVLM captioner
  llm/            Groq streaming client (hedging, failover, rate-limit memory), prompt/context
  tts/            phrase chunker, Kokoro engine (silence trimming)
  session.py      per-connection pipeline wiring; main.py: FastAPI app + model loading
client/           browser UI: capture + player AudioWorklets, protocol, metrics panel
bench/            scenario generators, real-time replay client, benchmark + vision evaluation
tests/            unit tests per phase
reports/          benchmark outputs (JSON + Markdown)
PLAN.md           design notes, measurements log, references
```

## Design notes and limitations

- **Free-tier quotas shape the system.**
  - Groq's qwen is capped at 7,000 input tokens per minute and **200,000 tokens per day**. A turn costs ~800 tokens (~2,400 with an image), so sustained use is about 10 turns per hour. When the cap is hit, the client fails over to gpt-oss-20b, which reasons first and adds ~300 ms.
  - Gemini's free tier often returns 503 (overloaded). The describer fails over across three models.
- **Local captioner off by default.** SmolVLM-256M fits in VRAM, but on the 3050 it slowed ASR by 120 ms and TTS by 225 ms while captioning, took ~1 s per caption, and described objects that weren't there.
- **Echo:** use headphones (see Quick start).
- **Synthetic test media:** the accuracy test uses a scripted cartoon scene, so results are reproducible without a camera. Gemini sometimes names the drawn book "a blue box"; the prompt tells the LLM to accept plausible matches.

See `PLAN.md` for the measurement log, the decisions behind each component, and the research references (endpoint anticipation, speculative turn detection, streaming video token reduction, streaming TTS).
