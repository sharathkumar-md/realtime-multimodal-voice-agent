"""Day-1 model spike: measure latency / VRAM of candidate components on this machine.

Measures:
  * Silero VAD     - per-32ms-chunk inference latency (CPU)
  * Kokoro TTS     - time-to-first-audio-chunk for a short phrase, VRAM
  * faster-whisper - transcription latency of a ~2s utterance, VRAM
  * Gemini / Groq  - streaming time-to-first-token (TTFT) with an image, plus answer accuracy

Run:
    .venv\\Scripts\\python.exe -m spike.bench_models --runs 10
    .venv\\Scripts\\python.exe -m spike.bench_models --only gemini groq
Results go to reports/spike_results.json; logs to logs/spike.log.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import statistics
import time
from pathlib import Path
from typing import Callable

import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

from agent.core.logging_setup import setup_logging

logger = logging.getLogger("spike.bench")

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "spike_results.json"

TEST_SENTENCE = "Can you tell me what I am holding up to the camera right now?"
VLM_PROMPT = "Answer in one short sentence: what number is written in the image, and what colour is the circle?"
EXPECTED_KEYWORDS = ("42", "blue")


# --------------------------------------------------------------------------- helpers
def summarize(samples_ms: list[float]) -> dict:
    """p50/p90/min/max/mean for a list of millisecond samples."""
    if not samples_ms:
        return {}
    s = sorted(samples_ms)
    p90 = s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))]
    return {
        "n": len(s),
        "p50_ms": round(statistics.median(s), 1),
        "p90_ms": round(p90, 1),
        "min_ms": round(s[0], 1),
        "max_ms": round(s[-1], 1),
        "mean_ms": round(statistics.fmean(s), 1),
    }


def vram_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**20, 1)
    except Exception:  # noqa: BLE001
        logger.debug("VRAM query failed", exc_info=True)
    return None


def make_test_image() -> bytes:
    """Synthetic 512x384 JPEG: a blue circle and the number 42 — known ground truth."""
    img = Image.new("RGB", (512, 384), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((40, 90, 240, 290), fill=(30, 80, 220))
    try:
        font = ImageFont.truetype("arial.ttf", 140)
    except OSError:
        logger.warning("arial.ttf not found, using default font")
        font = ImageFont.load_default()
    d.text((290, 110), "42", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    logger.debug("Test image size: %d bytes", buf.tell())
    return buf.getvalue()


def timed_runs(name: str, runs: int, fn: Callable[[], float], warmup: int = 1) -> list[float]:
    """Call fn (which returns a latency in ms) warmup+runs times; return measured samples."""
    for i in range(warmup):
        ms = fn()
        logger.info("[%s] warm-up %d: %.1f ms", name, i + 1, ms)
    out = []
    for i in range(runs):
        ms = fn()
        out.append(ms)
        logger.info("[%s] run %d/%d: %.1f ms", name, i + 1, runs, ms)
    return out


# --------------------------------------------------------------------------- local components
def bench_vad(runs: int) -> dict:
    from silero_vad import load_silero_vad
    import torch

    logger.info("Loading Silero VAD (ONNX, CPU)")
    model = load_silero_vad(onnx=True)
    chunk = torch.from_numpy((np.random.randn(512) * 0.05).astype(np.float32))  # 32 ms @ 16 kHz

    def once() -> float:
        t0 = time.perf_counter()
        model(chunk, 16000)
        return (time.perf_counter() - t0) * 1000

    samples = timed_runs("vad", max(runs * 20, 200), once, warmup=5)
    return {"per_chunk_32ms": summarize(samples)}


def bench_tts(runs: int, device: str) -> tuple[dict, np.ndarray | None]:
    import torch
    from kokoro import KPipeline

    logger.info("Loading Kokoro-82M on %s", device)
    t0 = time.perf_counter()
    pipe = KPipeline(lang_code="a", device=device, repo_id="hexgrad/Kokoro-82M")
    logger.info("Kokoro loaded in %.1f s", time.perf_counter() - t0)

    phrase = "Sure, I can see a blue circle."
    last_audio: list[np.ndarray] = []

    def once() -> float:
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _gs, _ps, audio in pipe(phrase, voice="af_heart"):
            ms = (time.perf_counter() - t0) * 1000
            last_audio[:] = [audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio)]
            return ms  # first chunk only = TTFB
        raise RuntimeError("Kokoro produced no audio")

    samples = timed_runs(f"tts-{device}", runs, once, warmup=2)

    # Also synthesise the ASR test sentence (24 kHz) for the whisper benchmark.
    speech = np.concatenate([a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a)
                             for _g, _p, a in pipe(TEST_SENTENCE, voice="af_heart")])
    logger.info("Synthesised ASR test utterance: %.2f s of audio", len(speech) / 24000)
    return {"device": device, "first_chunk": summarize(samples), "vram_peak_mb": vram_mb()}, speech


def bench_asr(runs: int, speech_24k: np.ndarray | None, model_size: str) -> dict:
    from faster_whisper import WhisperModel

    if speech_24k is None:
        logger.warning("No synthesised speech available; using 2 s of noise for ASR timing")
        audio16 = (np.random.randn(32000) * 0.01).astype(np.float32)
    else:
        # Simple 24k -> 16k resample via linear interpolation (good enough for a spike).
        n_out = int(len(speech_24k) * 16000 / 24000)
        audio16 = np.interp(np.linspace(0, len(speech_24k) - 1, n_out),
                            np.arange(len(speech_24k)), speech_24k).astype(np.float32)

    for device, compute_type in (("cuda", "int8_float16"), ("cpu", "int8")):
        try:
            logger.info("Loading faster-whisper %s on %s (%s)", model_size, device, compute_type)
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
            text_holder: list[str] = []

            def once() -> float:
                t0 = time.perf_counter()
                segments, _info = model.transcribe(audio16, beam_size=1, language="en",
                                                   vad_filter=False, without_timestamps=True)
                text_holder[:] = [" ".join(s.text.strip() for s in segments)]
                return (time.perf_counter() - t0) * 1000

            samples = timed_runs(f"asr-{device}", runs, once, warmup=1)
            logger.info("ASR transcript: %r", text_holder[0] if text_holder else "")
            return {"device": device, "model": model_size, "audio_s": round(len(audio16) / 16000, 2),
                    "latency": summarize(samples), "transcript": text_holder[0] if text_holder else "",
                    "vram_peak_mb": vram_mb()}
        except Exception as exc:  # noqa: BLE001
            logger.warning("faster-whisper on %s failed (%s); trying next device", device, exc)
    return {"error": "faster-whisper failed on all devices"}


# --------------------------------------------------------------------------- cloud VLMs
def _accuracy(answers: list[str]) -> float:
    ok = sum(all(k in a.lower() for k in EXPECTED_KEYWORDS) for a in answers)
    return round(ok / max(1, len(answers)), 2)


def bench_gemini(runs: int, image: bytes, model: str) -> dict:
    from google import genai
    from google.genai import types

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        logger.warning("GEMINI_API_KEY not set; skipping Gemini")
        return {"skipped": "no GEMINI_API_KEY"}
    client = genai.Client(api_key=key)
    answers: list[str] = []
    totals: list[float] = []
    failures = {"transient": 0}
    # Newer models take thinking_level, older ones thinking_budget; fall through until one is accepted.
    thinking_options = [
        ("thinking_level=MINIMAL", lambda: types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)),
        ("thinking_budget=0", lambda: types.ThinkingConfig(thinking_budget=0)),
        ("no thinking_config", lambda: None),
    ]
    thinking_idx = [0]

    def attempt() -> float:
        label, make_cfg = thinking_options[thinking_idx[0]]
        cfg_kwargs: dict = {"max_output_tokens": 60, "temperature": 0.2}
        thinking_cfg = make_cfg()
        if thinking_cfg is not None:
            cfg_kwargs["thinking_config"] = thinking_cfg
        t0 = time.perf_counter()
        ttft = None
        text = []
        stream = client.models.generate_content_stream(
            model=model,
            contents=[types.Part.from_bytes(data=image, mime_type="image/jpeg"), VLM_PROMPT],
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        for chunk in stream:
            if chunk.text:
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000
                text.append(chunk.text)
        totals.append((time.perf_counter() - t0) * 1000)
        answers.append("".join(text).strip())
        logger.debug("Gemini answer (%s): %r", label, answers[-1])
        return ttft if ttft is not None else totals[-1]

    def once(max_retries: int = 4) -> float:
        for retry in range(max_retries + 1):
            try:
                return attempt()
            except Exception as exc:  # noqa: BLE001
                msg = str(exc)
                if msg.startswith("400") and thinking_idx[0] < len(thinking_options) - 1:
                    logger.warning("Model rejected %s (%s); trying %s", thinking_options[thinking_idx[0]][0],
                                   msg[:80], thinking_options[thinking_idx[0] + 1][0])
                    thinking_idx[0] += 1
                    continue
                if msg.startswith(("503", "429", "500")) and retry < max_retries:
                    failures["transient"] += 1
                    backoff = 1.5 * (2**retry)
                    logger.warning("Transient error %s; retry %d/%d in %.1fs", msg[:3], retry + 1, max_retries, backoff)
                    time.sleep(backoff)
                    continue
                raise
        raise RuntimeError("unreachable")

    try:
        samples = timed_runs(f"gemini:{model}", runs, once, warmup=1)
    except Exception as exc:  # noqa: BLE001
        logger.error("Gemini benchmark failed for model %s: %s", model, exc)
        try:
            names = [m.name for m in client.models.list()]
            logger.info("Models available to this key: %s", ", ".join(n for n in names if "gemini" in n))
        except Exception:  # noqa: BLE001
            logger.debug("Could not list Gemini models", exc_info=True)
        return {"model": model, "error": str(exc)}
    logger.info("Gemini sample answer: %r (thinking: %s, transient errors: %d)",
                answers[-1] if answers else "", thinking_options[thinking_idx[0]][0], failures["transient"])
    return {"model": model, "thinking": thinking_options[thinking_idx[0]][0],
            "transient_errors": failures["transient"], "ttft": summarize(samples),
            "total": summarize(totals[-len(samples):]),
            "accuracy": _accuracy(answers[-len(samples):]), "sample_answer": answers[-1] if answers else ""}


SCENE_CONTEXT = ("Scene description from the camera (updated 0.8 s ago): a white background with a large blue "
                 "filled circle on the left and the number 42 written in black on the right.")


def _groq_reasoning_kwargs(model: str) -> list[tuple[str, dict]]:
    """Candidate kwargs that minimise hidden reasoning, most aggressive first."""
    if "gpt-oss" in model:
        return [("reasoning_effort=low", {"reasoning_effort": "low"}), ("default", {})]
    if "qwen" in model:
        return [("reasoning_effort=none", {"reasoning_effort": "none"}),
                ("reasoning_format=hidden", {"reasoning_format": "hidden"}), ("default", {})]
    return [("default", {})]


def bench_groq(runs: int, image: bytes, model: str, use_image: bool = True, interval_s: float = 0.0) -> dict:
    """Groq streaming TTFT. use_image=False sends a text scene description instead (answering-model role).

    SDK auto-retries are disabled so rate-limit back-off never pollutes latency samples; 429s are
    handled here, logged, counted, and the request repeated after the server-suggested wait.
    interval_s spaces requests out like real conversation turns (free tier has tight per-minute limits).
    """
    import groq
    from groq import Groq

    key = os.getenv("GROQ_API_KEY")
    if not key:
        logger.warning("GROQ_API_KEY not set; skipping Groq")
        return {"skipped": "no GROQ_API_KEY"}
    client = Groq(api_key=key, max_retries=0)
    rate_limited = [0]
    data_url = "data:image/jpeg;base64," + base64.b64encode(image).decode()
    answers: list[str] = []
    totals: list[float] = []
    options = _groq_reasoning_kwargs(model)
    opt_idx = [0]
    if use_image:
        content = [{"type": "text", "text": VLM_PROMPT}, {"type": "image_url", "image_url": {"url": data_url}}]
    else:
        content = f"{SCENE_CONTEXT}\n\nUser: {VLM_PROMPT}"
    logger.info("Groq mode: %s", "image" if use_image else "text scene description")

    def create_stream():
        while True:
            label, extra = options[opt_idx[0]]
            try:
                return client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a fast voice assistant. Reply in one short sentence."},
                        {"role": "user", "content": content},
                    ],
                    max_tokens=200, temperature=0.2, stream=True, **extra,
                )
            except Exception as exc:  # noqa: BLE001
                if "400" in str(exc)[:30] and opt_idx[0] < len(options) - 1:
                    logger.warning("Groq rejected %s (%s); trying %s", label, str(exc)[:120], options[opt_idx[0] + 1][0])
                    opt_idx[0] += 1
                    continue
                raise

    def once(max_rate_limit_waits: int = 5) -> float:
        if interval_s:
            time.sleep(interval_s)  # pacing between turns; not part of the measurement
        for _ in range(max_rate_limit_waits + 1):
            t0 = time.perf_counter()
            ttft = None
            text = []
            try:
                stream = create_stream()
                for chunk in stream:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000
                        text.append(delta)
            except groq.RateLimitError as exc:
                rate_limited[0] += 1
                retry_after = 5.0
                try:
                    retry_after = float(exc.response.headers.get("retry-after", retry_after))
                except (AttributeError, TypeError, ValueError):
                    logger.debug("No usable retry-after header", exc_info=True)
                logger.warning("Rate limited (429) — not counted as latency; waiting %.1fs", retry_after)
                time.sleep(retry_after)
                continue
            totals.append((time.perf_counter() - t0) * 1000)
            answers.append("".join(text).strip())
            logger.debug("Groq answer: %r", answers[-1])
            return ttft if ttft is not None else totals[-1]
        raise RuntimeError(f"Still rate limited after {max_rate_limit_waits} waits")

    try:
        samples = timed_runs(f"groq:{model}", runs, once, warmup=1)
    except Exception as exc:  # noqa: BLE001
        logger.error("Groq benchmark failed for model %s: %s", model, exc)
        try:
            names = [m.id for m in client.models.list().data]
            logger.info("Models available to this key: %s", ", ".join(names))
        except Exception:  # noqa: BLE001
            logger.debug("Could not list Groq models", exc_info=True)
        return {"model": model, "error": str(exc)}
    logger.info("Groq sample answer: %r (%s)", answers[-1] if answers else "", options[opt_idx[0]][0])
    return {"model": model, "mode": "image" if use_image else "text", "reasoning": options[opt_idx[0]][0],
            "rate_limited_429": rate_limited[0], "interval_s": interval_s,
            "ttft": summarize(samples), "total": summarize(totals[-len(samples):]),
            "accuracy": _accuracy(answers[-len(samples):]), "sample_answer": answers[-1] if answers else ""}


# --------------------------------------------------------------------------- main
ALL = ("vad", "tts", "asr", "gemini", "groq")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--only", nargs="*", choices=ALL, default=list(ALL))
    parser.add_argument("--tts-device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--whisper-model", default="base.en")
    parser.add_argument("--gemini-model", default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"))
    parser.add_argument("--groq-model", default=os.getenv("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"))
    parser.add_argument("--groq-text", action="store_true",
                        help="Send a text scene description instead of the image (answering-model role)")
    parser.add_argument("--groq-interval", type=float, default=0.0,
                        help="Seconds to pause between Groq requests (simulates conversation pacing)")
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    setup_logging("spike", args.log_level)
    logger.info("Spike starting: components=%s runs=%d", args.only, args.runs)

    results: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "runs": args.runs}
    try:
        import torch

        results["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        logger.info("GPU: %s", results["gpu"])
    except Exception:  # noqa: BLE001
        logger.warning("torch not importable; GPU info unavailable", exc_info=True)

    speech = None
    image = make_test_image()
    steps: list[tuple[str, Callable[[], dict]]] = []
    if "vad" in args.only:
        steps.append(("vad", lambda: bench_vad(args.runs)))
    if "tts" in args.only or "asr" in args.only:
        def _tts() -> dict:
            nonlocal speech
            res, speech = bench_tts(args.runs, args.tts_device)
            return res
        steps.append(("tts", _tts))
    if "asr" in args.only:
        steps.append(("asr", lambda: bench_asr(args.runs, speech, args.whisper_model)))
    if "gemini" in args.only:
        steps.append(("gemini", lambda: bench_gemini(args.runs, image, args.gemini_model)))
    if "groq" in args.only:
        steps.append(("groq", lambda: bench_groq(args.runs, image, args.groq_model, not args.groq_text,
                                                       args.groq_interval)))

    for name, fn in steps:
        logger.info("===== %s =====", name)
        t0 = time.perf_counter()
        try:
            results[name] = fn()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Component %s failed", name)
            results[name] = {"error": str(exc)}
        logger.info("%s finished in %.1f s", name, time.perf_counter() - t0)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Results written to %s", REPORT_PATH)
    print(json.dumps(results, indent=2))  # intentional CLI output: final results


if __name__ == "__main__":
    main()
