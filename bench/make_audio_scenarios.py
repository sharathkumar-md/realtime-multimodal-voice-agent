"""Generate reproducible speech scenarios (16 kHz WAV + ground-truth JSON labels) with Kokoro TTS.

Ground truth is exact because we place the speech ourselves: each segment's voiced span is
measured by trimming Kokoro's leading/trailing near-silence (energy threshold).

    .venv\\Scripts\\python.exe -m bench.make_audio_scenarios
Outputs bench/scenarios/audio/<name>.wav and <name>.json
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from agent.core.logging_setup import setup_logging

logger = logging.getLogger("bench.scenarios")
OUT_DIR = Path(__file__).resolve().parent / "scenarios" / "audio"
SR = 16000

# Each scenario: list of ("speech", text) | ("silence", ms)
SCENARIOS: dict[str, list[tuple[str, object]]] = {
    "single_question": [("silence", 600), ("speech", "What am I holding up to the camera right now?"),
                        ("silence", 1500)],
    "mid_sentence_pause": [("silence", 600), ("speech", "Can you tell me"), ("silence", 230),
                           ("speech", "what color my shirt is?"), ("silence", 1500)],
    "three_turns": [("silence", 500), ("speech", "Hello there."), ("silence", 1500),
                    ("speech", "How many fingers am I holding up?"), ("silence", 1500),
                    ("speech", "Thanks, that is all for now."), ("silence", 1500)],
    "noisy_question": [("silence", 600), ("speech", "Is there a cup on the table?"), ("silence", 1500)],
}
NOISE_DB = {"noisy_question": -32.0}  # background noise level (dBFS) per scenario

# Timed Q&A scenarios: questions placed at absolute times on a silent timeline, aligned with a video
# scenario (desk_qa pairs with `make_video_scenarios --name desk_scene_slow --time-scale 2.5`, whose
# events are at 7.5 mug, 15 card, 22.5 card removed, 30 book, 37.5 lights dim, 42.5 three fingers).
# expect_any: the answer must contain at least one keyword (case-insensitive); [] = not scored.
TIMED_SCENARIOS = {
    # Barge-in: long answers interrupted mid-playback, plus false-alarm probes during playback that must NOT
    # cancel: a 60 ms speech blip ("hm", shorter than min_speech) and a 400 ms broadband noise burst.
    # Answers start ~0.6-0.9 s after each question ends; interrupts land ~2-4 s into the reply.
    "barge_in": {
        "duration_s": 34.0,
        "video": "desk_scene",
        "questions": [
            {"t": 1.0, "text": "Tell me a story about a brave little robot.", "expect_any": []},
            {"t": 6.0, "kind": "blip", "text": "Hm.", "trim_ms": 60, "expect_any": []},
            {"t": 7.5, "kind": "noise", "dur_ms": 400, "db": -30.0, "expect_any": []},
            {"t": 10.0, "kind": "interrupt", "text": "Wait, stop. What color is my shirt?", "expect_any": ["blue"]},
            {"t": 17.0, "text": "Now tell me a fun fact about the ocean, in detail.", "expect_any": []},
            {"t": 23.0, "kind": "interrupt", "text": "Okay, thanks, that's enough.", "expect_any": []},
        ],
    },
    "desk_qa": {
        "duration_s": 50.0,
        "video": "desk_scene_slow",
        "questions": [
            {"t": 2.5, "text": "Hi! Can you see me?", "expect_any": []},
            {"t": 10.0, "text": "What object did I just put on the desk?", "expect_any": ["mug", "cup"]},
            {"t": 17.0, "text": "What does the sign I'm holding say?", "expect_any": ["open", "24", "twenty"]},
            {"t": 25.0, "text": "Am I still holding the sign?",
             "expect_any": ["no", "not", "put", "don't", "no longer", "empty"]},
            {"t": 32.5, "text": "What color is the book on the desk?", "expect_any": ["blue"]},
            {"t": 45.0, "text": "How many fingers am I holding up?", "expect_any": ["three", "3"]},
        ],
    },
}


def trim_voiced(audio: np.ndarray, sr: int, thresh_db: float = -40.0, win_ms: int = 10) -> tuple[int, int]:
    win = int(sr * win_ms / 1000)
    n = len(audio) // win
    rms = np.sqrt(np.mean(audio[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    voiced = np.where(20 * np.log10(rms) > thresh_db)[0]
    if voiced.size == 0:
        return 0, len(audio)
    return int(voiced[0] * win), int(min(len(audio), (voiced[-1] + 1) * win))


def resample_24k_to_16k(x: np.ndarray) -> np.ndarray:
    n_out = int(len(x) * SR / 24000)
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--only", nargs="*", help="generate only these scenario names")
    args = parser.parse_args()
    setup_logging("scenarios")

    from kokoro import KPipeline

    pipe = KPipeline(lang_code="a", device=args.device, repo_id="hexgrad/Kokoro-82M")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    for name, parts in SCENARIOS.items():
        if args.only and name not in args.only:
            continue
        chunks, labels, cursor = [], [], 0
        for kind, value in parts:
            if kind == "silence":
                seg = np.zeros(int(SR * int(value) / 1000), dtype=np.float32)
            else:
                audio24 = np.concatenate([a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a)
                                          for _g, _p, a in pipe(str(value), voice=args.voice)])
                seg = resample_24k_to_16k(audio24)
                s, e = trim_voiced(seg, SR)
                seg = seg[s:e]
                labels.append({"text": value, "start_s": round(cursor / SR, 3),
                               "end_s": round((cursor + len(seg)) / SR, 3)})
            chunks.append(seg)
            cursor += len(seg)
        audio = np.concatenate(chunks)
        if name in NOISE_DB:
            noise = rng.standard_normal(len(audio)).astype(np.float32) * (10 ** (NOISE_DB[name] / 20))
            audio = np.clip(audio + noise, -1, 1)
        sf.write(OUT_DIR / f"{name}.wav", audio, SR, subtype="PCM_16")
        meta = {"name": name, "sample_rate": SR, "duration_s": round(len(audio) / SR, 3),
                "noise_dbfs": NOISE_DB.get(name), "speech_segments": labels,
                "expected_turns": sum(1 for k, v in parts if k == "speech")
                - (1 if name == "mid_sentence_pause" else 0)}
        (OUT_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("Wrote %s (%.2fs, %d speech segments)", name, meta["duration_s"], len(labels))

    for name, spec in TIMED_SCENARIOS.items():
        if args.only and name not in args.only:
            continue
        audio = np.zeros(int(spec["duration_s"] * SR), dtype=np.float32)
        labels = []
        rng = np.random.default_rng(5)
        for q in spec["questions"]:
            kind = q.get("kind", "question")
            if kind == "noise":
                n = int(q["dur_ms"] * SR / 1000)
                seg = (rng.standard_normal(n) * 10 ** (q["db"] / 20)).astype(np.float32)
            else:
                audio24 = np.concatenate([a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a)
                                          for _g, _p, a in pipe(q["text"], voice=args.voice)])
                seg = resample_24k_to_16k(audio24)
                s, e = trim_voiced(seg, SR)
                seg = seg[s:e]
                if "trim_ms" in q:  # short blip, 5 ms fade-out to avoid a click
                    seg = seg[:int(q["trim_ms"] * SR / 1000)].copy()
                    fade = min(len(seg), 80)
                    seg[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
            start = int(q["t"] * SR)
            audio[start:start + len(seg)] = seg
            labels.append({"kind": kind, "text": q.get("text", f"<noise {q.get('dur_ms')} ms>"), "start_s": q["t"],
                           "end_s": round(q["t"] + len(seg) / SR, 3), "expect_any": q["expect_any"]})
        sf.write(OUT_DIR / f"{name}.wav", audio, SR, subtype="PCM_16")
        meta = {"name": name, "sample_rate": SR, "duration_s": spec["duration_s"], "video": spec["video"],
                "speech_segments": labels,
                "expected_turns": sum(1 for x in labels if x["kind"] in ("question", "interrupt"))}
        (OUT_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("Wrote timed scenario %s (%d questions)", name, len(labels))


if __name__ == "__main__":
    main()
