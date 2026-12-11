"""Phase 2 evaluation: compute saving vs visual-information retention of the two-stage frame filter.

Runs the production FrameFilter offline over a labelled frame sequence and reports:
  * change recall       - fraction of 'new' events that produced a keyframe within --tolerance-s
  * false keyframes     - keyframes not explained by a 'new' event (excl. first frame)
  * nuisance rejection  - 'revisit' / 'illumination' events that correctly produced no keyframe
  * capture latency     - time from event to its keyframe
  * compute / tokens    - VLM calls and image tokens vs baselines (every frame, fixed 1 fps)
Also: ablation without stage B, a threshold sweep, and (--describe) Gemini description of each keyframe
with keyword checks (information actually retained in text form).

    .venv\\Scripts\\python.exe -m bench.eval_vision
    .venv\\Scripts\\python.exe -m bench.eval_vision --describe
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from agent.core.config import Settings
from agent.core.logging_setup import setup_logging
from agent.vision.frame_filter import FrameFilter

logger = logging.getLogger("bench.eval_vision")
ROOT = Path(__file__).resolve().parents[1]
IMAGE_TOKENS = 258          # Gemini: tokens per image <= 384 px per side (documented flat rate; assumption)
DESCRIPTION_TOKENS = 70     # typical ~45-word description in our prompt


def load_frames(scenario_dir: Path) -> tuple[list[bytes], dict]:
    labels = json.loads((scenario_dir / "labels.json").read_text())
    frames = [p.read_bytes() for p in sorted(scenario_dir.glob("frame_*.jpg"))]
    return frames, labels


def run_filter(frames: list[bytes], fps: int, change_t: float, nov_t: float, stable_t: float,
               max_unstable_s: float, mem: int) -> dict:
    flt = FrameFilter(change_t, nov_t, stable_t, max_unstable_s, mem)
    keyframes, stage_a, ms = [], 0, []
    for i, jpeg in enumerate(frames):
        d = flt.process(jpeg, t_s=i / fps)  # simulated clock: deterministic offline
        ms.append(d.filter_ms)
        stage_a += d.passed_a
        if d.keyframe:
            keyframes.append({"frame": i, "t": round(i / fps, 2), "reason": d.reason, "change": d.change,
                              "novelty": d.novelty})
    return {"keyframes": keyframes, "stage_a": stage_a, "avg_ms": sum(ms) / len(ms), "max_ms": max(ms)}


def _run(frames, fps, s: Settings, **override) -> dict:
    p = {"change_t": s.vision_change_threshold, "nov_t": s.vision_novelty_threshold,
         "stable_t": s.vision_stable_threshold, "max_unstable_s": s.vision_max_unstable_s,
         "mem": s.vision_keyframe_buffer}
    p.update(override)
    return run_filter(frames, fps, **p)


def score(result: dict, labels: dict, tolerance_s: float) -> dict:
    kfs = [k for k in result["keyframes"] if k["reason"] != "first"]
    explained: set[int] = set()
    per_event = []
    for ev in labels["events"]:
        hits = [k for k in kfs if ev["t"] <= k["t"] <= ev["t"] + tolerance_s]
        if ev["kind"] == "new":
            if hits:
                explained.add(id(hits[0]))
            per_event.append({"t": ev["t"], "kind": ev["kind"], "ok": bool(hits),
                              "latency_s": round(hits[0]["t"] - ev["t"], 2) if hits else None})
        else:
            per_event.append({"t": ev["t"], "kind": ev["kind"], "ok": not hits, "latency_s": None})
    new_events = [e for e in per_event if e["kind"] == "new"]
    nuisance = [e for e in per_event if e["kind"] != "new"]
    false_kf = [k for k in kfs if id(k) not in explained]
    lat = [e["latency_s"] for e in new_events if e["latency_s"] is not None]
    return {
        "change_recall": round(sum(e["ok"] for e in new_events) / len(new_events), 3),
        "nuisance_rejected": f"{sum(e['ok'] for e in nuisance)}/{len(nuisance)}",
        "false_keyframes": len(false_kf),
        "keyframes_total": len(result["keyframes"]),
        "mean_capture_latency_s": round(sum(lat) / len(lat), 3) if lat else None,
        "per_event": per_event,
    }


def compute_table(n_frames: int, fps: int, duration_s: float, keyframes: int, stage_a: int) -> dict:
    one_fps = int(duration_s)
    return {
        "frames_decoded": n_frames,
        "frames_to_stage_b": stage_a,
        "vlm_calls": {"every_frame": n_frames, "fixed_1fps": one_fps, "ours": keyframes},
        "image_tokens": {"every_frame": n_frames * IMAGE_TOKENS, "fixed_1fps": one_fps * IMAGE_TOKENS,
                         "ours": keyframes * IMAGE_TOKENS},
        "reduction_vs_every_frame": f"{100 * (1 - keyframes / n_frames):.1f}%",
        "reduction_vs_1fps": f"{100 * (1 - keyframes / one_fps):.1f}%",
        "worst_case_capture_latency_s": {"fixed_1fps": 1.0, "ours": round(1 / fps, 2)},
        "per_turn_prompt_tokens": {"latest_image_plus_2_keyframes": 3 * IMAGE_TOKENS,
                                   "ours_3_text_descriptions": 3 * DESCRIPTION_TOKENS},
    }


async def describe_keyframes(frames: list[bytes], result: dict, labels: dict, settings: Settings) -> list[dict]:
    from agent.vision.describer import GeminiVision, RateLimited

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        logger.warning("GEMINI_API_KEY not set; skipping --describe")
        return []
    gem = GeminiVision(key, settings)
    out = []
    for kf in result["keyframes"]:
        # ground-truth state at this time = all 'new' events up to t that are still active (keywords of latest)
        active = [e for e in labels["events"] if e["kind"] == "new" and e["t"] <= kf["t"]]
        expected = active[-1]["keywords"] if active else []
        for attempt in range(4):
            await gem.limiter.acquire()
            try:
                text, ms = await gem.describe(frames[kf["frame"]])
                break
            except (RateLimited, asyncio.TimeoutError):
                logger.warning("describe failed transiently, retrying (attempt %d)", attempt + 1)
        else:
            text, ms = "", 0.0
        hit = (not expected) or any(k.lower() in text.lower() for k in expected)
        logger.info("keyframe t=%.2fs (%.0f ms) expected=%s hit=%s: %s", kf["t"], ms, expected, hit, text)
        out.append({"t": kf["t"], "expected_any": expected, "hit": hit, "latency_ms": round(ms), "text": text})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default=str(ROOT / "bench" / "scenarios" / "video" / "desk_scene"))
    parser.add_argument("--tolerance-s", type=float, default=0.5)
    parser.add_argument("--describe", action="store_true", help="describe keyframes with Gemini (rate-limited)")
    parser.add_argument("--out", default=str(ROOT / "reports" / "phase2" / "vision_eval.json"))
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    setup_logging("eval_vision")
    s = Settings.from_env()

    frames, labels = load_frames(Path(args.scenario))
    fps = labels["fps"]
    logger.info("Loaded %d frames (%s)", len(frames), labels["name"])

    main_run = _run(frames, fps, s)
    report = {
        "scenario": labels["name"],
        "thresholds": {"change": s.vision_change_threshold, "novelty": s.vision_novelty_threshold,
                       "stable": s.vision_stable_threshold, "max_unstable_s": s.vision_max_unstable_s},
        "filter_cost_ms": {"avg": round(main_run["avg_ms"], 2), "max": round(main_run["max_ms"], 2)},
        "keyframes": main_run["keyframes"],
        "score": score(main_run, labels, args.tolerance_s),
        "compute": compute_table(len(frames), fps, labels["duration_s"], len(main_run["keyframes"]),
                                 main_run["stage_a"]),
    }
    # Ablations: without stage B (novelty 0 -> every stage-A pass is a keyframe), without stability wait
    abl = _run(frames, fps, s, nov_t=0.0)
    report["ablation_stage_a_only"] = {"score": score(abl, labels, args.tolerance_s),
                                       "keyframes": len(abl["keyframes"])}
    abl2 = _run(frames, fps, s, max_unstable_s=0.0)
    report["ablation_no_stability_wait"] = {"score": score(abl2, labels, args.tolerance_s),
                                            "keyframes": len(abl2["keyframes"])}
    # Threshold sweep (change x novelty)
    sweep = []
    for change in (4.0, 8.0, 12.0, 20.0, 30.0):
        for nov in (6.0, 10.0, 15.0, 25.0, 35.0):
            r = _run(frames, fps, s, change_t=change, nov_t=nov)
            sc = score(r, labels, args.tolerance_s)
            sweep.append({"change": change, "novelty": nov, "keyframes": len(r["keyframes"]),
                          "recall": sc["change_recall"], "false": sc["false_keyframes"],
                          "nuisance_rejected": sc["nuisance_rejected"]})
    report["sweep"] = sweep

    if args.describe:
        report["descriptions"] = asyncio.run(describe_keyframes(frames, main_run, labels, s))
        if report["descriptions"]:
            hits = sum(d["hit"] for d in report["descriptions"])
            report["description_keyword_retention"] = f"{hits}/{len(report['descriptions'])}"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Report written to %s", out)
    sc = report["score"]
    print(f"keyframes={sc['keyframes_total']} recall={sc['change_recall']} false={sc['false_keyframes']} "
          f"nuisance_rejected={sc['nuisance_rejected']} capture_latency={sc['mean_capture_latency_s']}s "
          f"filter={report['filter_cost_ms']}ms")
    for name in ("ablation_stage_a_only", "ablation_no_stability_wait"):
        a = report[name]
        print(f"{name}: keyframes={a['keyframes']} recall={a['score']['change_recall']} "
              f"false={a['score']['false_keyframes']} nuisance_rejected={a['score']['nuisance_rejected']}")
    for k in report["keyframes"]:
        print("  keyframe", k)
    print("compute:", json.dumps(report["compute"]["vlm_calls"]), report["compute"]["reduction_vs_every_frame"],
          "vs every frame")
    for row in sweep:
        print("sweep", row)
    if "description_keyword_retention" in report:
        print("description keyword retention:", report["description_keyword_retention"])


if __name__ == "__main__":
    main()
