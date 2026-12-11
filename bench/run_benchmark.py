"""Phase 3 benchmark: TTFAB across many runs + visual-verbal accuracy, against a running server.

For each run it replays an audio scenario (optionally with its paired video) through the real WebSocket
protocol and collects, per committed turn:
  * TTFAB (client)  first reply-audio byte received - send time of the user's last voiced audio frame
  * TTFAB (server)  first reply-audio frame handed to transport - arrival of the last voiced frame
  * per-stage breakdown (generation start, LLM first token, first phrase, TTS first audio, VAD commit)
  * answer text, and keyword accuracy for scenarios with expected answers

    .venv\\Scripts\\python.exe -m bench.run_benchmark --runs 3
    .venv\\Scripts\\python.exe -m bench.run_benchmark --scenarios single_question three_turns --runs 5
Writes reports/phase3/benchmark.json and reports/phase3/benchmark.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import statistics
import sys
import time
from pathlib import Path

from agent.core.logging_setup import setup_logging
from bench import replay

logger = logging.getLogger("bench.benchmark")
ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = ROOT / "bench" / "scenarios" / "audio"
VIDEO_DIR = ROOT / "bench" / "scenarios" / "video"
OUT_DIR = ROOT / "reports" / "phase3"

DEFAULT_SCENARIOS = ["desk_qa", "single_question", "three_turns", "mid_sentence_pause"]
DEFAULT_VIDEO = "desk_scene"


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 1)


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {"n": len(values), "p50": pct(values, 0.5), "p90": pct(values, 0.9), "p99": pct(values, 0.99),
            "mean": round(statistics.fmean(values), 1), "min": round(min(values), 1), "max": round(max(values), 1),
            "under_500ms": f"{100 * sum(v < 500 for v in values) / len(values):.0f}%"}


def _has_keyword(answer: str, keywords: list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(k.lower())}\b", answer.lower()) for k in keywords)


def score_answers(result: dict, labels: dict) -> list[dict]:
    """Match each scripted question to the committed turn whose speech ended during that question
    (by audio timeline), then check the answer for any expected keyword (word-boundary match)."""
    out = []
    for q in labels.get("speech_segments", []):
        if q.get("kind", "question") not in ("question", "interrupt"):
            continue
        expect = q.get("expect_any") or []
        turn = next((t for t in result["turns"]
                     if q["start_s"] <= t.get("voiced_end_s", -1) <= q["end_s"] + 1.0), None)
        answer = (turn or {}).get("answer") or ""
        out.append({"question": q["text"], "expect_any": expect, "answer": answer,
                    "correct": _has_keyword(answer, expect) if expect else None,
                    "visual_sources": (turn or {}).get("visual_sources"),
                    "ttfab_client_ms": (turn or {}).get("ttfab_client_ms")})
    return out


def score_barge_ins(result: dict, labels: dict) -> list[dict]:
    """Match each labelled interruption / false-alarm probe to the playback pause it caused (if any)."""
    out = []
    for q in labels.get("speech_segments", []):
        kind = q.get("kind", "question")
        if kind not in ("interrupt", "blip", "noise"):
            continue
        pause = next((b for b in result.get("barge_ins", [])
                      if q["start_s"] - 0.1 <= b["onset_s"] <= q["start_s"] + 0.6), None)
        row = {"kind": kind, "text": q["text"], "start_s": q["start_s"], "paused": pause is not None,
               "outcome": pause["outcome"] if pause else None,
               "pause_ms": pause["pause_ms"] if pause else None,
               "cancel_ms": pause["cancel_ms"] if pause else None,
               "heard_ms": pause["heard_ms"] if pause else None}
        if kind == "interrupt":
            row["ok"] = bool(pause) and pause["outcome"] == "cancelled"
        else:  # false-alarm probe: ok if playback was never cancelled
            row["ok"] = not pause or pause["outcome"] != "cancelled"
        out.append(row)
    return out


async def one_run(scenario: str, video: str | None, url: str) -> dict:
    wav = AUDIO_DIR / f"{scenario}.wav"
    labels = json.loads(wav.with_suffix(".json").read_text())
    video = labels.get("video", video)
    args = argparse.Namespace(wav=str(wav), url=url, drop_at=None, reconnect_after=0.5, tail_s=5.0,
                              video_dir=str(VIDEO_DIR / video) if video else None, out=None)
    result = await replay.run(args)
    result["scenario"] = scenario
    result["video"] = video
    result["barge_in_scores"] = score_barge_ins(result, labels)
    result["answers"] = score_answers(result, labels) if any(q.get("expect_any") for q in
                                                             labels.get("speech_segments", [])) else []
    return result


def write_markdown(report: dict, path: Path) -> None:
    def row(name: str, s: dict) -> str:
        return (f"| {name} | {s.get('n', 0)} | {s.get('p50')} | {s.get('p90')} | {s.get('p99')} | {s.get('mean')} | "
                f"{s.get('min')} | {s.get('max')} | {s.get('under_500ms', '-')} |")

    lines = ["# Phase 3 benchmark", "", f"Generated {report['generated']} · runs per scenario: {report['runs']} · "
             f"scenarios: {', '.join(report['scenarios'])}", "",
             "## Time to first audio byte (ms, from the user's last voiced audio frame)", "",
             "| Metric | n | p50 | p90 | p99 | mean | min | max | < 500 ms |", "|---|---|---|---|---|---|---|---|---|",
             row("TTFAB client (received)", report["ttfab_client"]),
             row("TTFAB server (sent)", report["ttfab_server"]),
             row("First *audible* sample (client)", report["ttfa_audible"]), "",
             "## Stage breakdown (median ms after the user's last voiced frame)", "",
             "| Stage | p50 | p90 |", "|---|---|---|"]
    for k, s in report["breakdown"].items():
        lines.append(f"| {k} | {s.get('p50')} | {s.get('p90')} |")
    lines += ["", "## Visual-verbal accuracy", "",
              f"Correct: **{report['accuracy']['correct']}/{report['accuracy']['scored']}** "
              f"({report['accuracy']['pct']})", "", "| Question | Expected (any) | Answer | OK |", "|---|---|---|---|"]
    for a in report["answers"]:
        if a["expect_any"]:
            lines.append(f"| {a['question']} | {', '.join(a['expect_any'])} | {a['answer']} | "
                         f"{'✅' if a['correct'] else '❌'} |")
    bi = report.get("barge_in")
    if bi and bi["interrupts"]:
        lines += ["", "## Barge-in (ms from the labelled start of the interrupting sound, incl. mic frame capture)", "",
                  "| Metric | n | p50 | p90 | p99 | mean | min | max | < 150 ms |", "|---|---|---|---|---|---|---|---|---|"]
        for name, key in (("Playback paused (client received)", "pause_ms"),
                          ("Reply cancelled + flushed (client received)", "cancel_ms")):
            st = bi[key]
            lines.append(f"| {name} | {st.get('n', 0)} | {st.get('p50')} | {st.get('p90')} | {st.get('p99')} | "
                         f"{st.get('mean')} | {st.get('min')} | {st.get('max')} | {st.get('under_150ms', '-')} |")
        lines += ["", f"Interruptions that stopped the reply: **{bi['interrupts_ok']}/{bi['interrupts']}** · "
                      f"false-alarm probes (60 ms blip, 400 ms noise) that did NOT cancel: "
                      f"**{bi['probes_ok']}/{bi['probes']}** ({bi['probes_paused']} briefly paused then resumed)", ""]
    lines += ["", f"Speculative generations cancelled: {report['cancelled']}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


async def main_async(args: argparse.Namespace) -> dict:
    runs = []
    for r in range(args.runs):
        for sc in args.scenarios:
            logger.info("=== run %d/%d: %s ===", r + 1, args.runs, sc)
            try:
                res = await one_run(sc, args.video, args.url)
            except Exception:  # noqa: BLE001
                logger.exception("run failed: %s", sc)
                continue
            runs.append(res)
            for t in res["turns"]:
                logger.info("  turn %s: ttfab client=%s server=%s | %r -> %r", t["utterance_id"],
                            t.get("ttfab_client_ms"), t.get("ttfab_server_ms"), t.get("transcript"), t.get("answer"))
            await asyncio.sleep(args.pause_s)
    turns = [t for r in runs for t in r["turns"]]
    client = [t["ttfab_client_ms"] for t in turns if t.get("ttfab_client_ms") is not None]
    audible = [t["ttfa_audible_ms"] for t in turns if t.get("ttfa_audible_ms") is not None]
    server = [t["ttfab_server_ms"] for t in turns if t.get("ttfab_server_ms") not in (None, -1.0)]
    breakdown = {}
    for k in ("commit_ms", "spec_start_ms", "llm_first_token_ms", "first_phrase_ms", "tts_first_audio_ms"):
        vals = [t["breakdown_ms"][k] for t in turns if t.get("breakdown_ms") and t["breakdown_ms"].get(k) is not None]
        breakdown[k] = summarize(vals)
    answers = [a for r in runs for a in r.get("answers", [])]
    scored = [a for a in answers if a["correct"] is not None]
    bis = [b for r in runs for b in r.get("barge_in_scores", [])]
    inter = [b for b in bis if b["kind"] == "interrupt"]
    probes = [b for b in bis if b["kind"] != "interrupt"]

    def summ150(vals):
        st = summarize(vals)
        if vals:
            st["under_150ms"] = f"{100 * sum(v < 150 for v in vals) / len(vals):.0f}%"
        return st

    barge_in = {"interrupts": len(inter), "interrupts_ok": sum(b["ok"] for b in inter),
                "probes": len(probes), "probes_ok": sum(b["ok"] for b in probes),
                "probes_paused": sum(b["paused"] for b in probes),
                "pause_ms": summ150([b["pause_ms"] for b in inter if b["pause_ms"] is not None]),
                "cancel_ms": summ150([b["cancel_ms"] for b in inter if b["cancel_ms"] is not None]),
                "rows": bis}
    report = {
        "barge_in": barge_in,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": args.runs, "scenarios": args.scenarios,
        "turns": len(turns), "turns_without_audio": sum(1 for t in turns if t.get("ttfab_client_ms") is None),
        "ttfab_client": summarize(client), "ttfab_server": summarize(server), "ttfa_audible": summarize(audible), "breakdown": breakdown,
        "accuracy": {"scored": len(scored), "correct": sum(a["correct"] for a in scored),
                     "pct": f"{100 * sum(a['correct'] for a in scored) / len(scored):.0f}%" if scored else "n/a"},
        "answers": answers,
        "cancelled": sum(len(r.get("cancelled_generations", [])) for r in runs),
        "raw_runs": runs,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", nargs="*", default=DEFAULT_SCENARIOS)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--video", default=DEFAULT_VIDEO, help="video paired with scenarios that don't name one")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--pause-s", type=float, default=2.0, help="pause between runs (rate limits)")
    parser.add_argument("--tag", default="benchmark")
    parser.add_argument("--out-dir", default=str(OUT_DIR), help="report directory (default reports/phase3)")
    args = parser.parse_args()
    setup_logging("benchmark")
    report = asyncio.run(main_async(args))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, out_dir / f"{args.tag}.md")
    logger.info("Wrote %s", out_dir / f"{args.tag}.md")
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    print((out_dir / f"{args.tag}.md").read_text(encoding="utf-8"))  # intentional CLI output


if __name__ == "__main__":
    main()
