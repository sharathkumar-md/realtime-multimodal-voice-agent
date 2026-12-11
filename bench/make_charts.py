"""Report figures from benchmark JSON (static PNGs for REPORT.md; every figure also gets a Markdown table).

    .venv\\Scripts\\python.exe -m bench.make_charts --benchmark reports/phase3/benchmark_final.json \\
        --bargein reports/phase4/phase4_bargein.json

Writes reports/figures/{ttfab_stages,ttfab_turns,bargein}.png and reports/figures/tables.md.
Palette: validated categorical order (blue, orange, aqua, yellow), light surface; target lines are neutral gray.
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from agent.core.logging_setup import setup_logging  # noqa: E402

logger = logging.getLogger("bench.charts")
ROOT = Path(__file__).resolve().parents[1]

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots 1-4 (light)
SURFACE, TEXT, TEXT_2, GRID, TARGET = "#ffffff", "#191919", "#666666", "#e6e6e6", "#8c8c8c"


def _style(ax, xlabel: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)


def _target(ax, x: float, label: str, ymax: float) -> None:
    ax.axvline(x, color=TARGET, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
    ax.text(x + 4, ymax, label, color=TEXT_2, fontsize=8.5, va="top")


def _turns(report: dict, model_prefix: str | None) -> list[dict]:
    turns = [t for r in report["raw_runs"] for t in r["turns"] if t.get("breakdown_ms")]
    if model_prefix:
        turns = [t for t in turns if (t.get("llm_model") or "").startswith(model_prefix)]
    return turns


def stages_chart(report: dict, out: Path, model_prefix: str | None) -> list[str]:
    """Where the time goes: median cumulative time of each pipeline mark after the user's last voiced frame."""
    turns = _turns(report, model_prefix)
    if not turns:
        logger.warning("no turns for stage chart (model filter %r)", model_prefix)
        return []

    def med(key_fn):
        vals = [v for v in (key_fn(t) for t in turns) if v is not None]
        return statistics.median(vals) if vals else None

    marks = [
        ("Turn detection + ASR\n(answer starts)", med(lambda t: t["breakdown_ms"]["spec_start_ms"])),
        ("LLM first token\n+ first phrase", med(lambda t: t["breakdown_ms"]["first_phrase_ms"])),
        ("TTS first audio\n(sent)", med(lambda t: t["breakdown_ms"]["tts_first_audio_ms"])),
        ("Received + first\naudible sample", med(lambda t: t.get("ttfa_audible_ms"))),
    ]
    marks = [(n, v) for n, v in marks if v is not None]
    commit = med(lambda t: t["breakdown_ms"]["commit_ms"])
    fig, ax = plt.subplots(figsize=(9, 2.6), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    left = 0.0
    rows = []
    for i, (name, cum) in enumerate(marks):
        width = max(0.0, cum - left)
        ax.barh(0, width, left=left, height=0.42, color=SERIES[i], edgecolor=SURFACE, linewidth=2)
        ax.text(left + width / 2, 0.33, f"{width:.0f} ms", ha="center", va="bottom", fontsize=9, color=TEXT,
                zorder=5, bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})
        ax.text(left + width / 2, -0.33, name, ha="center", va="top", fontsize=8, color=TEXT_2, zorder=5,
                bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})
        rows.append(f"| {name.replace(chr(10), ' ')} | {width:.0f} | {cum:.0f} |")
        left = cum
    if commit:
        ax.plot([commit, commit], [-0.24, 0.24], color=TEXT, linewidth=1.5)
        ax.text(commit, 0.27, f"turn committed\n{commit:.0f} ms", ha="center", va="bottom", fontsize=7.5,
                color=TEXT_2)
    _target(ax, 500, "500 ms target", 0.95)
    ax.set_xlim(0, max(560, left + 40))
    ax.set_ylim(-0.95, 1.0)
    ax.set_yticks([])
    _style(ax, "ms after the user's last voiced audio frame (median over turns)")
    scope = f"{len(turns)} turns" + (f" answered by {model_prefix}" if model_prefix else "")
    ax.set_title(f"Where the time to first audio goes ({scope})", loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    logger.info("wrote %s", out)
    return ["| Stage | median duration (ms) | cumulative (ms) |", "|---|---|---|", *rows]


def turns_chart(report: dict, out: Path) -> list[str]:
    """Every turn's TTFAB, split by the model that answered (free-tier quota decides which one)."""
    turns = _turns(report, None)
    groups: dict[str, list[float]] = {}
    for t in turns:
        if t.get("ttfab_client_ms") is not None:
            groups.setdefault(t.get("llm_model") or "?", []).append(t["ttfab_client_ms"])
    if not groups:
        return []
    names = sorted(groups, key=lambda m: (not m.startswith("qwen"), m))
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.7 * len(names)), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    rows = []
    xmax = max(max(v) for v in groups.values())
    for i, name in enumerate(names):
        vals = groups[name]
        y = len(names) - 1 - i
        ax.scatter(vals, y + rng.uniform(-0.15, 0.15, len(vals)), s=36, color=SERIES[i], edgecolors=SURFACE,
                   linewidths=1.5, zorder=3)
        p50 = statistics.median(vals)
        ax.plot([p50, p50], [y - 0.28, y + 0.28], color=TEXT, linewidth=1.8, zorder=4)
        under = sum(v < 500 for v in vals)
        ax.text(xmax + 30, y, f"n={len(vals)}  p50 {p50:.0f} ms  <500: {under}/{len(vals)}", va="center",
                fontsize=8.5, color=TEXT)
        s = sorted(vals)
        p90 = s[int(round(0.9 * (len(s) - 1)))]
        rows.append(f"| {name} | {len(vals)} | {p50:.0f} | {p90:.0f} | {min(vals):.0f} | {max(vals):.0f} | "
                    f"{under}/{len(vals)} |")
    _target(ax, 500, "500 ms", len(names) - 0.45)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(list(reversed(names)), fontsize=9, color=TEXT)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(0, xmax + 330)
    _style(ax, "TTFAB, client-measured (ms) · black tick = median")
    ax.set_title("Time to first audio byte, every turn, by answering model", loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    logger.info("wrote %s", out)
    return ["| Answering model | n | p50 | p90 | min | max | < 500 ms |", "|---|---|---|---|---|---|---|", *rows]


def bargein_chart(report: dict, out: Path) -> list[str]:
    rows_data = [b for b in report["barge_in"]["rows"] if b["kind"] == "interrupt"]
    pause = [b["pause_ms"] for b in rows_data if b["pause_ms"] is not None]
    cancel = [b["cancel_ms"] for b in rows_data if b["cancel_ms"] is not None]
    if not pause:
        return []
    rng = np.random.default_rng(4)
    fig, ax = plt.subplots(figsize=(9, 2.4), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    series = [("Reply audio paused", pause, SERIES[0]), ("Reply cancelled + flushed", cancel, SERIES[1])]
    rows = []
    for i, (name, vals, color) in enumerate(series):
        y = 1 - i
        ax.scatter(vals, y + rng.uniform(-0.12, 0.12, len(vals)), s=36, color=color, edgecolors=SURFACE,
                   linewidths=1.5, zorder=3)
        p50 = statistics.median(vals)
        ax.plot([p50, p50], [y - 0.25, y + 0.25], color=TEXT, linewidth=1.8, zorder=4)
        ax.text(168, y, f"n={len(vals)}  p50 {p50:.0f} ms  max {max(vals):.0f} ms", va="center", fontsize=8.5,
                color=TEXT)
        rows.append(f"| {name} | {len(vals)} | {p50:.0f} | {max(vals):.0f} | {sum(v < 150 for v in vals)}/{len(vals)} |")
    _target(ax, 150, "150 ms target", 1.55)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([s[0] for s in series], fontsize=9, color=TEXT)
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlim(0, 300)
    _style(ax, "ms from the start of the interrupting speech (incl. mic frame capture) · black tick = median")
    ax.set_title("Barge-in latency", loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    logger.info("wrote %s", out)
    bi = report["barge_in"]
    return ["| Event | n | p50 (ms) | max (ms) | < 150 ms |", "|---|---|---|---|---|", *rows, "",
            f"False-alarm probes that cancelled the reply: {bi['probes'] - bi['probes_ok']}/{bi['probes']} "
            f"({bi['probes_paused']} paused briefly, then resumed)."]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--bargein", required=True)
    parser.add_argument("--stage-model", default="qwen", help="model prefix for the stage chart ('' = all)")
    parser.add_argument("--out-dir", default=str(ROOT / "reports" / "figures"))
    args = parser.parse_args()
    setup_logging("charts")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bench = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    barge = json.loads(Path(args.bargein).read_text(encoding="utf-8"))
    tables = ["# Figure data", "", f"Source: `{args.benchmark}`, `{args.bargein}`", "",
              "## Where the time goes", "", *stages_chart(bench, out / "ttfab_stages.png", args.stage_model or None),
              "", "## TTFAB per turn", "", *turns_chart(bench, out / "ttfab_turns.png"),
              "", "## Barge-in", "", *bargein_chart(barge, out / "bargein.png"), ""]
    (out / "tables.md").write_text("\n".join(tables), encoding="utf-8")
    logger.info("wrote %s", out / "tables.md")


if __name__ == "__main__":
    main()
