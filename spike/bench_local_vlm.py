"""Spike: time-to-first-token / throughput / VRAM of small local VLMs on this GPU.

TTFT is measured as wall time of generate(max_new_tokens=1) (= preprocess + vision encode + prefill + 1 token).
Also reports the cost split: image preprocessing on CPU vs model forward.

Run:
    .venv\\Scripts\\python.exe -m spike.bench_local_vlm --runs 10
    .venv\\Scripts\\python.exe -m spike.bench_local_vlm --models HuggingFaceTB/SmolVLM-500M-Instruct
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import logging
import time
from pathlib import Path

import torch
from PIL import Image

from agent.core.logging_setup import setup_logging
from spike.bench_models import EXPECTED_KEYWORDS, VLM_PROMPT, make_test_image, summarize

logger = logging.getLogger("spike.local_vlm")
ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODELS = [
    "HuggingFaceTB/SmolVLM-256M-Instruct",
    "HuggingFaceTB/SmolVLM-500M-Instruct",
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
]


def bench_model(model_id: str, image: Image.Image, runs: int, max_new_tokens: int) -> dict:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    logger.info("Loading %s (fp16, cuda)", model_id)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    # Single 512px tile instead of image splitting: far fewer visual tokens -> faster prefill.
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "do_image_splitting"):
        processor.image_processor.do_image_splitting = False
        logger.info("Disabled image splitting for %s", model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float16).to("cuda").eval()
    logger.info("Loaded in %.1f s, weights VRAM %.0f MB", time.perf_counter() - t0,
                torch.cuda.memory_allocated() / 2**20)

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_PROMPT}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)

    def preprocess():
        return processor(text=prompt, images=[image], return_tensors="pt").to("cuda", torch.float16)

    inputs = preprocess()
    n_input_tokens = int(inputs["input_ids"].shape[1])
    logger.info("Prompt length incl. image tokens: %d", n_input_tokens)

    pre_ms, ttft_ms, full_ms, answers = [], [], [], []

    @torch.inference_mode()
    def run_once(record: bool) -> None:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        inp = preprocess()
        t1 = time.perf_counter()
        model.generate(**inp, max_new_tokens=1, do_sample=False)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        text = processor.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        if record:
            pre_ms.append((t1 - t0) * 1000)
            ttft_ms.append((t2 - t0) * 1000)
            full_ms.append((t3 - t2) * 1000)
            answers.append(text)
        logger.info("[%s] %s preprocess=%.1fms ttft=%.1fms full=%.1fms answer=%r",
                    model_id.split("/")[-1], "run" if record else "warm-up",
                    (t1 - t0) * 1000, (t2 - t0) * 1000, (t3 - t2) * 1000, text)

    for _ in range(2):
        run_once(record=False)
    for _ in range(runs):
        run_once(record=True)

    acc = sum(all(k in a.lower() for k in EXPECTED_KEYWORDS) for a in answers) / max(1, len(answers))
    result = {
        "model": model_id,
        "input_tokens": n_input_tokens,
        "preprocess": summarize(pre_ms),
        "ttft": summarize(ttft_ms),
        "full_generation": summarize(full_ms),
        "accuracy": round(acc, 2),
        "sample_answer": answers[-1] if answers else "",
        "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--max-new-tokens", type=int, default=30)
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    setup_logging("spike_local_vlm", args.log_level)
    if not torch.cuda.is_available():
        logger.error("CUDA not available; this spike needs the GPU")
        raise SystemExit(1)
    image = Image.open(io.BytesIO(make_test_image())).convert("RGB")

    results = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpu": torch.cuda.get_device_name(0), "models": []}
    for model_id in args.models:
        try:
            results["models"].append(bench_model(model_id, image, args.runs, args.max_new_tokens))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Benchmark failed for %s", model_id)
            results["models"].append({"model": model_id, "error": str(exc)})

    out = ROOT / "reports" / "spike_local_vlm.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Results written to %s", out)
    for r in results["models"]:  # intentional CLI output: summary table
        if "error" in r:
            print(f"{r['model']}: ERROR {r['error'][:150]}")
        else:
            print(f"{r['model']}: tokens={r['input_tokens']} pre_p50={r['preprocess']['p50_ms']} "
                  f"TTFT p50={r['ttft']['p50_ms']} p90={r['ttft']['p90_ms']} full30={r['full_generation']['p50_ms']} "
                  f"acc={r['accuracy']} vram={r['vram_peak_mb']}MB | {r['sample_answer']}")


if __name__ == "__main__":
    main()
