"""TTFT and tokens/s benchmark for one LoRA rank (skeleton).

For each config file given:
  1. load the base model (NF4, dev profile) and seed everything,
  2. attach a LoRA of the config's rank (or load a trained adapter, --adapter),
  3. measure
       * TTFT   = time to first token, generate(max_new_tokens=1), in ms
       * tok/s  = decode throughput over a fixed number of new tokens
  4. write results/<name>.json, then rebuild results/summary.csv from all JSONs.

Latency depends on the adapter's shape (rank), not on what it learned, so a
freshly attached adapter is enough to fill in the table. Pass --adapter once
the trained adapters from experiments/rank-sweep exist.

TTFT timing is reused from edge.ttft (CUDA sync, warmup discarded, median/p95).

Run from the repo root:
    python experiments/rank-sweep-bench/bench.py --config experiments/rank-sweep-bench/configs/r4_seed0.yaml
    python experiments/rank-sweep-bench/bench.py --config experiments/rank-sweep-bench/configs/*.yaml
"""
import argparse
import csv
import gc
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from peft import PeftModel

from edge.lora_init import attach_lora
from edge.model_loader import load_model
from edge.train_client import set_determinism
from edge.ttft import DEFAULT_PROMPTS, time_ttft

RESULTS_DIR = Path(__file__).parent / "results"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def tokens_per_second(model, tokenizer, prompt: str, new_tokens: int, repeats: int) -> dict:
    """Decode throughput: new_tokens / wall time. First call is warmup and is dropped."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    rates = []
    for i in range(repeats + 1):
        _sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=new_tokens, min_new_tokens=new_tokens,
                           do_sample=False, use_cache=True, pad_token_id=tokenizer.pad_token_id)
        _sync()
        if i > 0:
            rates.append(new_tokens / (time.perf_counter() - t0))
    return {"median_tok_s": round(statistics.median(rates), 2),
            "min_tok_s": round(min(rates), 2), "n": len(rates)}


def bench_one(cfg: dict, adapter: str | None) -> dict:
    set_determinism(cfg["seed"])
    model, tokenizer, _ = load_model(cfg["profile"])

    # TODO: once experiments/rank-sweep has trained adapters, always pass --adapter.
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    else:
        model = attach_lora(model, r=cfg["rank"], lora_alpha=cfg["lora_alpha"],
                            target_modules=tuple(cfg["target_modules"]))
    model.eval()
    model.config.use_cache = True

    b = cfg["bench"]
    ttft = [time_ttft(model, tokenizer, p, b["ttft_repeats"], b["ttft_warmup"])
            for p in DEFAULT_PROMPTS]
    tps = tokens_per_second(model, tokenizer, DEFAULT_PROMPTS[1],
                            b["decode_tokens"], b["decode_repeats"])

    result = {
        "name": cfg["name"],
        "rank": cfg["rank"],
        "seed": cfg["seed"],
        "adapter": adapter or "fresh (untrained)",
        "ttft_median_ms": round(statistics.mean(r["median_ms"] for r in ttft), 2),
        "ttft_worst_p95_ms": max(r["p95_ms"] for r in ttft),
        "tok_s_median": tps["median_tok_s"],
        "peak_vram_gb": (round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
                         if torch.cuda.is_available() else None),
        "ttft_per_prompt": ttft,
        "tok_s_detail": tps,
        "config": cfg,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "utc": datetime.now(timezone.utc).isoformat(),
    }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return result


SUMMARY_COLUMNS = ["name", "rank", "seed", "ttft_median_ms", "ttft_worst_p95_ms",
                   "tok_s_median", "peak_vram_gb", "adapter", "device", "utc"]


def write_summary() -> None:
    """One row per results/*.json, sorted by rank then seed."""
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in RESULTS_DIR.glob("*.json")]
    rows.sort(key=lambda r: (r["rank"], r["seed"]))
    with open(RESULTS_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="TTFT / tok/s per LoRA rank")
    ap.add_argument("--config", nargs="+", required=True, help="one or more sweep configs")
    ap.add_argument("--adapter", help="trained adapter dir (single config only)")
    args = ap.parse_args()
    if args.adapter and len(args.config) > 1:
        ap.error("--adapter works with one --config at a time")

    RESULTS_DIR.mkdir(exist_ok=True)
    for path in args.config:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        print(f"\n===== {cfg['name']} =====")
        result = bench_one(cfg, args.adapter)
        (RESULTS_DIR / f"{cfg['name']}.json").write_text(json.dumps(result, indent=2),
                                                         encoding="utf-8")
        print(f"TTFT {result['ttft_median_ms']} ms | {result['tok_s_median']} tok/s | "
              f"peak VRAM {result['peak_vram_gb']} GB")
    write_summary()
    print(f"\nwrote {RESULTS_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
