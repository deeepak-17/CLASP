"""Write one config file per sweep point: 4 ranks x 3 seeds = 12 configs.

Run from the repo root:
    python experiments/rank-sweep-bench/make_configs.py

Output: experiments/rank-sweep-bench/configs/r{rank}_seed{seed}.yaml
        experiments/rank-sweep-bench/configs/index.csv   (one row per config)
"""
import csv
from pathlib import Path

import yaml

RANKS = [4, 8, 16, 32]
SEEDS = [0, 1, 2]

# Everything below is held fixed across the sweep; only rank and seed change.
FIXED = {
    "experiment": "rank-sweep-bench",
    "profile": "dev",                                  # deepseek-coder-1.3b-base, NF4
    "base_model": "deepseek-ai/deepseek-coder-1.3b-base",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "bench": {
        "ttft_repeats": 20,     # timed generate(max_new_tokens=1) calls per prompt
        "ttft_warmup": 3,       # discarded first calls
        "decode_tokens": 64,    # new tokens per tok/s measurement
        "decode_repeats": 5,
    },
}

OUT_DIR = Path(__file__).parent / "configs"


def make_config(rank: int, seed: int) -> dict:
    return {
        "name": f"r{rank}_seed{seed}",
        "rank": rank,
        "lora_alpha": rank,     # alpha = r keeps the LoRA scaling at 1.0 for every rank
        "seed": seed,
        **FIXED,
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    rows = []
    for rank in RANKS:
        for seed in SEEDS:
            cfg = make_config(rank, seed)
            path = OUT_DIR / f"{cfg['name']}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            rows.append({"name": cfg["name"], "rank": rank, "seed": seed, "file": path.name})

    with open(OUT_DIR / "index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "rank", "seed", "file"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} configs to {OUT_DIR}")


if __name__ == "__main__":
    main()
