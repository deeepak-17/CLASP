"""Aggregation-baselines harness: score naive / FFA-LoRA / FLoRA / SVD-exact.

Two inputs, same yardstick (relative Frobenius error of the aggregated update
against the exact weighted average of the clients' updates):

  synthetic  6 clients, 64x64 modules, rank 16, each client with its own A
             (and a shared-A variant, the only setting FFA-LoRA is defined for)
  real       the round-1 web-cluster client adapters on disk (deepseek-coder-1.3b,
             24 layers, q/k/v/o, rank 16), weighted by training tokens

Usage (from services/cluster, so `cluster` imports):
    ..\\..\\.venv\\Scripts\\python.exe ..\\..\\experiments\\aggregation-baselines\\run_harness.py
Writes results/harness.json next to this file.

    --real-only   skip both synthetic experiments; score only the saved round-1
                  web-cluster adapters (no retraining), print a table, and write
                  results/harness_real_web_round1.json instead.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from cluster.adapter_format import LoRAAdapter, random_adapter
from cluster.aggregation import AGGREGATION_METHODS, aggregate

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REAL_ROUND = REPO / "services" / "edge" / "artifacts" / "round1"
REAL_CLIENTS = ("client-flask", "client-requests", "client-werkzeug")  # web cluster
NUM_LAYERS = 24
RANK = 16


def synthetic_clients(n: int, dim: int, rank: int, shared_a: bool, seed: int) -> list[LoRAAdapter]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        ad = random_adapter(dim, dim, rank=rank, seed=seed if shared_a else seed + 1 + i)
        for m in ad.target_modules:
            ad.modules[0][m]["lora_B"] = rng.normal(scale=0.1, size=(dim, rank)).astype(np.float32)
        out.append(ad)
    return out


def load_real_client(name: str) -> tuple[LoRAAdapter, float]:
    client_dir = REAL_ROUND / name
    tensors = load_file(str(client_dir / "adapter" / "adapter_model.safetensors"))
    tensors = {k: v.astype(np.float32) for k, v in tensors.items()}
    adapter = LoRAAdapter.from_state_dict(tensors, rank=RANK, alpha=16.0, num_layers=NUM_LAYERS)
    manifest = json.loads((client_dir / "manifest.json").read_text(encoding="utf-8"))
    return adapter, float(manifest["data"]["train"]["n_tokens"])


def score(adapters, weights, methods) -> dict:
    rows = {}
    for method in methods:
        t0 = time.perf_counter()
        try:
            merged, err = aggregate(method, adapters, weights)
        except ValueError as exc:  # FFA-LoRA on clients that trained their own A
            rows[method] = {"status": "not applicable", "reason": str(exc)}
            continue
        rows[method] = {
            "status": "ok",
            "rank_out": merged.rank,
            "max_rel_err": err["max_rel_err"],
            "mean_rel_err": err["mean_rel_err"],
            "n_modules": err["n_modules"],
            "seconds": round(time.perf_counter() - t0, 2),
        }
    return rows


def environment() -> dict:
    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "machine": platform.platform(),
        "metric": "||dW_agg - sum_k w_k B_k A_k||_F / ||sum_k w_k B_k A_k||_F, per (layer, module)",
    }


def real_web_round1() -> dict:
    real = [load_real_client(n) for n in REAL_CLIENTS]
    adapters = [a for a, _ in real]
    weights = [w for _, w in real]
    return {
        "clients": dict(zip(REAL_CLIENTS, weights)),
        "source": str(REAL_ROUND.relative_to(REPO)),
        "scores": score(adapters, weights, AGGREGATION_METHODS),
    }


METHOD_LABELS = {
    "naive": "Naive (mean A, mean B)",
    "ffa": "FFA-LoRA",
    "flora": "FLoRA stacking",
    "svd": "SVD-exact (rank 16)",
}


def print_table(section: dict) -> None:
    """Readable terminal table. n_modules is deliberately not shown (it stays in the JSON)."""
    total = sum(section["clients"].values())
    print(f"Real web cluster, round 1  (source: {section['source']})")
    print("Aggregation weights = training tokens from each manifest.json:")
    for name, tok in section["clients"].items():
        print(f"  {name:<16} {int(tok):>8,} tokens  (w = {tok / total:.3f})")
    print()
    head = ("Method", "Output factor width", "Mean rel. err (%)", "Max rel. err (%)", "Agg + scoring (s)")
    widths = (24, 19, 17, 16, 17)
    line = "  ".join(h.ljust(w) for h, w in zip(head, widths))
    print(line)
    print("-" * len(line))
    for method, row in section["scores"].items():
        label = METHOD_LABELS.get(method, method)
        if row["status"] != "ok":
            print("  ".join([label.ljust(widths[0]), "not applicable".ljust(widths[1])]))
            print(f"{'':<{widths[0]}}  ({row['reason']})")
            continue
        cells = (
            label,
            str(row["rank_out"]),
            f"{row['mean_rel_err'] * 100:.2f}",
            f"{row['max_rel_err'] * 100:.2f}",
            f"{row['seconds']:.2f}",
        )
        print("  ".join(c.ljust(w) for c, w in zip(cells, widths)))
    print()
    print("Errors are adapter reconstruction errors (relative Frobenius norm of the merged")
    print("update vs. the exact token-weighted average, per layer x module), NOT code-generation accuracy.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--real-only",
        action="store_true",
        help="score only the saved round-1 web-cluster adapters; skip the synthetic experiments",
    )
    args = parser.parse_args()

    if args.real_only:
        results = environment()
        results["real_web_round1"] = real_web_round1()
        out = HERE / "results" / "harness_real_web_round1.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print_table(results["real_web_round1"])
        print()
        print(f"Full report (incl. n_modules): {out.relative_to(REPO)}")
        return

    results: dict = environment()
    weights6 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    results["synthetic_own_A"] = score(
        synthetic_clients(6, 64, RANK, shared_a=False, seed=0), weights6, AGGREGATION_METHODS
    )
    results["synthetic_shared_A"] = score(
        synthetic_clients(6, 64, RANK, shared_a=True, seed=0), weights6, AGGREGATION_METHODS
    )

    results["real_web_round1"] = real_web_round1()

    out = HERE / "results" / "harness.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
