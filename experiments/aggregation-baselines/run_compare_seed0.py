"""Four-method comparison, seed 0 (P2, Thu Dec 3): naive, FFA-LoRA, FLoRA, SVD.

SYNTHETIC EXPERIMENT. Toy torch LoRA clients (frozen random linear base, 4 target
modules), FedProx local training on synthetic non-IID regression partitions.
Prediction loss is MSE on the clients' TRAINING data: the simulation has no
held-out split. This is one seed: it shows no variability across seeds.

Held fixed for every method: seed 0, the same 6 client datasets (same generator
seed), the same base weights, the same client weights (num_examples, normalized),
the same starting adapter A0 (random A, B = 0), 6 clients, local width r = 16,
alpha = 16 (scaling 1), 8 rounds, 20 local steps, FedProx mu = 0.01.

Methods:
  naive  train A and B; server averages A and B separately
  ffa    one shared A0, frozen throughout; train and average B
  flora  train A and B; server stacks the weighted factors (width 6 x 16 = 96),
         merges the correction into the base, next round starts from fresh
         width-16 adapters (round 1 starts from A0 like the others)
  svd    train A and B; exact weighted average of B_k A_k, truncated to rank 16

Learning-rate policy (fixed before looking at seed 0): every method picks its
rate from the SAME grid LR_GRID by the SAME rule, the lowest mean final
training MSE over tuning seeds 1 and 2 (a diverged rate is excluded). Seed 0 is
never used for tuning. Use --lr-from-file to skip the tuning step and reuse
the rates saved in a previous output.

Reconstruction error: relative Frobenius error of the aggregated update against
the exact weighted sum of THAT method's own client updates in THAT round
(cluster.aggregation.layerwise_exact_average_error), mean and max over modules.

Timing:
  aggregate_seconds  wall time of the server aggregation call alone
  round_seconds      wall time of the whole round: local training of all
                     clients + aggregation + evaluation

Usage (from services/cluster, so `cluster` imports):
    ..\\..\\.venv\\Scripts\\python.exe ..\\..\\experiments\\aggregation-baselines\\run_compare_seed0.py
Writes results/compare_seed0.json and results/tables/compare_seed0.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

from cluster.adapter_format import AdapterFormatError, random_adapter
from cluster.aggregation import aggregate, aggregate_flora, layerwise_exact_average_error
from cluster.simulation import make_real_clients, run_flora_round, shared_base

HERE = Path(__file__).resolve().parent
COMMAND = (r"cd services\cluster; ..\..\.venv\Scripts\python.exe "
           r"..\..\experiments\aggregation-baselines\run_compare_seed0.py")
METHODS = ("naive", "ffa", "flora", "svd")
LR_GRID = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
TUNE_SEEDS = [1, 2]

CONFIG = {
    "data": "synthetic toy regression (non-IID); MSE is on TRAINING data, no held-out split",
    "seed": 0,
    "clients": 6,
    "dim": 64,
    "local_width": 16,
    "alpha": 16.0,
    "rounds": 8,
    "local_steps": 20,
    "fedprox_mu": 0.01,
    "samples_per_client": 64,
    "client_weights": "num_examples, normalized to sum to 1 (equal here: 64 each)",
    "start_adapter": "random_adapter(seed=0): A ~ N(0, 0.02), B = 0; shared by all methods",
    "lr_policy": "per method: argmin over LR_GRID of mean final training MSE on seeds 1,2",
    "lr_grid": LR_GRID,
    "tune_seeds": TUNE_SEEDS,
}


def _clients(method: str, seed: int, lr: float, cfg: dict):
    return make_real_clients(
        n=cfg["clients"], dim=cfg["dim"], rank=cfg["local_width"], mu=cfg["fedprox_mu"],
        local_steps=cfg["local_steps"], samples_per_client=cfg["samples_per_client"],
        seed=seed, freeze_a=(method == "ffa"), lr=lr,
    )


def _mean_eval(clients, adapter) -> float:
    arrays = adapter.to_ndarrays()
    return float(np.mean([c.evaluate([a.copy() for a in arrays], {})[0] for c in clients]))


def run(method: str, seed: int, lr: float, cfg: dict) -> dict:
    clients = _clients(method, seed, lr, cfg)
    start = random_adapter(cfg["dim"], cfg["dim"], rank=cfg["local_width"],
                           alpha=cfg["alpha"], seed=seed)
    rounds = [{"round": 0, "training_mse": _mean_eval(clients, start)}]

    if method == "flora":
        base = shared_base(clients)
        for r in range(1, cfg["rounds"] + 1):
            t0 = time.perf_counter()
            res = run_flora_round(clients, base, round_id=r, seed=seed,
                                  start=start if r == 1 else None)
            round_s = time.perf_counter() - t0
            base = res.base
            # Aggregation time: the same stacking call on the same inputs, timed alone.
            t1 = time.perf_counter()
            aggregate_flora(res.updates, res.weights)
            agg_s = time.perf_counter() - t1
            err = layerwise_exact_average_error(res.updates, res.weights, res.adapter)
            rounds.append({
                "round": r, "training_mse": res.post_merge_loss,
                "recon_mean_rel_err": err["mean_rel_err"], "recon_max_rel_err": err["max_rel_err"],
                "output_width": res.output_width, "local_width": res.local_width,
                "aggregate_seconds": agg_s, "round_seconds": round_s,
            })
        return {"method": method, "seed": seed, "lr": lr, "rounds": rounds}

    adapter = start
    for r in range(1, cfg["rounds"] + 1):
        t0 = time.perf_counter()
        sent = adapter.to_ndarrays()
        updates, weights = [], []
        for c in clients:
            _, n, _ = c.fit([a.copy() for a in sent], {})
            updates.append(c.model.get_adapter())
            weights.append(float(n))
        t1 = time.perf_counter()
        adapter, _ = aggregate(method, updates, weights, rank=cfg["local_width"])
        agg_s = time.perf_counter() - t1
        err = layerwise_exact_average_error(updates, weights, adapter)
        mse = _mean_eval(clients, adapter)
        rounds.append({
            "round": r, "training_mse": mse,
            "recon_mean_rel_err": err["mean_rel_err"], "recon_max_rel_err": err["max_rel_err"],
            "output_width": adapter.rank, "local_width": cfg["local_width"],
            "aggregate_seconds": agg_s, "round_seconds": time.perf_counter() - t0,
        })
    return {"method": method, "seed": seed, "lr": lr, "rounds": rounds}


def tune(cfg: dict) -> dict:
    out = {}
    for method in METHODS:
        scores = {}
        for lr in LR_GRID:
            try:
                final = [run(method, s, lr, cfg)["rounds"][-1]["training_mse"] for s in TUNE_SEEDS]
                scores[str(lr)] = float(np.mean(final)) if np.all(np.isfinite(final)) else None
            except (AdapterFormatError, ValueError, RuntimeError):  # diverged to NaN/inf
                scores[str(lr)] = None
        valid = {k: v for k, v in scores.items() if v is not None}
        best = min(valid, key=valid.get)
        out[method] = {"chosen_lr": float(best), "final_mse_by_lr": scores}
        print(f"tune {method:5} -> lr {best:>5}   " + "  ".join(
            f"{k}:{'div' if v is None else f'{v:.3f}'}" for k, v in scores.items()))
    return out


def table_rows(runs: list[dict]) -> list[dict]:
    rows = []
    for x in runs:
        rs = x["rounds"]
        later = rs[1:]
        rows.append({
            "method": x["method"], "seed": x["seed"], "lr": x["lr"], "rounds": len(later),
            "initial_training_mse": rs[0]["training_mse"],
            "final_training_mse": rs[-1]["training_mse"],
            "recon_mean_rel_err_final_round": rs[-1]["recon_mean_rel_err"],
            "recon_max_rel_err_final_round": rs[-1]["recon_max_rel_err"],
            "recon_mean_rel_err_avg_over_rounds": float(np.mean([r["recon_mean_rel_err"] for r in later])),
            "recon_max_rel_err_worst_round": float(max(r["recon_max_rel_err"] for r in later)),
            "local_width": later[-1]["local_width"],
            "output_width": later[-1]["output_width"],
            "aggregate_seconds_mean": float(np.mean([r["aggregate_seconds"] for r in later])),
            "round_seconds_mean": float(np.mean([r["round_seconds"] for r in later])),
        })
    return rows


def verify(json_path: Path, csv_path: Path) -> list[str]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = {r["method"]: r for r in csv.DictReader(f)}
    fails = []
    for x in data["runs"]:
        row, rs = rows[x["method"]], x["rounds"]
        for col, ref in (("initial_training_mse", rs[0]["training_mse"]),
                         ("final_training_mse", rs[-1]["training_mse"]),
                         ("recon_mean_rel_err_final_round", rs[-1]["recon_mean_rel_err"]),
                         ("recon_max_rel_err_final_round", rs[-1]["recon_max_rel_err"]),
                         ("output_width", rs[-1]["output_width"]),
                         ("lr", x["lr"])):
            if not math.isclose(float(row[col]), float(ref), rel_tol=1e-12):
                fails.append(f"{x['method']} {col}: csv {row[col]} != json {ref}")
    starts = {x["method"]: x["rounds"][0]["training_mse"] for x in data["runs"]}
    if max(starts.values()) - min(starts.values()) > 1e-6:
        fails.append(f"round-0 MSE differs between methods (not the same start): {starts}")
    return fails


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE / "results" / "compare_seed0.json")
    ap.add_argument("--lr-from-file", type=Path, default=None,
                    help="reuse chosen_lr from a previous compare_seed0.json instead of tuning")
    args = ap.parse_args(argv)
    cfg = dict(CONFIG)

    t0 = time.perf_counter()
    if args.lr_from_file:
        tuning = json.loads(args.lr_from_file.read_text(encoding="utf-8"))["lr_tuning"]
    else:
        tuning = tune(cfg)
    tune_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    runs = [run(m, cfg["seed"], tuning[m]["chosen_lr"], cfg) for m in METHODS]
    compare_s = time.perf_counter() - t1

    out = {
        "experiment": "four-method-comparison-seed0",
        "label": "SYNTHETIC; training-data MSE; one seed (no variability estimate)",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": COMMAND,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "config": cfg,
        "lr_tuning": tuning,
        "tuning_wall_seconds": round(tune_s, 1),
        "comparison_wall_seconds": round(compare_s, 1),
        "timing_definitions": {
            "aggregate_seconds": "server aggregation call alone (FLoRA: the stacking call re-run on the same inputs)",
            "round_seconds": "whole round: all clients' local training + aggregation + evaluation",
        },
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")

    rows = table_rows(runs)
    csv_path = HERE / "results" / "tables" / "compare_seed0.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nSYNTHETIC, seed 0, training-data MSE, one run")
    print(f"{'method':6} {'lr':>5} {'MSE r0':>8} {'MSE r8':>8} {'recon mean':>10} {'recon max':>9} "
          f"{'width':>5} {'agg s':>7} {'round s':>7}")
    for r in rows:
        print(f"{r['method']:6} {r['lr']:5g} {r['initial_training_mse']:8.4f} {r['final_training_mse']:8.4f} "
              f"{r['recon_mean_rel_err_final_round']:10.2e} {r['recon_max_rel_err_final_round']:9.2e} "
              f"{r['output_width']:5d} {r['aggregate_seconds_mean']:7.4f} {r['round_seconds_mean']:7.3f}")
    fails = verify(args.out, csv_path)
    print(f"verify: {len(fails)} failure(s)")
    for f_ in fails:
        print("  FAIL", f_)
    print(f"wrote {args.out}\nwrote {csv_path}\n(tuning {tune_s:.0f} s, comparison {compare_s:.0f} s)")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
