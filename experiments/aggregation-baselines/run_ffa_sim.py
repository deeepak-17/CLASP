"""FFA-LoRA simulation baseline (P2, Wed Nov 25): frozen shared A0, train and average B.

Runs the in-process simulation (toy torch LoRA clients, FedProx, synthetic
non-IID regression partitions) for several rounds in three modes on the SAME
client data and the SAME initial adapter:

  ffa    clients freeze A0 (only B trains); server averages B   (FFA-LoRA)
  naive  clients train A and B; server averages A and B          (FedIT-style)
  svd    clients train A and B; exact mean of B_k A_k, rank-r SVD (CLASP)

Every round it records, per mode:
  * post-aggregation loss: the aggregated adapter evaluated on each client's
    data (mean over clients) — the quality signal in this toy setting;
  * aggregation error vs the exact weighted mean of the clients' B_k A_k;
  * max |A - A0| after local training and after aggregation (FFA must be 0);
  * upload size per client (FFA sends B only).

This is a toy simulation: it checks that the baseline behaves correctly over
rounds. It is not a result about code-completion quality.

Usage (from services/cluster, so `cluster` imports):
    ..\\..\\.venv\\Scripts\\python.exe ..\\..\\experiments\\aggregation-baselines\\run_ffa_sim.py
Writes results/ffa_sim.json next to this file.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from cluster.adapter_format import AdapterFormatError, random_adapter
from cluster.aggregation import aggregate
from cluster.simulation import make_real_clients

HERE = Path(__file__).resolve().parent

CONFIG = {
    "clients": 6,
    "dim": 64,
    "rank": 16,          # contract local adapter width
    "alpha": 16.0,
    "rounds": 8,
    "local_steps": 20,
    # Best of LR_GRID per method (final post-aggregation loss, 3 seeds; run
    # --lr-sweep to regenerate). FFA-LoRA needs a much larger step: with A frozen
    # at its N(0, 0.02) init, B's gradient is scaled by A. The FFA paper tunes
    # its methods on separate grids for the same reason (FFA: 0.1-1, LoRA: 0.01-0.1).
    "lr": {"ffa": 50.0, "naive": 2.0, "svd": 2.0},
    "fedprox_mu": 0.01,
    "samples_per_client": 64,
    "seeds": [0, 1, 2],
    "weights": "num_examples",
    "modes": ["ffa", "naive", "svd"],
}


LR_GRID = {"ffa": [2.0, 5.0, 10.0, 20.0, 50.0, 100.0], "naive": [0.5, 1.0, 2.0, 5.0, 10.0],
           "svd": [0.5, 1.0, 2.0, 5.0, 10.0]}


def lr_sweep(cfg: dict) -> dict:
    out = {}
    for mode, grid in LR_GRID.items():
        out[mode] = {}
        for lr in grid:
            c = dict(cfg, lr={mode: lr})
            try:
                final = [run(mode, s, c)["rounds"][-1]["post_agg_loss"] for s in cfg["seeds"]]
            except AdapterFormatError:  # training diverged to NaN/inf
                final = [float("nan")]
            out[mode][str(lr)] = None if not np.all(np.isfinite(final)) else float(np.mean(final))
    return out


def run(mode: str, seed: int, cfg: dict) -> dict:
    freeze = mode == "ffa"
    clients = make_real_clients(
        n=cfg["clients"], dim=cfg["dim"], rank=cfg["rank"], mu=cfg["fedprox_mu"],
        local_steps=cfg["local_steps"], samples_per_client=cfg["samples_per_client"],
        seed=seed, freeze_a=freeze, lr=cfg["lr"][mode],
    )
    a0 = random_adapter(cfg["dim"], cfg["dim"], rank=cfg["rank"], alpha=cfg["alpha"], seed=seed)
    a0_arrays = {m: a0.modules[0][m]["lora_A"].copy() for m in a0.target_modules}

    def max_a_drift(adapter) -> float:
        return max(float(np.abs(adapter.modules[0][m]["lora_A"] - a0_arrays[m]).max())
                   for m in a0.target_modules)

    def eval_loss(adapter) -> float:
        arrays = adapter.to_ndarrays()
        return float(np.mean([c.evaluate([a.copy() for a in arrays], {})[0] for c in clients]))

    adapter = a0
    rounds = [{"round": 0, "post_agg_loss": eval_loss(adapter)}]
    for r in range(1, cfg["rounds"] + 1):
        updates, weights, local_drift = [], [], 0.0
        sent = adapter.to_ndarrays()
        for c in clients:
            arrays, n, metrics = c.fit([a.copy() for a in sent], {})
            update = c.model.get_adapter()
            updates.append(update)
            weights.append(float(n))
            local_drift = max(local_drift, max_a_drift(update))
        t0 = time.perf_counter()
        adapter, err = aggregate(mode, updates, weights, rank=cfg["rank"])
        agg_s = time.perf_counter() - t0
        rounds.append({
            "round": r,
            "post_agg_loss": eval_loss(adapter),
            "agg_mean_rel_err": err["mean_rel_err"],
            "agg_max_rel_err": err["max_rel_err"],
            "a_drift_after_local": local_drift,
            "a_drift_after_agg": max_a_drift(adapter),
            "aggregate_seconds": round(agg_s, 4),
        })
    per_module = cfg["rank"] * cfg["dim"]  # B is (dim x r), A is (r x dim)
    upload = per_module * len(a0.target_modules) * (1 if freeze else 2)
    return {"mode": mode, "seed": seed, "upload_params_per_client": upload,
            "output_width": adapter.rank, "rounds": rounds}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=CONFIG["rounds"])
    ap.add_argument("--out", type=Path, default=HERE / "results" / "ffa_sim.json")
    ap.add_argument("--lr-sweep", action="store_true",
                    help="score every LR in LR_GRID and write results/ffa_sim_lr_sweep.json")
    args = ap.parse_args(argv)
    cfg = dict(CONFIG, rounds=args.rounds)

    if args.lr_sweep:
        sweep = lr_sweep(cfg)
        path = HERE / "results" / "ffa_sim_lr_sweep.json"
        path.write_text(json.dumps({"config": cfg, "grid": LR_GRID, "final_loss_mean": sweep},
                                   indent=2), encoding="utf-8")
        for mode, row in sweep.items():
            print(mode, "  ".join(f"lr={k}: {'diverged' if v is None else f'{v:.4f}'}"
                                  for k, v in row.items()))
        print(f"wrote {path}")
        return 0

    t0 = time.perf_counter()
    runs = [run(mode, seed, cfg) for mode in cfg["modes"] for seed in cfg["seeds"]]

    summary = {}
    for mode in cfg["modes"]:
        mine = [x for x in runs if x["mode"] == mode]
        last = [x["rounds"][-1] for x in mine]
        summary[mode] = {
            "start_loss": float(np.mean([x["rounds"][0]["post_agg_loss"] for x in mine])),
            "final_loss_mean": float(np.mean([r["post_agg_loss"] for r in last])),
            "final_loss_std": float(np.std([r["post_agg_loss"] for r in last])),
            "agg_err_mean_over_rounds": float(np.mean(
                [r["agg_mean_rel_err"] for x in mine for r in x["rounds"][1:]])),
            "max_a_drift_after_agg": float(max(
                r["a_drift_after_agg"] for x in mine for r in x["rounds"][1:])),
            "upload_params_per_client": mine[0]["upload_params_per_client"],
            "output_width": mine[0]["output_width"],
        }

    out = {
        "experiment": "ffa-lora-simulation",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "config": cfg,
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"{'mode':6} {'start':>8} {'final (mean±std, 3 seeds)':>27} {'agg err':>8} "
          f"{'A drift':>8} {'upload':>7} {'width':>5}")
    for mode, s in summary.items():
        print(f"{mode:6} {s['start_loss']:8.4f} {s['final_loss_mean']:16.4f} ± {s['final_loss_std']:.4f}"
              f" {s['agg_err_mean_over_rounds']:7.1%} {s['max_a_drift_after_agg']:8.1e}"
              f" {s['upload_params_per_client']:7d} {s['output_width']:5d}")
    print(f"wrote {args.out}  ({out['wall_seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
