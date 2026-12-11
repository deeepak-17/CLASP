"""FLoRA simulation baseline (P2, Mon Nov 30): stack client adapters, merge, re-init.

SYNTHETIC EXPERIMENT. Toy torch LoRA clients (frozen random linear "base model",
one adapter per target module), FedProx local training on synthetic non-IID
regression partitions. It checks that the FLoRA baseline behaves correctly over
rounds. It says nothing about code-completion quality.

Each round:
  1. every client gets the shared effective model W (base + all earlier merged
     corrections), frozen, and a FRESH width-16 adapter (A ~ N(0, 0.02), B = 0);
  2. it trains A and B locally;
  3. the server stacks the factors with normalized declared weights, applied once
     (aggregate_flora): output factor width = k * 16, scaling alpha/rank preserved;
  4. the stacked correction s * B @ A is merged into W, and the next round starts
     again from fresh width-16 adapters.

Recorded per round: post-merge prediction loss (merged model, zero adapter,
mean over clients' data), mean local training loss, reconstruction error of the
stacked correction against sum_k c_k s B_k A_k (computed separately), output
factor width, numerical matrix rank of the correction, and runtime.

Usage (from services/cluster, so `cluster` imports):
    ..\\..\\.venv\\Scripts\\python.exe ..\\..\\experiments\\aggregation-baselines\\run_flora_sim.py
Writes results/flora_sim_seed0.json next to this file.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from cluster.simulation import make_real_clients, run_flora_round, shared_base

HERE = Path(__file__).resolve().parent
COMMAND = (
    r"cd services\cluster; ..\..\.venv\Scripts\python.exe "
    r"..\..\experiments\aggregation-baselines\run_flora_sim.py"
)

CONFIG = {
    "data": "synthetic (toy linear regression, non-IID shifts; NOT code data)",
    "clients": 6,
    "dim": 64,
    "local_width": 16,   # contract local adapter width r
    "alpha": 16.0,       # scaling alpha / r = 1.0
    "rounds": 5,
    "local_steps": 20,
    "lr": 2.0,           # same as naive/SVD in run_ffa_sim.py (A and B both train)
    "fedprox_mu": 0.01,
    "samples_per_client": 64,
    "seed": 0,
    "client_weights": "num_examples, normalized to sum to 1",
}


def run(cfg: dict) -> dict:
    clients = make_real_clients(
        n=cfg["clients"], dim=cfg["dim"], rank=cfg["local_width"], mu=cfg["fedprox_mu"],
        local_steps=cfg["local_steps"], samples_per_client=cfg["samples_per_client"],
        seed=cfg["seed"], lr=cfg["lr"],
    )
    base = shared_base(clients)

    # Round-0 reference: the untouched base on every client's data.
    zero = [np.zeros((cfg["local_width"], cfg["dim"]), np.float32),
            np.zeros((cfg["dim"], cfg["local_width"]), np.float32)] * len(clients[0].model.target_modules)
    start_loss = float(np.mean([c.evaluate([z.copy() for z in zero], {})[0] for c in clients]))

    rounds = [{"round": 0, "post_merge_loss": start_loss}]
    for r in range(1, cfg["rounds"] + 1):
        t0 = time.perf_counter()
        res = run_flora_round(clients, base, round_id=r, seed=cfg["seed"])
        seconds = time.perf_counter() - t0
        base = res.base
        rounds.append({
            "round": r,
            "post_merge_loss": res.post_merge_loss,
            "mean_local_train_loss": float(np.mean(list(res.client_losses.values()))),
            "reconstruction_rel_err": res.reconstruction_rel_err,
            "local_width": res.local_width,
            "output_factor_width": res.output_width,
            "correction_matrix_rank": {
                m: int(np.linalg.matrix_rank(c)) for m, c in res.correction.items()
            },
            "scaling": res.adapter.scaling,
            "weights": res.weights,
            "min_a_change": min(res.a_change.values()),
            "min_b_change": min(res.b_change.values()),
            "round_seconds": round(seconds, 4),
        })
    return {"rounds": rounds}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=CONFIG["rounds"])
    ap.add_argument("--seed", type=int, default=CONFIG["seed"])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    cfg = dict(CONFIG, rounds=args.rounds, seed=args.seed)
    out_path = args.out or HERE / "results" / f"flora_sim_seed{cfg['seed']}.json"

    t0 = time.perf_counter()
    result = run(cfg)
    wall = time.perf_counter() - t0
    rs = result["rounds"]

    out = {
        "experiment": "flora-simulation",
        "label": "SYNTHETIC — toy simulation, not a code-completion result",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": COMMAND + (f" --seed {cfg['seed']}" if cfg["seed"] else "")
                   + (f" --rounds {cfg['rounds']}" if cfg["rounds"] != CONFIG["rounds"] else ""),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "config": cfg,
        "wall_seconds": round(wall, 2),
        "summary": {
            "start_loss": rs[0]["post_merge_loss"],
            "final_loss": rs[-1]["post_merge_loss"],
            "max_reconstruction_rel_err": max(r["reconstruction_rel_err"] for r in rs[1:]),
            "output_factor_width": rs[-1]["output_factor_width"],
            "local_width": rs[-1]["local_width"],
        },
        **result,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("FLoRA simulation, seed", cfg["seed"])
    print(f"{'round':>5} {'post-merge loss':>15} {'local loss':>10} {'recon err':>9} "
          f"{'width':>5} {'rank(q)':>7} {'sec':>6}")
    for r in rs:
        if r["round"] == 0:
            print(f"{0:5d} {r['post_merge_loss']:15.4f}")
            continue
        print(f"{r['round']:5d} {r['post_merge_loss']:15.4f} {r['mean_local_train_loss']:10.4f} "
              f"{r['reconstruction_rel_err']:9.1e} {r['output_factor_width']:5d} "
              f"{min(r['correction_matrix_rank'].values()):7d} {r['round_seconds']:6.2f}")
    print(f"wrote {out_path}  ({out['wall_seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
