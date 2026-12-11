"""Dec 7 -- static vs dynamic clustering: MECHANISM VALIDATION (synthetic).

NOT a code-model experiment and NOT evidence about code-generation quality.
Synthetic linear-regression clients (make_clustered_clients), seed 0, 5 rounds.
It checks that the trigger, the reassignment timing and the per-cluster
aggregation behave as designed, and records what happens to held-out
*synthetic* MSE when a client is mislabelled.

Both arms share: seed, client datasets (bit-identical), initial membership,
initial adapter, aggregation (SVD, rank 16), client weights (num_examples),
local training (30 SGD steps, lr 0.1, FedProx mu 0.01), alpha 16. They differ
only in ClusterAssigner(mode=...). Settings: configs/mechanism_sim.yaml.

Run from services/cluster:
    ..\\..\\.venv\\Scripts\\python.exe ..\\..\\experiments\\clustering-static-vs-dynamic\\run_mechanism_sim.py
Writes results/mechanism_sim_seed0.json and results/mechanism_sim_seed0.csv.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from cluster.adapter_format import random_adapter
from cluster.clustering import ClusterAssigner
from cluster.federation import MultiClusterFederation
from cluster.simulation import make_clustered_clients

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "configs" / "mechanism_sim.yaml").read_text(encoding="utf-8"))
LABEL = "SYNTHETIC MECHANISM VALIDATION -- held-out MSE of synthetic regression, not code quality"


def mse(client, adapter, split: str) -> float:
    client.model.set_adapter(adapter)
    x, y = client.heldout if split == "heldout" else (client.x, client.y)
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(client.model(x), y))


def run_arm(mode: str, mislabelled: list[str]) -> dict:
    lt, cl = CFG["local_training"], CFG["clustering"]
    clients, truth = make_clustered_clients(
        groups=dict(CFG["clients"]), dim=CFG["dim"], rank=CFG["lora"]["r"], mu=lt["fedprox_mu"],
        lr=lt["lr"], local_steps=lt["local_steps"], samples_per_client=lt["samples_per_client"],
        seed=CFG["seed"], heldout_samples=CFG["heldout_samples_per_client"],
    )
    ids = sorted(CFG["clients"])
    warm = dict(truth)
    for cid in mislabelled:
        warm[cid] = next(g for g in ids if g != truth[cid])
    assigner = ClusterAssigner(
        warm, ids, mode=mode, recluster_after_round=cl["recluster_after_round"],
        recluster_every=cl["recluster_every"], min_cluster_size=cl["min_cluster_size"],
        min_separation=cl["min_separation"], seed=cl["kmeans_seed"],
    )
    init = random_adapter(CFG["dim"], CFG["dim"], rank=CFG["lora"]["r"], seed=CFG["seed"])
    fed = MultiClusterFederation(clients, assigner, init, aggregation=CFG["aggregation"])
    rounds = [{
        "round": 0,
        "assignment": dict(sorted(warm.items())),
        "heldout_mse": {c: mse(clients[c], init, "heldout") for c in sorted(clients)},
        "train_mse": {c: mse(clients[c], init, "train") for c in sorted(clients)},
    }]
    for _ in range(CFG["rounds"]):
        t0 = time.perf_counter()
        fr = fed.run_round()
        wall = time.perf_counter() - t0
        held = {c: mse(clients[c], fed.client_adapters[c], "heldout") for c in sorted(clients)}
        train = {c: mse(clients[c], fed.client_adapters[c], "train") for c in sorted(clients)}
        rounds.append({
            "round": fr.round_id + 1,
            "assignment_before": dict(sorted(fr.assignment_before.items())),
            "assignment": dict(sorted(fr.assignment_after.items())),
            "contributors": {cid: r.contributors for cid, r in sorted(fr.clusters.items())},
            "skipped": {cid: r.skipped for cid, r in sorted(fr.clusters.items()) if r.skipped},
            "recluster": None if fr.recluster is None else {
                k: v for k, v in fr.recluster.to_dict().items() if k != "similarity"
            } | {"similarity": fr.recluster.similarity},
            "heldout_mse": held,
            "train_mse": train,
            "round_seconds": wall,
        })
    final = rounds[-1]
    return {
        "mode": mode,
        "mislabelled": mislabelled,
        "true_groups": dict(sorted(truth.items())),
        "schedule": assigner.schedule(CFG["rounds"]),
        "rounds": rounds,
        "final_heldout_mse_mean": float(np.mean(list(final["heldout_mse"].values()))),
        "final_heldout_mse_by_client": final["heldout_mse"],
        "final_assignment_equals_truth": final["assignment"] == dict(sorted(truth.items())),
        "isolation_violations": fed.isolation_violations(),
    }


def main() -> int:
    torch.manual_seed(CFG["seed"])
    report = {
        "label": LABEL,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "command": "cd services\\cluster; ..\\..\\.venv\\Scripts\\python.exe "
                   "..\\..\\experiments\\clustering-static-vs-dynamic\\run_mechanism_sim.py",
        "config": CFG,
        "metric_definitions": {
            "heldout_mse": "MSE on each client's synthetic held-out inputs (separate generator) of the "
                           "adapter the client holds after the round's redistribution",
            "train_mse": "same adapter on the client's training data (reported separately, not for claims)",
            "round_seconds": "wall time of MultiClusterFederation.run_round (training + aggregation + "
                             "re-clustering + redistribution); evaluation excluded",
        },
        "scenarios": {},
    }
    rows = []
    for scen, mis in CFG["scenarios"].items():
        report["scenarios"][scen] = {}
        for mode in ("static", "dynamic"):
            res = run_arm(mode, list(mis))
            report["scenarios"][scen][mode] = res
            for r in res["rounds"]:
                for c in sorted(r["heldout_mse"]):
                    rows.append({
                        "scenario": scen, "mode": mode, "round": r["round"], "client": c,
                        "true_group": res["true_groups"][c], "assigned": r["assignment"][c],
                        "heldout_mse": r["heldout_mse"][c], "train_mse": r["train_mse"][c],
                        "recluster_status": (r.get("recluster") or {}).get("status", ""),
                        "round_seconds": r.get("round_seconds", ""),
                    })
            print(f"{scen:16s} {mode:8s} schedule={res['schedule']} "
                  f"final held-out MSE mean={res['final_heldout_mse_mean']:.4f} "
                  f"assignment==truth={res['final_assignment_equals_truth']} "
                  f"violations={len(res['isolation_violations'])}")
            for r in res["rounds"]:
                if r.get("recluster"):
                    rc = r["recluster"]
                    print(f"    round {r['round']}: {rc['status']} ({rc['reason']}); moved={rc['moved']}")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "mechanism_sim_seed0.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out / "mechanism_sim_seed0.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'mechanism_sim_seed0.json'} and .csv ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
