"""Dec 5 -- run the dynamic re-clustering trigger on the SAVED seed-0 real updates.

Inputs: the round-1 web-cluster client adapters (deepseek-coder-1.3b-base, seed 0,
r = 16, 24 layers x q/k/v/o) in services/edge/artifacts/round1 and, when present,
the round-2 (D3) web adapters in services/edge/artifacts/round2_d3. Round 1 was
trained on the frozen base from B = 0, and the D3 round-2 adapters are residuals
trained from B = 0 on top of the frozen cluster adapter, so in both cases a
client's update equals its own delta_W (start = zero adapter).

Only 3 clients (all labelled "web") are on this machine; the scientific
clients' weights are missing. With k = 2 the experiment's acceptance rule
(min cluster size 2) cannot be met by 3 clients, so the expected and correct
decision is a FALLBACK to the current assignment. A diagnostic call with
min cluster size 1 shows what k-means alone would have proposed; it is NOT
applied and NOT a clustering result.

Run from the repository root:
    .venv\\Scripts\\python.exe experiments\\clustering-static-vs-dynamic\\validate_trigger_real.py
Writes results/trigger_real_seed0.json next to this file.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "services" / "cluster" / "src"))
sys.path.insert(0, str(REPO))

from safetensors.numpy import load_file  # noqa: E402

from cluster.adapter_format import LoRAAdapter  # noqa: E402
from cluster.clustering import ClusterAssigner  # noqa: E402

CLIENTS = ("client-flask", "client-requests", "client-werkzeug")
SOURCES = {
    "round1": REPO / "services" / "edge" / "artifacts" / "round1",
    "round2_d3": REPO / "services" / "edge" / "artifacts" / "round2_d3",
}
CLUSTER_IDS = ["scientific", "web"]


def load(dir_: Path) -> LoRAAdapter:
    tensors = load_file(str(dir_ / "adapter" / "adapter_model.safetensors"))
    tensors = {k: v.astype(np.float32) for k, v in tensors.items()}
    return LoRAAdapter.from_state_dict(tensors, rank=16, alpha=16.0, num_layers=24)


def main() -> int:
    out: dict[str, object] = {
        "label": "REAL saved seed-0 updates; trigger validation only (no training, no quality metric)",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "warm_start": {f"web/{c}": "web" for c in CLIENTS},
        "cluster_ids": CLUSTER_IDS,
        "k": 2,
        "missing_resources": [
            "scientific clients (numpy, pandas, scikit-learn): no adapter weights and no "
            "materialized dataset on this machine",
        ],
        "sets": {},
    }
    for name, root in SOURCES.items():
        dirs = {c: root / c for c in CLIENTS}
        if not all((d / "adapter" / "adapter_model.safetensors").exists() for d in dirs.values()):
            out["sets"][name] = {"status": "missing", "path": str(root)}
            continue
        t0 = time.perf_counter()
        updates = {f"web/{c}": load(d) for c, d in dirs.items()}
        load_s = time.perf_counter() - t0
        warm = {cid: "web" for cid in updates}
        entry: dict[str, object] = {"path": str(root.relative_to(REPO)), "load_s": round(load_s, 2)}
        # The experiment's rule: trigger after round 2 is treated as due here
        # because these are the updates of one completed round.
        t1 = time.perf_counter()
        rule = ClusterAssigner(warm, CLUSTER_IDS, recluster_after_round=1,
                               min_cluster_size=2, min_separation=0.1, seed=0)
        rec = rule.maybe_recluster(1, updates, {cid: None for cid in updates})
        entry["experiment_rule"] = {"min_cluster_size": 2, "min_separation": 0.1,
                                    "decision": rec.to_dict(),
                                    "decision_s": round(time.perf_counter() - t1, 2)}
        diag = ClusterAssigner(warm, CLUSTER_IDS, recluster_after_round=1,
                               min_cluster_size=1, min_separation=-1.0, seed=0)
        drec = diag.maybe_recluster(1, updates, {cid: None for cid in updates})
        entry["diagnostic_kmeans_only_not_applied"] = drec.to_dict()
        out["sets"][name] = entry
        print(f"[{name}] experiment rule -> {rec.status}: {rec.reason}")
        sim = np.array(rec.similarity) if rec.similarity is not None else np.array(drec.similarity)
        print(f"[{name}] cosine similarity of updates (flask, requests, werkzeug):")
        print(np.array2string(sim, precision=3))
        print(f"[{name}] diagnostic k-means proposal (not applied): {drec.assignment}")
    path = HERE / "results" / "trigger_real_seed0.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
