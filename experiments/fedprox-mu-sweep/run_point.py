"""Run one point of the FedProx mu sweep: `rounds` chained federated rounds (P4).

    round 1     every client trains on the bare base       (edge.train_client --fedprox-mu)
                server: weighted SVD average per cluster    (edge.aggregate.aggregate_svd, D2)
    round r>1   every client trains a residual on the frozen
                base + train_alpha * cluster_(r-1)          (D3, --cluster-adapter)
                server: dW_r = dW_(r-1) + (1/alpha) * sum_k w_k dW_k
                                                            (cluster.aggregation.accumulate_svd_lowrank,
                                                             P2's FedProx step under D3)
    final eval  each client's last adapter on the cluster it trained against,
                base + train_alpha * cluster + eval_beta * client
                                                            (alpha-beta-sweep/eval_point.py)

Weights are each client's training-set size in blocks (FedAvg), read from the
trainer's manifest. Writes <out-dir>/metrics.json: the mean in-project metrics
over clients (what experiments/analysis/sweep_tables.py reads), every client's
own numbers, and each round's server-step stats.

Run by `registry.runs`, once per sweep point:

    python -m registry.runs run experiments/fedprox-mu-sweep/config.yaml -- \\
        python experiments/fedprox-mu-sweep/run_point.py \\
            --config experiments/fedprox-mu-sweep/config.yaml \\
            --mu {mu} --seed {seed} --out-dir {outputs_dir}

No DP: whether the mu sweep trains under DP-SGD is an open team decision, and
train_client's DP calibration assumes 2 rounds. metrics.json records dp: false.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import yaml

#: train_client's built-in step cap; the config's max_steps must agree with it.
TRAINER_STEP_CAP = 200
EVAL_POINT = Path(__file__).resolve().parents[1] / "alpha-beta-sweep" / "eval_point.py"
SUMMARY_METRICS = ("edit_similarity", "exact_match", "perplexity")

Runner = Callable[[list[str]], int]


@dataclass(frozen=True)
class PointSpec:
    mu: float
    seed: int
    rounds: int
    rank: int
    seq_len: int
    lr: float
    train_alpha: float
    eval_beta: float
    corpus_root: str
    clusters: tuple[tuple[str, tuple[str, ...]], ...]
    out_dir: Path

    @property
    def clients(self) -> tuple[str, ...]:
        return tuple(c for _, members in self.clusters for c in members)

    def cluster_of(self, client: str) -> str:
        return next(name for name, members in self.clusters if client in members)

    def round_dir(self, round_no: int) -> Path:
        return self.out_dir / f"round{round_no}"


def spec_from_config(config: dict, *, mu: float, seed: int, out_dir: Path) -> PointSpec:
    """The sweep point, or ValueError naming the field the trainer cannot honour."""
    if mu < 0:
        raise ValueError(f"mu must be >= 0, got {mu}")
    if config.get("max_steps") != TRAINER_STEP_CAP:
        raise ValueError(f"max_steps must be {TRAINER_STEP_CAP} (train_client's built-in cap), "
                         f"got {config.get('max_steps')}")
    if int(config.get("rounds", 0)) < 1:
        raise ValueError(f"rounds must be >= 1, got {config.get('rounds')}")
    if not float(config.get("train_alpha", 0)) > 0:
        raise ValueError("train_alpha must be > 0 (the FedProx server step divides by it)")
    clusters = config.get("clusters") or {}
    if not clusters or not all(clusters.values()):
        raise ValueError("clusters must map each cluster to at least one client")
    return PointSpec(
        mu=float(mu), seed=int(seed), rounds=int(config["rounds"]), rank=int(config["rank"]),
        seq_len=int(config["seq_len"]), lr=float(config["lr"]),
        train_alpha=float(config["train_alpha"]), eval_beta=float(config["eval_beta"]),
        corpus_root=str(config["corpus_root"]),
        clusters=tuple((name, tuple(members)) for name, members in clusters.items()),
        out_dir=Path(out_dir),
    )


def train_command(spec: PointSpec, client: str, *, round_no: int,
                  cluster_dir: Path | None) -> list[str]:
    cmd = [sys.executable, "-m", "edge.train_client", "--client", client,
           "--corpus-root", spec.corpus_root, "--seq-len", str(spec.seq_len),
           "--lr", str(spec.lr), "--seed", str(spec.seed), "--fedprox-mu", str(spec.mu),
           "--out-dir", str(spec.round_dir(round_no) / "clients")]
    if cluster_dir is not None:
        cmd += ["--cluster-adapter", str(cluster_dir), "--alpha", str(spec.train_alpha)]
    return cmd


def eval_command(spec: PointSpec, client: str, cluster_dir: Path, client_dir: Path, *,
                 alpha: float) -> list[str]:
    return [sys.executable, str(EVAL_POINT), "--alpha", str(alpha),
            "--beta", str(spec.eval_beta), "--client", client,
            "--cluster-adapter", str(cluster_dir), "--client-adapter", str(client_dir),
            "--out-dir", str(spec.out_dir / "eval" / client.split("/")[-1])]


def server_step(start: Path | None, client_dirs: Sequence[Path], weights: Sequence[float], *,
                alpha: float, rank: int, out: Path) -> dict:
    """Write the next cluster adapter to `out`; return the step's stats.

    `start` is None in round 1 (plain average); otherwise it is the cluster
    adapter the clients trained on, and the clients' adapters are residuals.
    """
    from edge.aggregate import (
        _aggregated_cfg,
        _key_map,
        aggregate_svd,
        from_cluster_adapter,
        to_cluster_adapter,
    )
    from edge.merge import load_adapter, save_adapter

    adapters = [load_adapter(d) for d in client_dirs]
    if start is None:
        sd, cfg, stats = aggregate_svd(adapters, list(weights), rank=rank)
        save_adapter(out, sd, cfg)
        return {"update_rule": "average", **stats}

    from cluster.aggregation import accumulate_svd_lowrank

    start_sd, start_cfg = load_adapter(start)
    merged, errors = accumulate_svd_lowrank(
        to_cluster_adapter(start_sd, start_cfg),
        [to_cluster_adapter(sd, cfg) for sd, cfg in adapters],
        list(weights), alpha=alpha, rank=rank)
    save_adapter(out, from_cluster_adapter(merged, _key_map(adapters)),
                 _aggregated_cfg(adapters[0][1], rank))
    vals = list(errors.values())
    return {"update_rule": "fedprox_cumulative", "start": str(start), "alpha": alpha,
            "rank": rank, "n_modules": len(vals),
            "reconstruction_error_mean": round(statistics.fmean(vals), 6) if vals else 0.0,
            "reconstruction_error_max": round(max(vals), 6) if vals else 0.0}


def summarize(per_client: dict[str, dict]) -> dict:
    """Mean in-project metrics over clients (each client counts once), plus each client."""
    if not per_client:
        raise ValueError("no client metrics to summarize")
    rows = list(per_client.values())
    in_project = {m: statistics.fmean(r[m] for r in rows) for m in SUMMARY_METRICS}
    in_project["n_examples"] = sum(int(r["n_examples"]) for r in rows)
    return {"in_project": in_project, "per_client": per_client}


def _client_dir(spec: PointSpec, round_no: int, client: str) -> Path:
    return spec.round_dir(round_no) / "clients" / client.split("/")[-1]


def _train_round(spec: PointSpec, round_no: int, runner: Runner) -> int:
    for client in spec.clients:
        prev = (spec.round_dir(round_no - 1) / f"cluster-{spec.cluster_of(client)}"
                if round_no > 1 else None)
        code = runner(train_command(spec, client, round_no=round_no, cluster_dir=prev))
        if code != 0:
            print(f"round {round_no}: training {client} failed (exit {code})", file=sys.stderr)
            return code
    return 0


def _aggregate_round(spec: PointSpec, round_no: int) -> dict:
    stats = {}
    for cluster, members in spec.clusters:
        dirs = [_client_dir(spec, round_no, c) for c in members]
        weights = [json.loads((d / "manifest.json").read_text())["train"]["n_chunks"]
                   for d in dirs]
        start = (spec.round_dir(round_no - 1) / f"cluster-{cluster}" if round_no > 1 else None)
        stats[cluster] = server_step(start, [d / "adapter" for d in dirs], weights,
                                     alpha=spec.train_alpha, rank=spec.rank,
                                     out=spec.round_dir(round_no) / f"cluster-{cluster}")
        stats[cluster]["sample_weights"] = weights
    return stats


def _evaluate(spec: PointSpec, runner: Runner) -> tuple[int, dict]:
    last = spec.rounds
    # Score each client on the cluster it trained against: round (last-1)'s, or,
    # in a 1-round run, none at all (alpha 0 on round 1's cluster).
    trained_on, alpha = ((last - 1, spec.train_alpha) if last > 1 else (1, 0.0))
    per_client = {}
    for client in spec.clients:
        cluster_dir = spec.round_dir(trained_on) / f"cluster-{spec.cluster_of(client)}"
        cmd = eval_command(spec, client, cluster_dir, _client_dir(spec, last, client) / "adapter",
                           alpha=alpha)
        code = runner(cmd)
        if code != 0:
            print(f"eval of {client} failed (exit {code})", file=sys.stderr)
            return code, {}
        metrics_path = Path(cmd[cmd.index("--out-dir") + 1]) / "metrics.json"
        per_client[client] = json.loads(metrics_path.read_text())["in_project"]
    return 0, per_client


def _subprocess_runner(cmd: list[str]) -> int:
    return subprocess.run(cmd, check=False).returncode


def run_point(spec: PointSpec, runner: Runner = _subprocess_runner) -> int:
    """Train, aggregate and evaluate every round; 0 on success, else the failing exit code."""
    spec.out_dir.mkdir(parents=True, exist_ok=True)
    server_stats = {}
    for round_no in range(1, spec.rounds + 1):
        code = _train_round(spec, round_no, runner)
        if code != 0:
            return code
        server_stats[f"round{round_no}"] = _aggregate_round(spec, round_no)
    code, per_client = _evaluate(spec, runner)
    if code != 0:
        return code
    result = {**summarize(per_client), "mu": spec.mu, "seed": spec.seed, "rounds": spec.rounds,
              "train_alpha": spec.train_alpha, "eval_beta": spec.eval_beta, "dp": False,
              "server": server_stats}
    (spec.out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="one FedProx mu sweep point: chained rounds + eval")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--mu", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    try:
        spec = spec_from_config(config, mu=args.mu, seed=args.seed, out_dir=args.out_dir)
    except ValueError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    return run_point(spec)


if __name__ == "__main__":
    raise SystemExit(main())
