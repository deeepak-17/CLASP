"""P4 sweep analysis: read the result store, write the paper's tables and figures.

    alpha-beta : mean in-project metric per (alpha, beta) cell, averaged over clients
    mu         : mean +- sample std of the metric per FedProx mu, across seeds (and clients)

Reads what `registry.runs` writes: <store>/runs/<experiment>/<run_id>/run.json and
outputs/metrics.json (the `in_project` block from edge.completion_eval). Only
completed runs count; every other run is listed on stderr, never dropped silently.

    python experiments/analysis/sweep_tables.py alpha-beta --store .runtime/results \\
        --out docs/figures/alpha_beta.csv --plot docs/figures/alpha_beta.png
    python experiments/analysis/sweep_tables.py mu --store .runtime/results \\
        --out docs/figures/mu_curve.csv --plot docs/figures/mu_curve.png

Plotting needs matplotlib (present on Kaggle); the tables need only the stdlib.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

METRICS = ("edit_similarity", "exact_match", "perplexity")
POINT_KEYS = ("alpha", "beta", "mu", "client", "seed")
EXPERIMENTS = {"alpha-beta": "alpha-beta-sweep", "mu": "fedprox-mu-sweep"}
DEFAULT_STORE = ".runtime/results"


def _check_metric(metric: str) -> None:
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")


def _row_from_run(run_dir: Path) -> tuple[dict | None, str | None]:
    """One table row for a run, or the reason it cannot give one."""
    record = json.loads((run_dir / "run.json").read_text())
    if record.get("status") != "completed":
        return None, f"{run_dir.name} (status {record.get('status')})"
    metrics_path = run_dir / "outputs" / "metrics.json"
    if not metrics_path.exists():
        return None, f"{run_dir.name} (no outputs/metrics.json)"
    in_project = json.loads(metrics_path.read_text())["in_project"]
    point = record.get("point") or {}
    row = {k: point[k] for k in POINT_KEYS if k in point}
    row.setdefault("seed", record.get("manifest", {}).get("seed"))
    return {**row, **{m: in_project[m] for m in METRICS}}, None


def collect_points(store: str | Path, experiment: str) -> tuple[list[dict], list[str]]:
    """Rows for every completed run of `experiment`, and a note for each skipped run."""
    base = Path(store) / "runs" / experiment
    rows, skipped = [], []
    for run_json in sorted(base.glob("*/run.json")):
        row, reason = _row_from_run(run_json.parent)
        if row is None:
            skipped.append(reason)
        else:
            rows.append(row)
    return rows, skipped


def _grouped(rows: list[dict], keys: tuple[str, ...], metric: str) -> dict[tuple, list[float]]:
    _check_metric(metric)
    groups: dict[tuple, list[float]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row[metric])
    return groups


def alpha_beta_grid(rows: list[dict], metric: str) -> list[dict]:
    """Mean of `metric` per (alpha, beta), over clients; sorted by alpha then beta."""
    groups = _grouped(rows, ("alpha", "beta"), metric)
    return [{"alpha": a, "beta": b, "mean": statistics.fmean(v), "n": len(v)}
            for (a, b), v in sorted(groups.items())]


def mu_curve(rows: list[dict], metric: str) -> list[dict]:
    """Mean and sample std of `metric` per mu (std 0 for a single value)."""
    groups = _grouped(rows, ("mu",), metric)
    return [{"mu": mu, "mean": statistics.fmean(v),
             "std": statistics.stdev(v) if len(v) > 1 else 0.0, "n": len(v)}
            for (mu,), v in sorted(groups.items())]


def write_csv(table: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def plot_alpha_beta(table: list[dict], metric: str, out: Path) -> None:
    import matplotlib.pyplot as plt

    alphas = sorted({r["alpha"] for r in table})
    betas = sorted({r["beta"] for r in table})
    cell = {(r["alpha"], r["beta"]): r["mean"] for r in table}
    grid = [[cell.get((a, b), float("nan")) for a in alphas] for b in betas]
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    image = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
    ax.set_yticks(range(len(betas)), [f"{b:g}" for b in betas])
    ax.set_xlabel(r"$\alpha$ (cluster)")
    ax.set_ylabel(r"$\beta$ (client)")
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white", fontsize=7)
    fig.colorbar(image, ax=ax, label=metric.replace("_", " "))
    fig.tight_layout()
    fig.savefig(out, dpi=300)


def plot_mu(table: list[dict], metric: str, out: Path) -> None:
    import matplotlib.pyplot as plt

    # mu = 0 cannot sit on a log axis, so the x axis is categorical.
    labels = [f"{r['mu']:g}" for r in table]
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    ax.errorbar(range(len(table)), [r["mean"] for r in table],
                yerr=[r["std"] for r in table], marker="o", capsize=3)
    ax.set_xticks(range(len(table)), labels)
    ax.set_xlabel(r"FedProx $\mu$")
    ax.set_ylabel(metric.replace("_", " "))
    fig.tight_layout()
    fig.savefig(out, dpi=300)


TABLES = {"alpha-beta": (alpha_beta_grid, plot_alpha_beta), "mu": (mu_curve, plot_mu)}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep", choices=sorted(TABLES))
    ap.add_argument("--store", type=Path, default=Path(DEFAULT_STORE))
    ap.add_argument("--experiment", default=None, help="override the result-store experiment name")
    ap.add_argument("--metric", choices=METRICS, default="edit_similarity")
    ap.add_argument("--out", type=Path, required=True, help="CSV to write")
    ap.add_argument("--plot", type=Path, default=None, help="PNG/PDF figure to write")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    experiment = args.experiment or EXPERIMENTS[args.sweep]
    rows, skipped = collect_points(args.store, experiment)
    for note in skipped:
        print(f"skipped {note}", file=sys.stderr)
    if not rows:
        print(f"{experiment}: no completed runs with metrics in {args.store}", file=sys.stderr)
        return 1
    summarize, plot = TABLES[args.sweep]
    table = summarize(rows, args.metric)
    write_csv(table, args.out)
    if args.plot is not None:
        plot(table, args.metric, args.plot)
    print(f"{experiment}: {len(rows)} runs -> {args.out}"
          + (f", {args.plot}" if args.plot else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
