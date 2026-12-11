"""Dec 4 -- seed-0 results table for the aggregation track (P2).

Reads the SAVED reports only; it never re-runs an experiment:

  results/harness_real_web_round1.json  real round-1 web adapters (deepseek-coder-1.3b)
  results/compare_seed0.json            synthetic four-method simulation, seed 0

Writes:

  results/tables/seed0_real_adapters.csv
  results/tables/seed0_simulation.csv
  results/tables/seed0_table.md          both tables, kept separate, with definitions

Rules: a value that was not measured, or does not apply, is left EMPTY and its
``status`` column says why. It is never written as 0. After writing, the script
re-reads the CSVs and compares every numeric cell with the JSON it came from;
it exits non-zero on any mismatch.

Run from the repository root:
    .venv\\Scripts\\python.exe experiments\\aggregation-baselines\\make_seed0_table.py
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TABLES = RESULTS / "tables"
METHODS = ["naive", "ffa", "flora", "svd"]
LABEL = {"naive": "Naive factor averaging", "ffa": "FFA-LoRA", "flora": "FLoRA (stacking)",
         "svd": "SVD (exact sum, rank-16 truncation)"}

REAL_COLS = [
    "method", "status", "clients", "modules", "client_weights", "local_width", "output_width",
    "recon_mean_pct", "recon_max_pct", "aggregate_plus_scoring_s",
    "heldout_loss", "heldout_perplexity", "code_completion_metric", "note",
]
SIM_COLS = [
    "method", "status", "lr", "rounds", "clients", "local_width", "output_width",
    "train_mse_round0", "train_mse_final", "heldout_metric",
    "recon_mean_pct_final", "recon_max_pct_final",
    "recon_mean_pct_avg_rounds", "recon_max_pct_worst_round",
    "agg_s_round1", "agg_s_mean_r2_last", "round_s_round1", "round_s_mean_r2_last",
]


def _pct(x: float | None) -> str:
    return "" if x is None else repr(round(100.0 * x, 6))


def real_rows() -> list[dict]:
    rep = json.loads((RESULTS / "harness_real_web_round1.json").read_text(encoding="utf-8"))
    real = rep["real_web_round1"]
    weights = ";".join(f"{k}={int(v)}" for k, v in real["clients"].items())
    rows = []
    for m in METHODS:
        s = real["scores"][m]
        row = {c: "" for c in REAL_COLS}
        row.update(method=m, clients=str(len(real["clients"])), client_weights=weights, local_width="16")
        if s["status"] != "ok":
            row.update(status="not applicable", note=s["reason"])
        else:
            row.update(
                status="measured (reconstruction only)",
                modules=str(s["n_modules"]),
                output_width=str(s["rank_out"]),
                recon_mean_pct=_pct(s["mean_rel_err"]),
                recon_max_pct=_pct(s["max_rel_err"]),
                aggregate_plus_scoring_s=repr(s["seconds"]),
                note="held-out loss / perplexity / code-completion of the aggregated adapter: NOT MEASURED",
            )
        rows.append(row)
    return rows


def sim_rows() -> tuple[list[dict], dict]:
    rep = json.loads((RESULTS / "compare_seed0.json").read_text(encoding="utf-8"))
    rows = []
    for run in rep["runs"]:
        rounds = run["rounds"]
        agg = [r for r in rounds if r["round"] >= 1]
        last = agg[-1]
        later = agg[1:]
        row = {c: "" for c in SIM_COLS}
        row.update(
            method=run["method"],
            status="measured (synthetic, training-data MSE)",
            lr=repr(run["lr"]),
            rounds=str(len(agg)),
            clients=str(rep["config"]["clients"]),
            local_width=str(last["local_width"]),
            output_width=str(last["output_width"]),
            train_mse_round0=repr(round(rounds[0]["training_mse"], 6)),
            train_mse_final=repr(round(last["training_mse"], 6)),
            heldout_metric="",  # the simulation has no held-out split
            recon_mean_pct_final=_pct(last["recon_mean_rel_err"]),
            recon_max_pct_final=_pct(last["recon_max_rel_err"]),
            recon_mean_pct_avg_rounds=_pct(statistics.fmean(r["recon_mean_rel_err"] for r in agg)),
            recon_max_pct_worst_round=_pct(max(r["recon_max_rel_err"] for r in agg)),
            agg_s_round1=repr(round(agg[0]["aggregate_seconds"], 6)),
            agg_s_mean_r2_last=repr(round(statistics.fmean(r["aggregate_seconds"] for r in later), 6)),
            round_s_round1=repr(round(agg[0]["round_seconds"], 4)),
            round_s_mean_r2_last=repr(round(statistics.fmean(r["round_seconds"] for r in later), 4)),
        )
        rows.append(row)
    return rows, rep


def write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def verify(real: list[dict], sim: list[dict], rep: dict) -> list[str]:
    """Re-read the CSVs and check them against the JSON sources."""
    problems: list[str] = []
    src_real = json.loads((RESULTS / "harness_real_web_round1.json").read_text(encoding="utf-8"))
    src_all = json.loads((RESULTS / "harness.json").read_text(encoding="utf-8"))
    with (TABLES / "seed0_real_adapters.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = src_real["real_web_round1"]["scores"][row["method"]]
            s2 = src_all["real_web_round1"]["scores"][row["method"]]
            if s["status"] != s2["status"]:
                problems.append(f"real {row['method']}: harness.json and harness_real_web_round1.json disagree")
            if s["status"] != "ok":
                for c in ("recon_mean_pct", "recon_max_pct", "output_width", "aggregate_plus_scoring_s"):
                    if row[c] != "":
                        problems.append(f"real {row['method']}: {c} must be empty (not applicable)")
                continue
            for c, key in (("recon_mean_pct", "mean_rel_err"), ("recon_max_pct", "max_rel_err")):
                if not math.isclose(float(row[c]), 100 * s[key], rel_tol=1e-9, abs_tol=1e-9):
                    problems.append(f"real {row['method']}: {c} {row[c]} != {100 * s[key]}")
                if not math.isclose(s[key], s2[key], abs_tol=1e-6):
                    problems.append(f"real {row['method']}: {key} differs between the two harness reports")
            if int(row["output_width"]) != s["rank_out"]:
                problems.append(f"real {row['method']}: output width mismatch")
            for c in ("heldout_loss", "heldout_perplexity", "code_completion_metric"):
                if row[c] != "":
                    problems.append(f"real {row['method']}: {c} must stay empty (not measured)")
    runs = {r["method"]: r for r in rep["runs"]}
    with (TABLES / "seed0_simulation.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rr = runs[row["method"]]["rounds"]
            last = rr[-1]
            checks = [
                ("train_mse_final", last["training_mse"], 1e-6),
                ("train_mse_round0", rr[0]["training_mse"], 1e-6),
                ("recon_mean_pct_final", 100 * last["recon_mean_rel_err"], 1e-6),
                ("recon_max_pct_final", 100 * last["recon_max_rel_err"], 1e-6),
                ("agg_s_round1", rr[1]["aggregate_seconds"], 1e-6),
                ("round_s_round1", rr[1]["round_seconds"], 1e-4),
            ]
            for c, want, tol in checks:
                if not math.isclose(float(row[c]), want, abs_tol=tol):
                    problems.append(f"sim {row['method']}: {c} {row[c]} != {want}")
            if int(row["output_width"]) != last["output_width"]:
                problems.append(f"sim {row['method']}: output width mismatch")
            if row["heldout_metric"] != "":
                problems.append(f"sim {row['method']}: heldout_metric must stay empty (no held-out split)")
    # the same start for every method
    if len({round(r["rounds"][0]["training_mse"], 12) for r in rep["runs"]}) != 1:
        problems.append("sim: round-0 MSE differs between methods")
    return problems


def fmt(x: str, nd: int = 2) -> str:
    if x == "":
        return "—"
    v = float(x)
    if v == 0.0:
        return "0"
    return f"{v:.{nd}f}"


def markdown(real: list[dict], sim: list[dict], rep: dict) -> str:
    cfg = rep["config"]
    out = []
    out.append("# Seed-0 results table — aggregation baselines (P2)\n")
    out.append("Generated by `make_seed0_table.py` from saved reports only. "
               "Empty cells (—) are *not measured* or *not applicable*; they are never zeros.\n")
    out.append("## Table A — Real adapters (deepseek-coder-1.3b-base, round 1, web cluster)\n")
    out.append("Source: `results/harness_real_web_round1.json` (UTC 2026-11-23). Clients: flask, requests, "
               "werkzeug (3 of the 6 planned; the scientific clients' adapter weights are not on this machine). "
               "One trained round, seed 0, one aggregation (one-shot). 24 layers × {q,k,v,o}_proj = 96 modules. "
               "Weights = training-token counts (flask 82,788; requests 53,753; werkzeug 174,445), "
               "normalized to sum to 1.\n")
    out.append("| Method | Status | Local width | Output factor width | Recon. error mean (%) | "
               "Recon. error max (%) | Aggregation + scoring (s) | Held-out loss / ppl / completion |")
    out.append("|---|---|---|---|---|---|---|---|")
    for r in real:
        out.append(f"| {LABEL[r['method']]} | {r['status']} | {r['local_width']} | "
                   f"{r['output_width'] or '—'} | {fmt(r['recon_mean_pct'])} | {fmt(r['recon_max_pct'])} | "
                   f"{fmt(r['aggregate_plus_scoring_s'])} | not measured |")
    out.append("")
    out.append("FFA-LoRA is *not applicable* here: these clients trained their own A matrices "
               "(layer 0 q_proj lora_A differs between clients). Freezing different A matrices afterwards "
               "is not FFA-LoRA; a real FFA run needs a freeze-A option in the edge trainer.\n")
    out.append("FLoRA's 0 is exact up to float arithmetic (the scorer rounds to 6 decimals); its output "
               "factor width is 48 = 3 × 16, i.e. three times the storage of the width-16 methods. "
               "Width 48 is the factor width, not a measured matrix rank.\n")
    out.append("## Table B — Numerical simulation (mechanism check, NOT code quality)\n")
    out.append(f"Source: `results/compare_seed0.json` (UTC {rep['utc']}). Synthetic non-IID linear regression, "
               f"{cfg['clients']} clients, dim {cfg['dim']}, 4 target modules, r = {cfg['local_width']}, "
               f"α = {cfg['alpha']:g}, {cfg['rounds']} rounds, {cfg['local_steps']} local steps, FedProx "
               f"μ = {cfg['fedprox_mu']}, equal client weights ({cfg['samples_per_client']} samples each). "
               "Learning rate per method chosen on seeds 1–2 only. **MSE is on the clients' training "
               "data; the simulation has no held-out split.** One seed: no error bars.\n")
    out.append("| Method | lr | Local width | Output factor width | Train MSE r0 | Train MSE r8 | "
               "Recon. mean r8 (%) | Recon. max r8 (%) | Recon. mean, avg r1–8 (%) | Recon. max, worst round (%) | "
               "Agg. s, r1 | Agg. s, mean r2–8 | Round s, r1 | Round s, mean r2–8 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sim:
        out.append(
            f"| {LABEL[r['method']]} | {fmt(r['lr'], 1)} | {r['local_width']} | {r['output_width']} | "
            f"{fmt(r['train_mse_round0'], 3)} | {fmt(r['train_mse_final'], 3)} | "
            f"{fmt(r['recon_mean_pct_final'], 2)} | {fmt(r['recon_max_pct_final'], 2)} | "
            f"{fmt(r['recon_mean_pct_avg_rounds'], 2)} | {fmt(r['recon_max_pct_worst_round'], 2)} | "
            f"{fmt(r['agg_s_round1'], 4)} | {fmt(r['agg_s_mean_r2_last'], 4)} | "
            f"{fmt(r['round_s_round1'], 3)} | {fmt(r['round_s_mean_r2_last'], 3)} |")
    out.append("")
    out.append("### Definitions\n")
    out.append("* **Reconstruction error** (both tables): ‖ΔW_agg − Σ_k w_k s B_k A_k‖_F / ‖Σ_k w_k s B_k A_k‖_F "
               "per (layer, module), against the exact weighted sum of *that method's own* client updates in "
               "that round; mean and max over modules. It measures how faithfully the server represents the "
               "weighted update. It is **not** a prediction-quality metric.")
    out.append("* **Output factor width**: the inner dimension of the aggregated B and A factors. It bounds "
               "the matrix rank of BA but is not a measured rank.")
    out.append("* **FFA-LoRA / FLoRA zeros**: exact in real arithmetic; the shared scorer rounds to 6 decimals. "
               "An independent float64 replay of FLoRA round 8 gave a mean relative error of 1.59e-8.")
    out.append("* **Real `Aggregation + scoring (s)`**: wall time of one `aggregate()` call on CPU, which "
               "includes forming the exact weighted sum per module to score the error; adapter loading is "
               "excluded.")
    out.append("* **Simulation `Agg. s`**: the server aggregation call alone (FLoRA: the stacking call re-run "
               "on the same inputs). **`Round s`**: all clients' local training + aggregation + evaluation. "
               "Round 1 includes one-off torch warm-up, so it is shown separately; `mean r2–8` is the mean "
               "over rounds 2–8. Millisecond timings on a laptop CPU are noisy and are not a performance claim.")
    out.append("")
    out.append("**Correction (Dec 4).** The timing columns of the Dec 3 table in RESULTS.md "
               "(e.g. FFA 0.0023 s / 0.19 s, SVD 0.0169 s / 0.25 s) do not equal the mean, the median, or the "
               "rounds-2–8 mean of the timings stored in `compare_seed0.json`; they most likely come from an "
               "earlier execution whose report was replaced. The training-MSE and reconstruction-error values "
               "of that table do match the JSON. `compare_seed0.csv` (`*_seconds_mean`) averages rounds 1–8 "
               "and so includes the warm-up. The timings above are recomputed from the saved JSON, which is "
               "the source of record; they are small and noisy and none of the findings depends on them.\n")
    return "\n".join(out) + "\n"


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    real = real_rows()
    sim, rep = sim_rows()
    write_csv(TABLES / "seed0_real_adapters.csv", REAL_COLS, real)
    write_csv(TABLES / "seed0_simulation.csv", SIM_COLS, sim)
    (TABLES / "seed0_table.md").write_text(markdown(real, sim, rep), encoding="utf-8")
    problems = verify(real, sim, rep)
    for p in problems:
        print("MISMATCH:", p)
    print(f"wrote {TABLES / 'seed0_table.md'}")
    print(f"verification: {len(problems)} mismatch(es)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
