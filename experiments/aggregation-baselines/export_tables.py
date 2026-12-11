"""Export the aggregation-baseline results as flat, comparable CSV tables (P2, Tue Dec 1).

Reads the saved reports. It never re-runs an experiment:

  results/harness.json                  one-shot harness, synthetic (own A / shared A)
  results/harness_real_web_round1.json  one-shot harness, real round-1 web adapters
  results/ffa_sim.json                  simulation: ffa / naive / svd, 8 rounds, seeds 0-2
  results/flora_sim_seed0.json          simulation: flora, 5 rounds, seed 0
  services/edge/artifacts/round1/<client>/manifest.json
                                        held-out loss / perplexity of each real client's
                                        OWN adapter (before aggregation; reference only)

Writes to results/tables/:

  reconstruction_error.csv   relative Frobenius error of the aggregated update vs the
                             exact weighted sum of client updates (a nonnegative ratio;
                             value_percent = 100 x value)
  prediction_quality.csv     loss / perplexity metrics, kept apart from reconstruction
  coverage.csv               experiment group x method: what was measured, what is
                             missing, what is not applicable

Status is one of: measured | not applicable | missing. A missing or not-applicable
row has an EMPTY value, never 0. Every row carries an experiment_group. Only rows
in the same group share dataset, evaluation split, seeds, rounds and training
settings, so only those rows are comparable.

After writing, the script re-reads the CSVs and checks a sample of values against
the source JSON. It exits non-zero if any check fails.

Usage (from the repo root):
    .venv\\Scripts\\python.exe experiments\\aggregation-baselines\\export_tables.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE / "results"
ROUND1 = REPO / "services" / "edge" / "artifacts" / "round1"
METHODS = ("naive", "ffa", "flora", "svd")
COMMAND = r".venv\Scripts\python.exe experiments\aggregation-baselines\export_tables.py"

# One entry per comparable group: what is held fixed inside it.
GROUPS = {
    "G1-harness-synthetic-ownA": {
        "data": "synthetic random factors (no training data)",
        "eval_split": "n/a",
        "setting": "one-shot aggregation; 6 clients each with its own A; 64x64 modules; "
                   "weights 1..6; no training",
        "source": "harness.json",
    },
    "G2-harness-synthetic-sharedA": {
        "data": "synthetic random factors (no training data)",
        "eval_split": "n/a",
        "setting": "one-shot aggregation; 6 clients sharing one A; 64x64 modules; "
                   "weights 1..6; no training",
        "source": "harness.json",
    },
    "G3-harness-real-web-round1": {
        "data": "REAL: round-1 web-cluster adapters (deepseek-coder-1.3b, 24 layers, q/k/v/o)",
        "eval_split": "held_out (per-client code files)",
        "setting": "one-shot aggregation of 3 trained client adapters; weights = training tokens",
        "source": "harness_real_web_round1.json",
    },
    "G4-sim-8round-3seed": {
        "data": "synthetic toy regression (non-IID), 64-dim, 4 modules",
        "eval_split": "training data (no held-out split)",
        "setting": "8 rounds; seeds 0,1,2; 20 local steps; FedProx mu 0.01; "
                   "lr ffa 50 / naive 2 / svd 2 (best of per-method grid)",
        "source": "ffa_sim.json",
    },
    "G5-sim-flora-5round-seed0": {
        "data": "synthetic toy regression (non-IID), 64-dim, 4 modules",
        "eval_split": "training data (no held-out split)",
        "setting": "5 rounds; seed 0; 20 local steps; FedProx mu 0.01; lr 2.0 (untuned); "
                   "fresh width-16 adapters each round, merged into base",
        "source": "flora_sim_seed0.json",
    },
}

FIELDS = [
    "experiment_group", "data", "eval_split", "method", "seed", "round", "clients",
    "local_width", "output_width", "metric", "value", "unit", "value_percent",
    "status", "note", "source",
]


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _row(group: str, method: str, metric: str, value, *, seed="", rnd="", clients="",
         local_width="", output_width="", unit="", status="measured", note="", source=None):
    if status == "measured":
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            raise ValueError(f"{group}/{method}/{metric}: measured row without a finite value")
    else:
        value = None  # never let a placeholder 0 through
    g = GROUPS[group]
    return {
        "experiment_group": group, "data": g["data"], "eval_split": g["eval_split"],
        "method": method, "seed": seed, "round": rnd, "clients": clients,
        "local_width": local_width, "output_width": output_width, "metric": metric,
        "value": "" if value is None else repr(float(value)),
        "unit": unit,
        "value_percent": "" if value is None or unit != "fraction" else f"{100 * float(value):.6g}",
        "status": status, "note": note, "source": source or g["source"],
    }


# --- reconstruction error -------------------------------------------------------


def _harness_recon(group: str, scores: dict, *, clients: int, seed, rnd, note: str) -> list[dict]:
    rows = []
    for method in METHODS:
        s = scores.get(method)
        if s is None:
            for metric in ("mean_rel_err", "max_rel_err"):
                rows.append(_row(group, method, metric, None, seed=seed, rnd=rnd, clients=clients,
                                 local_width=16, unit="fraction", status="missing",
                                 note="method not in report"))
            continue
        for metric in ("mean_rel_err", "max_rel_err"):
            if s["status"] == "ok":
                rows.append(_row(group, method, metric, s[metric], seed=seed, rnd=rnd,
                                 clients=clients, local_width=16, output_width=s["rank_out"],
                                 unit="fraction", note=f"{note}; {s['n_modules']} modules"))
            else:
                rows.append(_row(group, method, metric, None, seed=seed, rnd=rnd, clients=clients,
                                 local_width=16, unit="fraction", status=s["status"],
                                 note=s.get("reason", "")))
    return rows


def reconstruction_rows() -> list[dict]:
    rows: list[dict] = []
    harness = _load("harness.json")
    rows += _harness_recon("G1-harness-synthetic-ownA", harness["synthetic_own_A"],
                           clients=6, seed=0, rnd="one-shot", note="untrained random factors")
    rows += _harness_recon("G2-harness-synthetic-sharedA", harness["synthetic_shared_A"],
                           clients=6, seed=0, rnd="one-shot", note="untrained random factors")

    real = _load("harness_real_web_round1.json")["real_web_round1"]
    seeds = sorted({_manifest(c).get("seed") for c in real["clients"]})
    rows += _harness_recon("G3-harness-real-web-round1", real["scores"],
                           clients=len(real["clients"]),
                           seed="/".join(str(s) for s in seeds), rnd=1,
                           note="training seed from client manifests")

    ffa = _load("ffa_sim.json")
    group = "G4-sim-8round-3seed"
    k = ffa["config"]["clients"]
    for run in ffa["runs"]:
        for r in run["rounds"][1:]:
            for metric, key in (("mean_rel_err", "agg_mean_rel_err"), ("max_rel_err", "agg_max_rel_err")):
                rows.append(_row(group, run["mode"], metric, r[key], seed=run["seed"],
                                 rnd=r["round"], clients=k, local_width=ffa["config"]["rank"],
                                 output_width=run["output_width"], unit="fraction"))
    missing_in_g4 = [m for m in METHODS if m not in ffa["config"]["modes"]]
    for m in missing_in_g4:
        for seed in ffa["config"]["seeds"]:
            for metric in ("mean_rel_err", "max_rel_err"):
                rows.append(_row(group, m, metric, None, seed=seed, rnd=f"1-{ffa['config']['rounds']}",
                                 clients=k, local_width=ffa["config"]["rank"], unit="fraction",
                                 status="missing", note="method not run in this setup"))

    flora = _load("flora_sim_seed0.json")
    group = "G5-sim-flora-5round-seed0"
    cfg = flora["config"]
    for r in flora["rounds"][1:]:
        rows.append(_row(group, "flora", "max_rel_err", r["reconstruction_rel_err"],
                         seed=cfg["seed"], rnd=r["round"], clients=cfg["clients"],
                         local_width=r["local_width"], output_width=r["output_factor_width"],
                         unit="fraction",
                         note="worst module; correction matrix rank "
                              f"{min(r['correction_matrix_rank'].values())} (factor width is not rank)"))
        rows.append(_row(group, "flora", "mean_rel_err", None, seed=cfg["seed"], rnd=r["round"],
                         clients=cfg["clients"], local_width=r["local_width"],
                         output_width=r["output_factor_width"], unit="fraction",
                         status="missing", note="run_flora_sim.py records only the worst module"))
    for m in METHODS:
        if m == "flora":
            continue
        for metric in ("mean_rel_err", "max_rel_err"):
            rows.append(_row(group, m, metric, None, seed=cfg["seed"], rnd=f"1-{cfg['rounds']}",
                             clients=cfg["clients"], local_width=cfg["local_width"],
                             unit="fraction", status="missing", note="method not run in this setup"))
    return rows


# --- prediction quality ---------------------------------------------------------


def _manifest(client: str) -> dict:
    path = ROUND1 / client / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def quality_rows() -> list[dict]:
    rows: list[dict] = []
    na = "no data or model: the harness aggregates random factors only"
    for group in ("G1-harness-synthetic-ownA", "G2-harness-synthetic-sharedA"):
        for m in METHODS:
            rows.append(_row(group, m, "prediction_quality", None, seed=0, rnd="one-shot",
                             clients=6, local_width=16, status="not applicable", note=na))

    group = "G3-harness-real-web-round1"
    real = _load("harness_real_web_round1.json")["real_web_round1"]
    n = len(real["clients"])
    for m in METHODS:
        s = real["scores"].get(m, {})
        for metric, unit in (("held_out_loss", "nats/token"), ("held_out_perplexity", "ppl"),
                             ("code_generation_metric", "")):
            if s.get("status") == "not applicable":
                status, note = "not applicable", "aggregation itself not applicable: " + s.get("reason", "")
            else:
                status, note = "missing", "aggregated adapter was never evaluated"
            rows.append(_row(group, m, metric, None, seed=0, rnd=1, clients=n, local_width=16,
                             output_width=s.get("rank_out", ""), unit=unit, status=status, note=note))
    # Reference only: each client's own adapter on its own held-out split.
    for client in real["clients"]:
        man = _manifest(client)
        res = man.get("results", {})
        for phase, label in (("base_held_out", "base model, no adapter"),
                             ("final_held_out", "client's own adapter, before aggregation")):
            for metric, key, unit in (("held_out_loss", "loss", "nats/token"),
                                      ("held_out_perplexity", "perplexity", "ppl")):
                v = res.get(phase, {}).get(key)
                rows.append(_row(
                    group, f"reference: {client} ({'base' if phase.startswith('base') else 'local'})",
                    metric, v, seed=man.get("seed", ""), rnd=1, clients=1,
                    local_width="" if phase.startswith("base") else 16, unit=unit,
                    status="measured" if v is not None else "missing",
                    note=f"{label}; {res.get(phase, {}).get('n_tokens', '?')} held-out tokens",
                    source=f"services/edge/artifacts/round1/{client}/manifest.json"))

    group = "G4-sim-8round-3seed"
    ffa = _load("ffa_sim.json")
    k = ffa["config"]["clients"]
    for run in ffa["runs"]:
        for r in run["rounds"]:
            rows.append(_row(group, run["mode"], "training_data_mse", r["post_agg_loss"],
                             seed=run["seed"], rnd=r["round"], clients=k,
                             local_width=ffa["config"]["rank"], output_width=run["output_width"],
                             unit="mse", note="aggregated model, mean over clients' training data"
                             + ("; round 0 = shared starting adapter" if r["round"] == 0 else "")))
    for m in METHODS:
        if m not in ffa["config"]["modes"]:
            for seed in ffa["config"]["seeds"]:
                rows.append(_row(group, m, "training_data_mse", None, seed=seed,
                                 rnd=f"0-{ffa['config']['rounds']}", clients=k,
                                 local_width=ffa["config"]["rank"], unit="mse",
                                 status="missing", note="method not run in this setup"))
        for seed in ffa["config"]["seeds"]:
            rows.append(_row(group, m, "held_out_mse", None, seed=seed, rnd=f"0-{ffa['config']['rounds']}",
                             clients=k, local_width=ffa["config"]["rank"], unit="mse",
                             status="missing", note="simulation has no held-out split"))

    group = "G5-sim-flora-5round-seed0"
    flora = _load("flora_sim_seed0.json")
    cfg = flora["config"]
    for r in flora["rounds"]:
        width = r.get("output_factor_width", "")
        rows.append(_row(group, "flora", "training_data_mse", r["post_merge_loss"], seed=cfg["seed"],
                         rnd=r["round"], clients=cfg["clients"], local_width=cfg["local_width"],
                         output_width=width, unit="mse",
                         note="merged model, mean over clients' training data"
                         + ("; round 0 = untouched base" if r["round"] == 0 else "")))
        if r["round"] > 0:
            rows.append(_row(group, "flora", "local_training_mse", r["mean_local_train_loss"],
                             seed=cfg["seed"], rnd=r["round"], clients=cfg["clients"],
                             local_width=cfg["local_width"], unit="mse",
                             note="mean over clients, last local step, before aggregation"))
    for m in METHODS:
        if m != "flora":
            rows.append(_row(group, m, "training_data_mse", None, seed=cfg["seed"],
                             rnd=f"0-{cfg['rounds']}", clients=cfg["clients"],
                             local_width=cfg["local_width"], unit="mse", status="missing",
                             note="method not run in this setup"))
        rows.append(_row(group, m, "held_out_mse", None, seed=cfg["seed"], rnd=f"0-{cfg['rounds']}",
                         clients=cfg["clients"], local_width=cfg["local_width"], unit="mse",
                         status="missing", note="simulation has no held-out split"))
    return rows


# --- coverage -------------------------------------------------------------------


def coverage_rows(recon: list[dict], quality: list[dict]) -> list[dict]:
    def status(rows, group, method):
        got = {r["status"] for r in rows if r["experiment_group"] == group and r["method"] == method}
        if not got:
            return "missing"
        if got == {"measured"}:
            return "measured"
        return "partial" if "measured" in got else "/".join(sorted(got))

    out = []
    for group, g in GROUPS.items():
        for m in METHODS:
            out.append({"experiment_group": group, "method": m, "data": g["data"],
                        "eval_split": g["eval_split"], "setting": g["setting"],
                        "reconstruction_error": status(recon, group, m),
                        "prediction_quality": status(quality, group, m)})
    return out


# --- write + verify -------------------------------------------------------------


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _one(rows, **key) -> dict:
    hits = [r for r in rows if all(str(r[k]) == str(v) for k, v in key.items())]
    if len(hits) != 1:
        raise AssertionError(f"expected one row for {key}, found {len(hits)}")
    return hits[0]


def verify(out_dir: Path) -> list[str]:
    """Re-read the CSVs and check them against the source JSON."""
    recon = _read(out_dir / "reconstruction_error.csv")
    qual = _read(out_dir / "prediction_quality.csv")
    harness, real_file = _load("harness.json"), _load("harness_real_web_round1.json")
    ffa, flora = _load("ffa_sim.json"), _load("flora_sim_seed0.json")
    checks: list[tuple[str, float, float]] = []

    def val(row):
        return float(row["value"])

    r = _one(recon, experiment_group="G1-harness-synthetic-ownA", method="svd", metric="max_rel_err")
    checks.append(("G1 svd max_rel_err", val(r), harness["synthetic_own_A"]["svd"]["max_rel_err"]))
    checks.append(("G1 svd output width", float(r["output_width"]), harness["synthetic_own_A"]["svd"]["rank_out"]))
    r = _one(recon, experiment_group="G3-harness-real-web-round1", method="naive", metric="mean_rel_err")
    checks.append(("G3 naive mean_rel_err", val(r), real_file["real_web_round1"]["scores"]["naive"]["mean_rel_err"]))
    checks.append(("G3 naive value_percent", float(r["value_percent"]),
                   100 * real_file["real_web_round1"]["scores"]["naive"]["mean_rel_err"]))
    r = _one(recon, experiment_group="G3-harness-real-web-round1", method="flora", metric="max_rel_err")
    checks.append(("G3 flora output width", float(r["output_width"]), 48))
    run = next(x for x in ffa["runs"] if x["mode"] == "naive" and x["seed"] == 2)
    r = _one(recon, experiment_group="G4-sim-8round-3seed", method="naive", seed=2, round=8, metric="mean_rel_err")
    checks.append(("G4 naive s2 r8 mean_rel_err", val(r), run["rounds"][8]["agg_mean_rel_err"]))
    run = next(x for x in ffa["runs"] if x["mode"] == "svd" and x["seed"] == 0)
    r = _one(qual, experiment_group="G4-sim-8round-3seed", method="svd", seed=0, round=8, metric="training_data_mse")
    checks.append(("G4 svd s0 r8 training MSE", val(r), run["rounds"][8]["post_agg_loss"]))
    r = _one(recon, experiment_group="G5-sim-flora-5round-seed0", method="flora", round=3, metric="max_rel_err")
    checks.append(("G5 flora r3 recon", val(r), flora["rounds"][3]["reconstruction_rel_err"]))
    checks.append(("G5 flora r3 width", float(r["output_width"]), flora["rounds"][3]["output_factor_width"]))
    r = _one(qual, experiment_group="G5-sim-flora-5round-seed0", method="flora", round=5, metric="training_data_mse")
    checks.append(("G5 flora r5 training MSE", val(r), flora["rounds"][5]["post_merge_loss"]))
    r = _one(qual, experiment_group="G3-harness-real-web-round1",
             method="reference: client-flask (local)", metric="held_out_perplexity")
    checks.append(("G3 flask local held-out ppl", val(r),
                   _manifest("client-flask")["results"]["final_held_out"]["perplexity"]))

    failures = [f"{name}: csv {a!r} != json {b!r}" for name, a, b in checks
                if not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)]

    # harness.json and the real-only rerun must agree on the real errors
    for m, s in real_file["real_web_round1"]["scores"].items():
        t = harness["real_web_round1"]["scores"][m]
        if s.get("mean_rel_err") != t.get("mean_rel_err") or s.get("max_rel_err") != t.get("max_rel_err"):
            failures.append(f"real {m}: harness.json and harness_real_web_round1.json disagree")

    # FFA on own-A clients must stay 'not applicable' with no value
    for g in ("G1-harness-synthetic-ownA", "G3-harness-real-web-round1"):
        r = _one(recon, experiment_group=g, method="ffa", metric="mean_rel_err")
        if r["status"] != "not applicable" or r["value"] != "":
            failures.append(f"{g} ffa should be 'not applicable' with an empty value, got {r}")
    # Every non-measured row is empty; every measured row has a value
    for name, rows in (("reconstruction", recon), ("quality", qual)):
        for row in rows:
            if (row["status"] == "measured") != (row["value"] != ""):
                failures.append(f"{name}: status/value mismatch in {row}")
    # A method that was not run stays 'missing', not silently dropped
    if _one(recon, experiment_group="G4-sim-8round-3seed", method="flora", seed=0,
            metric="mean_rel_err")["status"] != "missing":
        failures.append("G4 flora should be missing")
    return [f"{len(checks)} value checks"] + failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=RESULTS / "tables")
    args = ap.parse_args(argv)

    recon, qual = reconstruction_rows(), quality_rows()
    cov = coverage_rows(recon, qual)
    write_csv(args.out_dir / "reconstruction_error.csv", recon, FIELDS)
    write_csv(args.out_dir / "prediction_quality.csv", qual, FIELDS)
    write_csv(args.out_dir / "coverage.csv", cov, list(cov[0]))

    report = verify(args.out_dir)
    failures = report[1:]
    print(f"reconstruction_error.csv  {len(recon)} rows "
          f"({sum(r['status'] == 'measured' for r in recon)} measured)")
    print(f"prediction_quality.csv    {len(qual)} rows "
          f"({sum(r['status'] == 'measured' for r in qual)} measured)")
    print(f"coverage.csv              {len(cov)} rows (group x method)\n")
    print(f"{'group':30} {'method':6} {'reconstruction':15} {'quality'}")
    for c in cov:
        print(f"{c['experiment_group']:30} {c['method']:6} {c['reconstruction_error']:15} {c['prediction_quality']}")
    print(f"\nverify: {report[0]}, {len(failures)} failure(s)")
    for f in failures:
        print("  FAIL", f)
    print(f"wrote {args.out_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
