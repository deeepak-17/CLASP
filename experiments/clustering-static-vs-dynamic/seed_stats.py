"""Dec 15 -- statistics on the real static-vs-dynamic clustering runs, seeds 0 and 1.

Reads ONLY the saved run directories (results/real/<arm> for seed 0,
results/real_seed<s>/<arm> for seed s) and writes

* results/stats/paired_per_seed.csv   one row per (seed, client, comparison, metric)
* results/stats/across_seeds.csv      one row per (client, comparison, metric)
* results/stats/seed_stats.json       both tables + provenance and status
* reports/seed_stats.md               the readable report

Protocol (P5, services/evaluation/docs/P5_NonFederated_Baseline_Design.md, Statistics 1-5):

* Experimental unit: one training run (seed) of one arm. Rounds, clients and
  completion problems are NOT independent replicates and are never pooled as such.
* Pairing: static and dynamic, and round 0 (base) and round R, are scored on the
  identical held-out examples of the client (examples_sha256 and the
  (file, line, gold) list are checked equal before anything is paired).
* Comparisons, kept separate:
    - change from the base model: arm's served model after round R minus round 0
      (per arm);
    - dynamic minus static after round R.
* Per-example uncertainty (test-set variation, within one seed): paired bootstrap
  of the per-example difference, 10,000 resamples, seed 0, percentile 95% CI
  (evaluation.eval_harness.noise.paired_bootstrap_diff_ci); Cohen's d_z = mean /
  SD of the paired per-example differences; for exact match also the discordant
  counts (b better / a better), McNemar style.
* Across-seed variability (training variation): the per-seed differences'
  mean, SD and a t-interval with n - 1 degrees of freedom (n = 2: t = 12.706).
  With two seeds this interval is very wide and its SD rests on one degree of
  freedom; it is reported, not interpreted as a test.
* Combined (P5 step 3): per-example differences averaged over the available
  seeds first, then the paired bootstrap and d_z on those averages.
* Perplexity is a corpus-level value per client (no per-example scores were
  saved), so it gets the per-seed difference and the across-seed statistics only.
* Undefined values are written as empty cells with a reason, never as 0.
  No multiple-comparison correction: results are per-client and descriptive.

    .venv\\Scripts\\python.exe experiments\\clustering-static-vs-dynamic\\seed_stats.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from real_driver import pin_repo_packages, read_json, short  # noqa: E402

pin_repo_packages()
from evaluation.eval_harness.noise import paired_bootstrap_diff_ci  # noqa: E402

ARMS = ("static", "dynamic")
METRICS = {"exact_match": "EM", "edit_similarity": "ES", "perplexity": "PPL"}
# two-sided 95% t quantiles, df = n - 1 (scipy.stats.t.ppf(0.975, df))
T975 = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105}
N_RESAMPLES, BOOT_SEED = 10_000, 0


def seed_root(results: Path, seed: int) -> Path:
    return results / ("real" if seed == 0 else f"real_seed{seed}")


def load_eval(arm_dir: Path, rnd: int, client: str) -> dict | None:
    p = arm_dir / f"round_{rnd}" / "eval" / f"{short(client)}.json"
    done = arm_dir / f"round_{rnd}" / "eval" / "DONE.json"
    if not (p.exists() and done.exists()):
        return None
    return read_json(p)


def items(ev: dict) -> list[tuple]:
    return [(p["file"], p["line_no"], p["gold"]) for p in ev["predictions"]]


def per_example(ev: dict, metric: str) -> list[float]:
    return [float(p[metric]) for p in ev["predictions"]]


def scalar(ev: dict, metric: str) -> float:
    return float(ev["held_out_perplexity"] if metric == "perplexity" else ev[metric])


def d_z(diffs: list[float]) -> tuple[float | None, str]:
    if len(diffs) < 2:
        return None, "undefined: fewer than 2 paired examples"
    sd = statistics.stdev(diffs)
    m = statistics.fmean(diffs)
    if sd == 0:
        return None, ("undefined: every paired difference is 0" if m == 0 else
                      "undefined: every paired difference is identical (SD 0)")
    return m / sd, ""


def arm_status(results: Path, seed: int, rounds: int) -> dict:
    out = {}
    for arm in ARMS:
        d = seed_root(results, seed) / arm
        ident = d / "run_identity.json"
        if not ident.exists():
            out[arm] = {"state": "not started", "rounds_evaluated": -1}
            continue
        idn = read_json(ident)
        done = [t for t in range(0, rounds + 1)
                if (d / f"round_{t}" / "eval" / "DONE.json").exists()]
        out[arm] = {"state": "complete" if (d / "run_complete.json").exists() else "incomplete (not finished; resumable from checkpoints)",
                    "rounds_evaluated": max(done, default=-1),
                    "config_seed": idn["config"].get("seed"),
                    "training_seeds": [idn["config"]["local_training"]["seed"] + t - 1
                                       for t in range(1, rounds + 1)],
                    "kmeans_seed": idn["config"]["clustering"]["kmeans_seed"],
                    "matched_config_sha256": idn["matched_config_sha256"],
                    "config_sha256": idn["config_sha256"]}
    return out


def compare(a_ev: dict, b_ev: dict, metric: str) -> dict:
    """b minus a on the same client and examples."""
    row = {"a_value": scalar(a_ev, metric), "b_value": scalar(b_ev, metric)}
    row["diff"] = row["b_value"] - row["a_value"]
    row["n_examples"] = a_ev["n_examples"]
    if metric == "perplexity":
        row.update(ci_note="corpus-level value: no per-example interval",
                   dz_note="corpus-level value: no per-example effect size")
        return row
    a, b = per_example(a_ev, metric), per_example(b_ev, metric)
    diffs = [y - x for x, y in zip(a, b)]
    lo, hi = paired_bootstrap_diff_ci(a, b, n_resamples=N_RESAMPLES, seed=BOOT_SEED)
    dz, note = d_z(diffs)
    row.update(per_example_mean_diff=statistics.fmean(diffs), ci_lo=lo, ci_hi=hi, d_z=dz,
               dz_note=note, ci_note=("all paired differences are 0: the interval is [0, 0] "
                                      "by construction" if not any(diffs) else ""))
    if metric == "exact_match":
        row["b_better"] = sum(1 for x, y in zip(a, b) if y > x)
        row["a_better"] = sum(1 for x, y in zip(a, b) if x > y)
    return row


COMPARISONS = (  # name, (arm, round) of a, (arm, round) of b
    ("static_minus_base", ("static", 0), ("static", "R")),
    ("dynamic_minus_base", ("dynamic", 0), ("dynamic", "R")),
    ("dynamic_minus_static", ("static", "R"), ("dynamic", "R")),
)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--report", default=str(HERE / "reports" / "seed_stats.md"))
    args = ap.parse_args()
    results = Path(args.results)
    seeds = [int(s) for s in args.seeds.split(",")]
    R = args.rounds
    status = {s: arm_status(results, s, R) for s in seeds}
    usable = [s for s in seeds if all(status[s][a]["state"] == "complete" for a in ARMS)]
    missing = [s for s in seeds if s not in usable]

    # matched configs within each seed; identical non-seed config across seeds
    for s in usable:
        m = {a: status[s][a]["matched_config_sha256"] for a in ARMS}
        if m["static"] != m["dynamic"]:
            print(f"seed {s}: arms not matched; refusing")
            return 2
    ident0 = read_json(seed_root(results, usable[0]) / "static" / "run_identity.json") if usable else None
    clients = sorted(ident0["config"]["clients"]) if ident0 else []
    if len(usable) > 1:
        from real_driver import check_seed_matched
        for s in usable[1:]:
            for a in ARMS:
                c0 = read_json(seed_root(results, usable[0]) / a / "run_identity.json")["config"]
                cs = read_json(seed_root(results, s) / a / "run_identity.json")["config"]
                check_seed_matched(c0, cs)

    per_seed, evs = [], {}
    for s in usable:
        for a in ARMS:
            for t in (0, R):
                for k in clients:
                    evs[(s, a, t, k)] = load_eval(seed_root(results, s) / a, t, k)
    # pairing check: every evaluation of a client scored the same examples
    for k in clients:
        refs = {(s, a, t): evs[(s, a, t, k)] for s in usable for a in ARMS for t in (0, R)}
        shas = {v["examples_sha256"] for v in refs.values()}
        lists = {tuple(items(v)) for v in refs.values()}
        if len(shas) != 1 or len(lists) != 1:
            print(f"{k}: evaluations did not score identical examples; refusing to pair")
            return 2
    base_identical = {k: len({json.dumps([(p['pred'], p['exact_match'], p['edit_similarity'])
                                          for p in evs[(s, a, 0, k)]['predictions']])
                              for s in usable for a in ARMS}) == 1 for k in clients}

    for s in usable:
        for k in clients:
            for name, (aa, at), (ba, bt) in COMPARISONS:
                a_ev = evs[(s, aa, R if at == "R" else at, k)]
                b_ev = evs[(s, ba, R if bt == "R" else bt, k)]
                for metric in METRICS:
                    per_seed.append({"seed": s, "client": k, "comparison": name,
                                     "metric": METRICS[metric], "round": R,
                                     **compare(a_ev, b_ev, metric)})

    across = []
    for k in clients:
        for name, (aa, at), (ba, bt) in COMPARISONS:
            for metric in METRICS:
                rows = [r for r in per_seed if r["client"] == k and r["comparison"] == name
                        and r["metric"] == METRICS[metric]]
                ds = [r["diff"] for r in rows]
                row = {"client": k, "comparison": name, "metric": METRICS[metric], "round": R,
                       "n_seeds": len(ds), "seeds": ",".join(str(r["seed"]) for r in rows),
                       "n_examples": rows[0]["n_examples"] if rows else None}
                for r in rows:
                    row[f"diff_seed{r['seed']}"] = r["diff"]
                if len(ds) >= 2:
                    m, sd = statistics.fmean(ds), statistics.stdev(ds)
                    t = T975[len(ds) - 1]
                    row.update(seed_mean_diff=m, seed_sd=sd, seed_t_df=len(ds) - 1,
                               seed_ci_lo=m - t * sd / math.sqrt(len(ds)),
                               seed_ci_hi=m + t * sd / math.sqrt(len(ds)),
                               seed_note=("SD from 1 degree of freedom" if len(ds) == 2 else "")
                               + ("; the seeds gave identical differences (SD 0), which two "
                                  "seeds cannot distinguish from small variance" if sd == 0 else ""))
                else:
                    row.update(seed_note=f"across-seed statistics need >= 2 complete seeds; "
                                         f"have {len(ds)}")
                if metric != "perplexity" and rows:
                    a_list, b_list = [], []
                    for s in usable:
                        a_list.append(per_example(evs[(s, aa, R if at == "R" else at, k)], metric))
                        b_list.append(per_example(evs[(s, ba, R if bt == "R" else bt, k)], metric))
                    n = len(a_list[0])
                    a_avg = [statistics.fmean(x[i] for x in a_list) for i in range(n)]
                    b_avg = [statistics.fmean(x[i] for x in b_list) for i in range(n)]
                    diffs = [y - x for x, y in zip(a_avg, b_avg)]
                    lo, hi = paired_bootstrap_diff_ci(a_avg, b_avg, n_resamples=N_RESAMPLES,
                                                      seed=BOOT_SEED)
                    dz, note = d_z(diffs)
                    row.update(combined_mean_diff=statistics.fmean(diffs), combined_ci_lo=lo,
                               combined_ci_hi=hi, combined_d_z=dz, combined_dz_note=note)
                across.append(row)

    out = results / "stats"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("paired_per_seed.csv", per_seed), ("across_seeds.csv", across)):
        cols = list(dict.fromkeys(c for r in rows for c in r))
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    state = "COMPLETE" if not missing else "PARTIAL"
    payload = {"status": state, "seeds_requested": seeds, "seeds_used": usable,
               "seeds_missing": missing, "arm_status": status, "round": R,
               "base_model_eval_identical_across_seeds_and_arms": base_identical,
               "protocol": __doc__.split("Protocol")[1].split("    .venv")[0].strip(),
               "bootstrap": {"resamples": N_RESAMPLES, "seed": BOOT_SEED, "interval": "percentile 95%"},
               "per_seed": per_seed, "across_seeds": across}
    (out / "seed_stats.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md = report(payload, clients)
    Path(args.report).write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {out / 'paired_per_seed.csv'}\nwrote {out / 'across_seeds.csv'}\n"
          f"wrote {out / 'seed_stats.json'}\nwrote {args.report}")
    return 0


def f(x, nd=3, sign=True):
    if x is None or x == "":
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def report(p: dict, clients: list[str]) -> str:
    R, used = p["round"], p["seeds_used"]
    md = [f"# Static vs dynamic clustering — statistics on seeds {', '.join(map(str, p['seeds_requested']))} — {p['status']}", ""]
    md += ["## Run status", "", "| Seed | Arm | State | Rounds evaluated | Training seeds | k-means seed |",
           "|---|---|---|---|---|---|"]
    for s, arms in p["arm_status"].items():
        for a, v in arms.items():
            md.append(f"| {s} | {a} | {v['state']} | {v['rounds_evaluated']} | "
                      f"{v.get('training_seeds', '—')} | {v.get('kmeans_seed', '—')} |")
    if p["seeds_missing"]:
        md += ["", f"**Seeds {p['seeds_missing']} are not complete, so they are not used.** Every "
               "across-seed cell below is empty until they are; per-seed numbers come only from "
               f"seeds {used}. Re-run this script when the run finishes."]
    md += ["", "## How to read this", "",
           "- Unit: one training run (seed) of one arm. Rounds, clients and completion problems are "
           "not replicates and are not pooled as if they were.",
           "- Pairing: every comparison is on the identical held-out examples of the client "
           "(checked by `examples_sha256` and the example list).",
           "- *Per-example CI* (test-set variation within one seed): paired bootstrap, "
           f"{p['bootstrap']['resamples']} resamples, seed {p['bootstrap']['seed']}, percentile 95%. "
           "It says nothing about how much another training seed would change the result.",
           "- *Across seeds* (training variation): mean ± t-interval over seeds. With two seeds the "
           "SD has 1 degree of freedom and t = 12.71, so this interval is very wide; it is reported "
           "for completeness, not used as a test.",
           "- d_z = mean / SD of paired per-example differences; empty with a reason when the SD is 0.",
           "- Perplexity is one corpus-level value per client and run: no per-example interval.",
           "- client-requests has only 5 completion problems (two small held-out files); the "
           "others have 60. One problem = 0.2 EM for requests and 0.017 for the others.",
           "- No multiple-comparison correction; per-client results are descriptive. Nothing here is "
           "called significant, equivalent or 'within noise'."]
    for comp, title in (("static_minus_base", "Change from the base model — static arm"),
                        ("dynamic_minus_base", "Change from the base model — dynamic arm"),
                        ("dynamic_minus_static", "Dynamic minus static")):
        md += ["", f"## {title} (round {R} − {'round 0' if 'base' in comp else 'static, round ' + str(R)})", ""]
        md += ["| Client | n | Metric | " + " | ".join(f"seed {s} diff [per-example 95% CI]" for s in used)
               + " | seed mean ± SD (t-CI, df) | seeds-averaged diff [95% CI] | d_z (seeds-avg) | EM discordant (b/a) per seed |",
               "|---|---|---|" + "---|" * len(used) + "---|---|---|---|"]
        for k in clients:
            for m in ("EM", "ES", "PPL"):
                ps = {r["seed"]: r for r in p["per_seed"] if r["client"] == k and r["comparison"] == comp and r["metric"] == m}
                ac = next(r for r in p["across_seeds"] if r["client"] == k and r["comparison"] == comp and r["metric"] == m)
                cells = []
                for s in used:
                    r = ps[s]
                    ci = (f" [{f(r['ci_lo'])}, {f(r['ci_hi'])}]" if "ci_lo" in r else "")
                    cells.append(f"{f(r['diff'])}{ci}")
                if ac.get("seed_mean_diff") is not None:
                    sd = (f"{f(ac['seed_mean_diff'])} ± {f(ac['seed_sd'], sign=False)} "
                          f"([{f(ac['seed_ci_lo'])}, {f(ac['seed_ci_hi'])}], {ac['seed_t_df']})")
                else:
                    sd = "— (needs 2 seeds)"
                comb = (f"{f(ac['combined_mean_diff'])} [{f(ac['combined_ci_lo'])}, {f(ac['combined_ci_hi'])}]"
                        if ac.get("combined_mean_diff") is not None else "— (corpus-level)")
                dz = (f(ac["combined_d_z"], 2) if ac.get("combined_d_z") is not None
                      else ("—" + (f" ({ac['combined_dz_note']})" if ac.get("combined_dz_note") else "")))
                disc = ("; ".join(f"{ps[s]['b_better']}/{ps[s]['a_better']}" for s in used)
                        if m == "EM" else "")
                md.append(f"| {short(k)} | {ac['n_examples']} | {m} | " + " | ".join(cells)
                          + f" | {sd} | {comb} | {dz} | {disc} |")
    md += ["", "b/a: problems where the later/dynamic model (b) is exact and the earlier/static one "
           "(a) is not, and vice versa.",
           "", "Base-model evaluation identical across seeds and arms (greedy decoding, same examples): "
           + ", ".join(f"{short(k)} {'yes' if v else 'NO'}" for k, v in
                       p["base_model_eval_identical_across_seeds_and_arms"].items()) + "."]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    sys.exit(main())
