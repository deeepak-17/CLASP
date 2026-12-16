"""Export the REAL static-vs-dynamic comparison from the saved run directories.

Reads only what run_real.py saved under results/real/<arm>/ and writes:

* results/real/comparison_rounds.csv  one row per (arm, round, client): held-out
  exact match / edit similarity / loss / perplexity of the model the client is
  SERVED after that round, membership, re-clustering decision, timings, and --
  in separate, clearly named columns -- the client's training metrics;
* results/real/comparison.json        the same plus per-arm decisions/provenance;
* reports/real_comparison.md          the readable table (small, committed).

Refuses to export an arm that is not complete, or two arms whose configs differ
in anything but clustering.mode. Seed 0, one run per arm: no error bars.

    .venv\\Scripts\\python.exe experiments\\clustering-static-vs-dynamic\\export_real.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from real_driver import read_json, short  # noqa: E402

ARMS = ("static", "dynamic")


def load_arm(root: Path, arm: str) -> dict:
    d = root / arm
    ident = read_json(d / "run_identity.json")
    complete = (d / "run_complete.json").exists()
    rounds = int(ident["rounds"])
    clients = sorted(ident["config"]["clients"])
    rows, decisions, aggregates = [], {}, {}
    for t in range(0, rounds + 1):
        rdir = d / f"round_{t}"
        if not (rdir / "eval" / "DONE.json").exists():
            break
        rec = read_json(rdir / "recluster" / "DONE.json") if t else None
        agg = read_json(rdir / "aggregate" / "DONE.json") if t else None
        ev_done = read_json(rdir / "eval" / "DONE.json")
        if rec:
            decisions[t] = {k: rec[k] for k in ("decision", "reason", "due", "moved",
                                                 "assignment_before", "assignment_after")}
            decisions[t]["similarity"] = (rec["record"] or {}).get("similarity")
            decisions[t]["clients_clustered"] = (rec["record"] or {}).get("clients_clustered")
            decisions[t]["cluster_seconds"] = rec["cluster_seconds"]
        if agg:
            aggregates[t] = {c: {k: v.get(k) for k in ("contributors", "weights_normalized",
                                                       "reconstruction_error_mean",
                                                       "reconstruction_error_max", "sha256",
                                                       "aggregate_seconds", "kept_previous")}
                             for c, v in agg["clusters"].items()}
        for k in clients:
            ev = read_json(rdir / "eval" / f"{short(k)}.json")
            row = {"arm": arm, "round": t, "client": k,
                   "train_cluster": rec["assignment_before"][k] if rec else None,
                   "served_cluster": rec["assignment_after"][k] if rec else "base",
                   "moved_after_round": bool(rec and k in rec["moved"]),
                   "heldout_exact_match": ev["exact_match"],
                   "heldout_edit_similarity": ev["edit_similarity"],
                   "heldout_loss": ev["held_out_loss"],
                   "heldout_perplexity": ev["held_out_perplexity"],
                   "heldout_tokens": ev["held_out_tokens"], "n_examples": ev["n_examples"],
                   "examples_sha256": ev["examples_sha256"],
                   "served_adapter_sha256": ev["adapter_sha256"],
                   "eval_seconds_client": ev["timings"]["client_total_seconds"],
                   "eval_seconds_round": ev_done["eval_seconds"]}
            if t:
                tr = read_json(rdir / "train" / short(k) / "DONE.json")
                man = read_json(rdir / "train" / short(k) / "manifest.json")
                res = man["results"]
                row.update({
                    "train_seed": tr["seed"], "train_tokens": tr["training_tokens"],
                    "train_start_sha256": tr["start_sha256"],
                    "residual_sha256": tr["adapter_sha256"],
                    "train_loss_first_window": res.get("first_window"),
                    "train_loss_last_window": res.get("last_window"),
                    "train_optimizer_steps": res.get("optimizer_steps"),
                    "train_max_grad_norm": res.get("max_grad_norm"),
                    "train_seconds_loop": res.get("wall_seconds"),
                    "train_seconds_process": tr["wall_seconds"],
                    "train_peak_vram_gb": man["hardware"]["peak_vram_gb"],
                    # held-out, but of the client's LOCAL model (base + C_{t-1} + d_k),
                    # before aggregation; reported apart from the served model
                    "local_model_heldout_perplexity": (res.get("final_held_out") or {}).get("perplexity"),
                    "aggregate_seconds_cluster": agg["clusters"][rec["assignment_before"][k]].get("aggregate_seconds"),
                    "cluster_seconds": rec["cluster_seconds"],
                })
            rows.append(row)
    return {"arm": arm, "identity": ident, "complete": complete, "rows": rows,
            "decisions": decisions, "aggregates": aggregates, "clients": clients,
            "rounds_done": max((r["round"] for r in rows), default=-1)}


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0,
                    help="run seed: 0 -> results/real, s -> results/real_seed<s> (paths and label)")
    ap.add_argument("--root", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="export a partial table (labelled INCOMPLETE) for monitoring")
    args = ap.parse_args()
    sfx = "" if args.seed == 0 else f"_seed{args.seed}"
    root = Path(args.root or HERE / "results" / f"real{sfx}")
    args.report = args.report or str(HERE / "reports" / f"real_comparison{sfx}.md")
    arms = {a: load_arm(root, a) for a in ARMS if (root / a / "run_identity.json").exists()}
    if set(arms) != set(ARMS):
        print(f"missing arm(s): {set(ARMS) - set(arms)}")
        if not args.allow_incomplete:
            return 2
    incomplete = [a for a, v in arms.items() if not v["complete"]]
    if incomplete and not args.allow_incomplete:
        print(f"incomplete arm(s): {incomplete}; refusing to export a final table")
        return 2
    wrong = {a: v["identity"]["config"].get("seed") for a, v in arms.items()
             if v["identity"]["config"].get("seed") != args.seed}
    if wrong:
        print(f"{root} holds config seed(s) {wrong}, not --seed {args.seed}; refusing")
        return 2
    if len(arms) == 2:
        m = {a: v["identity"]["matched_config_sha256"] for a, v in arms.items()}
        if m["static"] != m["dynamic"]:
            print("arms were not run from matched configs; refusing")
            return 2

    rows = [r for v in arms.values() for r in v["rows"]]
    cols = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k)
                  if k in rows[-1] else 999)
    with open(root / "comparison_rounds.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    (root / "comparison.json").write_text(json.dumps(
        {a: {k: v[k] for k in ("complete", "decisions", "aggregates", "rounds_done")} |
         {"config": v["identity"]["config"],
          "matched_config_sha256": v["identity"]["matched_config_sha256"]}
         for a, v in arms.items()}, indent=2, default=str), encoding="utf-8")

    by = {(r["arm"], r["round"], r["client"]): r for r in rows}
    clients = next(iter(arms.values()))["clients"]
    # Headline round: the last round every arm with results has evaluated; per-round tables
    # run to the furthest round any arm reached (missing cells print as "—").
    started = [v["rounds_done"] for v in arms.values() if v["rounds_done"] >= 0]
    last = min(started, default=0)
    furthest = max(started, default=0)
    cfg0 = next(iter(arms.values()))["identity"]["config"]
    done_txt = ", ".join(f"{a} {v['rounds_done']}" if v["rounds_done"] >= 0 else f"{a} none yet"
                         for a, v in arms.items())
    # problem counts come from the evaluations, not the config cap (requests has fewer)
    n_ex = {k: by[(a, 0, k)]["n_examples"] for a in arms for k in clients if (a, 0, k) in by}
    common_n = max(set(n_ex.values()), key=list(n_ex.values()).count) if n_ex else cfg0["eval_settings"]["max_examples"]
    odd_n = [f"{short(k)}: {n}" for k, n in n_ex.items() if n != common_n]
    n_txt = f"{common_n} completion problems per client" + (f" ({', '.join(odd_n)})" if odd_n else "")
    status = "COMPLETE" if not incomplete and len(arms) == 2 else "INCOMPLETE (monitoring export)"
    md = [f"# Real static vs dynamic clustering — seed {args.seed} — {status}", "",
          f"{cfg0['base_model']} (NF4), LoRA r{cfg0['lora']['r']}/α{cfg0['lora']['alpha']} on "
          f"{'/'.join(m.split('_')[0] for m in cfg0['lora']['target_modules'])}, "
          f"{cfg0['local_training']['max_steps']} local steps, lr {cfg0['local_training']['lr']}, "
          f"FedProx μ {cfg0['local_training']['fedprox_mu']}, per-cluster SVD (rank "
          f"{cfg0['lora']['r']}, token weights), {len(cfg0['clients'])} clients, "
          f"{n_txt}, rounds completed: {done_txt}. "
          "All quality numbers are on each client's **held-out** files (never trained on), "
          f"for the cluster model the client is served after the round. Seed {args.seed}, one run per "
          f"arm: no error bars here; one completion problem is 1/{common_n} = {1 / common_n:.3f} EM. "
          "Statistics across seeds: reports/seed_stats.md.", ""]
    md += [f"## Held-out results after round {last} (round 0 = base model)", "",
           "| Client | EM r0 | EM static | EM dynamic | ES r0 | ES static | ES dynamic | "
           "PPL r0 | PPL static | PPL dynamic | served cluster (static / dynamic) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in clients:
        r0 = by.get(("static", 0, k)) or by.get(("dynamic", 0, k))
        s = by.get(("static", last, k))
        dy = by.get(("dynamic", last, k))
        md.append(f"| {k} | {fmt(r0['heldout_exact_match'])} | {fmt(s and s['heldout_exact_match'])} | "
                  f"{fmt(dy and dy['heldout_exact_match'])} | {fmt(r0['heldout_edit_similarity'])} | "
                  f"{fmt(s and s['heldout_edit_similarity'])} | {fmt(dy and dy['heldout_edit_similarity'])} | "
                  f"{fmt(r0['heldout_perplexity'])} | {fmt(s and s['heldout_perplexity'])} | "
                  f"{fmt(dy and dy['heldout_perplexity'])} | {s and s['served_cluster']} / "
                  f"{dy and dy['served_cluster']} |")
    for metric, nd in (("heldout_exact_match", 3), ("heldout_edit_similarity", 3),
                       ("heldout_perplexity", 3)):
        md += ["", f"## {metric} by round", "", "| Client | Arm | " +
               " | ".join(f"r{t}" for t in range(0, furthest + 1)) + " |",
               "|---|---|" + "---|" * (furthest + 1)]
        for k in clients:
            for a in arms:
                md.append(f"| {k} | {a} | " + " | ".join(
                    fmt(by[(a, t, k)][metric], nd) if (a, t, k) in by else "—"
                    for t in range(0, furthest + 1)) + " |")
    if len(arms) == 2 and last > 0:
        md += ["", f"## Dynamic minus static after round {last}", "",
               "Positive EM/ES differences and negative perplexity differences favour the dynamic arm.", "",
               "| Client | EM D−S | problems | ES D−S | PPL D−S | served (static / dynamic) |",
               "|---|---|---|---|---|---|"]
        for k in clients:
            s, dy = by.get(("static", last, k)), by.get(("dynamic", last, k))
            if not (s and dy):
                continue
            n = s["n_examples"]
            dem = dy["heldout_exact_match"] - s["heldout_exact_match"]
            md.append(f"| {k} | {dem:+.3f} | {round(dem * n):+d} of {n} | "
                      f"{dy['heldout_edit_similarity'] - s['heldout_edit_similarity']:+.3f} | "
                      f"{dy['heldout_perplexity'] - s['heldout_perplexity']:+.3f} | "
                      f"{s['served_cluster']} / {dy['served_cluster']} |")
    md += ["", "## Membership and re-clustering decisions", "",
           "| Arm | Round | Decision | Moved | Reason |", "|---|---|---|---|---|"]
    for a, v in arms.items():
        for t, dec in sorted(v["decisions"].items()):
            md.append(f"| {a} | {t} | {dec['decision']} | {dec['moved'] or '—'} | {dec['reason']} |")
    for a, v in arms.items():
        for t, dec in sorted(v["decisions"].items()):
            if dec.get("similarity"):
                names = [short(c) for c in dec["clients_clustered"]]
                md += ["", f"Cosine similarity of round-{t} updates ({a} arm):", "",
                       "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
                for n, row in zip(names, dec["similarity"]):
                    md.append(f"| {n} | " + " | ".join(f"{x:.3f}" for x in row) + " |")
    md += ["", "## Timings (seconds, summed over clients)", "",
           "| Arm | Round | train (process) | aggregate | cluster | eval |", "|---|---|---|---|---|---|"]
    for a in arms:
        for t in range(1, furthest + 1):
            rs = [by[(a, t, k)] for k in clients if (a, t, k) in by]
            if not rs:
                continue
            agg = arms[a]["aggregates"].get(t, {})
            md.append(f"| {a} | {t} | {sum(r['train_seconds_process'] for r in rs):.0f} | "
                      f"{sum((x.get('aggregate_seconds') or 0) for x in agg.values()):.1f} | "
                      f"{rs[0]['cluster_seconds']:.2f} | {rs[0]['eval_seconds_round']:.0f} |")
    loops = sorted(r["train_seconds_loop"] for r in rows if r.get("train_seconds_loop"))
    if loops:
        med = loops[len(loops) // 2]
        slow = [r for r in rows if (r.get("train_seconds_loop") or 0) > 5 * med]
        md += ["", f"Timings are wall-clock (median training loop {med:.0f} s per client)."]
        for r in slow:
            md.append(f"Outlier: {r['arm']} round {r['round']} {short(r['client'])} training loop "
                      f"{r['train_seconds_loop']:.0f} s with {r['train_optimizer_steps']} optimizer steps "
                      "(the same step count as every other job): the wall-clock time most likely includes a "
                      "period when the laptop was asleep, so this timing is not compute time; the trained result is unaffected.")
    md += ["", "Training metrics (train-loss windows, local-model held-out perplexity) are in "
           f"`results/{root.name}/comparison_rounds.csv` under `train_*` / `local_model_*` columns and are "
           "not used for any quality claim above."]
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out}\nwrote {root / 'comparison_rounds.csv'}\nwrote {root / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
