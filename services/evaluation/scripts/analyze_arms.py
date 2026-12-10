#!/usr/bin/env python3
"""Phase III P5 analysis: Base vs Local-only vs CLASP vs Centralized, per client.

Reads the result files each arm writes and produces one comparison:
  1. table: client x arm, edit similarity (ES) and exact match (EM), with n
  2. macro-average over the six clients (and without client-requests, 5 examples)
  3. the three planned gaps per client, PAIRED on identical held-out examples:
       personalization gain  B - A        (Local-only - Base)
       federation gain       CLASP - B    (CLASP - Local-only)   <- main claim
       privacy gap           C - CLASP    (Centralized - CLASP)
     each with a paired-bootstrap 95% CI (eval_harness.noise, 10,000 resamples,
     seed 0) and Cohen's d_z. A gap is computed only on examples both arms scored.

An arm whose file is not given (or not found) is reported as "pending"; nothing
is filled in or estimated. Mock / DEMO_TEST files are refused.

Inputs (all optional; the newest REAL file per arm is used when a path is not given):
  --base        results/base_model_eval/p5-base-*.json        (run_base_model_eval.py)
  --local       results/local_only/p5-local-only-*.json       (run_local_only.py)
  --centralized results/centralized/p5-centralized-*.json     (run_centralized.py)
  --clasp       CLASP results in the local-only layout, or rows [{client, example_id,
                edit_similarity, exact_match}] (from P1/P4; same evaluator required)

Usage::

    python scripts/analyze_arms.py --label seed0 --seed 0
    python scripts/analyze_arms.py --base results/base_model_eval/p5-base-50sample-....json --label demo
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import fmean, stdev

import _bootstrap  # noqa: F401

from evaluation.eval_harness.heldout_manifest import FEDERATION
from evaluation.eval_harness.noise import paired_bootstrap_diff_ci
from evaluation.utils.io_utils import write_json
from evaluation.utils.paths import project_paths
from evaluation.utils.timing import utc_timestamp

ROOT = project_paths().root
CLIENTS = [key for key, *_ in FEDERATION]
SMALL = "web/client-requests"                     # 5 canonical examples: flagged
ARMS = {"A": "Base", "B": "Local-only", "CLASP": "CLASP", "C": "Centralized"}
GAPS = [("personalization_gain", "B", "A"), ("federation_gain", "CLASP", "B"),
        ("privacy_gap", "C", "CLASP")]
GLOBS = {"A": "results/base_model_eval/p5-base-*.json", "B": "results/local_only/p5-local-only-*.json",
         "C": "results/centralized/p5-centralized-*.json"}

Scores = dict[str, dict[str, tuple[float, int]]]   # client -> example_id -> (ES, EM)


def load_arm(path: Path) -> tuple[Scores, dict]:
    """Per-example scores from any P5 result layout. Refuses mock results."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    prov = doc.get("provenance", "REAL") if isinstance(doc, dict) else "REAL"
    if prov not in ("REAL", "REAL_SMOKE"):
        raise SystemExit(f"{path}: provenance {prov!r} is not a real model result; refusing to analyse it")
    scores: Scores = {}

    def put(client: str, row: dict) -> None:
        key = next((k for k in CLIENTS if k == client or k.endswith("/" + client)), client)
        scores.setdefault(key, {})[row["example_id"]] = (float(row["edit_similarity"]), int(row["exact_match"]))

    if isinstance(doc, list):                                   # plain rows
        for row in doc:
            put(row["client"], row)
    elif "clients" in doc:                                      # local-only / centralized layout
        for key, entry in doc["clients"].items():
            for row in (entry.get("in_project") or {}).get("rows", []):
                put(key, row)
    else:                                                       # base-model layout
        for row in doc["rows"]:
            put(row["client"], row)
    meta = {"path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
            "provenance": prov, "run_id": doc.get("run_id") if isinstance(doc, dict) else None}
    return scores, meta


def newest(pattern: str, seed: int | None) -> Path | None:
    files = sorted(ROOT.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    for f in files:
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if doc.get("provenance") != "REAL":
            continue
        if seed is not None and "seed" in doc and doc["seed"] != seed:
            continue
        return f
    return None


def cohens_dz(diffs: list[float]) -> float | None:
    if len(diffs) < 2:
        return None
    sd = stdev(diffs)
    return None if sd == 0 else round(fmean(diffs) / sd, 3)


def summarize(arms: dict[str, Scores]) -> dict:
    table = {}
    for client in CLIENTS:
        row = {}
        for arm, scores in arms.items():
            ex = scores.get(client, {})
            row[arm] = ({"n": len(ex), "edit_similarity": round(fmean(v[0] for v in ex.values()), 6),
                         "exact_match": round(fmean(v[1] for v in ex.values()), 6)} if ex else None)
        table[client] = row

    def macro(arm: str, clients: list[str]) -> dict | None:
        cells = [table[c][arm] for c in clients if table[c].get(arm)]
        if len(cells) != len(clients):
            return None                                     # macro-average only over complete rows
        return {m: round(fmean(c[m] for c in cells), 6) for m in ("edit_similarity", "exact_match")}

    macro_all = {arm: macro(arm, CLIENTS) for arm in arms}
    macro_wo = {arm: macro(arm, [c for c in CLIENTS if c != SMALL]) for arm in arms}

    gaps: dict = {}
    for name, hi, lo in GAPS:
        if hi not in arms or lo not in arms:
            continue
        gaps[name] = {}
        for client in CLIENTS:
            a, b = arms[lo].get(client, {}), arms[hi].get(client, {})
            common = sorted(set(a) & set(b))
            if not common:
                gaps[name][client] = None
                continue
            out = {"n_paired": len(common)}
            for i, metric in enumerate(("edit_similarity", "exact_match")):
                base = [a[e][i] for e in common]
                cand = [b[e][i] for e in common]
                diffs = [y - x for x, y in zip(base, cand)]
                lo_ci, hi_ci = paired_bootstrap_diff_ci(base, cand)
                out[metric] = {"diff": round(fmean(diffs), 6), "ci95": [round(lo_ci, 6), round(hi_ci, 6)],
                               "excludes_zero": lo_ci > 0 or hi_ci < 0, "cohens_dz": cohens_dz(diffs)}
            gaps[name][client] = out
    return {"table": table, "macro": macro_all, "macro_without_requests": macro_wo, "gaps": gaps}


def fmt(cell: dict | None, metric: str) -> str:
    return "pending" if cell is None else f"{cell[metric]:.4f}"


def write_report(doc: dict, path: Path) -> None:
    L = [f"# CLASP-P5 · Arm comparison ({doc['label']})", "",
         f"Generated {doc['created_at']} by `scripts/analyze_arms.py`. Unit = client; "
         "macro-average weights the six clients equally.", "", "## Inputs", "",
         "| Arm | Status | File |", "|---|---|---|"]
    for arm, name in ARMS.items():
        meta = doc["arms"].get(arm)
        L.append(f"| {name} | {meta['provenance'] if meta else 'pending'} | "
                 f"{('`' + meta['path'] + '`') if meta else 'not yet available'} |")
    for metric, title in (("edit_similarity", "Edit similarity (primary)"), ("exact_match", "Exact match")):
        L += ["", f"## {title}", "", "| Client | n | " + " | ".join(ARMS[a] for a in ARMS) + " |",
              "|---|---|" + "---|" * len(ARMS)]
        for client in CLIENTS:
            row = doc["summary"]["table"][client]
            n = max((c["n"] for c in row.values() if c), default=0)
            flag = " ⚠" if client == SMALL else ""
            L.append(f"| {client.split('/')[1]}{flag} | {n} | " +
                     " | ".join(fmt(row.get(a), metric) for a in ARMS) + " |")
        for label, key in (("**macro-average**", "macro"), ("macro w/o requests", "macro_without_requests")):
            vals = doc["summary"][key]
            L.append(f"| {label} | | " + " | ".join(
                "pending" if not vals.get(a) else f"{vals[a][metric]:.4f}" for a in ARMS) + " |")
    L += ["", "## Paired gaps (95% bootstrap CI over identical examples)", ""]
    if not doc["summary"]["gaps"]:
        L.append("No gap can be computed yet: each gap needs both of its arms (see Inputs).")
    for name, per_client in doc["summary"]["gaps"].items():
        L += [f"### {name.replace('_', ' ')}", "", "| Client | n paired | ΔES | 95% CI | d_z | ΔEM | 95% CI |",
              "|---|---|---|---|---|---|---|"]
        for client, g in per_client.items():
            if g is None:
                L.append(f"| {client.split('/')[1]} | 0 | pending | | | | |")
                continue
            es, em = g["edit_similarity"], g["exact_match"]
            star = lambda m: " *" if m["excludes_zero"] else ""  # noqa: E731
            L.append(f"| {client.split('/')[1]} | {g['n_paired']} | {es['diff']:+.4f}{star(es)} | "
                     f"[{es['ci95'][0]:+.4f}, {es['ci95'][1]:+.4f}] | {es['cohens_dz']} | "
                     f"{em['diff']:+.4f}{star(em)} | [{em['ci95'][0]:+.4f}, {em['ci95'][1]:+.4f}] |")
        L.append("")
    L += ["`*` = the 95% CI excludes zero. Gaps inside the CI are \"no evidence of a difference\" "
          "(design note §6). ⚠ client-requests has only 5 examples."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base")
    ap.add_argument("--local")
    ap.add_argument("--centralized")
    ap.add_argument("--clasp")
    ap.add_argument("--seed", type=int, help="pick the newest REAL file of this seed when a path is not given")
    ap.add_argument("--label", default="seed0")
    args = ap.parse_args()

    paths = {"A": args.base, "B": args.local, "C": args.centralized, "CLASP": args.clasp}
    arms: dict[str, Scores] = {}
    metas: dict[str, dict] = {}
    for arm, given in paths.items():
        path = Path(given) if given else (newest(GLOBS[arm], args.seed) if arm in GLOBS else None)
        if path is None:
            print(f"{ARMS[arm]}: pending (no result file)")
            continue
        arms[arm], metas[arm] = load_arm(path.resolve())
        print(f"{ARMS[arm]}: {metas[arm]['path']}")
    if not arms:
        print("no arm has results yet")
        return 1

    doc = {"label": args.label, "created_at": utc_timestamp(), "arms": metas,
           "summary": summarize(arms)}
    out = ROOT / "results" / "analysis" / f"p5-arms-{args.label}.json"
    write_json(out, doc)
    with (out.with_suffix(".csv")).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["client", "arm", "n", "edit_similarity", "exact_match"])
        for client, row in doc["summary"]["table"].items():
            for arm, cell in row.items():
                if cell:
                    w.writerow([client, ARMS[arm], cell["n"], cell["edit_similarity"], cell["exact_match"]])
    report = ROOT / "reports" / f"p5_arms_{args.label}_report.md"
    write_report(doc, report)
    print(f"results: {out.relative_to(ROOT)} (+ .csv)\nreport:  {report.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
