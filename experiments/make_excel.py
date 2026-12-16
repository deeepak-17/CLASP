"""Excel workbooks for finished P2 experiments, built only from saved result files.

    .venv\\Scripts\\python.exe experiments\\make_excel.py            # all workbooks
    .venv\\Scripts\\python.exe experiments\\make_excel.py clustering # one of: aggregation, clustering, mechanism

Every workbook has a README sheet (source files, status, caveats), raw data sheets copied from
the saved CSV/JSON, and summary sheets whose derived columns are Excel formulas over the raw
values. Missing values stay empty (never 0). Excel recalculates the formulas when the file opens.
The clustering workbook includes only rounds whose evaluation is complete and labels a
run that has not finished as PARTIAL.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
AGG = ROOT / "aggregation-baselines"
CLU = ROOT / "clustering-static-vs-dynamic"

FONT = Font(name="Arial", size=10)
BOLD = Font(name="Arial", size=10, bold=True)
HEAD = Font(name="Arial", size=10, bold=True, color="FFFFFF")
TITLE = Font(name="Arial", size=13, bold=True)
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
NOTE_FILL = PatternFill("solid", fgColor="FFF2CC")


# ---------------------------------------------------------------- helpers
def num(v):
    """CSV text -> float/int where possible; '' -> None (empty cell, never 0)."""
    if v is None:
        return None
    if isinstance(v, (int, float, bool)):
        return v
    s = str(v).strip()
    if s == "":
        return None
    if s in ("True", "False"):
        return s == "True"
    try:
        f = float(s)
        return int(f) if f.is_integer() and "." not in s and "e" not in s.lower() else f
    except ValueError:
        return s


def read_csv(path: Path) -> tuple[list[str], list[list]]:
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], [[num(v) for v in r] for r in rows[1:]]


def table(ws, header, rows, start_row=1, fmt=None, widths=None):
    """Write a header + rows table; fmt maps column name -> number format."""
    fmt = fmt or {}
    for j, h in enumerate(header, 1):
        c = ws.cell(start_row, j, h)
        c.font, c.fill = HEAD, HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for i, row in enumerate(rows, start_row + 1):
        for j, v in enumerate(row, 1):
            c = ws.cell(i, j, v)
            c.font = FONT
            f = fmt.get(header[j - 1])
            if f:
                c.number_format = f
    ws.freeze_panes = ws.cell(start_row + 1, 2)
    for j, h in enumerate(header, 1):
        w = (widths or {}).get(h)
        if w is None:
            longest = max([len(str(h))] + [len(str(r[j - 1])) for r in rows if j - 1 < len(r) and r[j - 1] is not None])
            w = min(max(10, longest + 2), 48)
        ws.column_dimensions[get_column_letter(j)].width = w
    return start_row + len(rows)


def readme(ws, title, lines):
    if ws.title == "Sheet":
        ws.title = "README"
    ws["A1"] = title
    ws["A1"].font = TITLE
    r = 3
    for key, val in lines:
        a, b = ws.cell(r, 1, key), ws.cell(r, 2, val)
        a.font, b.font = BOLD, FONT
        b.alignment = Alignment(wrap_text=True, vertical="top")
        if key.upper().startswith(("STATUS", "CAVEAT", "NOT ")):
            a.fill = b.fill = NOTE_FILL
        r += 1
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 110


def save(wb: Workbook, path: Path):
    wb.calculation.fullCalcOnLoad = True  # openpyxl stores no cached values
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                if c.font is None or c.font.name != "Arial":
                    c.font = Font(name="Arial", size=c.font.size or 10, bold=c.font.bold, color=c.font.color)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    print("wrote", path.relative_to(ROOT.parent))


def generated() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M") + " by experiments/make_excel.py"


# ---------------------------------------------------------------- aggregation baselines
def aggregation():
    t = AGG / "results" / "tables"
    wb = Workbook()
    readme(wb.active, "P2 — Aggregation baselines, seed 0 (naive, FFA-LoRA, FLoRA, SVD)", [
        ("Status", "COMPLETE for seed 0 (Dec 3–4, 2026). Seeds 1–2 not run yet (plan: Dec 14+)."),
        ("Generated", generated()),
        ("Sheet 'Real adapters'", "Real deepseek-coder-1.3b round-1 adapters of the 3 web clients, 96 modules, one-shot "
         "aggregation. Source: results/tables/seed0_real_adapters.csv (from harness_real_web_round1.json)."),
        ("Sheet 'Simulation'", "Synthetic non-IID linear regression, 6 clients, 8 rounds. Source: "
         "results/tables/seed0_simulation.csv (from compare_seed0.json). Column 'Train MSE reduction' is a formula."),
        ("Sheet 'Reconstruction error'", "Every reconstruction-error measurement, all experiment groups. "
         "Source: results/tables/reconstruction_error.csv."),
        ("Sheet 'Coverage'", "Which metric is measured / not applicable for each group and method. Source: coverage.csv."),
        ("Reconstruction error", "||ΔW_agg − Σ_k w_k s B_k A_k||_F / ||Σ_k w_k s B_k A_k||_F per module; mean and max over "
         "modules. Faithfulness of the server's merge, NOT a prediction-quality metric."),
        ("Caveat: simulation", "Simulation MSE is on the clients' TRAINING data (no held-out split). It is a mechanism "
         "check, not code-quality evidence."),
        ("Caveat: FFA-LoRA", "Not applicable to the real adapters: the clients trained their own A matrices."),
        ("Caveat: FLoRA", "Exact (0 error) but its output factor width is 48 for 3 clients (96 for 6): more storage."),
        ("Caveat: seeds", "One seed: no error bars or confidence intervals."),
        ("Empty cells", "Not measured or not applicable. Never zero."),
    ])
    h, rows = read_csv(t / "seed0_real_adapters.csv")
    table(wb.create_sheet("Real adapters"), h, rows, fmt={"recon_mean_pct": "0.00", "recon_max_pct": "0.00",
                                                          "aggregate_plus_scoring_s": "0.00"})
    h, rows = read_csv(t / "seed0_simulation.csv")
    ws = wb.create_sheet("Simulation")
    h2 = h + ["train_mse_reduction (formula)"]
    i0, i1 = h.index("train_mse_round0"), h.index("train_mse_final")
    c0, c1 = get_column_letter(i0 + 1), get_column_letter(i1 + 1)
    rows2 = [r + [f"=IF({c0}{k}>0,({c0}{k}-{c1}{k})/{c0}{k},\"\")"] for k, r in enumerate(rows, 2)]
    table(ws, h2, rows2, fmt={"train_mse_round0": "0.000000", "train_mse_final": "0.000000",
                              "train_mse_reduction (formula)": "0.0%"})
    h, rows = read_csv(t / "reconstruction_error.csv")
    table(wb.create_sheet("Reconstruction error"), h, rows, fmt={"value": "0.000000", "value_percent": "0.00"},
          widths={"setting": 40, "note": 48})
    h, rows = read_csv(t / "coverage.csv")
    table(wb.create_sheet("Coverage"), h, rows, widths={"setting": 60})
    save(wb, AGG / "reports" / "aggregation_baselines_seed0.xlsx")


# ---------------------------------------------------------------- clustering, real code model
def _complete_rounds(arm_dir: Path) -> list[int]:
    out = []
    for d in sorted(arm_dir.glob("round_*"), key=lambda p: int(p.name.split("_")[1])):
        if (d / "eval" / "DONE.json").exists():
            out.append(int(d.name.split("_")[1]))
    return out


SEED0_HISTORY = ("Static arm started Dec 10, 21:33; stopped Dec 11, 09:12 during round-5 training (its background "
         "job was killed when Windows ran critically low on memory); resumed from checkpoints Dec 13, 15:45 "
         "(completed steps skipped, the interrupted client retrained from scratch) and completed Dec 13, 16:33. "
         "Dynamic arm started Dec 13, 16:33 in its own run directory; it stopped and was resumed from checkpoints "
         "three times (17:30, 19:38, 19:49; completed steps reused, see results/real/dynamic/driver.log) and "
         "completed Dec 13, 21:19.")


def _run_history(real: Path) -> str:
    """Start / resume / completion times read from each arm's driver.log."""
    parts = []
    for arm in ("static", "dynamic"):
        log = real / arm / "driver.log"
        if not log.exists():
            parts.append(f"{arm}: not started")
            continue
        lines = log.read_text(encoding="utf-8").splitlines()
        ts = lambda l: l[:16]
        start = next((ts(l) for l in lines if "round 0:" in l), ts(lines[0]) if lines else "?")
        resumes = [ts(l) for l in lines if " resuming " in l]
        done = next((ts(l) for l in lines if "COMPLETE:" in l), None)
        parts.append(f"{arm}: started {start}" + (f"; resumed from checkpoints {len(resumes)}x "
                     f"({', '.join(resumes)})" if resumes else "; no resume")
                     + (f"; completed {done}" if done else "; not complete"))
    return ". ".join(parts) + f". Logs: {real.relative_to(CLU)}/<arm>/driver.log."


def clustering(seed: int = 0):
    real = CLU / "results" / ("real" if seed == 0 else f"real_seed{seed}")
    cfg_rounds = 5
    arms = {a: _complete_rounds(real / a) for a in ("static", "dynamic") if (real / a).exists()}
    finished = {a: r for a, r in arms.items() if r and r[-1] == cfg_rounds}
    status = "COMPLETE" if len(finished) == 2 else "PARTIAL"
    arm_txt = "; ".join(f"{a}: rounds {r[0]}–{r[-1]} evaluated" if r else f"{a}: none" for a, r in arms.items())
    if "dynamic" not in arms:
        arm_txt += "; dynamic: not started"

    h, rows = read_csv(real / "comparison_rounds.csv")
    ia, ir, ic = h.index("arm"), h.index("round"), h.index("client")
    rows = [r for r in rows if r[ir] in arms.get(r[ia], [])]
    rows.sort(key=lambda r: (r[ia], r[ir], r[ic]))

    wb = Workbook()
    history = (SEED0_HISTORY if seed == 0 else _run_history(real))
    readme(wb.active, f"P2 — Static vs dynamic clustering on the code model, seed {seed} (real run)", [
        ("Status", f"{status}. {arm_txt}. Planned: both arms, rounds 0–5."),
        ("Run history", history),
        ("Seed policy", "Run seed s: training seeds 100·s + round − 1 (LoRA init and block sampling), "
         "k-means seed s, evaluation seed 0 (greedy decoding; identical held-out examples for every seed). "
         "Seed 0 = training seeds 0–4; seed 1 = 100–104 (real_driver.config_for_seed)."),
        ("Generated", generated()),
        ("Setup", "6 clients (web: flask, requests, werkzeug; scientific: numpy, pandas, scikit-learn), "
         "deepseek-coder-1.3b-base 4-bit, LoRA r16/α16 q,k,v,o, 200 local steps per round, lr 2e-4, FedProx μ 0.01, "
         f"seed {seed}. Round 0 = base model. Each client is evaluated with the cluster model it is served."),
        ("Cross-round rule", "C_t[c] = SVD_16(C_{t−1}[c] + Σ_k w_k d_k), w = training tokens normalized in the cluster "
         "(cluster.aggregation.accumulate_svd_lowrank, α = 1)."),
        ("Held-out metrics", "Held-out files only (no client trained on them): perplexity, next-line exact match and edit "
         "similarity (60 completion problems per client; requests has 5)."),
        ("Sheet 'Summary'", "Base model vs latest evaluated round, per arm and client. Change columns are formulas."),
        ("Sheet 'Per round'", "Every evaluated round and client (results/real/comparison_rounds.csv). Training columns "
         "(train_*) are training metrics, kept separate from held-out columns (heldout_*)."),
        ("Sheet 'Aggregation'", "Per round and cluster: contributors, token weights, SVD truncation error "
         "(round_N/aggregate/DONE.json)."),
        ("Sheet 'Recluster preview'", "Dynamic rule applied to the STATIC arm's saved round-2 updates "
         "(results/real/preview_recluster_on_static_round2.json). Not the dynamic arm's own result."),
        ("Sheet 'Trigger check'", "Dec 5 trigger validation on saved real web-client updates "
         "(results/trigger_real_seed0.json). No training, no quality metric."),
        ("Caveat: seeds", "One seed, one run per arm: no error bars. A change of one completion problem is 0.017 EM "
         "(0.2 for requests). Across-seed statistics are in seed_stats_seeds0-1.xlsx."),
        ("Caveat: requests", "client-requests has only 5 held-out completion problems (513 held-out tokens)."),
        ("Caveat: timings", "Timings are wall-clock. Static round 3, client-requests: train_seconds_loop 28,450 s "
         "(other jobs ~330 s) because the laptop slept during that job overnight; its step count is unchanged, "
         "so the result is valid but that timing is not compute time."),
        ("Sheet 'Static vs dynamic'", "Final round, per client: both arms side by side; D − S columns are formulas."),
        ("Sheet 'Membership'", "Per arm and round: membership before/after, whether re-clustering was due, decision, "
         "reason, moved clients (round_N/recluster/DONE.json)."),
        ("Not included", "The synthetic mechanism simulation; it is in mechanism_sim_seed0.xlsx and is not code-quality evidence."),
    ])

    # Summary: base vs latest round, with formula deltas
    ws = wb.create_sheet("Summary")
    head = ["Arm", "Client", "Latest round", "EM base", "EM latest", "EM change", "ES base", "ES latest", "ES change",
            "PPL base", "PPL latest", "PPL change", "PPL change %", "Served cluster (latest)", "Problems"]
    idx = {k: h.index(k) for k in ("heldout_exact_match", "heldout_edit_similarity", "heldout_perplexity",
                                   "served_cluster", "n_examples")}
    srows = []
    for arm, rs in arms.items():
        if not rs or rs[-1] == 0:
            continue
        last = rs[-1]
        by = {(r[ir], r[ic]): r for r in rows if r[ia] == arm}
        for cl in sorted({r[ic] for r in rows if r[ia] == arm}):
            b, l = by.get((0, cl)), by.get((last, cl))
            if not (b and l):
                continue
            k = len(srows) + 2
            srows.append([arm, cl, last,
                          b[idx["heldout_exact_match"]], l[idx["heldout_exact_match"]], f"=E{k}-D{k}",
                          b[idx["heldout_edit_similarity"]], l[idx["heldout_edit_similarity"]], f"=H{k}-G{k}",
                          b[idx["heldout_perplexity"]], l[idx["heldout_perplexity"]], f"=K{k}-J{k}",
                          f"=IF(J{k}>0,(K{k}-J{k})/J{k},\"\")",
                          l[idx["served_cluster"]], l[idx["n_examples"]]])
    f3, f3s = "0.000", "+0.000;-0.000;0.000"
    end = table(ws, head, srows, fmt={"EM base": f3, "EM latest": f3, "EM change": f3s, "ES base": f3,
                                      "ES latest": f3, "ES change": f3s, "PPL base": f3, "PPL latest": f3,
                                      "PPL change": f3s, "PPL change %": "+0.0%;-0.0%;0.0%"})
    n = ws.cell(end + 2, 1, "Lower perplexity is better; higher EM/ES is better. EM = exact match, ES = edit "
                "similarity, PPL = held-out perplexity. Change columns are formulas (latest − base).")
    n.font = FONT

    # Static vs dynamic at the final round both arms reached (only when both have it)
    common_last = min((rs[-1] for rs in arms.values() if rs), default=0) if len(arms) == 2 else 0
    if common_last > 0 and all(common_last in rs for rs in arms.values()):
        by = {(r[ia], r[ir], r[ic]): r for r in rows}
        crows = []
        for cl in sorted({r[ic] for r in rows}):
            b, s, d = by.get(("static", 0, cl)), by.get(("static", common_last, cl)), by.get(("dynamic", common_last, cl))
            if not (b and s and d):
                continue
            k = len(crows) + 2
            crows.append([cl, common_last,
                          b[idx["heldout_exact_match"]], s[idx["heldout_exact_match"]], d[idx["heldout_exact_match"]],
                          f"=E{k}-D{k}",
                          b[idx["heldout_edit_similarity"]], s[idx["heldout_edit_similarity"]],
                          d[idx["heldout_edit_similarity"]], f"=I{k}-H{k}",
                          b[idx["heldout_perplexity"]], s[idx["heldout_perplexity"]], d[idx["heldout_perplexity"]],
                          f"=M{k}-L{k}", s[idx["served_cluster"]], d[idx["served_cluster"]], s[idx["n_examples"]]])
        ws = wb.create_sheet("Static vs dynamic")
        end = table(ws, ["Client", "Round", "EM base", "EM static", "EM dynamic", "EM D−S", "ES base", "ES static",
                         "ES dynamic", "ES D−S", "PPL base", "PPL static", "PPL dynamic", "PPL D−S",
                         "Served (static)", "Served (dynamic)", "Problems"], crows,
                    fmt={"EM base": f3, "EM static": f3, "EM dynamic": f3, "EM D−S": f3s, "ES base": f3,
                         "ES static": f3, "ES dynamic": f3, "ES D−S": f3s, "PPL base": f3, "PPL static": f3,
                         "PPL dynamic": f3, "PPL D−S": f3s})
        ws.cell(end + 2, 1, "D − S > 0 favours dynamic for EM/ES; D − S < 0 favours dynamic for perplexity. "
                "One seed: one completion problem = 0.017 EM at 60 problems (0.2 for requests); no "
                "uncertainty estimate on this sheet (see seed_stats_seeds0-1.xlsx).").font = FONT

    # Membership and re-clustering decisions
    mrows = []
    for arm, rs in arms.items():
        for rnd in rs:
            p = real / arm / f"round_{rnd}" / "recluster" / "DONE.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            short = lambda m: "; ".join(f"{k.split('/')[-1]}→{v}" for k, v in sorted((m or {}).items()))
            rec = d.get("record") or {}
            mrows.append([arm, rnd, d.get("due"), d.get("decision"), d.get("reason"), short(d.get("moved")),
                          short(d.get("assignment_before")), short(d.get("assignment_after")),
                          rec.get("cohesion") if isinstance(rec, dict) else None,
                          rec.get("separation") if isinstance(rec, dict) else None, d.get("cluster_seconds")])
    table(wb.create_sheet("Membership"),
          ["Arm", "Round", "Due", "Decision", "Reason", "Moved", "Membership before", "Membership after (from next round)",
           "Cohesion", "Separation", "Cluster seconds"], mrows, fmt={"Cohesion": "0.000", "Separation": "0.000"})

    fmt = {c: "0.0000" for c in h if c.startswith(("heldout_exact", "heldout_edit", "train_loss"))}
    fmt.update({"heldout_perplexity": "0.000", "heldout_loss": "0.0000"})
    table(wb.create_sheet("Per round"), h, rows, fmt=fmt)

    # Aggregation
    arows = []
    for arm, rs in arms.items():
        for rnd in rs:
            p = real / arm / f"round_{rnd}" / "aggregate" / "DONE.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            for cname, c in sorted(d.get("clusters", {}).items()):
                arows.append([arm, rnd, cname, ", ".join(x.split("/")[-1] for x in c.get("contributors", [])),
                              ", ".join(f"{w:.3f}" for w in c.get("weights_normalized", [])),
                              c.get("reconstruction_error_mean"), c.get("reconstruction_error_max"),
                              c.get("rank"), c.get("n_modules"), c.get("aggregate_seconds"), c.get("aggregator")])
    table(wb.create_sheet("Aggregation"),
          ["Arm", "Round", "Cluster", "Contributors", "Token weights", "SVD trunc. error mean", "SVD trunc. error max",
           "Rank", "Modules", "Seconds", "Aggregator"], arows,
          fmt={"SVD trunc. error mean": "0.0%", "SVD trunc. error max": "0.0%"})

    # Recluster preview
    p = real / "preview_recluster_on_static_round2.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        ws = wb.create_sheet("Recluster preview")
        readme(ws, "Re-clustering preview (dynamic rule on static round-2 updates)", [
            ("What", d.get("what", "")), ("Decision", d.get("status")), ("Reason", d.get("reason")),
            ("Moved", json.dumps(d.get("moved", {}))), ("Cohesion", d.get("cohesion")),
            ("Separation", d.get("separation"))])
        names = [c.split("/")[-1] for c in d.get("clients_clustered", [])]
        r0 = 11
        ws.cell(r0, 1, "Cosine similarity of round-2 updates").font = BOLD
        for j, nm in enumerate(names, 2):
            ws.cell(r0 + 1, j, nm).font = BOLD
        for i, (nm, row) in enumerate(zip(names, d.get("similarity", [])), r0 + 2):
            ws.cell(i, 1, nm).font = BOLD
            for j, v in enumerate(row, 2):
                c = ws.cell(i, j, v)
                c.number_format = "0.000"
        for j in range(2, len(names) + 2):
            ws.column_dimensions[get_column_letter(j)].width = 16
        ws.column_dimensions["B"].width = 110

    # Trigger check
    p = CLU / "results" / "trigger_real_seed0.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        trows = []
        for setname, s in d.get("sets", {}).items():
            dec = (s.get("experiment_rule") or {}).get("decision") or {}
            trows.append([setname, s.get("path"), dec.get("status"), dec.get("reason"),
                          dec.get("cohesion"), dec.get("separation"), json.dumps(dec.get("moved", {}))])
        ws = wb.create_sheet("Trigger check")
        end = table(ws, ["Update set", "Path", "Decision", "Reason", "Cohesion", "Separation", "Moved"], trows,
                    fmt={"Cohesion": "0.000", "Separation": "0.000"})
        ws.cell(end + 2, 1, d.get("label", "")).font = FONT

    save(wb, CLU / "reports" / f"clustering_real_seed{seed}.xlsx")


# ---------------------------------------------------------------- mechanism simulation
def mechanism():
    src = CLU / "results" / "mechanism_sim_seed0.csv"
    h, rows = read_csv(src)
    meta = json.loads((CLU / "results" / "mechanism_sim_seed0.json").read_text(encoding="utf-8"))
    wb = Workbook()
    readme(wb.active, "P2 — Clustering mechanism simulation, seed 0 (SYNTHETIC)", [
        ("Status", "COMPLETE (Dec 7, 2026), seed 0."),
        ("Generated", generated()),
        ("Not code quality", "Synthetic numerical simulation of the clustering mechanism. It is NOT a measurement of "
         "code-completion quality and is kept separate from the real code-model run."),
        ("Label", str(meta.get("label", ""))),
        ("Sheet 'Summary'", "Mean held-out MSE per scenario and mode at the first and last round (AVERAGEIFS formulas "
         "over 'Data'), and the change."),
        ("Sheet 'Data'", "Every round and client. Source: results/mechanism_sim_seed0.csv."),
        ("Caveat: seeds", "One seed: no error bars."),
    ])
    ws_data = wb.create_sheet("Data")
    last = table(ws_data, h, rows, fmt={"heldout_mse": "0.0000", "train_mse": "0.0000"})
    col = {k: get_column_letter(h.index(k) + 1) for k in ("scenario", "mode", "round", "heldout_mse")}
    first_r, last_r = min(r[h.index("round")] for r in rows), max(r[h.index("round")] for r in rows)
    combos = sorted({(r[h.index("scenario")], r[h.index("mode")]) for r in rows})
    ws = wb.create_sheet("Summary", 1)
    ws["A1"], ws["B1"] = "First round", first_r
    ws["A2"], ws["B2"] = "Last round", last_r
    for c in ("A1", "A2"):
        ws[c].font = BOLD
    rng = lambda k: f"Data!${col[k]}$2:${col[k]}${last}"
    srows = []
    for i, (sc, mo) in enumerate(combos, 5):
        avg = lambda rc: (f"=AVERAGEIFS({rng('heldout_mse')},{rng('scenario')},A{i},{rng('mode')},B{i},"
                          f"{rng('round')},{rc})")
        srows.append([sc, mo, avg("$B$1"), avg("$B$2"), f"=D{i}-C{i}"])
    table(ws, ["Scenario", "Mode", "Mean held-out MSE, first round", "Mean held-out MSE, last round", "Change"],
          srows, start_row=4, fmt={"Mean held-out MSE, first round": "0.0000",
                                   "Mean held-out MSE, last round": "0.0000", "Change": "+0.0000;-0.0000;0.0000"})
    save(wb, CLU / "reports" / "mechanism_sim_seed0.xlsx")


# ---------------------------------------------------------------- statistics over seeds (Dec 15)
def seeds():
    """Seed statistics for the real clustering run, from results/stats/ (seed_stats.py)."""
    st = CLU / "results" / "stats"
    meta = json.loads((st / "seed_stats.json").read_text(encoding="utf-8"))
    used, missing = meta["seeds_used"], meta["seeds_missing"]
    status = meta["status"]
    arm_txt = "; ".join(f"seed {s} {a}: {v['state']}, rounds evaluated up to {v['rounds_evaluated']}"
                        for s, arms in meta["arm_status"].items() for a, v in arms.items())
    wb = Workbook()
    readme(wb.active, "P2 — Static vs dynamic clustering, statistics over training seeds (real runs)", [
        ("Status", f"{status}. Seeds used: {used}; incomplete or missing: {missing or 'none'}. {arm_txt}."),
        ("Generated", generated()),
        ("Source files", "results/stats/paired_per_seed.csv, results/stats/across_seeds.csv, "
         "results/stats/seed_stats.json (written by seed_stats.py from results/real/ and results/real_seed1/)."),
        ("Unit and pairing", "Unit = one training run (seed) of one arm. Every comparison is paired on the identical "
         "held-out examples of a client (examples_sha256 checked). Rounds, clients and completion problems are not "
         "replicates."),
        ("Comparisons", "static_minus_base and dynamic_minus_base: arm's served model after round "
         f"{meta['round']} minus the base model (round 0). dynamic_minus_static: dynamic minus static after round "
         f"{meta['round']}. Kept separate."),
        ("Per-example CI", "Paired bootstrap over the client's held-out examples (10,000 resamples, seed 0, percentile "
         "95%; evaluation.eval_harness.noise.paired_bootstrap_diff_ci). Test-set variation within ONE seed only."),
        ("Across seeds", "Sheet 'Across seeds': mean, SD and t-interval over seeds as Excel formulas (T.INV.2T, "
         "df = seeds − 1). With 2 seeds df = 1 and t = 12.71: very wide, reported but not used as a test."),
        ("Effect size", "d_z = mean / SD of paired per-example differences (computed by seed_stats.py; empty with a "
         "reason when the SD is 0). Exact match also has discordant counts (b better / a better)."),
        ("Perplexity", "One corpus-level value per client and run: no per-example interval or d_z."),
        ("Caveat: requests", "client-requests has 5 held-out completion problems; the others have 60."),
        ("Caveat: inference", "No multiple-comparison correction. Nothing is labelled significant, equivalent or "
         "'within noise'."),
        ("Not included", "The synthetic mechanism simulation (mechanism_sim_seed0.xlsx); not code-quality evidence."),
    ])
    h, rows = read_csv(st / "paired_per_seed.csv")
    # raw sheet: per-seed values; 'diff' is replaced by a formula over a_value / b_value
    ia, ib, idf = h.index("a_value"), h.index("b_value"), h.index("diff")
    ra, rb = get_column_letter(ia + 1), get_column_letter(ib + 1)
    raw = []
    for i, r in enumerate(rows, 2):
        r = list(r)
        r[idf] = f"={rb}{i}-{ra}{i}"
        raw.append(r)
    f3, f3s = "0.000", "+0.000;-0.000;0.000"
    ws_raw = wb.create_sheet("Per seed")
    fmt = {c: f3s for c in ("diff", "per_example_mean_diff", "ci_lo", "ci_hi")}
    fmt.update({"a_value": f3, "b_value": f3, "d_z": "+0.00;-0.00;0.00"})
    last = table(ws_raw, h, raw, fmt=fmt)
    ws_raw.cell(last + 2, 1, "a = earlier/static model, b = later/dynamic model; diff = b − a (formula). "
                "ci_lo/ci_hi: per-example paired bootstrap within that seed.").font = FONT
    # across seeds: one column per seed (lookups into 'Per seed'), mean/SD/t-CI as formulas
    col = {k: get_column_letter(h.index(k) + 1) for k in ("seed", "client", "comparison", "metric", "diff")}
    rng = lambda k: f"'Per seed'!${col[k]}$2:${col[k]}${last}"
    keys = sorted({(r[h.index("client")], r[h.index("comparison")], r[h.index("metric")]) for r in rows},
                  key=lambda x: (x[1], x[0], ["EM", "ES", "PPL"].index(x[2])))
    seed_list = sorted({r[h.index("seed")] for r in rows})
    head = ["Client", "Comparison", "Metric"] + [f"diff seed {s}" for s in seed_list] + [
        "n seeds", "mean over seeds", "SD over seeds", "t (df = n−1)", "t-CI low", "t-CI high"]
    arows = []
    for i, (cl, comp, m) in enumerate(keys, 2):
        cells = [f"=IFERROR(SUMIFS({rng('diff')},{rng('client')},$A{i},{rng('comparison')},$B{i},"
                 f"{rng('metric')},$C{i},{rng('seed')},{s})/(COUNTIFS({rng('client')},$A{i},{rng('comparison')},"
                 f"$B{i},{rng('metric')},$C{i},{rng('seed')},{s})=1),\"\")" for s in seed_list]
        first, lastc = get_column_letter(4), get_column_letter(3 + len(seed_list))
        span = f"{first}{i}:{lastc}{i}"
        n_c, m_c, sd_c, t_c = (get_column_letter(4 + len(seed_list) + j) for j in range(4))
        arows.append([cl, comp, m] + cells + [
            f"=COUNT({span})", f"=IF({n_c}{i}>=1,AVERAGE({span}),\"\")",
            f"=IF({n_c}{i}>=2,STDEV.S({span}),\"\")", f"=IF({n_c}{i}>=2,T.INV.2T(0.05,{n_c}{i}-1),\"\")",
            f"=IF({n_c}{i}>=2,{m_c}{i}-{t_c}{i}*{sd_c}{i}/SQRT({n_c}{i}),\"\")",
            f"=IF({n_c}{i}>=2,{m_c}{i}+{t_c}{i}*{sd_c}{i}/SQRT({n_c}{i}),\"\")"])
    ws = wb.create_sheet("Across seeds", 1)
    fmt = {k: f3s for k in head if k.startswith(("diff", "mean", "t-CI"))}
    fmt.update({"SD over seeds": f3, "t (df = n−1)": "0.000"})
    end = table(ws, head, arows, fmt=fmt)
    ws.cell(end + 2, 1, "All columns after 'Metric' are formulas over 'Per seed'. Empty = fewer than 2 complete "
            "seeds. Positive EM/ES and negative PPL differences favour the later (or dynamic) model.").font = FONT
    # combined (seed-averaged per-example) bootstrap, as computed by seed_stats.py
    h2, rows2 = read_csv(st / "across_seeds.csv")
    keep = [c for c in ("client", "comparison", "metric", "n_examples", "seeds", "combined_mean_diff",
                        "combined_ci_lo", "combined_ci_hi", "combined_d_z", "combined_dz_note", "seed_note")
            if c in h2]
    table(wb.create_sheet("Seed-averaged bootstrap"), keep,
          [[r[h2.index(c)] for c in keep] for r in rows2],
          fmt={"combined_mean_diff": f3s, "combined_ci_lo": f3s, "combined_ci_hi": f3s,
               "combined_d_z": "+0.00;-0.00;0.00"})
    tag = "-".join(str(s) for s in meta["seeds_requested"])
    save(wb, CLU / "reports" / f"seed_stats_seeds{tag}.xlsx")


if __name__ == "__main__":
    jobs = {"aggregation": aggregation, "clustering": clustering, "mechanism": mechanism,
            "clustering_seed1": lambda: clustering(1), "seeds": seeds}
    for name in (sys.argv[1:] or ["aggregation", "clustering", "mechanism"]):
        jobs[name]()
