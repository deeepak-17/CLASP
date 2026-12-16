"""Dec 9 -- aggregation-error figure, generated from the SAVED reports only.

Writes TikZ code (no plotting library needed; the paper already loads TikZ):

  paper/figures/agg_error.tex        two panels, kept separate:
     (a) real round-1 web adapters  <- results/harness_real_web_round1.json
     (b) synthetic simulation, round 8 <- results/compare_seed0.json
  paper/figures/agg_error_values.csv the exact numbers plotted
  paper/figures/agg_error_caption.txt the caption text (also inside the .tex)

Plain greyscale: white bar = mean over modules, grey bar = max over modules.
A method that does not apply is drawn as "n/a"; a value recorded as 0 by the
6-decimal scorer is drawn as "0*" and explained in the caption. No error bars:
each panel is a single run (seed 0).

After writing, the CSV is re-read and checked against freshly loaded JSON;
the script exits non-zero on any mismatch.

Run from the repository root:
    .venv\\Scripts\\python.exe experiments\\aggregation-baselines\\make_agg_error_figure.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE.parents[1] / "paper" / "figures"
METHODS = [("naive", "Naive"), ("ffa", "FFA-LoRA"), ("flora", "FLoRA"), ("svd", "SVD")]


def real_values() -> list[dict]:
    rep = json.loads((RESULTS / "harness_real_web_round1.json").read_text(encoding="utf-8"))
    rows = []
    for m, _ in METHODS:
        s = rep["real_web_round1"]["scores"][m]
        if s["status"] != "ok":
            rows.append({"panel": "a_real", "method": m, "status": "not applicable",
                         "mean_pct": "", "max_pct": "", "output_width": "", "modules": ""})
        else:
            rows.append({"panel": "a_real", "method": m, "status": "measured",
                         "mean_pct": 100 * s["mean_rel_err"], "max_pct": 100 * s["max_rel_err"],
                         "output_width": s["rank_out"], "modules": s["n_modules"]})
    return rows


def sim_values() -> list[dict]:
    rep = json.loads((RESULTS / "compare_seed0.json").read_text(encoding="utf-8"))
    runs = {r["method"]: r for r in rep["runs"]}
    rows = []
    for m, _ in METHODS:
        last = runs[m]["rounds"][-1]
        rows.append({"panel": "b_sim", "method": m, "status": "measured",
                     "mean_pct": 100 * last["recon_mean_rel_err"], "max_pct": 100 * last["recon_max_rel_err"],
                     "output_width": last["output_width"], "modules": 4, "round": last["round"]})
    return rows


def panel(rows: list[dict], ymax: float, ticks: list[float], title: str, yoff: float,
          legend: bool = False) -> list[str]:
    """One bar panel. Plot area 0..7.2 cm wide, 0..3.2 cm high, shifted down by yoff."""
    h, w = 3.2, 7.2
    sy = h / ymax
    out = [f"\\begin{{scope}}[yshift={-yoff}cm]",
           f"\\node[anchor=south west,font=\\footnotesize] at (-0.9,{h + 0.15}) {{{title}}};",
           f"\\draw (0,0) -- ({w},0);", f"\\draw (0,0) -- (0,{h});"]
    for t in ticks:
        y = t * sy
        lab = f"{t:g}"
        out.append(f"\\draw (0,{y:.4f}) -- (-0.08,{y:.4f}) node[left,font=\\scriptsize] {{{lab}}};")
        if t > 0:
            out.append(f"\\draw[gray!40,very thin] (0,{y:.4f}) -- ({w},{y:.4f});")
    out.append(f"\\node[rotate=90,font=\\scriptsize] at (-0.75,{h / 2}) {{rel.\\ error (\\%)}};")
    slot = w / len(rows)
    bw = 0.42
    for i, r in enumerate(rows):
        cx = slot * (i + 0.5)
        name = dict(METHODS)[r["method"]]
        width_txt = f"width {r['output_width']}" if r["output_width"] != "" else "width --"
        out.append(f"\\node[below,font=\\scriptsize,align=center] at ({cx:.3f},0) {{{name}\\\\{width_txt}}};")
        if r["status"] != "measured":
            out.append(f"\\node[above,font=\\scriptsize] at ({cx:.3f},0.05) {{n/a}};")
            continue
        for j, (key, fill) in enumerate((("mean_pct", "white"), ("max_pct", "gray!55"))):
            v = float(r[key])
            x0 = cx - bw + j * bw
            if v == 0.0:
                out.append(f"\\node[above,font=\\scriptsize] at ({x0 + bw / 2:.3f},0) {{0*}};")
                continue
            y = v * sy
            out.append(f"\\draw[fill={fill}] ({x0:.3f},0) rectangle ({x0 + bw:.3f},{y:.4f});")
            out.append(f"\\node[above,font=\\tiny] at ({x0 + bw / 2:.3f},{y:.4f}) {{{v:.1f}}};"
                       if ymax > 5 else
                       f"\\node[above,font=\\tiny] at ({x0 + bw / 2:.3f},{y:.4f}) {{{v:.2f}}};")
    if legend:   # key in the empty space above the FFA-LoRA / FLoRA slots
        lx, ly = slot * 1.15, h - 0.32
        out += [f"\\draw[fill=white] ({lx:.3f},{ly:.3f}) rectangle ({lx + 0.22:.3f},{ly + 0.16:.3f});",
                f"\\node[right,font=\\scriptsize] at ({lx + 0.24:.3f},{ly + 0.08:.3f}) {{mean over modules}};",
                f"\\draw[fill=gray!55] ({lx + 2.95:.3f},{ly:.3f}) rectangle ({lx + 3.17:.3f},{ly + 0.16:.3f});",
                f"\\node[right,font=\\scriptsize] at ({lx + 3.19:.3f},{ly + 0.08:.3f}) {{maximum}};"]
    out.append("\\end{scope}")
    return out


CAPTION = (
    "Relative reconstruction error of each aggregation rule, "
    "$\\lVert \\Delta W_{\\text{agg}} - D\\rVert_F/\\lVert D\\rVert_F$ with "
    "$D=\\sum_k p_k s B_kA_k$, per adapted module; white bars: mean over modules, grey bars: "
    "maximum. The two panels are separate experiments and are not comparable with each other. "
    "(a)~Real adapters: deepseek-coder-1.3b-base, round~1, seed~0, the three web clients "
    "(flask, requests, werkzeug), one aggregation, 96 modules (24 layers $\\times$ q,k,v,o), "
    "weights $p_k$ proportional to training tokens. FFA-LoRA is n/a because these clients "
    "trained their own $A$ matrices rather than one shared frozen $A$. "
    "(b)~Synthetic linear-regression simulation (mechanism check, not code quality): 6 clients, "
    "4 modules, equal weights, round~8 of 8, seed~0, each rule applied to its own clients' "
    "updates. ``Width'' is the output factor width, which bounds but is not the measured rank. "
    "0*: exact in real arithmetic and recorded as 0 by the 6-decimal scorer; an independent "
    "float64 replay of FLoRA in (b) gave $1.6\\times10^{-6}$\\,\\%. Single runs: no error bars."
)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    real, sim = real_values(), sim_values()
    real_max = max(float(r["max_pct"]) for r in real if r["status"] == "measured")
    sim_max = max(float(r["max_pct"]) for r in sim)
    lines = ["% GENERATED by experiments/aggregation-baselines/make_agg_error_figure.py -- do not edit.",
             "\\begin{figure}[t]", "\\centering", "\\begin{tikzpicture}"]
    lines += panel(real, ymax=math.ceil(real_max / 10) * 10, ticks=[0, 10, 20, 30, 40],
                   title="(a) Real adapters, round 1, 3 web clients", yoff=0, legend=True)
    lines += panel(sim, ymax=1.0, ticks=[0, 0.25, 0.5, 0.75, 1.0],
                   title="(b) Synthetic simulation, round 8, 6 clients", yoff=4.6)
    lines += ["\\end{tikzpicture}", f"\\caption{{{CAPTION}}}", "\\label{fig:agg-error}", "\\end{figure}"]
    assert sim_max <= 1.0 and real_max <= 40.0, "axis range too small for the data"
    (OUT / "agg_error.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "agg_error_caption.txt").write_text(CAPTION + "\n", encoding="utf-8")
    cols = ["panel", "method", "status", "mean_pct", "max_pct", "output_width", "modules", "round"]
    with (OUT / "agg_error_values.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in real + sim:
            w.writerow({c: r.get(c, "") for c in cols})

    # verification: re-read the CSV and compare with freshly loaded JSON
    problems = []
    fresh = {(r["panel"], r["method"]): r for r in real_values() + sim_values()}
    with (OUT / "agg_error_values.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ref = fresh[(row["panel"], row["method"])]
            if row["status"] != ref["status"]:
                problems.append(f"{row['panel']} {row['method']}: status")
            for c in ("mean_pct", "max_pct"):
                if ref[c] == "":
                    if row[c] != "":
                        problems.append(f"{row['panel']} {row['method']}: {c} should be empty")
                elif not math.isclose(float(row[c]), ref[c], abs_tol=1e-9):
                    problems.append(f"{row['panel']} {row['method']}: {c} {row[c]} != {ref[c]}")
    text = (OUT / "agg_error.tex").read_text(encoding="utf-8")
    for label in ("33.0", "39.2", "17.2", "22.8", "0.38", "0.76", "0.29", "0.62", "n/a", "0*"):
        if label not in text:
            problems.append(f"figure text lacks expected label {label}")
    for p in problems:
        print("MISMATCH:", p)
    for r in real + sim:
        print(f"{r['panel']:7s} {r['method']:6s} {r['status']:15s} mean={r['mean_pct']!s:>22} "
              f"max={r['max_pct']!s:>22} width={r['output_width']}")
    print(f"wrote {OUT / 'agg_error.tex'}; verification: {len(problems)} mismatch(es)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
