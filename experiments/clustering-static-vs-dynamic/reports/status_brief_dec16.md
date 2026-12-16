# CLASP P2 (Prasanth) — status brief and team-sync talking points, Wed Dec 16, 2026

Supersedes `faculty_brief_dec14.md`; that brief's line "training noise, not an effect of membership"
was an unsupported attribution and is replaced here by the round-1 evidence below.
Numbers come from `reports/real_comparison.md`, `reports/seed_stats.md` and
`experiments/aggregation-baselines/results/harness_real_web_round1.json`.

## Completed

- **Paper (P2 sections)**: intro and contributions now separate *implemented* (system, per-cluster
  SVD, update-direction clustering), *measured* (aggregation reconstruction error; static vs dynamic
  clustering, seed 0) and *not yet done* (held-out quality of the merged adapters; seed repeats;
  RQ1/RQ3/RQ4 belong to other tracks). Attribution of FlexLoRA (SVD redistribution), FLoRA
  (stacking), CF-LoRA (clustered LoRA clients), HiLoRA (cluster-level adapters) and FedDPA
  (global + personal adapters) checked against the arXiv records on Dec 16. Compiles with
  Tectonic 0.15; pages rendered and inspected (`outputs/clasp_p2_draft.pdf`, 7 pages).
- **Aggregation-error figure**: values re-checked against the source JSON (0 mismatches); legend
  added; FFA-LoRA n/a on real adapters; 0* explained; dataset, clients, round, 96 modules, token
  weights and the reference update D in the caption; no error bars (single runs).
- **Seed 1 tooling**: `run_real.py --seed 1` with a documented seed policy (training seeds
  100·s + t − 1, k-means seed s, evaluation seed 0); seed 0 configs and run identity unchanged
  (tested); outputs in `results/real_seed1/`. Runs this repository's packages (the shared venv's
  `edge`/`evaluation` were re-pointed to P5's worktree on Dec 14).
- **Statistics code** (`seed_stats.py`, P5 protocol): paired bootstrap per seed, across-seed
  t-interval, seed-averaged bootstrap, d_z with explicit undefined cases, EM discordant counts;
  workbook `reports/seed_stats_seeds0-1.xlsx`, paper Table II. Tests: 32 passed.
- **Review of P3**: `docs/reviews/2026-12-16-p2-review-of-p3-privacy.md`.

## Results (seed 0, held-out, after round 5)

- Perplexity of the served cluster model fell for all 6 clients in every round, both arms:
  −1.4 % (numpy) to −5.0 % (flask).
- Exact match changed by at most 2 of 60 problems per client; edit similarity +0.004 to +0.040
  (static). Per-example 95 % intervals for the EM change from base contain 0 for every client in
  both arms; for numpy, pandas and werkzeug 0 is an endpoint of the interval, and requests'
  interval is [0, 0] because none of its 5 problems changed.
- Dynamic re-clustering (after round 2) found no separation (gap 0.044 < 0.1) and moved nobody,
  so both arms served identical clusters. The arms already differ after round 1, before
  re-clustering could act, so repeated runs are not bit-identical; any static/dynamic gap here is
  not attributable to membership.
- Aggregation (real round-1 web adapters): naive 33.0 % mean / 39.2 % max relative error,
  SVD rank 16 17.2 % / 22.8 %, FLoRA exact at width 48.

## Limitations

- **Seed 1 is incomplete.** Started Dec 16 08:40; stopped 09:12 by Claude Code's memory-pressure
  protection (host critically low on memory) during round-1 training of the static arm. Done:
  round-0 evaluation (identical to seed 0 on every problem of every client) and round-1 training of
  numpy, pandas, scikit-learn. No trained seed-1 model has been evaluated, so **no across-seed
  statistic exists yet**. It resumes from checkpoints.
- Even with seed 1, two seeds give a seed-level SD with 1 degree of freedom (t = 12.71).
- client-requests has 5 held-out completion problems (others 60).
- Clustering experiment trains without DP: its adapters carry no DP guarantee.

## Remaining dependencies

1. Resume seed 1 (≈ 9 h for both arms on this laptop) when memory allows, then rerun
   `seed_stats.py`, `make_seed_table.py`, `make_excel.py seeds clustering_seed1` and rewrite
   `paper/results_seeds.tex` with the measured values.
2. Teammate sections (Dec 11 check, all `origin/*` branches fetched Dec 16):
   - P1 (system overview, architecture figure, quality/latency-vs-rank figure): **no `.tex` found**.
   - P3 (threat model + privacy guarantee, privacy–utility figure, ε sweep, MIA): **no `.tex`, no
     results** (see the review).
   - P4: `method_promotion_provenance.tex`, `setup_reproducibility.tex` (p4-phase3) — present,
     6 `[TBD]` markers.
   - P5: `related_work_p5.tex` (nonfed-baselines) — present; its metrics/statistics section is
     missing (`\ref{sec:stats}` undefined in the assembled draft).
3. Assembled draft (P2 + P4 + P5, scratch build, not committed): compiles only after escaping a
   `#` in P5's `refs_p5.bib` (`ding2023crosscodeeval` note field: reading notes, incl. "C#", would
   print in the reference list) — P5 to fix.

## Talking points for the 15-minute team sync (not yet held)

1. (2 min) P2 status: paper sections integrated and compiling; seed 0 complete; seed 1 interrupted,
   resumable; statistics code ready and labelled PARTIAL.
2. (3 min) Finding: dynamic re-clustering did not move anyone on real code updates; perplexity
   improves consistently, completion accuracy changes are within ±2 of 60 problems.
3. (3 min) Integration conflicts to settle:
   - P4 setup says "Clients train with DP-SGD"; P2's clustering and aggregation runs did not use DP.
     The setup must say which experiments ran with DP.
   - GPU memory: P4 setup says 4 GB development GPUs; P2's runs used the 6 GB RTX 3050 laptop GPU
     (intro says 6 GB).
   - P4 paragraph headings end with "." and IEEEtran adds ":" ("evaluations.:").
   - P5's bib `#` and the missing `sec:stats` section.
4. (3 min) P3 review headlines: privacy unit stated three ways (sweep config still says
   client-level); the only saved DP run records ε 7.99 (RDP) and 11.09 (tracker) yet
   "within budget"; ε sweep and MIA results absent, so MIA claims are unsupported.
5. (2 min) Shared environment: the `.venv` editable installs now point to `C:\CLASP-p5`;
   agree to pin per-repo packages or use separate venvs.
6. (2 min) Asks: memory headroom for the seed-1 resume (close heavy apps or run on another
   machine); who owns the full `main.tex` assembly.
