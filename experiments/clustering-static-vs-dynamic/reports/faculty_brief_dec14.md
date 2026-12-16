# CLASP P2 (Prasanth) — status for faculty, Mon Dec 14, 2026

**Real run status: COMPLETE for seed 0.** Both arms (static and dynamic clustering) ran all
5 rounds; the dynamic arm finished Dec 13, 21:19 with no isolation violations. Every number
below is copied from `reports/real_comparison.md`, which `export_real.py` builds from the saved
run files (workbook: `reports/clustering_real_seed0.xlsx`; paper table:
`paper/figures/clustering_table.tex`). Seed 0, one run per arm: no error bars.

## What changed since the Dec 11 brief
- Static arm finished round 5; the dynamic arm ran rounds 0–5. Both were interrupted (the static
  arm and the first dynamic stop when Windows ran critically low on memory) and resumed from
  checkpoints (completed steps reused).
- The paper's clustering results section (`paper/results_clustering.tex`) and the intro's
  summary are rewritten from the final export and now include the results table.

## Results after round 5 — held-out files only

Model each client is served: base (round 0) and its cluster model after round 5, with fixed
(static) and dynamic membership.

| Client | Exact match r0 / static / dynamic | Edit similarity r0 / static / dynamic | Perplexity r0 / static / dynamic |
|---|---|---|---|
| numpy | 0.117 / 0.133 / 0.133 | 0.391 / 0.431 / 0.420 | 2.735 / 2.698 / 2.697 |
| pandas | 0.217 / 0.250 / 0.250 | 0.488 / 0.511 / 0.512 | 2.910 / 2.835 / 2.835 |
| scikit-learn | 0.233 / 0.217 / 0.200 | 0.438 / 0.442 / 0.427 | 2.583 / 2.506 / 2.507 |
| flask | 0.250 / 0.267 / 0.283 | 0.533 / 0.540 / 0.560 | 2.451 / 2.329 / 2.328 |
| requests* | 0.200 / 0.200 / 0.200 | 0.427 / 0.446 / 0.439 | 3.467 / 3.327 / 3.324 |
| werkzeug | 0.267 / 0.250 / 0.250 | 0.541 / 0.549 / 0.548 | 2.827 / 2.705 / 2.704 |

\*requests has only 5 held-out completion problems (its held-out split is 2 small files); the
others have 60. One problem = 0.017 exact match (0.2 for requests).

**Clustered training vs the base model**
- **Perplexity fell for all 6 clients in every round, in both arms**, ending 1.4% (numpy) to
  5.0% (flask) below the base model.
- **Edit similarity** after round 5 is above the base model for all 6 clients with static
  membership (+0.004 to +0.040) and for 5 of 6 with dynamic (scikit-learn −0.011).
- **Exact match** moved by at most 2 of 60 problems per client in either arm: up for numpy,
  pandas, flask; unchanged for requests; down 1–2 problems for scikit-learn and werkzeug. Too
  small to call a completion-quality improvement from one seed.

**Static vs dynamic: no difference**
- The dynamic arm's one scheduled re-clustering check (after round 2) found **no separation**:
  pairwise cosine similarity of the round-2 updates −0.011 to 0.186, within-minus-between gap
  0.044 < required 0.1. Decision: fallback, nobody moved. This matches the Dec 11 preview
  (gap 0.045 on the static arm's updates).
- So both arms served the same clusters every round. After round 5 they differ by one problem
  for two clients (flask +1, scikit-learn −1 for dynamic), ≤0.020 edit similarity, ≤0.003
  perplexity: training noise, not an effect of membership. Re-clustering cost 0.45 s.
- Conclusion: dynamic membership correctly declined to move clients when the signal was weak
  and cost nothing, but in this setting it neither helps nor hurts. Showing a benefit needs a
  setting where the initial grouping is wrong (e.g. a mislabelled client or mid-run drift).

## Limitations (stated plainly)
- One seed; small held-out sets (requests: 5 problems). Further seeds have not been run.
- Rank-16 SVD truncation discards 26–34% of the folded cluster update per round in rounds 2–5
  (1–2% in round 1), because each round's residuals add new directions.
- One timing is not compute time: static round-3 client-requests training took 28,450 s of
  wall-clock time with the normal 200 steps (the laptop most likely slept); results unaffected.
- Synthetic mechanism results (where re-clustering repaired a mislabelled client) are kept
  separate and are **not** code-quality evidence.
- The paper PDF was not compiled in this session (no TeX engine available here).
