# CLASP P2 (Prasanth) — status for faculty, Fri Dec 11, 2026

**Real run status at the time of writing (09:10):** static arm, rounds 0–4 complete (round 5
running, due ~10:00); dynamic arm not started yet (it runs after static; ~5 h). Every number
below is copied from `reports/real_comparison_partial.md`, which `export_real.py` builds from
the saved run files. Seed 0, one run: no error bars.

## What was done (Dec 4–10 tasks)
1. **Scientific clients materialized from the real repositories** (numpy v2.1.3, pandas v2.2.3,
   scikit-learn 1.5.2, via the existing partition pipeline). A data audit checks every file's
   fingerprint and finds **no held-out file duplicated in any client's training data**. A
   line-ending bug in the materializer was found and fixed (with a regression test).
2. **The missing multi-round driver was built**: real local training (deepseek-coder-1.3b, 4-bit,
   LoRA r16), per-cluster SVD aggregation, re-clustering, redistribution and held-out evaluation,
   with checkpoints/resume and isolation checks. The cross-round rule reuses CLASP's existing
   `accumulate_svd_lowrank`. Tests: 22 new driver tests; 1,836 tests pass across the cluster,
   edge, evaluation, registry, integration and driver suites with no stall (three edge test
   files that load the model onto the GPU are deferred until the experiment frees the GPU).
3. **Real 5-round comparison launched** (static vs dynamic clustering, 6 clients).

## Real results so far — static clustering, held-out files only

Model each client is served: base (round 0) and its cluster model after round 4.

| Client | Exact match r0 → r4 | Edit similarity r0 → r4 | Perplexity r0 → r4 |
|---|---|---|---|
| numpy | 0.117 → 0.133 | 0.391 → 0.425 | 2.735 → 2.699 |
| pandas | 0.217 → 0.250 | 0.488 → 0.504 | 2.910 → 2.838 |
| scikit-learn | 0.233 → 0.217 | 0.438 → 0.440 | 2.583 → 2.512 |
| flask | 0.250 → 0.300 | 0.533 → 0.555 | 2.451 → 2.333 |
| requests* | 0.200 → 0.200 | 0.427 → 0.431 | 3.467 → 3.329 |
| werkzeug | 0.267 → 0.250 | 0.541 → 0.547 | 2.827 → 2.710 |

\*requests has only 5 held-out completion problems (its held-out split is 2 small files);
the others have 60. One problem = 0.017 exact match (0.2 for requests).

- **Perplexity fell for all 6 clients in every round** (rounds 1, 2, 3 and 4).
- **Edit similarity is above the base model for all 6 clients** at round 4, by 0.002–0.034.
- **Exact match**: up for 3 clients (flask +3 problems, pandas +2, numpy +1), unchanged for 1,
  down by one problem for 2 (scikit-learn, werkzeug). Too small to call a completion-quality
  improvement from one seed.

## Dynamic re-clustering — preview, not the dynamic arm's result
The dynamic rule (configs/dynamic.yaml) applied to the static arm's saved round-2 updates.
Rounds 1–2 are the same protocol in both arms, so this is the dynamic arm's expected input
(up to GPU nondeterminism):

- **Decision: fallback, nobody moves**: within-minus-between similarity gap 0.045 < required 0.1.
- Pairwise cosine similarity of the six clients' round-2 updates: −0.011 to 0.187. The real
  adapter updates do not separate web from scientific projects.
- Consequence if the dynamic arm reproduces it: its membership stays equal to static for all
  rounds, so dynamic re-clustering will not change the outcome in this setting.

## Limitations (stated plainly)
- One seed; small held-out sets (requests: 5 problems).
- Rank-16 SVD truncation discards 27–34% of the folded cluster update per round from round 2 on
  (measured), because each round's residuals add new directions.
- Synthetic mechanism results (where re-clustering repaired a mislabelled client) are kept
  separate and are **not** code-quality evidence.
- The paper PDF was not compiled in this session (no TeX engine available here), so the
  aggregation-error figure has not been visually re-inspected.
