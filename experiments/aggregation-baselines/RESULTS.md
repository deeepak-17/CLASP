# Results — aggregation baselines (P2)

## Fri Nov 20 — GPU smoke point

- GPU: NVIDIA GeForce RTX 3050 6 GB Laptop (CUDA available, torch 2.14.0+cu126).
- Command (from `services/edge`, `PYTHONPATH=src`):
  `python -m edge.train_client --client web/client-flask --max-steps 5 --seed 0 --skip-base-eval --log-every 1 --out-dir <results>/smoke-train-flask`
- Result: 5 optimizer steps, **2.38 s/step, peak VRAM 1.77 GB**, adapter written.
  Five steps is only a pipeline check: the loss window is too short to say
  anything about training (the acceptance check reports "loss decreased: False").
- Use: 200 steps ≈ 8 min per client, ≈ 48 min for 6 clients (GPU-hours in DESIGN.md §5).
- Settings: deepseek-coder-1.3b-base, 4-bit NF4, LoRA r = 16, α = 16, q/k/v/o, seq_len 1024,
  seed 0. Output: `results/smoke-train-flask/client-flask/` (adapter + `manifest.json`).
- Failures and fixes: none recorded in this log at the time of the run. The only
  unexpected output was the acceptance check's "loss decreased: False", which is
  expected for a 5-step window and was not treated as a failure.
  *(Add any setup problems you hit, e.g. driver or package issues, here.)*

## Sat Nov 21 — aggregation harness

Code: `aggregate(method, adapters, weights)` in
`services/cluster/src/cluster/aggregation.py` (new: `aggregate_ffa`,
`aggregate_flora`, the dispatch, and the shared error metric).
Tests: `services/cluster/tests/test_aggregation_baselines.py` (9 tests, passing),
including the Eckart–Young check that SVD-exact is never worse than naive at the same rank.

Run (from `services/cluster`):
`..\..\.venv\Scripts\python.exe ..\..\experiments\aggregation-baselines\run_harness.py`
→ `results/harness.json`; add `--real-only` to score only the saved round-1 web
adapters → `results/harness_real_web_round1.json`. Error = relative Frobenius error
against the exact weighted average of the client updates. Client weights are the
training-token counts, normalized to sum to 1.

Aggregation-plus-scoring time on the real adapters (96 modules, CPU, from
`harness_real_web_round1.json`): naive 12.22 s · FLoRA 10.79 s · SVD-exact 13.07 s.

| Input | naive | FFA-LoRA | FLoRA | SVD-exact |
|---|---|---|---|---|
| Synthetic, 6 clients, own A (64×64, r = 16) | 86.2% | n/a | 0.0% (rank 96) | 47.2% |
| Synthetic, 6 clients, shared A | 0.0% | 0.0% | 0.0% (rank 96) | 0.0% |
| **Real round-1 web adapters, 3 clients, 96 modules** | **33.0%** (max 39.2%) | n/a | **0.0%** (rank 48) | **17.2%** (max 22.8%) |

Takeaways:
1. On real adapters, SVD-exact keeps about half the error naive averaging loses, at the same rank and the same bytes.
2. SVD-exact is not lossless: the 17% is the cost of truncating a rank-48 sum to rank 16. FLoRA avoids it by sending 3× the rank.
3. With a shared A, every method is exact. That is FFA-LoRA's whole idea, and why it only applies to clients trained with A frozen.

Status: preliminary (1 round, 1 seed, 3 of 6 clients). Seed-0 table with quality metrics due Fri Dec 4.

## Wed Nov 25 — FFA-LoRA baseline in the simulation (frozen shared A0)

Code:
- `ToyLoRAModel(freeze_a=True)` (`services/cluster/src/cluster/client.py`): every
  `lora_A` is created with `requires_grad=False`, before any optimizer exists, so
  `LoRAClient._trainable()` (the optimizer's parameter list) is the B matrices only.
  Base weights stay frozen as before. After local training the client checks A
  bit-for-bit and raises if it moved; it reports `a_max_abs_change` in its metrics.
- `make_real_clients(..., freeze_a=True)` / `make_clustered_clients(..., freeze_a=True)`
  build FFA clients (`services/cluster/src/cluster/simulation.py`).
- `run_round(..., aggregation="ffa")` averages B with `aggregate_ffa` (which rejects
  clients whose A differ) and then checks the aggregated A is still A0 bit-for-bit.
  `MultiClusterFederation(aggregation="ffa")` does the same per cluster.
- Shared A0: the server's initial adapter, `random_adapter(...)`: A ~ N(0, 0.02),
  B = 0 (PEFT init). Clients receive identical copies through the broadcast, and
  A0 is redistributed unchanged every round.

Tests: `services/cluster/tests/test_ffa_simulation.py` (8 tests, passing; full cluster
suite 401 passed, 1 skipped). They check:
1. A is excluded from the optimizer, B is in it, and the base stays frozen.
2. After local training A is unchanged and B has moved off zero.
3. A deliberately unfrozen A is caught.
4. All clients' A equal A0, and the server output satisfies
   (Σ p_i B_i) A0 = Σ p_i B_i A0 (to float tolerance).
5. Clients that trained their own A are rejected.
6. A stays equal to A0 over 5 rounds while the loss falls.
7. The multi-cluster loop runs FFA and keeps A0 in every cluster.

Run: from `services/cluster`,
`..\..\.venv\Scripts\python.exe ..\..\experiments\aggregation-baselines\run_ffa_sim.py`
→ `results/ffa_sim.json` (config, every round, every seed). `--lr-sweep` →
`results/ffa_sim_lr_sweep.json`.

Setup: 6 toy clients (64-dim, 4 target modules, synthetic non-IID regression),
r = 16, α = 16, FedProx μ = 0.01, 20 local SGD steps, 8 rounds, seeds 0–2. All three
modes start from the same A0 and the same data. Learning rate = best of a grid per
method: FFA 50 (grid 2–100), LoRA 2.0 (grid 0.5–10). Values above those diverged.
FFA needs a much larger step because B's gradient is scaled by the small frozen A.

| Mode | Loss at round 0 | Loss after 8 rounds (mean ± std, 3 seeds) | Aggregation error (mean over rounds) | max abs(A − A0) after aggregation | Upload per client (params) | Output width |
|---|---|---|---|---|---|---|
| FFA-LoRA (freeze A, mean B) | 2.036 | 0.695 ± 0.026 | **0.0 %** | **0** | **4,096** | 16 |
| naive (train A and B, mean factors) | 2.036 | 0.108 ± 0.003 | 4.2 % | 0.44 | 8,192 | 16 |
| SVD-exact (train A and B) | 2.036 | 0.099 ± 0.002 | 1.2 % | 0.64 | 8,192 | 16 |

Takeaways:
1. **The baseline behaves correctly.** A0 never changes (0 drift in every round of
   every seed) and aggregation is exact.
   **Communication caveat:** the "Upload per client" column is a *theoretical* count
   (B only = 4,096 values, half of LoRA's 8,192). The simulator's `fit()` response
   still carries both factors, so the bytes actually transmitted were not halved.
   A B-only payload has to be implemented and measured before claiming the saving.
2. **Exact aggregation did not give better quality here.** FFA's loss stays well
   above both LoRA modes even at its best learning rate, because a frozen random
   A limits what the update can learn. This is the expressiveness cost the FFA
   paper names, and it is why reconstruction error and quality must be reported
   separately.
3. Toy setting only: synthetic regression, no DP, 6 clients. This shows the
   mechanism, not a code-completion result. The real FFA run still needs a
   freeze-A option in the edge trainer (`services/edge`), which does not exist
   yet (DESIGN.md §5: FFA needs its own training run).

## Mon Nov 30 — FLoRA baseline in the simulation (stack, merge, re-init)

**SYNTHETIC.** Toy simulation, not a code-completion result. Code:
`run_flora_round` / `run_flora` in `services/cluster/src/cluster/simulation.py`
(also `run_federated(..., aggregation="flora")`). Tests:
`services/cluster/tests/test_flora_simulation.py`. Output:
`results/flora_sim_seed0.json`, which holds the config, every round and the command.

Repeat with:

    cd services\cluster
    ..\..\.venv\Scripts\python.exe ..\..\experiments\aggregation-baselines\run_flora_sim.py

How a round works: each client gets the shared effective model W (frozen) and a
**fresh** width-16 adapter (A ~ N(0, 0.02), B = 0). It trains A and B. The server
stacks B = [c₁B₁ | … | c₆B₆] and A = [A₁; …; A₆], where c are the declared weights
(num_examples), normalized to sum to 1 and applied once, to B. α is scaled ×6
with the width, so α/r = 1.0 is unchanged. The correction s·B·A is merged into W,
and the next round starts again from fresh width-16 adapters. Because B starts at
0, a merged correction lives only in W and is counted exactly once.

Setup: 6 clients, 64-dim, 4 target modules, r = 16, α = 16, FedProx μ = 0.01,
20 local SGD steps, lr 2.0 (the LoRA setting from Nov 25, not tuned for FLoRA),
5 rounds, seed 0.

| Round | Post-merge loss | Mean local train loss | Reconstruction error | Output factor width | Matrix rank of correction | Seconds |
|---|---|---|---|---|---|---|
| 0 | 1.962 | – | – | – | – | – |
| 1 | 0.648 | 0.488 | 9.6e-09 | 96 | 64 | 4.27* |
| 2 | 0.531 | 0.465 | 1.2e-08 | 96 | 64 | 0.22 |
| 3 | 0.473 | 0.428 | 1.4e-08 | 96 | 64 | 0.24 |
| 4 | 0.433 | 0.396 | 1.6e-08 | 96 | 64 | 0.25 |
| 5 | 0.404 | 0.373 | 1.5e-08 | 96 | 64 | 0.23 |

\* Round 1 includes torch warm-up. Total wall time was 5.3 s. A second run gave
the same losses.

Takeaways:
1. **Stacking is exact.** The stacked correction matches Σ c_k·s·B_k·A_k, computed
   separately, to float32 precision (≤ 1.6e-8 relative error) in every round.
2. **Width is not rank.** The output factor width is 6 × 16 = 96, but the
   correction's numerical rank is 64, the toy dimension.
3. **No dimension errors across rounds.** Local width stays 16 and every client's
   A and B both change during training. Tests check that the base is bit-for-bit
   frozen during local training and that W_t = W₀ + Σ corrections.
4. Not yet comparable to the Nov 25 table (seed 0 only, 5 rounds, untuned lr). The
   four-method seed-0 comparison is scheduled for Dec 3.

## Tue Dec 1 — Results exported as comparable tables

Script: `experiments/aggregation-baselines/export_tables.py`. It only reads the saved
reports and never re-runs an experiment. Regenerate from the repo root with:

    .venv\Scripts\python.exe experiments\aggregation-baselines\export_tables.py

Outputs go to `experiments/aggregation-baselines/results/tables/`:

| File | Contents |
|---|---|
| `reconstruction_error.csv` | Relative Frobenius error vs the exact weighted sum of client updates. `value` is a nonnegative ratio and can exceed 1; `value_percent` = 100 × value. Output factor width is included where available. |
| `prediction_quality.csv` | Loss / perplexity, kept separate from reconstruction error. Simulation loss is labelled `training_data_mse`; the simulations have no held-out split. |
| `coverage.csv` | Experiment group × method: measured / partial / missing / not applicable. |

Every row has method, experiment group, seed, round, client count, local and output
width, metric, value, unit, status and source. Status is `measured`, `not applicable`
(e.g. FFA on clients that trained their own A) or `missing`. A row that is not
measured has an **empty value, never 0**. After writing, the script re-reads the CSVs
and checks 11 values against the source JSON. It also checks the status and value
rules, and that `harness.json` and `harness_real_web_round1.json` agree on the real
errors. It exits non-zero on any mismatch. A tampered copy of the CSVs failed these
checks as intended.

Only rows in the same group are comparable:

| Group | Data / split | Setting | Methods measured |
|---|---|---|---|
| G1 harness, synthetic, own A | random factors, no data | one-shot, 6 clients | naive, flora, svd (ffa n/a) |
| G2 harness, synthetic, shared A | random factors, no data | one-shot, 6 clients | all four |
| G3 harness, **real** web round 1 | deepseek-coder adapters | one-shot, 3 clients | naive, flora, svd (ffa n/a) — error only |
| G4 simulation | synthetic, training-data MSE | 8 rounds, seeds 0–2, per-method lr | ffa, naive, svd |
| G5 simulation | synthetic, training-data MSE | 5 rounds, seed 0, lr 2.0 untuned | flora |

G4 and G5 use the same seed-0 data (both start at loss 1.9620), but they differ in
rounds, seeds and lr policy, so they are kept apart.

Still needed for a controlled four-method comparison (Dec 3):
1. **FLoRA in the G4 setup:** 8 rounds, seeds 0–2, with the lr picked from the same
   grid procedure as the other methods.
2. **FLoRA mean reconstruction error:** `run_flora_sim.py` records only the worst
   module.
3. **A held-out split in the simulation:** every simulation quality number is
   currently training-data MSE.
4. **Real adapters:** no aggregated adapter has a held-out loss, perplexity or
   code-generation score for any method. The per-client held-out numbers in the
   table are references (each client's own adapter before aggregation), not
   method results.
5. **Real FFA:** not applicable until the edge trainer has a freeze-A option.

## Wed Dec 2 — Method section drafted

`paper/method.tex` (included from `paper/main.tex`; successfully compiled with the
desktop editor's compiler on Dec 3) covers notation, SVD aggregation, client clustering, pseudocode for
both, and a TikZ pipeline figure. Every equation names the function that implements
it. A numerical check with a non-trivial scaling (s = 2) confirmed all of these:

- both aggregation paths give s·B′A′ = D_r;
- the error formula √(Σ_{j>r}σ_j²/Σσ_j²) equals ‖D − D_r‖/‖D‖;
- the factor-based cosine equals the cosine of the flattened (BA − B₀A₀);
- the kernel k-means distances equal the explicit centroid distances.

The only proposed item, an automatic re-clustering trigger on the live server, is
labelled as such; today re-clustering runs there only on `POST /recluster`. Added 7
references to `refs.bib` (LoRA, FedProx, Eckart–Young, Sattler et al. clustered FL,
Lloyd, k-means++, kernel k-means). Source comments in `refs.bib` record checks against
the proceedings, publisher pages and original papers. Some IEEE/ACM publisher pages
remain access-limited; the bibliography does not claim every DOI was independently
re-verified there.

## Thu Dec 3 — Four-method comparison, seed 0

**SYNTHETIC. MSE is on the clients' training data (no held-out split). One seed: no
variability estimate.** Script `run_compare_seed0.py`, output
`results/compare_seed0.json`, table `results/tables/compare_seed0.csv` (re-checked
against the JSON by the script: 0 mismatches). Repeat with:

    cd services\cluster
    ..\..\.venv\Scripts\python.exe ..\..\experiments\aggregation-baselines\run_compare_seed0.py

Held fixed for all four methods:
- seed 0, the same 6 client datasets, the same base weights and client weights
  (num_examples; equal here);
- the same start adapter (A random, B = 0);
- r = 16, α = 16, 8 rounds, 20 local steps, FedProx μ = 0.01.

FLoRA now runs with the same dataset, round count and local training budget. It
starts from the shared adapter in round 1, then from fresh width-16 adapters, so it
no longer relies on the Nov 30 five-round run. This is CLASP's merge-and-reset
adaptation of FLoRA stacking. Its training parameterization differs from methods
that continue training an aggregated adapter; the comparison is not an ablation of
only the server aggregation operation or a full reproduction of the paper.

Learning-rate policy, fixed before the comparison: each method takes the rate from
one shared grid {0.5, 1, 2, 5, 10, 20, 50, 100} with the lowest mean final MSE on
**seeds 1 and 2**. Seed 0 is not used for tuning. Chosen: naive 2, FFA 50,
FLoRA 2, SVD 2. FFA's 50 sits next to a diverging 100, and its curve is flat
between 20 and 50 (0.714 vs 0.713).

| Method | lr | MSE round 0 | MSE round 8 | Recon. error, mean (round 8) | Recon. error, max (round 8) | Output width | Aggregation time (s) | Round time (s) |
|---|---|---|---|---|---|---|---|---|
| naive | 2 | 1.962 | 0.106 | 0.38 % | 0.76 % | 16 | 0.0018 | 0.24 |
| FFA-LoRA | 50 | 1.962 | 0.660 | 0 | 0 | 16 | 0.0023 | 0.19 |
| FLoRA | 2 | 1.962 | 0.342 | 0 (rounded) | 0 (rounded) | **96** | 0.0006 | 0.24 |
| SVD | 2 | 1.962 | **0.097** | 0.29 % | 0.62 % | 16 | 0.0169 | 0.25 |

Reconstruction error is measured against the exact weighted sum of each method's own
client updates in that round. The shared function rounds it to 6 decimals, which is
why FLoRA shows 0. An independent replay using float64 products of the stored
float32 factors gave round-8 mean relative error 1.5892615671192833e-8 and maximum
1.6727441291613945e-8 (ratios, approximately 1.6e-6 percent). This check isolates
factor rounding; the shared scorer also multiplies factors in their stored dtype.
Aggregation time is the server call alone,
mean over rounds; for FLoRA the stacking call is re-run on the same inputs and timed.
Round time covers local training of all clients, aggregation and evaluation.

Checks:
- round-0 MSE is identical for all four methods, so they share the same start;
- naive, FFA and SVD reproduce the Nov 25 seed-0 curves exactly;
- the same rate policy picked the same rates as the Nov 25 grid.

Takeaways:
1. **Low reconstruction error did not mean lower training MSE.** FLoRA and FFA
   aggregate exactly in real arithmetic but finish with 3.5× and 6.8× SVD's MSE.
   FLoRA is slightly ahead after round 1 (0.627 vs 0.639) and then falls behind.
   It restarts the local adapter with B = 0 each round, while retaining all prior
   corrections in the effective base. It does not restart the learned model from
   zero. SVD and naive continue training their aggregated factors. These different
   training parameterizations may affect optimization; this run does not isolate
   the reason for the MSE gap. FFA restricts updates to the shared A's row space.
2. **SVD and naive finish close together (0.097 vs 0.106).** In this toy setting,
   clients start each round from the same adapter and drift little in 20 steps,
   so naive's cross-term error is small (0.4 %). On the real round-1 adapters it is
   33 %.
3. FLoRA's stacked output is 6× wider (96 vs 16). This is a factor-storage cost,
   not a measured network cost: the in-process simulation merges the correction
   into each client's effective base and performs no network transfers.
4. **One seed:** these gaps have no error bars. Seeds 1 and 2 were used for
   tuning, so a fair spread needs new seeds (e.g. 3–5).

### Dec 3 verification

- Replayed all four seed-0 methods using the saved selected learning rates. Every
  round's MSE, reported reconstruction errors and output width matched the saved
  JSON; the original reports and timing measurements were not overwritten.
- Confirmed the selected learning rate minimizes each method's saved tuning grid;
  the 64 tuning runs were not repeated in this verification.
- The CSV/JSON verifier passed, and all 12 cited bibliography keys exist.
- 31 baseline/simulation tests and 28 aggregation/clustering tests passed (59 total).
  This is targeted verification, not a claim that the full repository suite passed.
- Corrected the method figure's round order, the zero-update cosine convention,
  width-versus-rank wording, QR-core dimensions and the attribution of CLASP's
  residual composition rule. The updated LaTeX project compiled successfully.

## Fri Dec 4 — Seed-0 results table

Script `make_seed0_table.py` reads the saved reports only and writes
`results/tables/seed0_table.md`, `seed0_real_adapters.csv` and `seed0_simulation.csv`.
It then re-checks every numeric cell against the JSON: **0 mismatches**.

There are two tables, kept apart:
- **Table A, real adapters:** reconstruction error only, with an empty "not measured"
  prediction column.
- **Table B, simulation:** training-data MSE plus reconstruction error.

| Real, round 1, 3 web clients, 96 modules | naive | FFA-LoRA | FLoRA | SVD |
|---|---|---|---|---|
| Mean / max recon. error (%) | 32.99 / 39.22 | n/a | 0* / 0* | 17.19 / 22.80 |
| Output factor width (local 16) | 16 | — | 48 | 16 |
| Held-out loss / completion | not measured | not measured | not measured | not measured |

Findings:
1. At the same width, SVD halves naive averaging's reconstruction error on real
   adapters. It is still lossy: three rank-16 updates span up to 48 directions.
2. Exact aggregation (FLoRA, FFA) did not give lower *training* MSE in the simulation:
   0.342 and 0.660 against SVD's 0.097.
3. No quality claim can be made for real merged adapters yet.

**Correction.** The Dec 3 table's timing columns do not match any statistic of
`compare_seed0.json`, probably because a later execution replaced the report. Its MSE
and error values do match. The new table recomputes timings from the JSON:
- round 1 is shown separately, because it includes warm-up;
- rounds 2–8 are shown as a mean.

`compare_seed0.csv` `*_seconds_mean` includes round 1.

## Tue Dec 8 — Introduction and contributions

- New file `paper/intro.tex`. It contains the motivation, the problem, the four
  headline RQs from `research_questions.md`, and the contributions labelled
  implemented / in progress, followed by an explicit evidence-scope paragraph.
- **Novelty fix.** FlexLoRA (NeurIPS 2024, arXiv 2402.11505, Sec. 3.2) already forms
  Σ nᵢ s Bᵢ Aᵢ / Σ nᵢ and redistributes its truncated SVD. CLASP's SVD rule is that rule
  at one shared rank. `related_work.tex` and `method.tex` no longer present it as a new
  "fourth option".
- Added CF-LoRA (arXiv 2609.36986, preprint, Sep 2026), which clusters clients by cosine
  of B factors, plus HiLoRA (CVPR 2026) and FedDPA (NeurIPS 2024).
- The 4 new `refs.bib` entries were verified on arXiv and the venue pages; page ranges
  are omitted.

## Wed Dec 9 — Aggregation-error figure

- `make_agg_error_figure.py` writes `paper/figures/agg_error.tex` (TikZ, greyscale),
  `agg_error_values.csv` and `agg_error_caption.txt`.
- Panel (a) shows the real adapters and panel (b) the simulation at round 8. They are
  separate experiments.
- FFA is marked n/a in (a). "0*" means exact and rounded to 0 by the 6-decimal scorer.
  There are no error bars.
- The plotted values were re-checked against the JSON: 0 mismatches.
- matplotlib is not installed, so TikZ was used. The figure has not been rendered on this
  machine (no TeX installed).

## Thu Dec 10 — Integration

- `paper/main.tex` now builds intro → related work → method → results
  (`results_aggregation.tex` with the figure).
- Static checks found no undefined refs or cites, no duplicate labels or bib keys, and
  balanced braces and environments. Every `\texttt` code name exists.
- **Not compiled:** pdflatex/BibTeX are not installed here, and fetching a TeX engine was
  not permitted in this session. Compile on Overleaf or after installing MiKTeX.
