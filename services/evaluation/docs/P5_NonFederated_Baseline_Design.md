# P5 · Non-federated baselines: experiment design note

**Owner:** Aditya S (P5, Evaluation & Data) · **Plan item:** Wed 18 Nov 2026 (pre-semester plan, Phase III track) · **Status:** draft v1, written 21 Nov 2026
**Paper sections fed:** evaluation protocol, metrics, statistical method, baseline results

Every number in this note is either read from a file in this repository (path given) or marked **ESTIMATE**. Settings the team still has to agree are marked **DECISION NEEDED**.

---

## 1. Research objective

CLASP claims that federated, three-layer LoRA personalization (`base + α·cluster + β·client`) improves code completion on a client's own code without that code leaving the client.

A claim like that only means something next to the alternatives a reviewer will ask about:

| Question a reviewer asks | Baseline that answers it |
|---|---|
| Does any training help at all? | **A. Base model** (no training) |
| Does federation add anything over a client training alone? | **B. Local-only LoRA** |
| How much do we give up by not pooling the data? | **C. Centralized LoRA** (privacy-free upper bound) |

**Hypothesis (H1):** on each client's held-out code,

```
Base  <  Local-only  <  CLASP  ≤  Centralized
```

"<" means better on the primary metric (higher edit similarity / exact match, lower perplexity), with a paired 95% interval that excludes zero.

H1 has three parts, and each is tested and reported on its own:

- **H1a** Local-only > Base: personalization by training works.
- **H1b** CLASP > Local-only: federation and the cluster layer add value beyond training alone. **This is the central claim.**
- **H1c** Centralized ≥ CLASP, with the gap reported: this is the cost of privacy. CLASP beating Centralized is not expected; if it happens it must be explained (e.g. regularisation from the cluster layer), not celebrated.

**Falsification.** If CLASP does not beat Local-only on most clients, the paper reports that federation adds no measurable value at this scale (1.3B, 6 clients). That is still a valid result.

## 2. The three experiments

All three use the same base model, clients, training files, held-out files, evaluation code and decoding settings as the CLASP rounds. The only thing that changes is how the adapter is trained.

### A. Base model (lower bound)
- `deepseek-ai/deepseek-coder-1.3b-base`, frozen, **no adapter**.
- Evaluated on every client's held-out split with the same evaluator as CLASP.
- **No training, so no training seed.** Greedy decoding is deterministic, so seeds 0/1/2 give identical numbers. It is run once, and three repeats are recorded only to confirm determinism (decode noise band = 0).
- An earlier base measurement already exists: base held-out perplexity per client is in `results/edge_rounds/round1_manifest.json`, summarised in `reports/personalization_report.md`. Phase III re-measures it under the pinned evaluation config in §4 so all four arms share one config.

### B. Local-only LoRA
- Each of the six clients trains its own LoRA adapter on its own `repo/` (training) files, starting from the frozen base.
- **No aggregation, no cluster adapter, no communication** (α = 0, nothing sent).
- Evaluated as `base + β·client` with β = 1.0, on that client's own held-out files.
- Six adapters per seed × 3 seeds = 18 training runs.
- **Note:** the round-1 client adapters (`round1_manifest.json`, "client only" column) were trained exactly this way: on the bare base, before any cluster adapter existed. They are a local-only arm at seed 0 and one round's budget. They can serve as a sanity check but not as the final arm, because of the budget question below.
- **DECISION NEEDED: training budget.** A fair comparison gives Local-only the same number of training blocks the client gets in CLASP:
  - **Option 1 (recommended): matched compute.** Local-only budget = the client's per-round budget × number of CLASP rounds (`budget_plan.json`, `sqrt` policy: e.g. flask 73 blocks/round, numpy 292). Any CLASP gain then cannot be explained by more training.
  - **Option 2: single round.** Local-only budget = one round's budget. This favours CLASP and a reviewer will catch it.

### C. Centralized LoRA (upper bound)
- Pool the `repo/` training files of all six clients and train **one** LoRA adapter on the pool, from the frozen base.
- Evaluated as `base + centralized adapter` **separately on each client's held-out files**, so it is scored on exactly the same examples as A, B and CLASP and reported per client.
- 1 training run per seed × 3 seeds = 3 runs.
- **DECISION NEEDED: mixing.** The pool is very unbalanced: about 4,669 of the 4,971 training blocks are scientific (`budget_plan.json`: numpy 1,286 + pandas 1,687 + scikit-learn 1,696 vs flask 80 + requests 52 + werkzeug 170).
  - **Option 1 (recommended): matched exposure.** Each client contributes the same number of blocks it gets in CLASP (sum of the per-client budgets, 1,200 blocks per round-equivalent), shuffled together. This isolates the one thing we want to measure: one shared adapter on pooled data vs federation.
  - **Option 2: natural pooling.** Sample blocks in proportion to pool size. This is more "realistic" but drowns the web clients. If time allows, report it as a secondary row.
- Total budget matched to CLASP's total across clients and rounds (same rule as B).

### CLASP (the arm being compared)
CLASP's own seeds 0/1/2 come from P4's α/β track and P2's aggregation track, with the same evaluator. The design here assumes CLASP is evaluated with the identical config in §4. Otherwise the comparison is void.

## 3. Experimental controls (what is held fixed)

| Control | Value | Source |
|---|---|---|
| Base model | `deepseek-ai/deepseek-coder-1.3b-base` ("dev" profile) | `services/edge/src/edge/config.py`; `experiments/w4w5-g2-g3-round/config.yaml` |
| Model revision | **DECISION NEEDED:** pin the HF commit hash. No revision is recorded in any manifest today. | not recorded |
| Quantization (training) | NF4 4-bit, double quant, bf16 compute (bitsandbytes, CUDA only) | `services/edge/src/edge/model_loader.py` |
| LoRA | r = 16, lora_alpha = 16, targets q/k/v/o_proj, dropout 0.0 | `services/edge/src/edge/train_client.py` (`LORA_*`) |
| Sequence length | 1,024 tokens | `train_client.py`, D8 |
| Optimizer / LR | AdamW, lr 1.0e-3, cosine with 3% warmup, grad clip 1.0 | `experiments/w4w5-g2-g3-round/config.yaml` (the code default is 2e-4; the rounds used 1e-3) |
| Batch | micro-batch 1, grad accum 1 | same |
| Budget policy | `sqrt`, total 1,200 blocks per round, max 2 epochs | `services/edge/budget_plan.json` |
| Dataset | D1 web + scientific; corpus SHA-256 `1d2d6f6e…` (web), `5901ae1a…` (scientific) | `docs/dataset.md`, `reports/corpus_collection_report.md` |
| Clients | web: flask, requests, werkzeug; scientific: numpy, pandas, scikit-learn | `experiments/*/config.yaml` |
| Partitions | project-level, seed 20260616, validated 9/9 | `reports/partition_validation_report.md` |
| Held-out split | 10% of files per client, seed 20260616, the same files P1 trains around | `configs/materialize_client.yaml`; fingerprinted in `results/heldout_split/heldout_manifest_v1.json` (Nov 21 deliverable) |
| Training seeds | 0, 1, 2 (`set_determinism`: python, numpy, torch, cuda) | `train_client.py` |
| Evaluation | §4, identical for every arm | |

**Known deviation, carried over and not fixed here:** D1 specified the web cluster as {django, flask, requests}. Every round used {flask, requests, werkzeug}. All arms use the werkzeug composition so the comparison stays internally consistent (`docs/dataset.md`).

## 4. Evaluation configuration (identical for all arms)

| Setting | Value | Source |
|---|---|---|
| Task | next-line completion on held-out `.py` files | `evaluation.completion` |
| Example selection | deterministic: every 7th usable line (stride 7), ≥ 3 prefix lines, target ≥ 4 non-space chars, no comment-only lines, ≤ 60 examples per client | `completion.py`, `edge/completion_eval.py` |
| Prompt | file prefix, left-truncated to the last **512 tokens** | `edge/completion_eval.py` `DEFAULT_PROMPT_TOKENS` |
| Decoding | greedy (`do_sample=False`, 1 beam), max 48 new tokens, cut at first newline | same |
| Example-set identity | `examples_sha256` recorded per client; arms are compared only when it matches | `completion.examples_fingerprint` |
| Guard | general ability on `line_guard_v1` (300 problems from Click/Jinja2/Colorama, never trained on), D5 tolerance 2 points | `CLASP_Team102_Dataset/4_line_completion_benchmark/` |

## 5. Metrics

| Metric | Definition | Direction |
|---|---|---|
| **Edit similarity** (primary) | mean of `1 − lev(pred, gold) / max(|pred|, |gold|)` over stripped lines (CodeXGLUE / RepoBench) | higher |
| **Exact match** | fraction of examples where stripped pred == stripped gold | higher |
| **Perplexity** | token-level perplexity on the client's held-out blocks (`edge.train_client.evaluate`, the repo's single implementation) | lower |
| **Personalization delta** | arm − base, per client, per metric (e.g. Δppl, ΔES) | ES up / ppl down |
| **Federation gain** | CLASP − Local-only per client: the test of H1b | |
| **Privacy gap** | Centralized − CLASP per client: H1c | |
| **Guard** | drop in general-ability score vs base; flagged if > 2 points and beyond the paired noise floor | ≤ 2 pts |

## 6. Statistical methodology

The unit of analysis is the **client**. Results are reported per client and as a macro-average over the six clients (each client weighted equally, so the three scientific clients cannot dominate).

1. **Across seeds (training variation).** For trained arms (B, C, CLASP), report mean ± 95% CI over seeds 0/1/2 using the t-distribution (t₀.₉₇₅,₂ = 4.303). With n = 3 these intervals are wide. That's the honest price of 3 seeds, and it is stated in the paper.
2. **Across examples (test-set variation).** For a pair of arms on the same client and seed, use the **paired bootstrap** over identical held-out examples (10,000 resamples, seed 0, percentile 95% CI). This uses the existing `eval_harness/noise.py::paired_bootstrap_diff_ci`. Pairing is valid only when both arms have the same `examples_sha256`.
3. **Combined (primary inference for H1a–c).** For each client, the per-example difference is averaged over the 3 seeds first, then the paired bootstrap runs on those seed-averaged differences. Report the mean difference, its 95% CI, and whether the CI excludes 0.
4. **Effect size.** Report the raw mean difference (the main effect size, in metric units) plus **Cohen's d_z** for the paired per-example differences (mean diff / SD of diffs). Exact match is binary per example, so also report discordant counts (McNemar style), as the guard analysis already does (`noise.paired_min_detectable_drop`).
5. **Multiple comparisons.** Three planned comparisons (H1a, H1b, H1c) × six clients. These are reported per client without correction as descriptive results. The headline claim uses the macro-average with a Holm–Bonferroni adjustment across the three hypotheses.
6. **Power check, stated up front.** At 60 examples per client and an assumed discordance of 0.1, an exact-match change smaller than about 0.08 is inside noise (`reports/eval_noise_report.md`). client-requests yields only 31 examples (`reports/in_project_eval_report.md`) and is flagged as the least reliable row.
7. **Decode noise.** Greedy decoding gives a decode noise band of 0. Seed variation (step 1) is the noise that matters, and it is reported as such.

## 7. Compute plan and GPU-hour estimate

Reference: P1's recorded runs on an RTX 2050 (4 GB). Training all six round-1 client adapters took **55.8 min**, and one full round took 27.8 min (`experiments/w4w5-g2-g3-round/config.yaml`, back-filled from SUMMARY.md).

| Arm | Runs | GPU-h per run (ESTIMATE) | Total (ESTIMATE) |
|---|---|---|---|
| A. Base | 1 eval over 6 clients (+2 determinism repeats) | 0.25 | 0.75 |
| B. Local-only (Option 1: matched to 2 rounds) | 3 seeds × 6 clients | 0.93 per seed for 1 round's budget × 2 rounds = 1.9 | 5.6 + eval 0.75 = **6.4** |
| C. Centralized (matched exposure) | 3 seeds × 1 adapter | about 1.9 (same total blocks as B) | 5.6 + eval 0.75 = **6.4** |
| **Total** | | | **about 13.5 GPU-h** |

The estimates scale linearly from the RTX 2050 timings. A Kaggle T4/P100 should be faster, but this hasn't been measured. Kaggle's weekly GPU quota is limited (check it in Kaggle's settings), and 13.5 h fits in one to two weeks of quota. If quota runs short, cut in this order: Centralized natural-pooling row → seed 2 of Centralized → never cut Base or Local-only seeds 0/1.

**Platform constraint:** training uses bitsandbytes NF4, which needs CUDA. A Mac (MPS) can run **evaluation only**, unquantized, and those numbers are not interchangeable with NF4 numbers (see `reports/p5_smoke_test_report.md`). All paper numbers must come from one platform.

## 8. Outputs

- `experiments/nonfed-baselines/config.yaml`: every parameter above (config-driven, D9)
- one run manifest per (arm, seed): seed, config hash, adapter sha256, `examples_sha256`, held-out manifest hash, GPU-h
- per-example rows for every evaluation (needed for the paired bootstrap)
- table: arms × clients, mean ± CI; figure: FL vs local vs centralized (Dec 9)

## 9. Schedule (from the pre-semester plan)

| Date | Step |
|---|---|
| Wed 25 Nov | launch Base + Local-only, seed 0 |
| Mon 30 Nov | launch Centralized, seed 0 |
| Tue 1 Dec | analysis script: FL vs local vs centralized |
| Fri 4 Dec | seed-0 results table |
| Mon 7 / Mon 14 Dec | seeds 1 / 2 |
| Tue 15 Dec | statistics on seeds 0–1 |
| Mon 21 Dec | final figure with error bars |

## 10. Decisions needed before Wed 25 Nov

1. Local-only training budget: matched compute (recommended) or single round.
2. Centralized mixing: matched exposure (recommended) or natural pooling.
3. Number of CLASP rounds the budgets are matched to (2 so far; D8 allows up to 5).
4. Pin the HF model revision hash for all tracks.
5. Platform for all paper numbers (Kaggle CUDA vs P1's RTX 2050). Evaluation must run on the same platform and precision as training-time evaluation.
6. Whether the guard runs on `line_guard_v1` for every arm, or only for the final CLASP vs Base comparison (cost about 300 completions per model).
