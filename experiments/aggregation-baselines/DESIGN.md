# Design note — aggregation baselines + static vs dynamic clustering

Owner: P2 Prasanth · Phase III (23CSE499), CO1 · written Wed Nov 18, 2026 · updated Sat Nov 21 with harness numbers

## 1. Question and hypotheses

**Q1 (aggregation).** When clients train LoRA adapters separately, how much of the
true averaged update does each aggregation method lose, and does that loss show
up as worse code-completion quality?

- **H1a.** Naive averaging (mean of A, mean of B) has a large aggregation error
  whenever clients train their own A, because `mean(B) @ mean(A) != mean(B @ A)`.
- **H1b.** SVD-exact (exact weighted mean of `B_k A_k`, then best rank-r
  truncation) has the lowest error of any rank-r method. This is a theorem
  (Eckart–Young), so the experiment measures *how much* lower, not *whether*.
- **H1c.** At the same communication cost (rank r), SVD-exact gives held-out
  quality at least as good as naive and FFA-LoRA. This is a hypothesis to test,
  not an expectation: lower reconstruction error does not guarantee better
  prediction quality (the Nov 25 toy run already shows exact FFA aggregation
  with worse loss). H1c is rejected if SVD-exact is worse on the paired per-seed
  comparison.

**Q2 (clustering).** Does re-clustering clients by the direction of their updates
(D4: k-means, k = 2, on cosine of ΔW from round 3) beat the static project
clusters?

- **H2.** Dynamic clustering gives equal or better per-cluster quality and never
  merges clients whose updates point in opposite directions.

## 2. Factors and levels

| Factor | Levels |
|---|---|
| Aggregation method | naive · FFA-LoRA (frozen shared A) · FLoRA (stacking) · SVD-exact |
| Clustering | static (project labels) · dynamic (D4, from round 3) |
| Seed | 0, 1, 2 |

Method summary (implemented in `services/cluster/src/cluster/aggregation.py`, `aggregate(method, ...)`):

| Method | Server step | Output rank | Exact? |
|---|---|---|---|
| naive | weighted mean of A and of B separately | r | no |
| FFA-LoRA | A frozen and shared; weighted mean of B | r | yes, only if A is shared |
| FLoRA | stack `[c_k B_k]` and `[A_k]` | k·r | yes, but rank grows with clients |
| SVD-exact | exact mean of `B_k A_k`, truncated SVD to rank r | r | optimal at rank r |

## 3. Held fixed

**Adapter width rule.** Every client trains at local width r = 16. Any method whose
server output is wider (FLoRA: K·16, e.g. 48 for 3 clients) is reported in its
own row with the output width stated, and is not counted as a same-cost
comparison with the width-16 methods.

Base model deepseek-coder-1.3b-base (4-bit NF4) · LoRA r = 16, alpha = 16,
q/k/v/o · seq_len 1024 · 200 steps per client per round · FedProx μ = 0.01 ·
6 clients (web: flask, requests, werkzeug; scientific: numpy, pandas,
scikit-learn) · client weights = training tokens · same data split and held-out
files for every method.

## 4. Metrics

1. **Aggregation error** per (layer, module):
   `||ΔW_agg − Σ_k w_k B_k A_k||_F / ||Σ_k w_k B_k A_k||_F`; report mean and max over the 96 modules.
2. **Quality**: held-out perplexity and completion metrics, using P5's evaluation protocol.
3. **Communication**: bytes per round down and up (rank × (in + out) × modules × layers).
4. **Clustering only**: per-cluster quality, assignment stability across rounds,
   silhouette of the cosine-similarity matrix.

Statistics: mean ± 95% CI over 3 seeds; paired comparison per seed against
SVD-exact; effect size (Cohen's d); Holm correction across comparisons.

## 5. Runs and GPU budget

Measured on the dev GPU (RTX 3050 6 GB laptop, Fri Nov 20 smoke):
**2.38 s per training step, 1.77 GB peak VRAM**. So 200 steps ≈ 8 min per client,
≈ 48 min for 6 clients, in line with the 55.8 min training measured in
`w4w5-g2-g3-round`.

**Saving.** The aggregation method only changes the server step, so naive,
FLoRA and SVD-exact can aggregate the *same* round-1 client adapters. Only
FFA-LoRA needs its own training run, because its clients must keep A frozen.

| Block | Runs | GPU-h each | GPU-h |
|---|---|---|---|
| Round-1 client training, standard | 3 seeds | 0.9 | 2.7 |
| Round-1 client training, frozen A (FFA) | 3 seeds | 0.9 | 2.7 |
| Aggregate 4 ways + evaluate | 3 seeds × 4 | 0.1 | 1.2 |
| Clustering ablation (5 rounds) | 2 modes × 3 seeds | 7.0 | 42.0 |
| **Total** | | | **48.6** |

Fallback if GPU quota is short: clustering ablation on seeds 0 and 1 only (−14 GPU-h).

## 6. Early evidence (Sat Nov 21, `run_harness.py`)

Real round-1 web-cluster adapters (flask, requests, werkzeug; 24 layers × 4 modules = 96 modules):

| Method | Output rank | Mean error | Max error |
|---|---|---|---|
| naive | 16 | 33.0% | 39.2% |
| FFA-LoRA | — | not applicable: these clients trained their own A | — |
| FLoRA | 48 | 0.0% | 0.0% |
| SVD-exact | 16 | 17.2% | 22.8% |

Read this as: at the same rank 16, SVD-exact loses about half as much of the true
averaged update as naive averaging. It is **not** zero: three rank-16 updates sum
to a rank-48 update, and squeezing that back to rank 16 costs 17%. FLoRA is
exact but sends 3× the rank, and that grows with every client added. The paper's
claim should be "optimal at fixed rank", not "lossless".

One round, one seed, 3 of the 6 clients (the scientific clients' adapter
weights are not on this machine). Preliminary.

## 7. Threats to validity (first list)

- Only 6 clients and a 1.3B model; error may scale differently with more clients.
- Truncation error depends on how aligned clients are; the web clients may be
  more alike than the scientific ones.
- FFA-LoRA changes training as well as aggregation, so its quality difference
  mixes both effects.
