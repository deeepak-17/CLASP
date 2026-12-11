# Real static vs dynamic clustering — seed 0 — INCOMPLETE (monitoring export)

deepseek-ai/deepseek-coder-1.3b-base (NF4), LoRA r16/α16 on q/k/v/o, 200 local steps, lr 0.0002, FedProx μ 0.01, per-cluster SVD (rank 16, token weights), 6 clients, 60 completion problems per client, rounds completed: static 2. All quality numbers are on each client's **held-out** files (never trained on), for the cluster model the client is served after the round. One seed, one run per arm: no error bars; differences of one completion problem (1/60 = 0.017 EM) are within what a single seed can resolve.

## Held-out results after round 2 (round 0 = base model)

| Client | EM r0 | EM static | EM dynamic | ES r0 | ES static | ES dynamic | PPL r0 | PPL static | PPL dynamic | served cluster (static / dynamic) |
|---|---|---|---|---|---|---|---|---|---|---|
| scientific/client-numpy | 0.117 | 0.133 | — | 0.391 | 0.429 | — | 2.735 | 2.703 | — | scientific / None |
| scientific/client-pandas | 0.217 | 0.250 | — | 0.488 | 0.506 | — | 2.910 | 2.851 | — | scientific / None |
| scientific/client-scikit-learn | 0.233 | 0.233 | — | 0.438 | 0.453 | — | 2.583 | 2.524 | — | scientific / None |
| web/client-flask | 0.250 | 0.283 | — | 0.533 | 0.545 | — | 2.451 | 2.351 | — | web / None |
| web/client-requests | 0.200 | 0.200 | — | 0.427 | 0.446 | — | 3.467 | 3.360 | — | web / None |
| web/client-werkzeug | 0.267 | 0.250 | — | 0.541 | 0.548 | — | 2.827 | 2.724 | — | web / None |

## heldout_exact_match by round

| Client | Arm | r0 | r1 | r2 |
|---|---|---|---|---|
| scientific/client-numpy | static | 0.117 | 0.133 | 0.133 |
| scientific/client-pandas | static | 0.217 | 0.250 | 0.250 |
| scientific/client-scikit-learn | static | 0.233 | 0.217 | 0.233 |
| web/client-flask | static | 0.250 | 0.267 | 0.283 |
| web/client-requests | static | 0.200 | 0.200 | 0.200 |
| web/client-werkzeug | static | 0.267 | 0.250 | 0.250 |

## heldout_edit_similarity by round

| Client | Arm | r0 | r1 | r2 |
|---|---|---|---|---|
| scientific/client-numpy | static | 0.391 | 0.411 | 0.429 |
| scientific/client-pandas | static | 0.488 | 0.512 | 0.506 |
| scientific/client-scikit-learn | static | 0.438 | 0.434 | 0.453 |
| web/client-flask | static | 0.533 | 0.540 | 0.545 |
| web/client-requests | static | 0.427 | 0.439 | 0.446 |
| web/client-werkzeug | static | 0.541 | 0.550 | 0.548 |

## heldout_perplexity by round

| Client | Arm | r0 | r1 | r2 |
|---|---|---|---|---|
| scientific/client-numpy | static | 2.735 | 2.708 | 2.703 |
| scientific/client-pandas | static | 2.910 | 2.864 | 2.851 |
| scientific/client-scikit-learn | static | 2.583 | 2.537 | 2.524 |
| web/client-flask | static | 2.451 | 2.368 | 2.351 |
| web/client-requests | static | 3.467 | 3.378 | 3.360 |
| web/client-werkzeug | static | 2.827 | 2.743 | 2.724 |

## Membership and re-clustering decisions

| Arm | Round | Decision | Moved | Reason |
|---|---|---|---|---|
| static | 1 | static_mode | — | static arm: membership never re-evaluated |
| static | 2 | static_mode | — | static arm: membership never re-evaluated |

## Timings (seconds, summed over clients)

| Arm | Round | train (process) | aggregate | cluster | eval |
|---|---|---|---|---|---|
| static | 1 | 2347 | 26.2 | 0.00 | 716 |
| static | 2 | 2530 | 7.7 | 0.00 | 754 |

Training metrics (train-loss windows, local-model held-out perplexity) are in `results/real/comparison_rounds.csv` under `train_*` / `local_model_*` columns and are not used for any quality claim above.
