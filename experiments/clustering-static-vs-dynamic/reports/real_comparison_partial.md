# Real static vs dynamic clustering — seed 0 — INCOMPLETE (monitoring export)

deepseek-ai/deepseek-coder-1.3b-base (NF4), LoRA r16/α16 on q/k/v/o, 200 local steps, lr 0.0002, FedProx μ 0.01, per-cluster SVD (rank 16, token weights), 6 clients, 60 completion problems per client (client-requests: 5), rounds completed: static 5, dynamic 1. All quality numbers are on each client's **held-out** files (never trained on), for the cluster model the client is served after the round. One seed, one run per arm: no error bars; differences of one completion problem (1/60 = 0.017 EM) are within what a single seed can resolve.

## Held-out results after round 1 (round 0 = base model)

| Client | EM r0 | EM static | EM dynamic | ES r0 | ES static | ES dynamic | PPL r0 | PPL static | PPL dynamic | served cluster (static / dynamic) |
|---|---|---|---|---|---|---|---|---|---|---|
| scientific/client-numpy | 0.117 | 0.133 | 0.133 | 0.391 | 0.411 | 0.411 | 2.735 | 2.708 | 2.708 | scientific / scientific |
| scientific/client-pandas | 0.217 | 0.250 | 0.250 | 0.488 | 0.512 | 0.506 | 2.910 | 2.864 | 2.864 | scientific / scientific |
| scientific/client-scikit-learn | 0.233 | 0.217 | 0.233 | 0.438 | 0.434 | 0.447 | 2.583 | 2.537 | 2.537 | scientific / scientific |
| web/client-flask | 0.250 | 0.267 | 0.267 | 0.533 | 0.540 | 0.532 | 2.451 | 2.368 | 2.368 | web / web |
| web/client-requests | 0.200 | 0.200 | 0.200 | 0.427 | 0.439 | 0.438 | 3.467 | 3.378 | 3.364 | web / web |
| web/client-werkzeug | 0.267 | 0.250 | 0.250 | 0.541 | 0.550 | 0.548 | 2.827 | 2.743 | 2.744 | web / web |

## heldout_exact_match by round

| Client | Arm | r0 | r1 | r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|---|---|
| scientific/client-numpy | static | 0.117 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 |
| scientific/client-numpy | dynamic | 0.117 | 0.133 | — | — | — | — |
| scientific/client-pandas | static | 0.217 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 |
| scientific/client-pandas | dynamic | 0.217 | 0.250 | — | — | — | — |
| scientific/client-scikit-learn | static | 0.233 | 0.217 | 0.233 | 0.217 | 0.217 | 0.217 |
| scientific/client-scikit-learn | dynamic | 0.233 | 0.233 | — | — | — | — |
| web/client-flask | static | 0.250 | 0.267 | 0.283 | 0.267 | 0.300 | 0.267 |
| web/client-flask | dynamic | 0.250 | 0.267 | — | — | — | — |
| web/client-requests | static | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 |
| web/client-requests | dynamic | 0.200 | 0.200 | — | — | — | — |
| web/client-werkzeug | static | 0.267 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 |
| web/client-werkzeug | dynamic | 0.267 | 0.250 | — | — | — | — |

## heldout_edit_similarity by round

| Client | Arm | r0 | r1 | r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|---|---|
| scientific/client-numpy | static | 0.391 | 0.411 | 0.429 | 0.415 | 0.425 | 0.431 |
| scientific/client-numpy | dynamic | 0.391 | 0.411 | — | — | — | — |
| scientific/client-pandas | static | 0.488 | 0.512 | 0.506 | 0.501 | 0.504 | 0.511 |
| scientific/client-pandas | dynamic | 0.488 | 0.506 | — | — | — | — |
| scientific/client-scikit-learn | static | 0.438 | 0.434 | 0.453 | 0.436 | 0.440 | 0.442 |
| scientific/client-scikit-learn | dynamic | 0.438 | 0.447 | — | — | — | — |
| web/client-flask | static | 0.533 | 0.540 | 0.545 | 0.542 | 0.555 | 0.540 |
| web/client-flask | dynamic | 0.533 | 0.532 | — | — | — | — |
| web/client-requests | static | 0.427 | 0.439 | 0.446 | 0.438 | 0.431 | 0.446 |
| web/client-requests | dynamic | 0.427 | 0.438 | — | — | — | — |
| web/client-werkzeug | static | 0.541 | 0.550 | 0.548 | 0.551 | 0.547 | 0.549 |
| web/client-werkzeug | dynamic | 0.541 | 0.548 | — | — | — | — |

## heldout_perplexity by round

| Client | Arm | r0 | r1 | r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|---|---|
| scientific/client-numpy | static | 2.735 | 2.708 | 2.703 | 2.701 | 2.699 | 2.698 |
| scientific/client-numpy | dynamic | 2.735 | 2.708 | — | — | — | — |
| scientific/client-pandas | static | 2.910 | 2.864 | 2.851 | 2.844 | 2.838 | 2.835 |
| scientific/client-pandas | dynamic | 2.910 | 2.864 | — | — | — | — |
| scientific/client-scikit-learn | static | 2.583 | 2.537 | 2.524 | 2.517 | 2.512 | 2.506 |
| scientific/client-scikit-learn | dynamic | 2.583 | 2.537 | — | — | — | — |
| web/client-flask | static | 2.451 | 2.368 | 2.351 | 2.341 | 2.333 | 2.329 |
| web/client-flask | dynamic | 2.451 | 2.368 | — | — | — | — |
| web/client-requests | static | 3.467 | 3.378 | 3.360 | 3.341 | 3.329 | 3.327 |
| web/client-requests | dynamic | 3.467 | 3.364 | — | — | — | — |
| web/client-werkzeug | static | 2.827 | 2.743 | 2.724 | 2.716 | 2.710 | 2.705 |
| web/client-werkzeug | dynamic | 2.827 | 2.744 | — | — | — | — |

## Dynamic minus static after round 1

Positive EM/ES differences and negative perplexity differences favour the dynamic arm.

| Client | EM D−S | problems | ES D−S | PPL D−S | served (static / dynamic) |
|---|---|---|---|---|---|
| scientific/client-numpy | +0.000 | +0 of 60 | -0.000 | +0.000 | scientific / scientific |
| scientific/client-pandas | +0.000 | +0 of 60 | -0.006 | +0.000 | scientific / scientific |
| scientific/client-scikit-learn | +0.017 | +1 of 60 | +0.013 | +0.000 | scientific / scientific |
| web/client-flask | +0.000 | +0 of 60 | -0.007 | +0.000 | web / web |
| web/client-requests | +0.000 | +0 of 5 | -0.001 | -0.014 | web / web |
| web/client-werkzeug | +0.000 | +0 of 60 | -0.002 | +0.001 | web / web |

## Membership and re-clustering decisions

| Arm | Round | Decision | Moved | Reason |
|---|---|---|---|---|
| static | 1 | static_mode | — | static arm: membership never re-evaluated |
| static | 2 | static_mode | — | static arm: membership never re-evaluated |
| static | 3 | static_mode | — | static arm: membership never re-evaluated |
| static | 4 | static_mode | — | static arm: membership never re-evaluated |
| static | 5 | static_mode | — | static arm: membership never re-evaluated |
| dynamic | 1 | not_due | — | round 1 not in schedule [2] |

## Timings (seconds, summed over clients)

| Arm | Round | train (process) | aggregate | cluster | eval |
|---|---|---|---|---|---|
| static | 1 | 2347 | 26.2 | 0.00 | 716 |
| static | 2 | 2530 | 7.7 | 0.00 | 754 |
| static | 3 | 30627 | 6.3 | 0.00 | 547 |
| static | 4 | 2773 | 6.1 | 0.00 | 582 |
| static | 5 | 2520 | 7.4 | 0.00 | 740 |
| dynamic | 1 | 2308 | 29.1 | 0.00 | 814 |

Timings are wall-clock (median training loop 330 s per client).
Outlier: static round 3 client-requests training loop 28450 s with 200 optimizer steps (the same step count as every other job): the wall-clock time most likely includes a period when the laptop was asleep, so this timing is not compute time; the trained result is unaffected.

Training metrics (train-loss windows, local-model held-out perplexity) are in `results/real/comparison_rounds.csv` under `train_*` / `local_model_*` columns and are not used for any quality claim above.
