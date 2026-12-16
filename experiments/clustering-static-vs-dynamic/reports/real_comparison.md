# Real static vs dynamic clustering — seed 0 — COMPLETE

deepseek-ai/deepseek-coder-1.3b-base (NF4), LoRA r16/α16 on q/k/v/o, 200 local steps, lr 0.0002, FedProx μ 0.01, per-cluster SVD (rank 16, token weights), 6 clients, 60 completion problems per client (client-requests: 5), rounds completed: static 5, dynamic 5. All quality numbers are on each client's **held-out** files (never trained on), for the cluster model the client is served after the round. Seed 0, one run per arm: no error bars here; one completion problem is 1/60 = 0.017 EM. Statistics across seeds: reports/seed_stats.md.

## Held-out results after round 5 (round 0 = base model)

| Client | EM r0 | EM static | EM dynamic | ES r0 | ES static | ES dynamic | PPL r0 | PPL static | PPL dynamic | served cluster (static / dynamic) |
|---|---|---|---|---|---|---|---|---|---|---|
| scientific/client-numpy | 0.117 | 0.133 | 0.133 | 0.391 | 0.431 | 0.420 | 2.735 | 2.698 | 2.697 | scientific / scientific |
| scientific/client-pandas | 0.217 | 0.250 | 0.250 | 0.488 | 0.511 | 0.512 | 2.910 | 2.835 | 2.835 | scientific / scientific |
| scientific/client-scikit-learn | 0.233 | 0.217 | 0.200 | 0.438 | 0.442 | 0.427 | 2.583 | 2.506 | 2.507 | scientific / scientific |
| web/client-flask | 0.250 | 0.267 | 0.283 | 0.533 | 0.540 | 0.560 | 2.451 | 2.329 | 2.328 | web / web |
| web/client-requests | 0.200 | 0.200 | 0.200 | 0.427 | 0.446 | 0.439 | 3.467 | 3.327 | 3.324 | web / web |
| web/client-werkzeug | 0.267 | 0.250 | 0.250 | 0.541 | 0.549 | 0.548 | 2.827 | 2.705 | 2.704 | web / web |

## heldout_exact_match by round

| Client | Arm | r0 | r1 | r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|---|---|
| scientific/client-numpy | static | 0.117 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 |
| scientific/client-numpy | dynamic | 0.117 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 |
| scientific/client-pandas | static | 0.217 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 |
| scientific/client-pandas | dynamic | 0.217 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 |
| scientific/client-scikit-learn | static | 0.233 | 0.217 | 0.233 | 0.217 | 0.217 | 0.217 |
| scientific/client-scikit-learn | dynamic | 0.233 | 0.233 | 0.233 | 0.217 | 0.217 | 0.200 |
| web/client-flask | static | 0.250 | 0.267 | 0.283 | 0.267 | 0.300 | 0.267 |
| web/client-flask | dynamic | 0.250 | 0.267 | 0.267 | 0.267 | 0.300 | 0.283 |
| web/client-requests | static | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 |
| web/client-requests | dynamic | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 |
| web/client-werkzeug | static | 0.267 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 |
| web/client-werkzeug | dynamic | 0.267 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 |

## heldout_edit_similarity by round

| Client | Arm | r0 | r1 | r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|---|---|
| scientific/client-numpy | static | 0.391 | 0.411 | 0.429 | 0.415 | 0.425 | 0.431 |
| scientific/client-numpy | dynamic | 0.391 | 0.411 | 0.415 | 0.414 | 0.419 | 0.420 |
| scientific/client-pandas | static | 0.488 | 0.512 | 0.506 | 0.501 | 0.504 | 0.511 |
| scientific/client-pandas | dynamic | 0.488 | 0.506 | 0.505 | 0.504 | 0.507 | 0.512 |
| scientific/client-scikit-learn | static | 0.438 | 0.434 | 0.453 | 0.436 | 0.440 | 0.442 |
| scientific/client-scikit-learn | dynamic | 0.438 | 0.447 | 0.453 | 0.429 | 0.440 | 0.427 |
| web/client-flask | static | 0.533 | 0.540 | 0.545 | 0.542 | 0.555 | 0.540 |
| web/client-flask | dynamic | 0.533 | 0.532 | 0.542 | 0.539 | 0.558 | 0.560 |
| web/client-requests | static | 0.427 | 0.439 | 0.446 | 0.438 | 0.431 | 0.446 |
| web/client-requests | dynamic | 0.427 | 0.438 | 0.438 | 0.438 | 0.446 | 0.439 |
| web/client-werkzeug | static | 0.541 | 0.550 | 0.548 | 0.551 | 0.547 | 0.549 |
| web/client-werkzeug | dynamic | 0.541 | 0.548 | 0.550 | 0.547 | 0.549 | 0.548 |

## heldout_perplexity by round

| Client | Arm | r0 | r1 | r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|---|---|
| scientific/client-numpy | static | 2.735 | 2.708 | 2.703 | 2.701 | 2.699 | 2.698 |
| scientific/client-numpy | dynamic | 2.735 | 2.708 | 2.704 | 2.701 | 2.699 | 2.697 |
| scientific/client-pandas | static | 2.910 | 2.864 | 2.851 | 2.844 | 2.838 | 2.835 |
| scientific/client-pandas | dynamic | 2.910 | 2.864 | 2.851 | 2.844 | 2.838 | 2.835 |
| scientific/client-scikit-learn | static | 2.583 | 2.537 | 2.524 | 2.517 | 2.512 | 2.506 |
| scientific/client-scikit-learn | dynamic | 2.583 | 2.537 | 2.524 | 2.517 | 2.512 | 2.507 |
| web/client-flask | static | 2.451 | 2.368 | 2.351 | 2.341 | 2.333 | 2.329 |
| web/client-flask | dynamic | 2.451 | 2.368 | 2.351 | 2.340 | 2.334 | 2.328 |
| web/client-requests | static | 3.467 | 3.378 | 3.360 | 3.341 | 3.329 | 3.327 |
| web/client-requests | dynamic | 3.467 | 3.364 | 3.355 | 3.349 | 3.328 | 3.324 |
| web/client-werkzeug | static | 2.827 | 2.743 | 2.724 | 2.716 | 2.710 | 2.705 |
| web/client-werkzeug | dynamic | 2.827 | 2.744 | 2.726 | 2.716 | 2.710 | 2.704 |

## Dynamic minus static after round 5

Positive EM/ES differences and negative perplexity differences favour the dynamic arm.

| Client | EM D−S | problems | ES D−S | PPL D−S | served (static / dynamic) |
|---|---|---|---|---|---|
| scientific/client-numpy | +0.000 | +0 of 60 | -0.011 | -0.001 | scientific / scientific |
| scientific/client-pandas | +0.000 | +0 of 60 | +0.001 | +0.000 | scientific / scientific |
| scientific/client-scikit-learn | -0.017 | -1 of 60 | -0.014 | +0.001 | scientific / scientific |
| web/client-flask | +0.017 | +1 of 60 | +0.020 | -0.001 | web / web |
| web/client-requests | +0.000 | +0 of 5 | -0.007 | -0.003 | web / web |
| web/client-werkzeug | +0.000 | +0 of 60 | -0.000 | -0.001 | web / web |

## Membership and re-clustering decisions

| Arm | Round | Decision | Moved | Reason |
|---|---|---|---|---|
| static | 1 | static_mode | — | static arm: membership never re-evaluated |
| static | 2 | static_mode | — | static arm: membership never re-evaluated |
| static | 3 | static_mode | — | static arm: membership never re-evaluated |
| static | 4 | static_mode | — | static arm: membership never re-evaluated |
| static | 5 | static_mode | — | static arm: membership never re-evaluated |
| dynamic | 1 | not_due | — | round 1 not in schedule [2] |
| dynamic | 2 | fallback | — | weak separation (within-between gap 0.044 < 0.1) |
| dynamic | 3 | not_due | — | round 3 not in schedule [2] |
| dynamic | 4 | not_due | — | round 4 not in schedule [2] |
| dynamic | 5 | not_due | — | round 5 not in schedule [2] |

Cosine similarity of round-2 updates (dynamic arm):

| | client-numpy | client-pandas | client-scikit-learn | client-flask | client-requests | client-werkzeug |
|---|---|---|---|---|---|---|
| client-numpy | 1.000 | 0.066 | 0.071 | 0.045 | 0.058 | 0.068 |
| client-pandas | 0.066 | 1.000 | 0.086 | 0.103 | 0.064 | 0.105 |
| client-scikit-learn | 0.071 | 0.086 | 1.000 | 0.063 | 0.049 | 0.081 |
| client-flask | 0.045 | 0.103 | 0.063 | 1.000 | -0.003 | 0.186 |
| client-requests | 0.058 | 0.064 | 0.049 | -0.003 | 1.000 | -0.011 |
| client-werkzeug | 0.068 | 0.105 | 0.081 | 0.186 | -0.011 | 1.000 |

## Timings (seconds, summed over clients)

| Arm | Round | train (process) | aggregate | cluster | eval |
|---|---|---|---|---|---|
| static | 1 | 2347 | 26.2 | 0.00 | 716 |
| static | 2 | 2530 | 7.7 | 0.00 | 754 |
| static | 3 | 30627 | 6.3 | 0.00 | 547 |
| static | 4 | 2773 | 6.1 | 0.00 | 582 |
| static | 5 | 2520 | 7.4 | 0.00 | 740 |
| dynamic | 1 | 2308 | 29.1 | 0.00 | 814 |
| dynamic | 2 | 2456 | 7.3 | 0.45 | 779 |
| dynamic | 3 | 2381 | 4.0 | 0.00 | 537 |
| dynamic | 4 | 2356 | 5.6 | 0.00 | 562 |
| dynamic | 5 | 2375 | 5.8 | 0.00 | 549 |

Timings are wall-clock (median training loop 328 s per client).
Outlier: static round 3 client-requests training loop 28450 s with 200 optimizer steps (the same step count as every other job): the wall-clock time most likely includes a period when the laptop was asleep, so this timing is not compute time; the trained result is unaffected.

Training metrics (train-loss windows, local-model held-out perplexity) are in `results/real/comparison_rounds.csv` under `train_*` / `local_model_*` columns and are not used for any quality claim above.
