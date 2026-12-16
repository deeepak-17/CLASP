# Real static vs dynamic clustering — seed 1 — INCOMPLETE (monitoring export)

deepseek-ai/deepseek-coder-1.3b-base (NF4), LoRA r16/α16 on q/k/v/o, 200 local steps, lr 0.0002, FedProx μ 0.01, per-cluster SVD (rank 16, token weights), 6 clients, 60 completion problems per client (client-requests: 5), rounds completed: static 0. All quality numbers are on each client's **held-out** files (never trained on), for the cluster model the client is served after the round. Seed 1, one run per arm: no error bars here; one completion problem is 1/60 = 0.017 EM. Statistics across seeds: reports/seed_stats.md.

## Held-out results after round 0 (round 0 = base model)

| Client | EM r0 | EM static | EM dynamic | ES r0 | ES static | ES dynamic | PPL r0 | PPL static | PPL dynamic | served cluster (static / dynamic) |
|---|---|---|---|---|---|---|---|---|---|---|
| scientific/client-numpy | 0.117 | 0.117 | — | 0.391 | 0.391 | — | 2.735 | 2.735 | — | base / None |
| scientific/client-pandas | 0.217 | 0.217 | — | 0.488 | 0.488 | — | 2.910 | 2.910 | — | base / None |
| scientific/client-scikit-learn | 0.233 | 0.233 | — | 0.438 | 0.438 | — | 2.583 | 2.583 | — | base / None |
| web/client-flask | 0.250 | 0.250 | — | 0.533 | 0.533 | — | 2.451 | 2.451 | — | base / None |
| web/client-requests | 0.200 | 0.200 | — | 0.427 | 0.427 | — | 3.467 | 3.467 | — | base / None |
| web/client-werkzeug | 0.267 | 0.267 | — | 0.541 | 0.541 | — | 2.827 | 2.827 | — | base / None |

## heldout_exact_match by round

| Client | Arm | r0 |
|---|---|---|
| scientific/client-numpy | static | 0.117 |
| scientific/client-pandas | static | 0.217 |
| scientific/client-scikit-learn | static | 0.233 |
| web/client-flask | static | 0.250 |
| web/client-requests | static | 0.200 |
| web/client-werkzeug | static | 0.267 |

## heldout_edit_similarity by round

| Client | Arm | r0 |
|---|---|---|
| scientific/client-numpy | static | 0.391 |
| scientific/client-pandas | static | 0.488 |
| scientific/client-scikit-learn | static | 0.438 |
| web/client-flask | static | 0.533 |
| web/client-requests | static | 0.427 |
| web/client-werkzeug | static | 0.541 |

## heldout_perplexity by round

| Client | Arm | r0 |
|---|---|---|
| scientific/client-numpy | static | 2.735 |
| scientific/client-pandas | static | 2.910 |
| scientific/client-scikit-learn | static | 2.583 |
| web/client-flask | static | 2.451 |
| web/client-requests | static | 3.467 |
| web/client-werkzeug | static | 2.827 |

## Membership and re-clustering decisions

| Arm | Round | Decision | Moved | Reason |
|---|---|---|---|---|

## Timings (seconds, summed over clients)

| Arm | Round | train (process) | aggregate | cluster | eval |
|---|---|---|---|---|---|

Training metrics (train-loss windows, local-model held-out perplexity) are in `results/real_seed1/comparison_rounds.csv` under `train_*` / `local_model_*` columns and are not used for any quality claim above.
