# Static vs dynamic clustering — statistics on seeds 0, 1 — PARTIAL

## Run status

| Seed | Arm | State | Rounds evaluated | Training seeds | k-means seed |
|---|---|---|---|---|---|
| 0 | static | complete | 5 | [0, 1, 2, 3, 4] | 0 |
| 0 | dynamic | complete | 5 | [0, 1, 2, 3, 4] | 0 |
| 1 | static | incomplete (not finished; resumable from checkpoints) | 0 | [100, 101, 102, 103, 104] | 1 |
| 1 | dynamic | not started | -1 | — | — |

**Seeds [1] are not complete, so they are not used.** Every across-seed cell below is empty until they are; per-seed numbers come only from seeds [0]. Re-run this script when the run finishes.

## How to read this

- Unit: one training run (seed) of one arm. Rounds, clients and completion problems are not replicates and are not pooled as if they were.
- Pairing: every comparison is on the identical held-out examples of the client (checked by `examples_sha256` and the example list).
- *Per-example CI* (test-set variation within one seed): paired bootstrap, 10000 resamples, seed 0, percentile 95%. It says nothing about how much another training seed would change the result.
- *Across seeds* (training variation): mean ± t-interval over seeds. With two seeds the SD has 1 degree of freedom and t = 12.71, so this interval is very wide; it is reported for completeness, not used as a test.
- d_z = mean / SD of paired per-example differences; empty with a reason when the SD is 0.
- Perplexity is one corpus-level value per client and run: no per-example interval.
- client-requests has only 5 completion problems (two small held-out files); the others have 60. One problem = 0.2 EM for requests and 0.017 for the others.
- No multiple-comparison correction; per-client results are descriptive. Nothing here is called significant, equivalent or 'within noise'.

## Change from the base model — static arm (round 5 − round 0)

| Client | n | Metric | seed 0 diff [per-example 95% CI] | seed mean ± SD (t-CI, df) | seeds-averaged diff [95% CI] | d_z (seeds-avg) | EM discordant (b/a) per seed |
|---|---|---|---|---|---|---|---|
| client-numpy | 60 | EM | +0.017 [+0.000, +0.050] | — (needs 2 seeds) | +0.017 [+0.000, +0.050] | +0.13 | 1/0 |
| client-numpy | 60 | ES | +0.040 [-0.003, +0.091] | — (needs 2 seeds) | +0.040 [-0.003, +0.091] | +0.21 |  |
| client-numpy | 60 | PPL | -0.037 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-pandas | 60 | EM | +0.033 [+0.000, +0.083] | — (needs 2 seeds) | +0.033 [+0.000, +0.083] | +0.18 | 2/0 |
| client-pandas | 60 | ES | +0.023 [-0.021, +0.077] | — (needs 2 seeds) | +0.023 [-0.021, +0.077] | +0.12 |  |
| client-pandas | 60 | PPL | -0.075 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-scikit-learn | 60 | EM | -0.017 [-0.083, +0.033] | — (needs 2 seeds) | -0.017 [-0.083, +0.033] | -0.07 | 1/2 |
| client-scikit-learn | 60 | ES | +0.004 [-0.035, +0.048] | — (needs 2 seeds) | +0.004 [-0.035, +0.048] | +0.02 |  |
| client-scikit-learn | 60 | PPL | -0.077 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-flask | 60 | EM | +0.017 [-0.033, +0.067] | — (needs 2 seeds) | +0.017 [-0.033, +0.067] | +0.07 | 2/1 |
| client-flask | 60 | ES | +0.007 [-0.031, +0.041] | — (needs 2 seeds) | +0.007 [-0.031, +0.041] | +0.05 |  |
| client-flask | 60 | PPL | -0.122 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-requests | 5 | EM | +0.000 [+0.000, +0.000] | — (needs 2 seeds) | +0.000 [+0.000, +0.000] | — (undefined: every paired difference is 0) | 0/0 |
| client-requests | 5 | ES | +0.019 [+0.000, +0.042] | — (needs 2 seeds) | +0.019 [+0.000, +0.042] | +0.69 |  |
| client-requests | 5 | PPL | -0.140 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-werkzeug | 60 | EM | -0.017 [-0.050, +0.000] | — (needs 2 seeds) | -0.017 [-0.050, +0.000] | -0.13 | 0/1 |
| client-werkzeug | 60 | ES | +0.008 [-0.034, +0.052] | — (needs 2 seeds) | +0.008 [-0.034, +0.052] | +0.05 |  |
| client-werkzeug | 60 | PPL | -0.122 | — (needs 2 seeds) | — (corpus-level) | — |  |

## Change from the base model — dynamic arm (round 5 − round 0)

| Client | n | Metric | seed 0 diff [per-example 95% CI] | seed mean ± SD (t-CI, df) | seeds-averaged diff [95% CI] | d_z (seeds-avg) | EM discordant (b/a) per seed |
|---|---|---|---|---|---|---|---|
| client-numpy | 60 | EM | +0.017 [+0.000, +0.050] | — (needs 2 seeds) | +0.017 [+0.000, +0.050] | +0.13 | 1/0 |
| client-numpy | 60 | ES | +0.029 [-0.013, +0.080] | — (needs 2 seeds) | +0.029 [-0.013, +0.080] | +0.16 |  |
| client-numpy | 60 | PPL | -0.038 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-pandas | 60 | EM | +0.033 [+0.000, +0.083] | — (needs 2 seeds) | +0.033 [+0.000, +0.083] | +0.18 | 2/0 |
| client-pandas | 60 | ES | +0.024 [-0.020, +0.078] | — (needs 2 seeds) | +0.024 [-0.020, +0.078] | +0.12 |  |
| client-pandas | 60 | PPL | -0.075 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-scikit-learn | 60 | EM | -0.033 [-0.100, +0.033] | — (needs 2 seeds) | -0.033 [-0.100, +0.033] | -0.13 | 1/3 |
| client-scikit-learn | 60 | ES | -0.011 [-0.061, +0.040] | — (needs 2 seeds) | -0.011 [-0.061, +0.040] | -0.05 |  |
| client-scikit-learn | 60 | PPL | -0.076 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-flask | 60 | EM | +0.033 [-0.033, +0.100] | — (needs 2 seeds) | +0.033 [-0.033, +0.100] | +0.13 | 3/1 |
| client-flask | 60 | ES | +0.027 [-0.019, +0.075] | — (needs 2 seeds) | +0.027 [-0.019, +0.075] | +0.14 |  |
| client-flask | 60 | PPL | -0.123 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-requests | 5 | EM | +0.000 [+0.000, +0.000] | — (needs 2 seeds) | +0.000 [+0.000, +0.000] | — (undefined: every paired difference is 0) | 0/0 |
| client-requests | 5 | ES | +0.012 [+0.000, +0.035] | — (needs 2 seeds) | +0.012 [+0.000, +0.035] | +0.45 |  |
| client-requests | 5 | PPL | -0.143 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-werkzeug | 60 | EM | -0.017 [-0.050, +0.000] | — (needs 2 seeds) | -0.017 [-0.050, +0.000] | -0.13 | 0/1 |
| client-werkzeug | 60 | ES | +0.008 [-0.034, +0.051] | — (needs 2 seeds) | +0.008 [-0.034, +0.051] | +0.05 |  |
| client-werkzeug | 60 | PPL | -0.123 | — (needs 2 seeds) | — (corpus-level) | — |  |

## Dynamic minus static (round 5 − static, round 5)

| Client | n | Metric | seed 0 diff [per-example 95% CI] | seed mean ± SD (t-CI, df) | seeds-averaged diff [95% CI] | d_z (seeds-avg) | EM discordant (b/a) per seed |
|---|---|---|---|---|---|---|---|
| client-numpy | 60 | EM | +0.000 [+0.000, +0.000] | — (needs 2 seeds) | +0.000 [+0.000, +0.000] | — (undefined: every paired difference is 0) | 0/0 |
| client-numpy | 60 | ES | -0.011 [-0.024, -0.001] | — (needs 2 seeds) | -0.011 [-0.024, -0.001] | -0.23 |  |
| client-numpy | 60 | PPL | -0.001 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-pandas | 60 | EM | +0.000 [+0.000, +0.000] | — (needs 2 seeds) | +0.000 [+0.000, +0.000] | — (undefined: every paired difference is 0) | 0/0 |
| client-pandas | 60 | ES | +0.001 [-0.009, +0.013] | — (needs 2 seeds) | +0.001 [-0.009, +0.013] | +0.03 |  |
| client-pandas | 60 | PPL | +0.000 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-scikit-learn | 60 | EM | -0.017 [-0.050, +0.000] | — (needs 2 seeds) | -0.017 [-0.050, +0.000] | -0.13 | 0/1 |
| client-scikit-learn | 60 | ES | -0.014 [-0.043, +0.000] | — (needs 2 seeds) | -0.014 [-0.043, +0.000] | -0.13 |  |
| client-scikit-learn | 60 | PPL | +0.001 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-flask | 60 | EM | +0.017 [+0.000, +0.050] | — (needs 2 seeds) | +0.017 [+0.000, +0.050] | +0.13 | 1/0 |
| client-flask | 60 | ES | +0.020 [-0.000, +0.051] | — (needs 2 seeds) | +0.020 [-0.000, +0.051] | +0.19 |  |
| client-flask | 60 | PPL | -0.001 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-requests | 5 | EM | +0.000 [+0.000, +0.000] | — (needs 2 seeds) | +0.000 [+0.000, +0.000] | — (undefined: every paired difference is 0) | 0/0 |
| client-requests | 5 | ES | -0.007 [-0.021, +0.000] | — (needs 2 seeds) | -0.007 [-0.021, +0.000] | -0.45 |  |
| client-requests | 5 | PPL | -0.003 | — (needs 2 seeds) | — (corpus-level) | — |  |
| client-werkzeug | 60 | EM | +0.000 [+0.000, +0.000] | — (needs 2 seeds) | +0.000 [+0.000, +0.000] | — (undefined: every paired difference is 0) | 0/0 |
| client-werkzeug | 60 | ES | -0.000 [-0.001, +0.000] | — (needs 2 seeds) | -0.000 [-0.001, +0.000] | -0.10 |  |
| client-werkzeug | 60 | PPL | -0.001 | — (needs 2 seeds) | — (corpus-level) | — |  |

b/a: problems where the later/dynamic model (b) is exact and the earlier/static one (a) is not, and vice versa.

Base-model evaluation identical across seeds and arms (greedy decoding, same examples): client-numpy yes, client-pandas yes, client-scikit-learn yes, client-flask yes, client-requests yes, client-werkzeug yes.
