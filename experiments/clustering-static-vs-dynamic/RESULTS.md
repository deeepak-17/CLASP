# Static vs dynamic clustering (P2) — trigger, configs, mechanism run, real-run status

## Sat Dec 5 — Dynamic re-clustering trigger

**Reused (already correct):** `ClusterAssigner` (`services/cluster/src/cluster/clustering.py`)
and `MultiClusterFederation` (`federation.py`). Both already did the following:
- clustered each client's update measured from the adapter it started the round with;
- aggregated round *t* under the membership from the start of round *t*;
- applied a reassignment from round *t + 1*;
- kept the warm start in static mode;
- fell back on too few clients, tiny clusters, weak separation, unknown clients or errors.

**Added on Dec 5:**
- **Decision record.** `AssignmentRecord` now carries `previous_assignment`,
  `status` (`initial` / `accepted` / `fallback`), `trigger_round`, `applies_from_round`,
  `excluded` (client → reason) and `missing` (clients with no update), plus `to_dict()`.
  `POST /recluster` returns `status`, `previous_assignment` and `excluded` as new keys;
  the existing keys are unchanged.
- **Per-client screening.** A client whose upload or start adapter has NaN/inf values is
  left out with a reason and keeps its cluster; everyone else is still clustered. Before
  this change it either aborted the clustering for everyone or was never caught. A client
  whose update is zero (squared norm ≤ 1e-12 × the round's largest) has no direction; it
  is left out too. Before this change it was clustered with an arbitrary 0 similarity.
- **Schedule.** `schedule(n)` lists the rounds whose updates are clustered. Constructor
  validation: `recluster_after_round ≥ 1`, `recluster_every ≥ 0`.
- `make_clustered_clients(..., heldout_samples=N)` gives every synthetic client a held-out
  split from a separate generator. The training data are bit-identical; a test checks this.

**Schedule, rounds counted from 1.** By default the first trigger is **after round 2**.
Round 2's updates are clustered *after* round 2 has been aggregated under the old
membership. The new membership trains from **round 3**. There is no repeat by default
(D4). `recluster_every = m` repeats at rounds 2, 2+m, 2+2m, … Static mode never
triggers. The live server still re-clusters only on the operator call `POST /recluster`;
an automatic live trigger remains *proposed*.

**Tests.** `services/cluster/tests/test_recluster_trigger.py` has 15 tests: schedule,
validation, record fields, static mode over 5 rounds, NaN/inf exclusion, zero-update
exclusion, the fallback when too many clients are excluded, undersized clusters, and
missing clients. Three of them go through the round driver:
- round 2 is aggregated under the old membership and the moved client trains in its new
  cluster from round 3;
- the repeat schedule [2, 4] holds over 5 rounds;
- static membership stays fixed for all 5 rounds.

The same tests also cover the held-out split.

**On saved real seed-0 updates** (`validate_trigger_real.py` →
`results/trigger_real_seed0.json`): round-1 and round-2 (D3) web adapters of flask,
requests and werkzeug, deepseek-coder-1.3b, r = 16, 96 modules.

| Update set | Cosine flask–requests | flask–werkzeug | requests–werkzeug | Decision (k = 2, min size 2, min gap 0.1) |
|---|---|---|---|---|
| round 1 | 0.029 | 0.073 | 0.030 | fallback: degenerate clustering, sizes [2, 1] |
| round 2 (D3 residuals) | −0.002 | 0.022 | −0.002 | fallback: degenerate clustering, sizes [2, 1] |

The three real web clients' updates are almost orthogonal. Run without the guards,
k-means alone would move `requests` into the "scientific" cluster. That proposal is
recorded as a diagnostic and was not applied; it would also fail the 0.1 separation
check. **Finding to carry forward:** on real adapters, cosine similarity of the full
ΔW update may not separate projects at all. This is three clients and one domain, so it
is not evidence about the web/scientific split. It is a risk for H2.

## Mon Dec 7 — Static vs dynamic experiment

### Matched configurations
`configs/common.yaml` holds everything shared. `configs/static.yaml` and
`configs/dynamic.yaml` differ only in `clustering.mode`, and `preflight.py` checks that.

Shared settings:
- seed 0, 5 rounds, deepseek-coder-1.3b-base in 4-bit NF4;
- LoRA r 16, α 16 on q/k/v/o;
- 200 steps, seq 1024, lr 2e-4, FedProx μ 0.01;
- SVD aggregation, token weights;
- initial membership web = {flask, requests, werkzeug}, scientific = {numpy, pandas, scikit-learn};
- k = 2, first trigger after round 2, min size 2, min gap 0.1;
- held-out completion as the primary metric.

### Real code-model run (Dec 7 status, superseded by the Dec 10 section below): BLOCKED at the time
`preflight.py` → `results/preflight.json` reports BLOCKED, with 4 missing resources:
1. `datasets/materialized/scientific/client-numpy` is missing (no repo, no held-out split).
2. `datasets/materialized/scientific/client-pandas` is missing.
3. `datasets/materialized/scientific/client-scikit-learn` is missing. Their round-1
   adapter weights are also absent, and `datasets/partitions/manifest.json` does not exist.
4. There is no multi-round driver that runs real edge training, per-cluster SVD and
   `ClusterAssigner` together: `edge.round` runs one round only. Before writing one, the
   team must fix how a round's D3 residual client adapters are folded into the next
   round's cluster adapter on the real model.

Available: RTX 3050 6 GB, torch 2.14 + CUDA, transformers 5.19, peft 0.21,
bitsandbytes 0.50, the cached base model, the web clients' data (2/2/5 held-out files)
and `edge.completion_eval`. Estimated cost once unblocked: about 7.9 GPU-h of training
for both arms, plus evaluation.

### Mechanism validation (synthetic) — completed
**This is not code quality.** It is held-out MSE of a synthetic linear regression.
Run: `run_mechanism_sim.py` → `results/mechanism_sim_seed0.json` and `.csv`. The CSV has
144 rows: per round, per client, per arm and scenario, with membership and decision.

Settings: `configs/mechanism_sim.yaml`. 6 clients in 2 true groups, dim 32, r 16, α 16,
30 local steps, lr 0.1, μ 0.01, SVD, seed 0, 5 rounds, 256 held-out samples per client.

| Scenario | Arm | Trigger | Decision | Mean held-out MSE r0 → r5 | Mislabelled client r5 | Final = true groups |
|---|---|---|---|---|---|---|
| correct labels | static | none | — | 4.384 → 1.832 | — | yes |
| correct labels | dynamic | after r2 | accepted, nobody moved | 4.384 → 1.832 | — | yes |
| sci/client-2 mislabelled | static | none | — | 4.384 → 2.173 | 2.831 | no |
| sci/client-2 mislabelled | dynamic | after r2 | accepted, moved web → sci | 4.384 → 1.867 | 1.789 | yes |

Checks:
- In both arms, round 2 is aggregated under the warm start, and the moved client
  contributes to cluster-sci from round 3.
- There were 0 isolation violations.
- With correct labels the two arms are bit-identical.

The scores are taken *after* redistribution. So in the dynamic arm the round-2 value
already reflects the new cluster's adapter, even though the client still trained in
cluster-web during round 2.

Interpretation: the mechanism repairs a wrong warm start in a setting built to have
separable groups. This is one seed and synthetic data. The real-update check above
shows such separation may not exist for real code adapters.

## Discussion notes for the faculty/team sync (prepared, not yet held)
- Seed-0 aggregation table is ready (`experiments/aggregation-baselines/results/tables/seed0_table.md`).
  Real numbers are reconstruction error only.
- SVD aggregation equals FlexLoRA's rule at one shared rank; the paper now says so.
  Ask: what is CLASP's claimed contribution? Proposal: the system and the code-domain
  evidence, not the aggregation rule.
- Ask: who owns materializing the scientific clients on this machine (dataset partitions
  manifest)?
- Ask: the D3 cross-round composition rule for the real multi-round driver.
- Ask: real cosines are ≈ 0. Should the clustering representation change (e.g. B-only
  as in CF-LoRA, per-layer cosine)? That would be a design decision, not a tweak.


## Thu Dec 10 — Unblocked: data, driver, real run

### 1. Scientific clients materialized (real data)
P5's existing pipeline, unchanged except for one bug fix:
`services/evaluation/scripts/materialize_client_repo.py --manifest
datasets/partitions/scientific/manifest.json --output-dir ../../datasets/materialized/scientific`.
The partition shards (committed, `services/evaluation/datasets/partitions/scientific/`) come from
the corpus built from numpy v2.1.3 (`98464cc0`), pandas v2.2.3 (`0691c5cf`) and scikit-learn
1.5.2 (`156ef141`), `acquisition_mode: git`, `synthetic: false`. Split rule: file-level held-out,
seed 20260616, fraction 0.10 → numpy 199/22, pandas 239/26, scikit-learn 222/25 train/held-out
files — exactly the training file lists of the Aug 14 round-1 adapters.

**Bug found and fixed:** `evaluation.partitions.materialize._safe_write` wrote in Windows text
mode, turning every `\n` into `\r\n`, so all 733 scientific files disagreed with the
`content_sha256` their manifest records (training was unaffected: `read_text` reads universal
newlines). Fixed with `newline=""`; regression test
`test_written_files_match_the_manifest_sha256_byte_for_byte` fails without the fix.

`data_audit.py` → `results/data_audit.json`, `reports/data_audit.md`: **PASS** for all six clients —
every train/held-out `.py` file matches its recorded sha256, real git sources, split fingerprints
recorded, no path in both splits, and **no held-out file duplicates any client's training file**
(exact bytes or whitespace-normalized; cross-client too, because the cluster model is trained on
other clients' data). Web clients rechecked: unchanged since Aug 12 (flask has a stray `.DS_Store`
that no loader reads). Preflight (`preflight.py`) now reports READY.

Held-out size caveat: web/client-requests' held-out split is 2 small files: **5 completion
problems, 513 tokens**. Its exact match moves in steps of 0.2 and is reported, never pooled
silently. Every other client has 60 problems.

### 2. Multi-round real driver
`real_driver.py` (orchestration), `run_real.py` (GPU backend + CLI), `real_eval_worker.py`
(held-out evaluation), `export_real.py` (tables), `make_clustering_table.py` (paper table).

Cross-round rule (also in `configs/common.yaml: composition`), rounds from 1, `C_0 = 0`:
client k in cluster c = M_t(k) trains a fresh rank-16 residual d_k on frozen
`base + 1.0·C_{t−1}[c]` (`edge.train_client --cluster-adapter --alpha 1.0`, all other settings
from the config); `C_t[c] = SVD_16(C_{t−1}[c] + Σ_k w_k d_k)` over M_t's members only, w = training
tokens normalized in the cluster — computed by CLASP's existing
`cluster.aggregation.accumulate_svd_lowrank(alpha=1)` (round 1: `aggregate_svd_lowrank`). Since
Σw = 1 this equals averaging the clients' full models `C_{t−1}+d_k`, the same rule as
`MultiClusterFederation`: the previous cluster counted once, each residual once. Clustering uses
d_k = ΔW(returned) − ΔW(start). An accepted reassignment applies from round t+1; client k is
served (and evaluated on) `C_t[M_{t+1}(k)]`. Local seed = 0 + t − 1, the same for all clients of a
round, so both arms start identically.

Checks the driver enforces (each a `DriverError`, never a skip): arm configs differ only in
`clustering.mode`; trained manifest names the expected client, seed, block budget, start adapter
and α; adapter contract (r16/α16, q/k/v/o, base model); start-adapter sha equals C_{t−1}[c];
aggregation contributors ⊆ M_t; evaluated adapter sha equals the delivered one; delivered
adapters unchanged on resume; a run directory cannot be reused by another arm/config. Every step
writes `DONE.json` with fingerprints; resume skips completed steps and redoes a crashed one.

Tests: `tests/test_real_driver.py`, 22 tests (composition exact and vs dense best-rank-r SVD,
production route vs an independent `edge.merge.compose` route, zero update leaves the cluster
unchanged, token weights, static never re-clusters, dynamic aggregates round 2 under the warm start
and moves the client from round 3, arms identical until the trigger, isolation check bites,
wrong-start and silent-backend failures, crash/resume repeats no work and equals an uninterrupted
run, refusal to mix arms). Mutation checks: counting the previous cluster twice, or α = 0.5,
makes 3 tests fail each. On real GPU-trained smoke adapters the production route and the compose
route agree to 6×10⁻⁸ relative difference.

GPU smoke (`run_real.py --arm dynamic --smoke`: 2 steps, 2 rounds, 4 problems; **not results**):
all steps ran, D3 stacking trained, re-clustering was due after round 2 and fell back
(degenerate 1/5 split; cosines in [−0.012, 0.019]), 0 isolation violations.

### 3. HTTP-inclusive test "stall" — diagnosis
Re-run with hard timeouts: every suite completes (cluster 430 passed/1 skipped, edge 206/2 skipped
with the three model-loading files deferred, evaluation 532/1 skipped, registry 498, repo `tests/`
148, driver 22). No infinite hang reproduced. The slow part is `tests/integration/test_demo_ui_live.py`
(63 tests, ~297 s): under a 240 s cap it looked stalled at 79%. Root cause of its slowest teardown
(exactly 20.01 s): in `test_the_panel_rate_limits_a_burst_but_not_health` the fixture's two uvicorn
servers do not finish their graceful shutdown (uvicorn 0.49 waits for open connections/tasks with
no `timeout_graceful_shutdown`), so both `thread.join(timeout=10)` calls expire and the server
threads are left running. This is in the demo-UI fixture (not P2 code) and was not caused by
this work; left unchanged and reported. An interrupted run was never counted as a pass.
