# CLASP-P5 · Evaluation harness + base-model 50-sample evaluation (plan item: Sat 21 Nov 2026)

**Verdict:** the held-out split is fixed and fingerprinted (PASS, no leakage, identical to P1's split). The frozen DeepSeek-Coder-1.3B base model was evaluated for real on a fixed 50-example held-out sample. The result is schema-valid and reproduced exactly on a repeat run.

> **Status of these numbers.** REAL model output, but a **pilot**: 50 examples, unquantized fp16 on Apple MPS. It is not yet the Phase III baseline-A measurement, which needs the full canonical set (≤ 60 per client) on the platform and precision chosen for all paper numbers.

## 1. Held-out split: fixed, fingerprinted, leak-free

`scripts/build_heldout_manifest.py` → `results/heldout_split/heldout_manifest_v1.json`, `reports/heldout_split_report.md`

**manifest SHA-256 `7a7e21d6d609bb896aa8a59c356722b6b7339389a1f313cfbb04d51ccd6c0663`** · seed 20260616 · 10% · `split_held_out` (existing, unchanged)

| Client | Train files | Held-out files | Leakage | Same split as P1 | Canonical examples | Client fingerprint |
|---|---|---|---|---|---|---|
| web/client-flask | 21 | 2 | none | yes | 60 | `364faec8…` |
| web/client-requests | 16 | 2 | none | yes | **5** | `6397c0cb…` |
| web/client-werkzeug | 44 | 5 | none | yes | 60 | `27152116…` |
| scientific/client-numpy | 199 | 22 | none | yes | 60 | `5bb039a8…` |
| scientific/client-pandas | 239 | 26 | none | yes | 60 | `ec9c8c6e…` |
| scientific/client-scikit-learn | 222 | 25 | none | yes | 60 | `6cbd9214…` |

The fingerprints above are the first 8 hex characters; the full values are in the manifest.

Checks per client:
- held-out vs train, by file id **and** by content hash
- content hashes recomputed from the shard text
- P1's `materialize_manifest.json`: seed, fraction, held-out ids and hashes, kept ids
- P1's on-disk `held_out/` bytes
- P5's shard route and P1's directory route yield the same `examples_sha256`

`--check` rebuilds and compares: **IDENTICAL**. Nothing was regenerated.

## 2. Base-model evaluation, 50 samples

`scripts/run_base_model_eval.py --backend transformers --device mps --dtype float16 --n 50` → `results/base_model_eval/p5-base-50sample-20261121T082112Z.json` (all 50 per-example rows) and `reports/p5_base_model_50sample_report.md` (auto-generated)

| Scope | n | Edit similarity | Exact match |
|---|---|---|---|
| **All six clients** | **50** | **0.4268** (95% bootstrap CI 0.343–0.513) | **0.14** (7/50; CI 0.06–0.24) |
| scientific/client-numpy | 10 | 0.5185 | 0.10 |
| scientific/client-pandas | 10 | 0.5328 | 0.30 |
| scientific/client-scikit-learn | 9 | 0.2680 | 0.00 |
| web/client-flask | 8 | 0.3535 | 0.125 |
| web/client-requests | 5 | 0.3685 | 0.20 |
| web/client-werkzeug | 8 | 0.4679 | 0.125 |

Perplexity: **not measured** (null). The client interface returns text, not logits, and the repo keeps a single perplexity implementation (`edge.train_client.evaluate`). The base held-out perplexity per client already exists in `results/edge_rounds/round1_manifest.json`.

Per-client rows rest on 5–10 examples and are descriptive only. The CIs are over examples (bootstrap, 10,000 resamples, seed 0, `eval_harness/noise.py`).

**Sample:** even per-client quota (10/10/9/8/8/5; requests' whole pool is 5), members chosen by `sha256(20260616:client:example_id)` from each client's canonical set. `sample_sha256 8320536c021cb48c7e7b33af321aab74f7226fac73fb8595af8ad075bbf8a6f3`.

**Determinism:** a full repeat (`p5-base-50sample-repeat-20261121T082741Z.json`) produced **50/50 identical predictions** and identical metrics. The decode noise band on this platform is therefore 0, as expected for greedy decoding.

**Compute:** model load 7.1 s; generation 412.5 s (≈ 8.3 s per example, single prompt, no batching); repeat 345.0 s.

**Not comparable** with the integration round's werkzeug ES 0.5337. That number came from a CLASP composite (with adapters), 60 examples, NF4 on CUDA.

## 3. Contracts and reproducibility

- Six `EvalResult` documents (one per client, `in_project` = InProjectMetrics, `perplexity: null`) validated against the shared JSON schema: **0 failures**. Same convention as `run_in_project_eval.py` (adapter version 0 = no adapter; the benchmark slot holds the guard, which this run doesn't score). No contract or schema was changed.
- Each result records: model id + revision `c919139c…`, precision and device, held-out manifest hash, corpus hashes, split config, sample method + seed + fingerprint + per-client quota, generation config (greedy, 48 new tokens, prompt left-truncated to 512 tokens, cut at first newline), evaluation config (stride 7, ≤ 60 per client, stripped comparison), environment (Python, package versions, accelerator), timestamp, per-example scores and aggregates.

## 4. What was built (reusing the existing harness)

| New / changed | Purpose | Reuses |
|---|---|---|
| `src/evaluation/eval_harness/heldout_manifest.py` (new) | split record, leakage + P1 checks, canonical hashing, `--check` verification | `split_held_out`, `build_completion_examples`, `completion.examples_fingerprint/collect_examples` |
| `src/evaluation/eval_harness/base_model_eval.py` (new) | stratified fixed sample, scoring wrapper, environment capture | `InProjectEvaluator`, `completion.score` |
| `scripts/build_heldout_manifest.py`, `scripts/run_base_model_eval.py` (new) | CLIs, reports | `_cli`, `MarkdownReport`, `validate_document` |
| `src/evaluation/interfaces/edge_transformers_adapter.py` (changed, opt-in) | `prompt_tokens` left truncation (parity with `edge.completion_eval`), `revision` pinning, clean greedy call | existing client |
| `tests/test_heldout_base_eval.py` (new) | 28 tests | |

**Bug found and fixed:** P5's real-model client sent the full file prefix as the prompt, but the edge lane uses the last 512 tokens. Real-model numbers from P5's path would therefore not have matched P1's. The fix is opt-in, so the default behaviour is unchanged.

## 5. Tests (actually run)

| Suite | Environment | Result |
|---|---|---|
| `tests/test_heldout_base_eval.py`: dataset loading, split integrity/leakage, hash reproducibility, tamper detection, sampling, mock inference, metrics, serialization, contract | project `.venv` (no torch) | 26 passed, 2 skipped (torch) |
| same file, incl. prompt-truncation tests | GPU venv (torch 2.6.0) | **28 passed** |
| full `services/evaluation/tests` | project `.venv` | **531 passed, 8 skipped** (skips are pre-existing: fastapi / registry / edge not installed) |
| `ruff check .` (CI's lint, whole repo, ruff 0.15.20) | project `.venv` | All checks passed |

Not run: P1/P2/P4 service test suites (their packages aren't installed in this venv), and the CI workflow itself.

## 6. Findings to carry forward
1. **client-requests has only 5 canonical examples** (2 held-out files: 33 and 23 lines; stride 7). The Sep 2026 report's 31 used an older, stride-free selection. Any requests number is very noisy. **Team decision:** accept it and flag it, or use a smaller stride for that client only (which breaks parity with the edge lane).
2. **Docstring lines are valid targets** (e.g. the scikit-learn example in the smoke test is prose inside a docstring). The canonical filter only excludes comments and short lines. Changing it would alter the example set shared with the edge lane, so it is flagged, not changed.
3. **Platform/precision:** fp16 on MPS here, NF4 on CUDA in the edge lane. Pick one for paper numbers.

## 7. Reproduce

```bash
cd CLASP-P5/services/evaluation
python scripts/build_heldout_manifest.py --check            # IDENTICAL, 7a7e21d6…
TOKENIZERS_PARALLELISM=false python scripts/run_base_model_eval.py \
    --backend transformers --device mps --dtype float16 --n 50 --label 50sample
# expect sample_sha256 8320536c…, edit_similarity 0.426773, exact_match 0.14 (same platform)
python -m pytest tests/test_heldout_base_eval.py -q
```
Environment setup: `docs/p5_gpu_setup.md`. A mock run (`--backend mock`) tests the pipeline only. Its output (`p5-base-mock50-…json`, `reports/p5_base_model_mock50_report.md`) is labelled DEMO_TEST and is **not** a model result.
