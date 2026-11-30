# CLASP-P5 · GPU setup and smoke test (plan item: Fri 20 Nov 2026)

**Run on:** 21 Nov 2026 · **Verdict: PASS.** The real DeepSeek-Coder-1.3B base model ran on this laptop's GPU (Apple M2, Metal/MPS) through the whole evaluation-only path, and two identical runs gave identical numbers.

## 1. Environment (inspected, not assumed)

| Item | Value |
|---|---|
| Machine | Apple M2 (8-core GPU), **8 GB unified memory**, macOS 26.6.2 |
| NVIDIA GPU / CUDA | **none** (`torch.cuda.is_available() == False`) |
| Accelerator used | Apple Metal (MPS), `torch.backends.mps.is_available() == True` |
| Python | 3.13.13 |
| Project `.venv` | had **no** torch/transformers (CPU-only CI environment). Left unchanged |
| GPU environment | separate venv (scratchpad): torch 2.6.0, transformers 4.48.3, accelerate 1.3.0, safetensors 0.8.0, tokenizers 0.21.4, huggingface_hub 0.36.2, clasp-evaluation 0.1.0 (editable), clasp-contracts 1.1.0 (editable) |
| bitsandbytes | not available on MPS, so inference is **unquantized float16** |
| Model | `deepseek-ai/deepseek-coder-1.3b-base` @ revision **`c919139c3a9b4070729c8b2cca4847ab29ca8d94`** (pinned; queried from the HF Hub), cached in `~/.cache/huggingface` (about 2.7 GB, `pytorch_model.bin`) |
| Dataset / config | partitions + shards in `datasets/partitions/` (tracked); P1's materialized splits in `<repo>/datasets/materialized/` (present locally, gitignored); held-out manifest `results/heldout_split/heldout_manifest_v1.json` = `7a7e21d6…0663` |
| Kaggle GPU quota | **not checked.** Kaggle exposes no API for it, and no Kaggle credentials are on this machine. Manual steps: `docs/p5_gpu_setup.md` §B |

## 2. Commands executed

```bash
# GPU environment (isolated from the project .venv)
python3.13 -m venv <scratchpad>/venv-gpu
<venv>/bin/pip install "torch==2.6.0" "transformers==4.48.3" "accelerate==1.3.0" safetensors pyyaml jsonschema pytest
<venv>/bin/pip install -e contracts -e services/evaluation
<venv>/bin/python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"   # 2.6.0 True

# Smoke test: 3 fixed held-out examples, real model, MPS
cd services/evaluation
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 <venv>/bin/python scripts/run_base_model_eval.py \
    --backend transformers --device mps --dtype float16 --n 3 --label smoke
```

## 3. What the smoke test verified

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Model loading | PASS: loaded on `mps:0` in 9.3 s (cached) | log line `TransformersEdgeInferenceClient loaded … (0 adapter(s) composed)` |
| 2 | Evaluation-only pipeline | PASS: no training, no adapter | `arm: A_base_model`, `adapters: []` |
| 3 | Held-out data loading | PASS: all six clients' canonical example sets rebuilt and matched to the recorded manifest's `examples_sha256` before sampling | the script aborts on any mismatch |
| 4 | Code-completion inference | PASS: 3 greedy completions, 0 errors, 2.6 s per example | rows below |
| 5 | Metric calculation | PASS: edit similarity 0.4174, exact match 0.0 (n = 3) | per-example ES matches a hand check of the rows |
| 6 | Results serialization | PASS: JSON with per-example rows, aggregates, reproducibility record; 6 `EvalResult` documents, **0 schema failures** | `results/base_model_eval/p5-base-smoke-20261121T082843Z.json` |

Per-example rows (real model output):

| Client | Line | Target | Prediction | ES |
|---|---|---|---|---|
| numpy | 53 | `print(customized_fcompiler(compiler='nv').get_version())` | `customized_fcompiler.main()` | 0.446 |
| pandas | 22 | `is_integer_dtype,` | `is_integer,` | 0.647 |
| scikit-learn | 4 | `refurbished versions of :class:`~sklearn.pipeline.Pipeline` and` | `the following meta-estimators:` | 0.159 |

**Determinism:** three runs (1: with download; 2: cached and offline, `logs/p5_smoke_test.log`; 3: after a report-text fix, the result file kept above) produced the same predictions and the same metrics (ES 0.417406, EM 0.0) on the same sample (`sample_sha256 1a53ea4e…`).

## 4. Errors and resolutions

| Problem | Cause | Resolution |
|---|---|---|
| First run took 31 min, mostly in "model load" (1,024.7 s) | The prefetch matched only `*.safetensors`, but this model ships `pytorch_model.bin`, so the first load downloaded about 2.7 GB through hf-xet. Diagnosed with `sample <pid>` (all threads in `hf_xet`) | Let it finish; reran offline (`HF_HUB_OFFLINE=1`): load 9.3 s. Run 1 is kept as `logs/p5_smoke_test_run1_with_download.log` |
| Run 1 recorded held-out manifest hash `faef33c2…` | It started before a manifest fix (see §5) | Run 1's result renamed `…smoke-run1-with-download…`; the clean run records the final `7a7e21d6…` |
| `huggingface/tokenizers … forked after parallelism` warning | `platform.processor()` forks after the tokenizer has run | harmless; silenced with `TOKENIZERS_PARALLELISM=false` |
| Real-model prompts would have used the whole file prefix | P5's `TransformersEdgeInferenceClient` did not truncate; P1's edge lane keeps the last 512 tokens | added opt-in `prompt_tokens` (left truncation, same as `edge.completion_eval`); the script passes 512 |

## 5. Related fix made during setup
The held-out manifest's client fingerprint first included the hash of P1's directory route, which only exists where `datasets/materialized/` (gitignored) is present. The fingerprint would then differ between this laptop and CI. That hash is now recorded as a cross-check and excluded from the fingerprint. Final manifest SHA-256: `7a7e21d6d609bb896aa8a59c356722b6b7339389a1f313cfbb04d51ccd6c0663`.

## 6. Limits of this setup
- **Evaluation only.** Training (local-only and centralized arms) needs CUDA for NF4 → Kaggle or P1's RTX 2050.
- **Precision differs from the edge lane** (fp16 here vs NF4 there), so numbers are close but not interchangeable. One platform and precision must be chosen for all paper numbers (design note §10.5).
- 8 GB unified memory is enough for 1.3B fp16 (about 2.7 GB of weights). 6.7B would not fit.

Logs: `logs/p5_smoke_test.log` (clean run), `logs/p5_smoke_test_run1_with_download.log`. Note that `*.log` is gitignored, so the logs stay local; this report carries the key lines.
