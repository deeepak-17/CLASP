# P5 · GPU setup for Phase III (laptop or Kaggle)

Reproducible environment for the non-federated baseline track. **Evaluation** (arm A, and scoring every trained arm) runs on either platform. **Training** (arms B and C) needs CUDA, because the edge lane loads the base model in NF4 through bitsandbytes.

Smoke-test evidence: `reports/p5_smoke_test_report.md`.

## A. This laptop (Apple M2, 8 GB unified memory, Metal/MPS): evaluation only

Kept separate from the project `.venv` so the CPU-only CI environment stays unchanged.

```bash
cd CLASP-P5
python3.13 -m venv ~/venvs/clasp-gpu
~/venvs/clasp-gpu/bin/pip install --upgrade pip
~/venvs/clasp-gpu/bin/pip install "torch==2.6.0" "transformers==4.48.3" "accelerate==1.3.0" \
    safetensors pyyaml jsonschema pytest
~/venvs/clasp-gpu/bin/pip install -e contracts -e services/evaluation
~/venvs/clasp-gpu/bin/python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

Model weights (first load downloads about 2.7 GB to `~/.cache/huggingface`). Pin the revision:

```bash
cd services/evaluation
~/venvs/clasp-gpu/bin/python scripts/build_heldout_manifest.py --check          # split unchanged?
~/venvs/clasp-gpu/bin/python scripts/run_base_model_eval.py --backend transformers \
    --device mps --dtype float16 --n 3 --label smoke                            # smoke test
~/venvs/clasp-gpu/bin/python scripts/run_base_model_eval.py --backend transformers \
    --device mps --dtype float16 --n 50 --label 50sample                        # 50-sample run
```

Limits: no bitsandbytes on MPS, so inference is unquantized fp16. That is close to, but not interchangeable with, NF4 edge-lane numbers. Training is not possible here.

## B. Kaggle notebook (CUDA): training and evaluation

1. kaggle.com → Create → New Notebook → **Settings**: *Accelerator* = GPU T4 x2 or P100, *Internet* = On (phone verification required once).
2. Cells:

```bash
!git clone https://github.com/deeepak-17/CLASP.git && cd CLASP && git checkout <branch-or-tag>
!pip install -q "transformers==4.48.3" "accelerate==1.3.0" "peft" "bitsandbytes" safetensors
!pip install -q -e CLASP/contracts -e CLASP/services/evaluation -e CLASP/services/edge
!nvidia-smi
!python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

3. The materialized client corpora (`datasets/materialized/`) are gitignored. Rebuild them in the notebook (`python services/evaluation/scripts/materialize_client_repo.py --client-id <id>` for each client), or upload them as a private Kaggle Dataset. Then confirm the split hasn't changed:

```bash
!cd CLASP/services/evaluation && python scripts/build_heldout_manifest.py --check   # must print IDENTICAL
```

4. Evaluation on CUDA: `--device cuda`. NF4 parity with the edge lane would need a quantized load. `run_base_model_eval.py` loads unquantized (`load_in_4bit=False`). **DECISION (design note §10.5):** pick one precision for all paper numbers.

### Checking the Kaggle GPU quota (manual: no API exposes it)

The quota isn't available programmatically, so it was **not** checked automatically. To check it:
1. Sign in → profile picture (top right) → **Settings**. Or, inside any notebook, open the right-hand **Session options** panel.
2. Find the line "GPU: *x* / *y* hrs used this week" (Kaggle's usual allowance is about 30 GPU-hours per week, resetting weekly; confirm the figure shown on your account).
3. Record it in the run log. The track needs about 13.5 GPU-h in total (design note §7).

## C. Every run must record
model id + revision, held-out `manifest_sha256`, sample/example fingerprints, generation config, platform + precision, package versions. `run_base_model_eval.py` writes all of these into its result JSON.
