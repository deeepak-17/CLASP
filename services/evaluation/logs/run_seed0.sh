#!/bin/sh
# Phase III P5 · Wed 25 Nov: seed-0 launch (A: base full set, B: local-only, six clients)
cd /Users/adsa/Documents/CLASP-P5/services/evaluation
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
PY=$HOME/venvs/clasp-gpu/bin/python
echo "A start $(date -u +%FT%TZ)"
$PY scripts/run_base_model_eval.py --backend transformers --device mps --dtype float16 --n 305 --label seed0-full
echo "A exit=$? $(date -u +%FT%TZ)"
echo "B start $(date -u +%FT%TZ)"
$PY scripts/run_local_only.py --seed 0
echo "B exit=$? $(date -u +%FT%TZ)"
