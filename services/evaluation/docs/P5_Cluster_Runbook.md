# P5 · Cluster runbook (RTX 2050 laptop): everything to run up to Thu 10 Dec

What the cluster laptop runs for the P5 track (non-federated baselines), in order. Everything else in the plan up to 10 Dec (statistics section, figure script, shared section) is writing and is done on the Mac.

| Plan day | Plan task | Step below |
|---|---|---|
| Wed 25 Nov | Launch base-model and local-only evals, seed 0 | Step 2 (arms A + B) |
| Mon 30 Nov | Launch centralized-LoRA upper bound, seed 0 | Step 2 (arm C) |
| Thu 3 Dec | Archive runs, log GPU-hours, rerun failed points | Step 4 |
| Mon 7 Dec | Launch seed 1, all baselines | Step 3 |

Why this laptop: arms B and C train on an **NF4 base** (bitsandbytes, CUDA only), exactly like CLASP's edge training (P1). Running all arms here keeps one platform and one precision for every paper number.

The three arms:
- **A · Base:** frozen DeepSeek-Coder-1.3B, no adapter. Scored on all 305 held-out questions.
- **B · Local-only:** one LoRA adapter per client, trained only on that client's own training files.
- **C · Centralized:** one LoRA adapter trained on all six clients' training files pooled (matched exposure). This is the privacy-free upper bound.

---

## Step 0 · Setup (once, ~15 min)

```bash
cd <your CLASP clone>
git fetch origin
git checkout experiments/nonfed-baselines
git pull
```

Use the Python environment P1 already uses for CUDA training on this laptop (torch with CUDA, transformers, peft, bitsandbytes, accelerate). Install the evaluation package into it once:

```bash
pip install -e contracts -e services/evaluation -e services/edge
```

**Check the GPU and the libraries.** Each must print without error:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import bitsandbytes, peft, transformers; print('libs ok', transformers.__version__)"
python -c "import edge.lora_init, edge.model_loader, edge.train_client; print('edge ok')"
```

**Check the training data.** The client code lives in `datasets/materialized/` at the repo root. This folder is gitignored, so it doesn't come with `git pull`.

- P1 trained on this laptop, so it is probably already in P1's clone: copy that `datasets/materialized/` folder into this checkout.
- Otherwise, copy it from the Mac (about 20 MB). On the Mac: `cd ~/Documents/CLASP-P5 && zip -r materialized.zip datasets/materialized`, then unzip it at the repo root on this laptop.

It must contain `client-flask`, `client-requests`, `client-werkzeug` and `scientific/client-numpy`, `scientific/client-pandas`, `scientific/client-scikit-learn`.

**Check the held-out split.** It must report the split as identical to the recorded one (manifest `7a7e21d6…`):

```bash
cd services/evaluation
python scripts/build_heldout_manifest.py --check
```

If it does **not** match: stop and report. Never run on a different split.

The first model load downloads about 2.7 GB to the Hugging Face cache (revision `c919139c…` is pinned in the scripts). If P1 already used the model here, it is cached.

---

## Step 1 · Smoke test (~5–10 min). Do not skip.

```bash
cd services/evaluation
python scripts/run_p5_seed.py --seed 0 --cuda --smoke
```

Pass = the last line says `ALL DONE`, and each arm printed `exit=0`. Smoke results are labelled `smoke-…` and are **not** paper results.

If it fails: copy the full error and stop. Do not start Step 2.

---

## Step 2 · Seed 0, arms A → B → C (several hours, run overnight)

**Linux / WSL**, as a background job with a log:

```bash
cd services/evaluation
nohup python scripts/run_p5_seed.py --seed 0 --cuda > logs/p5_seed0_cluster.log 2>&1 &
tail -f logs/p5_seed0_cluster.log        # watch progress; Ctrl+C stops watching, not the run
```

**Windows (PowerShell):**

```powershell
cd services\evaluation
python scripts\run_p5_seed.py --seed 0 --cuda *>&1 | Tee-Object -FilePath logs\p5_seed0_cluster.log
```

Rough time, **estimates** from P1's measured times on this laptop (six round-1 adapters ≈ 56 min); check them against the log:

| Arm | What it does | Estimate |
|---|---|---|
| A | 305 questions, base model | ~40–60 min |
| B | 6 adapters (1,200 blocks in total) + perplexity + 305 questions | ~1.5–2 h |
| C | 1 pooled adapter (1,200 blocks) + perplexity + 305 questions | ~1–1.5 h |

The log prints `=== A start`, `=== A exit=0`, then B, then C, and finally `ALL DONE`.

**Keep the laptop awake and plugged in** for the whole run:
- Windows: Settings → System → Power → Sleep = **Never** (on battery and plugged in). Keep the lid open.
- Linux: `systemd-inhibit --what=sleep:idle nohup python …`, or turn off suspend in power settings.

**If one arm fails,** rerun only that arm, e.g. `python scripts/run_p5_seed.py --seed 0 --cuda --only C`.

---

## Step 3 · Seed 1, arms B and C (plan: Mon 7 Dec)

Arm A has no training and greedy decoding is deterministic, so it is run **once** (in seed 0) and skipped here:

```bash
nohup python scripts/run_p5_seed.py --seed 1 --cuda --skip-base > logs/p5_seed1_cluster.log 2>&1 &
```

About 2.5–3.5 h (estimate). Start it only after seed 0 printed `ALL DONE`.

---

## Step 4 · Check, record and bring the results back

**Quick check on the spot** (makes the comparison table; CLASP shows "pending" until P1's results are added):

```bash
python scripts/analyze_arms.py --seed 0 --label seed0-cluster
```

**Record for the progress log (plan Thu 3 Dec):** start and end time of each arm from the log (= GPU time), GPU name, any reruns.

**What to bring back:** only the small result files and logs. Never the adapter weights (`*.safetensors` are gitignored, ~25 MB each).

```
services/evaluation/results/base_model_eval/p5-base-seed0-full-cuda-nf4-*.json
services/evaluation/results/local_only/p5-local-only-seed0-*.json
services/evaluation/results/local_only/p5-local-only-seed1-*.json
services/evaluation/results/centralized/p5-centralized-seed0-*.json
services/evaluation/results/centralized/p5-centralized-seed1-*.json
services/evaluation/results/analysis/p5-arms-seed0-cluster.*
services/evaluation/reports/p5_arms_seed0-cluster_report.md
services/evaluation/logs/p5_seed0_cluster.log
services/evaluation/logs/p5_seed1_cluster.log
```

Either push them to this branch (`git add` those paths, commit, `git push origin experiments/nonfed-baselines`), or copy them to a USB drive.

---

## Also needed from P1 (not run by P5)

**CLASP seed-0 results** on the same 305 held-out questions with the same evaluator, so the federation gain (CLASP − Local-only) and the privacy gap (Centralized − CLASP) can be computed. Without them, those two gaps stay "pending".

## Settings that are fixed (don't change them on the cluster)

- Model `deepseek-ai/deepseek-coder-1.3b-base`, revision `c919139c3a9b4070729c8b2cca4847ab29ca8d94`.
- LoRA r 16, α 16, q/k/v/o, dropout 0; NF4 with bf16 compute and double quantization (P1's settings).
- lr 1e-3, cosine, 3% warmup, grad clip 1.0, sequence length 1,024.
- Budget: one round of the sqrt plan (`services/edge/budget_plan.json`, `--rounds-matched 1`). If the team decides on matched compute across several rounds, rerun B and C with `--rounds-matched <rounds>`.
- Held-out split `7a7e21d6…`, 305 questions, prompt = last 512 tokens, greedy, 48 new tokens.

Every result file records the model, revision, precision, platform, manifest hash and seed, so results from this laptop can be told apart from the old Mac runs.
