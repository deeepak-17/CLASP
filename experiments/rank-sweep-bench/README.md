# rank-sweep-bench

Serving speed per LoRA rank: **r = 4, 8, 16, 32 × seeds 0, 1, 2** (12 runs).

| File | What it is |
|---|---|
| `make_configs.py` | Writes the 12 sweep configs. Only `rank`, `lora_alpha` (= rank) and `seed` change. |
| `configs/r{rank}_seed{seed}.yaml` | One config per run. `configs/index.csv` lists all 12. |
| `bench.py` | Benchmark skeleton: loads the base model, attaches a LoRA of that rank, measures TTFT and tokens/s. |
| `results/<name>.json` | Full result of one run (per-prompt TTFT, config, device). |
| `results/summary.csv` | One row per run, rebuilt from the JSONs after every run. |

## Metrics

- **TTFT** (ms): time to first token = `generate(max_new_tokens=1)`. 3 prompts of different lengths, 20 timed repeats each, 3 warmup calls dropped. Headline value = mean of the per-prompt medians.
- **tok/s**: 64 new tokens divided by wall time, median of 5 runs (1 warmup dropped).
- **peak VRAM** (GB).

## Run (from the repo root, inside `.venv`)

```powershell
python experiments/rank-sweep-bench/make_configs.py
python experiments/rank-sweep-bench/bench.py --config experiments/rank-sweep-bench/configs/r4_seed0.yaml
python experiments/rank-sweep-bench/bench.py --config (Get-ChildItem experiments/rank-sweep-bench/configs/*.yaml).FullName
```

## Status

- Skeleton: a **fresh (untrained) adapter** is used. Latency depends on the adapter's shape, not on what it learned, so the numbers are already real.
- Next: pass `--adapter <dir>` with the trained adapters from `experiments/rank-sweep` once they exist.
- All 12 runs done on 2026-12-10 (RTX 2050, 4 GB, fresh adapters). Per-run numbers: `results/summary.csv`.

## Results (mean ± std over 3 seeds)

| rank | TTFT (ms) | tok/s | peak VRAM (GB) |
|---|---|---|---|
| 4  | 219.8 ± 37.7 | 5.00 ± 0.21 | 1.22–1.23 |
| 8  | 189.6 ± 1.8  | 5.18 ± 0.12 | 1.23 |
| 16 | 127.5 ± 40.8 | 5.82 ± 1.97 | 1.22–1.23 |
| 32 | 203.0 ± 6.7  | 6.14 ± 1.54 | 1.23 |

**Reading:** no trend with rank. The spread between seeds (up to ~40 ms TTFT, ~2 tok/s) is
as large as the differences between ranks, so on this laptop GPU the rank does not change
serving speed measurably. Peak VRAM is flat. This matches the earlier pilot
(`experiments/rank-sweep-latency`): choose rank on quality, not on latency.
