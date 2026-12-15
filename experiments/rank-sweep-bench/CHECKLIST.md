# P1 (Adithyaa) — test checklist · rank sweep + serving latency

Status as of **2026-12-15**. Source: semester plan v3 + repo state.

## Still to run

### Quality per rank (the main gap — 0 of 12 done)
One federated round per point (~1.4 GPU-h each, ~17 GPU-h total). Config: `experiments/rank-sweep/config.yaml`. `results/` is empty.

- [ ] r = 4, seed 0
- [ ] r = 8, seed 0
- [ ] r = 16, seed 0
- [ ] r = 32, seed 0
- [ ] r = 4, seed 1
- [ ] r = 8, seed 1
- [ ] r = 16, seed 1
- [ ] r = 32, seed 1
- [ ] r = 4, seed 2
- [ ] r = 8, seed 2
- [ ] r = 16, seed 2
- [ ] r = 32, seed 2

### Latency on trained adapters
The 12 bench runs used fresh (untrained) LoRA. Rerun once the quality runs produce adapters.

- [ ] TTFT + tok/s per rank, trained adapters (`bench.py --adapter`), seeds 0–2

### Serving profile (plan: Sat Dec 5)
- [ ] r = 16: TTFT + tok/s with **1** adapter
- [ ] r = 16: TTFT + tok/s with **2** concurrent adapters
- [ ] r = 16: TTFT + tok/s with **4** concurrent adapters

### Analysis (plan: Tue Dec 15)
- [ ] Stats on seeds 0–1: effect size + 95% CI (latency now; quality once runs land)

### Repro-check (plan: Mon Dec 28)
- [ ] Rerun 1 of Aditya's (P5) points from its manifest; confirm it matches

## Done

- [x] Pilot: unmerged overhead, swap time, adapter size per rank (2026-11-21, `rank-sweep-latency/`)
- [x] Sweep configs: r = 4, 8, 16, 32 × 3 seeds (2026-12-10)
- [x] TTFT / tok/s bench, all 12 points, fresh adapters (2026-12-10, `rank-sweep-bench/results/`) — no rank trend, VRAM flat ~1.23 GB
