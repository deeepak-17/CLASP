# P5 (Aditya) · Phase III progress log

Tracks the **semester plan v3** (`CLASP_Semester_Plan_Nov18-Dec31_2026_v3.pdf`): 1 focused hour per working day, including the working Saturdays (21 Nov, 5 Dec, 19 Dec). Tue 24 Nov is a class day.
Track: **non-federated baselines** (A base model · B local-only LoRA · C centralized LoRA). Paper sections: evaluation protocol, metrics + statistics.

Status key: ✅ done · 🟡 running or partly done · ⏳ upcoming · ⚠ blocked or needs a decision

---

## Week 1 · Wed 18 – Sat 21 Nov: design, venues, configs

| Day | Plan task | Status | Deliverable |
|---|---|---|---|
| Wed 18 | Design note: non-federated baselines | ✅ | `docs/P5_NonFederated_Baseline_Design.md`, `experiments/nonfed-baselines/config.yaml` |
| Thu 19 | Evaluate A* conferences: NeurIPS, ICLR | ✅ (official CORE rank: manual check) | `docs/P5_Conference_Venue_Evaluation.md` |
| Fri 20 | 20-min sync (present venues); GPU set up; 1 smoke point | ✅ GPU + smoke · ⚠ sync = in person · ⚠ Kaggle quota = manual | `reports/p5_smoke_test_report.md`, `docs/p5_gpu_setup.md` |
| Sat 21 | Eval harness: fix + hash the held-out split; base-model eval end to end on 50 samples | ✅ | `reports/p5_base_model_50_sample_report.md`, `reports/heldout_split_report.md`, `results/heldout_split/heldout_manifest_v1.json` |

Key numbers: held-out manifest `7a7e21d6…` (PASS, no leakage, same as P1). Base model on 50 samples: ES 0.4268, EM 0.14, reproduced exactly.

## Week 2 · Mon 23 – Fri 27 Nov: read, launch, choose venue

| Day | Plan task | Status | Deliverable |
|---|---|---|---|
| Mon 23 | Read 3: CodeXGLUE, RepoBench, CrossCodeEval | ✅ | `docs/paper/P5_Reading_Notes.md` §1–3 |
| Tue 24 | Read 2 completion-metric papers; all 5 into refs.bib with notes | ✅ CodeBLEU; Out of the BLEU (JSS 2023) | `docs/paper/refs_p5.bib`, notes §4–5 |
| Wed 25 | Launch base-model and local-only evals, seed 0 | 🟡 **launched 25 Nov 07:15 UTC**; paused (`kill -STOP 56462`) because the laptop was on battery. Resume with `kill -CONT 56462` when plugged in, lid open. Must finish before Fri 27's check | `scripts/run_local_only.py` (new); log `logs/p5_seed0_launch.log`; results → `results/base_model_eval/p5-base-seed0-full-*.json`, `results/local_only/p5-local-only-seed0-*.json` |
| Thu 26 | Related-work paragraph: code-completion evaluation | ✅ | `docs/paper/related_work_p5.tex` (cites `refs_p5.bib`; uses `\ref{sec:stats}` for the statistics section written Dec 8) |
| Fri 27 | Venue decision call; check seed-0 runs, fix configs | 🟡 brief ready; call = in person; seed-0 **not finished** (paused / Mac asleep), so resume plugged in | `docs/P5_Fri27_Call_Brief.md` |

### Wed 25 launch: what exactly runs
1. **A · base model, full canonical set:** all 305 held-out examples (6 clients, ≤ 60 each), fp16 on MPS, greedy, prompt = last 512 tokens. About 40 min.
2. **B · local-only, seed 0:** for each of the six clients:
   - frozen base (bf16, MPS) → held-out perplexity
   - attach LoRA (r 16, α 16, q/k/v/o, dropout 0; P1's pinned constants)
   - train on the client's own `repo/` only, with P1's `train()` loop (lr 1e-3, cosine, 3% warmup, clip 1.0, seq 1024)
   - one round's sqrt budget (`services/edge/budget_plan.json`: 59–335 blocks, 1,200 in total)
   - held-out perplexity again → save adapter → completion eval on the same canonical examples as A
   - About 4 h. Adapters go to `experiments/nonfed-baselines/results/local_only/` (gitignored weights)
3. A smoke run of B on client-requests (4 steps, 3 examples) passed before launch. Base held-out perplexity 3.38 vs P1's NF4 3.463, a consistent sanity check.

### Deviations recorded in every result
- **Platform:** bf16 base on Apple MPS. P1's edge lane trains on an NF4 base (bitsandbytes, CUDA only). Same LoraConfig, data, schedule, training loop and LR. Adapters are **not interchangeable** with NF4-trained CLASP adapters, and paper numbers need one platform for all arms (design note §10.5).
- **Budget:** local-only uses **one round's** budget (`--rounds-matched 1`), the same as P1's round-1 "client only" adapters. Matched-compute (× number of CLASP rounds) is the design-note recommendation and is still a team decision. Rerun with `--rounds-matched 2` once decided.
- **Why not reuse P1's local-only adapters:** P1's round-1 adapter **weights aren't on this machine** (only configs are tracked), so the arm had to be retrained here.

## Open decisions for the Fri 27 call
1. Local-only budget: matched compute (recommended) or single round.
2. Centralized mixing: matched exposure (recommended) or natural pooling.
3. Number of CLASP rounds to match.
4. Pin the model revision `c919139c…` for all tracks.
5. **Platform + precision for all paper numbers** (Mac fp16/bf16 vs CUDA NF4).
6. Guard (`line_guard_v1`) on every arm or only on the final comparison.
7. client-requests has only 5 test examples: accept and flag?
8. Venue: Q1 journal primary + NeurIPS 2027 alternate (my recommendation).
