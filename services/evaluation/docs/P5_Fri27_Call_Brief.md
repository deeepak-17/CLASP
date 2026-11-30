# P5 · Fri 27 Nov call brief (venue decision + seed-0 check)

Plan v3, Fri 27 Nov: *"Venue decision, 20-min call: primary Q1 journal + A* alternate. Then check your seed-0 runs, fix configs."*

## 1. What I bring to the venue decision (2 minutes)

From `docs/P5_Conference_Venue_Evaluation.md`:
- **ICLR is out.** The 2027 deadline closed on 25 Sep 2026, and the next one (about Sep 2027) falls after Phase III ends.
- **NeurIPS 2027 is possible.** The deadline is expected around early May 2027 (not yet announced), which fits after RESULTS LOCK. The Evaluations & Datasets track is a fallback framing.
- **Risks at NeurIPS:** reviewers will question the scale (1.3B, 6 clients) and may see the work as system integration; at least one author must attend in person (Europe).
- **My recommendation:** **Q1 journal = primary** (no fixed deadline, room for the full evaluation), **NeurIPS 2027 = A\* alternate**.
- To be confirmed by hand: the official CORE rank on portal.core.edu.au (automated access was blocked).

Compare with the other members' venues: IEEE TSE / ACM TOSEM (P1), EMSE / JSS (P2), IEEE TDSC / Computers & Security (P3), ICSE / FSE (P4). If an SE venue wins, my evaluation sections still apply unchanged.

## 2. Decisions I need from the team (from the design note §10)

| # | Decision | My recommendation |
|---|---|---|
| 1 | Local-only training budget | **matched compute** (budget × number of CLASP rounds) |
| 2 | Centralized mixing | **matched exposure** (same blocks per client as CLASP) |
| 3 | CLASP rounds the budgets match | the number every track's final CLASP result uses (2 so far) |
| 4 | Model revision for all tracks | pin `c919139c3a9b4070729c8b2cca4847ab29ca8d94` |
| 5 | **Platform + precision for paper numbers** | **one platform for all arms**: Kaggle CUDA (NF4) if quota allows, otherwise state the Mac bf16 deviation in the paper |
| 6 | Guard (`line_guard_v1`) on every arm or only the final comparison | final comparison only (on local-only it costs about +4 h per seed) |
| 7 | client-requests has only 5 test questions | keep it, flag it, and report the macro-average with and without it |

## 3. Seed-0 check (status 27 Nov, 09:13 UTC)

| Run | Status |
|---|---|
| A · base model, 305 questions | **not finished**: launched 26 Nov 10:25 UTC; paused for most of the time, and the Mac hibernated on low battery. About 5.5 min of compute so far |
| B · local-only, 6 clients | **not started** (it begins after A) |

**Cause:** the laptop wasn't left plugged in and awake. A paused or sleeping Mac makes no progress, and closing the lid always sleeps it.

**Fix (config/run side):**
1. Run only when plugged in with the lid open. Turn on *System Settings → Battery → Options → "Prevent automatic sleeping on power adapter when the display is off"*.
2. Resume the existing run (`kill -CONT 62620`). It needs about 5–6 h of awake time.
3. If an overnight Mac run isn't practical, run B on **Kaggle** (`docs/p5_gpu_setup.md` §B). This also resolves decision 5.
4. Deadline: the seed-0 table is due **Fri 4 Dec**. The run must finish before Mon 30 Nov, when the centralized launch needs the same GPU.

Fixed earlier this week: the temporary GPU environment was deleted by macOS. Everything now runs from the permanent `~/venvs/clasp-gpu`, and `logs/run_seed0.sh` points at it.
