# Review of P3 (Kapilan) privacy sections — by P2 (Prasanth), Wed Dec 16, 2026

Plan item: Week 5, Wed Dec 16, "Review Kapilan's sections". Comments only: nothing in
P3's files was edited. Line numbers refer to the files at commit `a20a964`
(branch `codex/p2-dec4-10-completion`).

## 1. What was available

| Planned P3 deliverable (semester plan v3) | Found? | Where looked |
|---|---|---|
| Shared section: threat model + privacy guarantee (Tue Dec 8), `.tex` | **No** | `paper/`, every `origin/*` branch (fetched Dec 16): no P3 `.tex` file; the only `.tex` outside P2's are P4's `docs/paper/sections/*.tex` (alpha-beta-sweep, p4-phase3) and P5's `services/evaluation/docs/paper/related_work_p5.tex` |
| Related-work paragraph: privacy in FL and code LLMs (Thu Nov 26) | **No** | same |
| Figure: privacy–utility curve (Wed Dec 9) | **No** | same; no figure source or data |
| ε sweep results, seeds 0–2 (Nov 25–Dec 14) | **No** | `experiments/epsilon-sweep/results/` holds only `.gitkeep` on every branch |
| MIA implementation (Sat Dec 5) and MIA run on no-DP vs ε = 8 adapters (Tue Dec 15) | **No** | no file matching `mia`, `membership_inf` or `attack` in any branch |
| Supporting design documents | Yes | `docs/threat_model.md`, `docs/dp_config.md`, `docs/decisions/2026-11-14-amended-decisions.md` (D7) |
| Implementation | Yes | `security/src/security/dp/{accountant,config,engine,ledger}.py`, `services/edge/src/edge/train_client.py` (`train_dp`), `experiments/epsilon-sweep/config.yaml` |
| Saved DP run | One smoke run | `services/edge/artifacts/dp_smoke/client-requests/manifest.json` (Oct 8) |

So this review covers the **design documents, configuration and implementation** that a
threat-model / privacy-guarantee section would rest on. The paper text, the privacy–utility
evaluation and the attack evaluation could not be reviewed: they are **review gaps** (§5).
`docs/dp_config.md` §"The budget covers the whole run" and `security/dp/ledger.py` were last
changed by P2 (Nov 16, per-client ledger), not P3; comments on them are included because the
privacy section will cite them.

## 2. Factual and mathematical issues (fix before the section is written on them)

**F1. Privacy unit stated three different ways.** D7/U2 (`docs/decisions/2026-11-14-amended-decisions.md`
lines 73–85) fixes the unit as *example-level DP applied on each client* and says client-level
DP was rejected. `docs/threat_model.md` line 45–46 and `docs/dp_config.md` lines 7–12 agree.
But `experiments/epsilon-sweep/config.yaml` line 1 still says **"client-level DP on LoRA params (D7)"**,
and `docs/dp_config.md` lines 4–6 calls the unit "each individual training example … any single
training record" while the mechanism's unit is one **packed 1024- or 512-token block**
(`dp_smoke` manifest `results.dp.privacy_unit`: "one packed block (record-level DP-SGD);
client-level DP … is not claimed").
*Suggested correction:* use one sentence everywhere: "(ε, δ)-DP with respect to adding or
removing one training block of one client's local dataset; not client-level DP." Fix the
ε-sweep config header.

**F2. Group privacy for files and repositories is not stated.** The sensitive asset is source
code (`docs/threat_model.md` line 31), and a file or a function usually spans several blocks.
Under block-level DP a set of k blocks is protected only at about kε (group privacy), so
"membership of a file" or "of a repository" is not bounded by ε = 8.
*Suggested correction:* add this as an explicit limitation in the guarantee paragraph, with the
measured block counts (e.g. training blocks per client range from 52 to 1,696 per
`budget_plan.json`, as quoted in P5's design doc).

**F3. The ε rationale contradicts the implementation.** `docs/dp_config.md` lines 51 and 57 give
"≤200 steps per client per round with `batch_size=1` (`sample_rate ≈ 1/60`)" and "σ = 1.0
(Default)". The implementation uses `DEFAULT_DP_BATCH_SIZE = 8` with Poisson sampling
(`train_client.py` lines 112–116, 578–601), a sample rate of 1/len(loader), and a σ calibrated
per run (`ledger.calibrate_run_sigma`, line 157). The only saved DP run shows q = 0.0769
(8/104 blocks), 26 optimizer steps and σ = 0.7016 (`dp_smoke` manifest
`results.dp.sample_rate`, `results.optimizer_steps`, `privacy.noise_multiplier`).
*Suggested correction:* report the actual (q, T, σ, C, δ, accountant) per client from the
manifests of the ε-sweep runs, not defaults.

**F4. The ε formula in `docs/dp_config.md` line 57 is not a bound.** "ε ≈ q·√(T·log(1/δ))/σ" is
the order of the moments-accountant result (Abadi et al., 2016) without its constant and
validity conditions; the code computes ε with Opacus's PRV accountant. *Suggested correction:*
drop the formula or write it as an O(·) statement with citation, and say that reported ε comes
from the PRV accountant.

**F5. The only saved DP run records two different ε values, one above the budget.**
`dp_smoke/client-requests/manifest.json`: `results.dp.epsilon_opacus_rdp = 7.991991`,
`results.dp.epsilon_security_tracker = 11.085878`, `results.dp.target_epsilon = 8.0`,
`results.dp.within_d7_budget = True`. Under the stated accountant policy (PRV ≤ RDP,
`accountant.py` lines 18–23: "on a run calibrated to epsilon 8 with PRV, RDP reads about 9.4")
the tracker should not read *higher* than RDP. A possible cause to check: `PrivacyAccountant`
defaults to `sample_rate=1.0` (`accountant.py` line 39) if the caller does not pass q. The
artifact predates the Nov 14 budget change (it uses `dp_epochs: 2`, single-round calibration), so
it may simply be stale. *Suggested correction:* regenerate the smoke run with the current code and
make sure only one accountant's ε is reported as "the" ε, with the other labelled as a
cross-check; do not cite this artifact in the paper as it stands.

**F6. An accountant error reads as zero spend.** `PrivacyAccountant.get_epsilon`
(`accountant.py` lines 109–114) returns `0.0` on `ValueError`/`IndexError`, so
`budget_remaining` and `is_exhausted` (lines 120–128) would report a full budget after an
accounting failure. *Suggested correction:* return 0.0 only when no step has been taken; raise
otherwise. (Implementation issue; affects any claim that the budget is enforced.)

**F7. ε per run vs ε per sweep point.** The budget is defined for a **2-round** run
(`ledger.py` line 29 `RUN_ROUNDS = 2`; `docs/dp_config.md` lines 18–27), and σ is calibrated so
that 2 rounds compose to ≤ ε. The ε sweep runs **1 round** (`epsilon-sweep/config.yaml`
line 18 `rounds: 1`). If sweep runs use the same calibration, a sweep point labelled ε = 8 has
actually spent less than 8 after its one round. *Suggested correction:* state in the
privacy–utility figure whether the x-axis is the target ε of a 2-round run or the ε spent by
the evaluated adapter (read from the ledger/manifest), and use the spent value.

**F8. Clipping is listed as a poisoning defence.** `docs/threat_model.md` line 60: "Adapter
Poisoning | DP-SGD | Gradient clipping strictly bounds update magnitude." DP-SGD runs on the
client; a malicious client (line 25) controls its own training and need not clip at all.
Client-side clipping bounds an *honest* client's per-example influence, not a malicious
upload. *Suggested correction:* list poisoning as mitigated by server-side checks (norm
bound on uploads, the promotion gate) or as a residual risk; keep DP-SGD only against
inference by the server and other clients.

**F9. δ rationale does not match the data.** `docs/dp_config.md` line 54 sets δ = 1/N with
"N ≈ 100,000 … across all clients". DP is applied per client, so the relevant N is one
client's block count (52–1,696, F2), and the usual requirement is δ ≪ 1/N. δ = 1e-5 does
satisfy δ ≪ 1/N for every client, but for a different reason than the one written.
*Suggested correction:* restate the rationale with per-client N.

**F10. Unsupported empirical claims.** `docs/dp_config.md` line 52 ("ε < 4 typically prevents
convergence within our step budget") and line 53 ("ε = 8 provides a meaningful protection
against membership inference") have no supporting run in the repository: the ε-sweep results
folder is empty and no MIA exists (§1). The privacy–utility table (lines 76–81) gives
"Expected Utility" words, not measurements. *Suggested correction:* mark these as
hypotheses, or replace them with the sweep and MIA results once they exist.

## 3. Separation of raw-code locality from adapter-leakage protection

The threat model's overview (`docs/threat_model.md` line 4) says CLASP shares improvements
"without centralizing private source code". That is an **architectural** property (raw code
never leaves the laptop) and holds for every run. Protection against **leakage through the
adapter** holds only when DP-SGD is on (`edge.train_client --dp`). The section should say so
explicitly, and say which experiments ran without DP. For example, P2's clustering
experiment trains **without** DP (all 60 seed-0 training manifests record
`optimization.dp_sgd: false`), and the round-1 adapters used for the aggregation figure
(`services/edge/artifacts/round1/*/manifest.json`) record no DP at all (no `privacy` or
`results.dp` block). Their adapters carry no DP guarantee, and the paper must not imply
otherwise. P2 will add the same sentence to the clustering setup paragraph.

## 4. Cumulative accounting across rounds — what is right

- Composition is by replaying every round's (σ, q, T) in one accountant, not by summing
  per-round ε (`docs/dp_config.md` lines 24–27; `ledger._compose`, line 52). Correct.
- The run-vs-lineage gap (a new `--run-id` gets a fresh budget while the cluster adapter
  already contains earlier rounds of the same client) is stated honestly
  (`docs/dp_config.md` lines 37–47). The paper should repeat it as a limitation, because the
  multi-round clustering runs go beyond 2 rounds.
- Charging at upload, not at training, is clearly defined (lines 28–32).

## 5. Review gaps (could not be reviewed: material not available)

1. Threat-model / privacy-guarantee section text (`.tex`): not on any branch.
2. Related-work paragraph on privacy in FL and code LLMs: not found, so citation accuracy of
   P3's references cannot be checked. `paper/refs.bib` has `sun2024ffalora` (cited by P2) but
   no DP-SGD, Opacus, PRV accountant or MIA references; the privacy section will need at least
   Abadi et al. (DP-SGD), the PRV accountant paper, and the MIA method actually used.
3. Privacy–utility curve: no figure, no data, no caption to check against reports.
4. ε sweep: no results for any ε or seed.
5. Membership-inference attack: no implementation, no run; therefore every MIA claim (threat
   model line 39 likelihood "High", dp_config line 53) is currently unsupported.

## 6. Writing suggestions (lower priority)

- `docs/threat_model.md` line 32 lists "Per-sample gradients" as an asset; the server never
  sees gradients, only the adapter after T steps. Say "adapter updates" as the observed asset
  and keep gradient inversion as a threat to that update.
- Name the accountant (PRV) and δ once, in the guarantee statement, then refer to them.
- Use one name for the privacy unit (block) across the threat model, DP config, sweep config
  and manifests.
- Put the D7 history (as written vs as built) in one footnote; the paper needs only the
  as-built guarantee.

## 7. Suggested order of fixes

F1 → F5/F6 (correctness of the numbers that will be reported) → F3/F7 (report actual
settings and spent ε) → F2/F8/F9/F10 (claims and limitations) → §3 sentence → §6 wording.
