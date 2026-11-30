# P5 · A* conference venue evaluation: NeurIPS and ICLR

**Owner:** Aditya S (P5) · **Plan item:** Thu 19 Nov 2026 ("Evaluate A* conferences: NeurIPS, ICLR") · **Researched:** 21 Nov 2026
**For:** the venue decision call on Fri 27 Nov (primary Q1 journal + A* alternate)

**How to read this.** Every fact is tagged:
- **[V]** verified on the official site on 21 Nov 2026 (URL in Sources)
- **[S]** from a secondary source only, not confirmed officially
- **[E]** my estimate, extrapolated from past cycles

---

## 1. Summary

| | **NeurIPS** | **ICLR** |
|---|---|---|
| CORE rank | A* **[S]** (the official CORE portal blocked automated access; see §4) | A* **[S]** (third-party copies of the CORE portal cite CORE2023 and CORE2021 as A*) |
| Scope | "all areas of machine learning"; topics include *Language and multimodal language models*, *Deep learning*, *SysML Infrastructure*. Federated learning, privacy and code generation are **not named** **[V]** | "all areas of machine learning"; topics include *transfer learning*, *optimization*, *societal considerations including fairness, safety, privacy*, *infrastructure, software libraries*. Federated learning, LLMs and code generation are **not named** **[V]** |
| Page limit | 9 content pages at submission, 10 at camera-ready; references, appendix and the mandatory checklist do not count **[V]** (2026 rules) | 9 pages at submission, 10 at rebuttal and camera-ready, strictly enforced; references and appendix unlimited **[V]** (2027 rules) |
| Review | OpenReview, double-blind, author-reviewer-AC discussion, 10,000-character rebuttal per review **[V]** | OpenReview, double-blind; reviews public; two-week public discussion where authors may revise the PDF **[V]** |
| Submission → decision | about 4.5 months (6 May → 24 Sep 2026) **[V]** | about 3 months (25 Sep → 16 Dec 2026) **[V]** |
| Last cycle's deadline | abstract 4 May, paper 6 May 2026 AoE **[V]** | abstract 18 Sep, paper 25 Sep 2026 AoE **[V]** |
| **Next usable deadline** | **NeurIPS 2027: about early to mid May 2027** **[E]**. Not announced. Trackers project 3–20 May **[S]** | **ICLR 2028: about late September 2027** **[E]**. ICLR 2027 has **already closed** (25 Sep 2026) **[V]** |
| Next edition | NeurIPS 2027, Europe, city and dates TBA **[V]** (Future Meetings page) | ICLR 2027: 26–28 Apr 2027 + workshops 29–30 Apr, location TBA **[V]** (we cannot submit to it) |
| Other tracks | **Evaluations & Datasets track** (formerly Datasets & Benchmarks), same dates **[V]** | none comparable |
| Reciprocal reviewing | no explicit rule found; negligent reviewer-authors can be desk-rejected **[V]** | authors on ≥ 3 papers must review ≥ 6; each paper needs an author registered to review ≥ 3 if any author qualifies **[V]** |
| In-person rule | at least one author per accepted paper must register in person **[V]** (2026) | not checked |

## 2. Fit with CLASP

**What CLASP contributes:** a federated, three-layer LoRA system for personalized code completion (exact SVD aggregation, dynamic clustering, client-level DP, a two-sided promotion gate). It is evaluated on a 1.3B model with 6 clients.

**What works for us at both venues:**
- federated LoRA aggregation is regularly published at ML venues (FFA-LoRA, FLoRA and FedSA-LoRA, the baselines Prasanth is implementing, are this kind of work). My reading list confirms the topic fits; neither CFP names it.
- a clear quantitative story with baselines, 3 seeds, CIs and an MIA privacy check.

**What works against us (honest view):**
- **Scale.** Main-track ML reviewers at A* level will question 1.3B parameters and 6 clients. The pre-semester plan already flags this.
- **Contribution type.** NeurIPS and ICLR reward a new method or a new insight with general evidence. CLASP is largely a system integrating known pieces (LoRA, FedProx, SVD, DP-SGD). Our method-level novelty is the three-layer composition with D3 training order and the exact SVD aggregation. The paper must lead with these, plus the "clients cluster by codebase without labels" claim (D4).
- **Topic labels.** Neither CFP names federated learning or code generation, so the paper will sit under "language models" or "privacy / optimization", where competition is heavy.

**NeurIPS-specific advantage:** the **Evaluations & Datasets track**. If the main-track method story is weak, the in-project evaluation protocol plus the D1 multi-project corpus and line-completion guard could be framed as an evaluation contribution. That would need the dataset hosted publicly with Croissant metadata **[V]**, and the team would need to decide it.

## 3. Recommendation

**A\* alternate: NeurIPS 2027 (main track), with the E&D track as a fallback framing.**

Why:
1. **Timing is the deciding factor.** ICLR 2027 closed on 25 Sep 2026 **[V]**. The next ICLR deadline (about Sep 2027 **[E]**) falls after Phase III ends (final viva in W16, about Apr–May 2027). NeurIPS 2027 (about May 2027 **[E]**) comes right after RESULTS LOCK (Phase III W8) and the writing weeks (W9–W13), so it is the only one of the two that fits our calendar.
2. **Scope is equal** (both "all areas of ML"), so timing decides.
3. The E&D track gives a second framing at the same deadline.

**Keep the Q1 journal as the primary**, as the plan already suggests. It has no fixed deadline and gives room for the full evaluation and the larger-model run, and it carries no in-person registration cost.

**Risks:**
| Risk | Impact | Mitigation |
|---|---|---|
| Scale critique (1.3B, 6 clients) | likely rejection at main track | strong baselines, 3 seeds, CIs, one larger-model run in Jan if quota allows |
| Novelty seen as system integration | rejection | lead with D3 composition + exact SVD + label-free clustering; ablations from every track |
| NeurIPS 2027 dates not announced | planning error | re-check neurips.cc in Feb 2027; plan for **early May** (2026 was 4/6 May) |
| Dual submission | desk rejection | do not send the same paper to the journal and NeurIPS at the same time; decide the order on 27 Nov |
| In-person registration (Europe) | travel cost for one author | budget for it or choose the journal |
| Official CORE rank unconfirmed | cosmetic | verify manually (§4) before writing it in any official document |

## 4. Verification still needed (manual, 5 minutes)

The CORE portal (portal.core.edu.au) returned HTTP 403 to automated requests, so the official rank could not be read. To confirm:
1. Open https://portal.core.edu.au/conf-ranks/ in a browser.
2. Search "Neural Information Processing" and then "Learning Representations".
3. Record the **Rank** and the **Source** column (ICORE2026 if present, else CORE2023) for each.
4. Replace the **[S]** tags in §1 with **[V]** and the round.

CORE's 2026 update page says the ICORE2026 rankings are now in the database and that 4 venues were re-ranked from A to B. It does not mention NeurIPS or ICLR **[V]**.

Also check: NeurIPS 2027 CFP (expected about Feb–Mar 2027) for the exact deadline and any reciprocal reviewing rule.

## Sources

Official:
- ICLR 2027 Author Guidelines: https://iclr.cc/Conferences/2027/AuthorGuidelines
- ICLR 2027 Dates: https://iclr.cc/Conferences/2027/Dates
- ICLR 2027 Call for Papers: https://iclr.cc/Conferences/2027/CallForPapers
- NeurIPS 2026 Call for Papers: https://neurips.cc/Conferences/2026/CallForPapers
- NeurIPS 2026 Dates: https://neurips.cc/Conferences/2026/Dates
- NeurIPS 2026 Main Track Handbook: https://neurips.cc/Conferences/2026/MainTrackHandbook
- NeurIPS 2026 Evaluations & Datasets CFP: https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets
- NeurIPS Future Meetings: https://neurips.cc/Conferences/FutureMeetings
- CORE ICORE 2026 update: https://www.core.edu.au/icore-portal/icore-portal-2026-rankings-updates

Secondary (estimates only):
- NeurIPS 2027 projections: https://qai.io/events/6498b1d4-a2a7-4d5c-81b5-2de15c565d02, https://www.lumina-research.com/venues/neurips/, https://researchtheta.com/conferences/neurips-2027/, https://mldeadlines.com/conference/neurips/
- ICLR 2027 trackers: https://mldeadlines.com/conference/iclr-2027/, https://www.opencurious.com/ai-conference-deadlines/iclr-2027
- CORE rank copies: https://www.myhuiban.com/conferences/core?lang=en_us, https://erh94.github.io/2024/01/21/technical/CORE-Computer-Science-Conference-Rankings
