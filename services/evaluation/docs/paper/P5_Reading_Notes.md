# P5 · Reading notes: code-completion evaluation

**Plan items:** Mon 23 Nov (CodeXGLUE, RepoBench, CrossCodeEval) · Tue 24 Nov (2 completion-metric papers, all 5 into `refs.bib`)
**BibTeX:** `docs/paper/refs_p5.bib` (keys below) · **Feeds:** Thu 26 related-work paragraph; Wed 2 Dec method section (evaluation protocol, metrics)

Author lists and arXiv IDs were checked on the arXiv abstract pages (25 Nov 2026). The metric details for papers 1–3 come from their full text; the summaries below are my own.

---

## 1. CodeXGLUE (`lu2021codexglue`) · Lu et al., 2021 · arXiv 2102.04664
- **What:** a benchmark of 10 code tasks over 14 datasets (understanding + generation), with CodeBERT / CodeGPT / encoder-decoder baselines.
- **Relevant part:** *line-level code completion* (Python from PY150, Java from the GitHub Java corpus), scored by **exact match (EM)** and **Levenshtein edit similarity (ES)**.
- **For CLASP:** this is where our metric pair comes from. `evaluation.completion.edit_similarity` is `1 − lev(pred, gold) / max(|pred|, |gold|)`, and we report EM next to it, as CodeXGLUE does.
- **Difference:** CodeXGLUE's completion data is a generic pooled corpus, so it can't measure *personalization*. We score each client on its own held-out project files.

## 2. RepoBench (`liu2024repobench`) · Liu, Xu, McAuley, 2023/24 · arXiv 2306.03091
- **What:** repository-level auto-completion for Python and Java, in three tasks: **R** (retrieve cross-file snippets; acc@k), **C** (next-line completion given in-file and cross-file context; EM + ES), **P** (the retrieval → completion pipeline; EM + ES).
- **For CLASP:** RepoBench-C is the **closest task to ours**: predict the next line from the code above it, scored by EM + ES. Our setting is the *in-file* variant (no retrieval), with prompts left-truncated to 512 tokens.
- **Takeaway:** it explicitly separates in-file from cross-file difficulty. We should say in the paper that CLASP measures in-file next-line completion, and that cross-file context is out of scope.

## 3. CrossCodeEval (`ding2023crosscodeeval`) · Ding et al., NeurIPS 2023 D&B · arXiv 2310.11248
- **What:** completion examples that **need cross-file context**, selected by static analysis from recent permissively licensed repos. Python, Java, TypeScript, C#. Evaluated on CodeGen, StarCoder and GPT-3.5 with and without retrieved context.
- **Metrics:** code match (**EM, ES**) and **identifier match** (EM, F1 over identifiers in the completion).
- **For CLASP:**
  - *Contamination:* they build from recent repos so models haven't seen the test code. Our clients are popular OSS projects (Flask, NumPy…) that DeepSeek-Coder very likely saw in pre-training. **This is a threat to validity to state in the paper.** It inflates base-model scores, but equally for every arm, so the *deltas* between arms stay meaningful.
  - *Identifier match* is a cheap extra metric we could add: personalization should show up as getting project-specific names right.

## 4. CodeBLEU (`ren2020codebleu`) · Ren et al., 2020 · arXiv 2009.10297
- **What:** a metric = weighted BLEU + keyword-weighted BLEU + AST sub-tree match + data-flow match. It correlates better with programmer ratings than BLEU or exact match on text-to-code, translation and refinement.
- **For CLASP:** **not adopted.** It's designed for whole functions or programs. A single line has too little syntax and data flow for the AST and data-flow terms to be meaningful. Cite it to justify choosing EM/ES instead.

## 5. Out of the BLEU (`evtikhiev2023outofbleu`) · Evtikhiev et al., JSS 2023 · arXiv 2208.03133
- **What:** compares BLEU, ROUGE-L, METEOR, ChrF, CodeBLEU and RUBY against human judgment on code generation (CoNaLa, HearthStone).
- **Finding:** no metric reliably agrees with humans when the score difference is small: under about **5 points** on CoNaLa, about **2 points** on HearthStone. ChrF does better than BLEU and CodeBLEU.
- **For CLASP:** this is the main support for our statistics design. **Small metric gaps between arms must not be over-claimed.** That's why we report paired bootstrap CIs over identical examples and 3 seeds, and treat differences inside the CI as "no evidence of a difference" (design note §6).

---

## Synthesis (draft for Thursday's related-work paragraph)
Line-level completion is conventionally scored by exact match and edit similarity (CodeXGLUE; RepoBench; CrossCodeEval). Repository-level benchmarks add cross-file context (RepoBench, CrossCodeEval) and guard against training-data contamination by building on recent repositories (CrossCodeEval). Structure-aware metrics such as CodeBLEU target whole-program synthesis, and Evtikhiev et al. show that small metric differences don't reliably reflect quality as humans judge it. CLASP follows the EM + ES convention, but measures **per-client, in-project** completion on each client's held-out files rather than a pooled benchmark. That is what personalization requires. It reports paired confidence intervals rather than point differences.

## Open points to check before writing
1. How RepoBench and CrossCodeEval compute ES in code (`fuzzywuzzy`/`rapidfuzz` ratio vs `1 − lev/max`). The two definitions differ slightly, so state ours exactly.
2. Whether CrossCodeEval strips whitespace before EM (we compare `line.strip()`).
3. Confirm the venue fields marked "verify" in `refs_p5.bib` (CodeXGLUE → NeurIPS 2021 D&B; RepoBench → ICLR 2024; JSS volume).
