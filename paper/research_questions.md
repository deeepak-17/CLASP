# CLASP — Research Questions

Draft v2, 8 Dec 2026. Domain: **code generation** (in-project code completion with a code LLM) for organisations whose
source code cannot leave their own infrastructure.

## How these are modelled on the reference papers

| Reference | How its RQs are built |
|---|---|
| Kumar & Chimalakonda, *Code Summarization without Direct Access to Code — Towards Exploring Federated LLMs for SE* (EASE 2024) | RQs ask about the **task and the learning setting**, not the system's settings: "Does few-parameter fine-tuning improve code summarization?", "Can an adapter-only federated LLM be as good as a non-federated one?", "What is the optimal performance a federated model reaches (at which round)?", "Where does FedLLM fine-tuning stand with respect to time and memory?" |
| Lu et al., *LLaMA-Reviewer* (ISSRE 2023) | Each RQ is a broad question about the phenomenon ("How effective is an LLM at automating code review compared to state-of-the-art methods?", "How does the representation of input data impact performance?"), followed by a **Motivation** paragraph and sub-questions RQx.1–x.3. Each answer is a boxed one-line finding. Ablations (rank, PEFT method) appear only as *evidence* inside an RQ, never as the RQ itself. |

The questions below use the same structure. Each RQ is something a code-generation researcher would want answered
whether or not CLASP existed. CLASP is the instrument used to answer it, and our sweeps (α/β, rank, ε, μ) appear only
as evidence under "How we answer it". The RQs are grouped by the service that answers them, as asked; RQ1 needs all of them.

Setting: DeepSeek-Coder-1.3B-base (4-bit), LoRA adapters, nine permissively licensed Python projects used as stand-ins
for private codebases. Six of them are federated clients: *web* = flask, requests, werkzeug and *scientific* = numpy,
pandas, scikit-learn. Quality is measured on each client's held-out files.

---

## RQ1 — Can a code LLM learn a project's code without that code leaving the project, and how close does it get to training on the pooled code? *(whole system)*

**Motivation.** Code LLMs complete code best when fine-tuned on the code they will be used on, but enterprise code is
proprietary and cannot be sent to a cloud assistant or pooled with other teams' code. Kumar & Chimalakonda showed for
code *summarization* that an adapter-only federated model matches a centrally trained one. Nobody has yet shown this
for code *generation*, where outputs must be syntactically and semantically exact, nor for a setting where the
participants are projects in different domains rather than random shards of one dataset.

- **RQ1.1** Does fine-tuning only a few parameters (LoRA) on a project's own code improve the LLM's completion of that
  project's code over the zero-shot base model?
- **RQ1.2** Can an adapter-only federated code LLM, which never sees other projects' code, be as good at in-project
  completion as a model fine-tuned centrally on all projects' code?
- **RQ1.3** Does federated collaboration help a project more than training alone on its own code, and are some projects
  (small or atypical ones) helped more than others?

*How we answer it:* base vs. local-only LoRA vs. CLASP vs. centralized LoRA on the pooled corpus. We report in-project
edit similarity, exact match and perplexity per client, and use a Wilcoxon signed-rank test for central vs. federated,
as Kumar et al. do.
*Status:* base and CLASP are measured (perplexity improves on 6/6 clients). Local-only and centralized need one
training run each.

---

## Edge layer

### RQ2 — How should a shared code model be personalized to an individual developer or project without losing what it shares with others?

**Motivation.** A developer's code mixes conventions shared across a domain (web frameworks, numerical libraries) with
project-specific APIs, naming and idioms. A single shared model misses the project-specific part, and a purely local
model overfits a small repository and forgets general coding ability. Whether a code LLM benefits from separating
these two kinds of knowledge into separate layers is an open question.

- **RQ2.1** Does a code LLM complete a project's code better when it combines shared domain knowledge with personal
  project knowledge than when it uses either one alone?
- **RQ2.2** How much does adapting to one project cost in general code-generation ability (catastrophic forgetting on
  HumanEval), and can the balance between shared and personal knowledge control that cost?
- **RQ2.3** Does personal knowledge learn better *on top of* the shared model (as a residual) than independently of it?

*How we answer it:* composite vs. cluster-only vs. client-only adapters, plus the α/β sweep (evidence for RQ2.2) and
residual (D3) vs. independent client training (evidence for RQ2.3). We report in-project edit similarity and
perplexity against HumanEval pass@1.

### RQ3 — Where does on-premise federated fine-tuning of a code LLM stand with respect to time, memory and latency on developer-grade hardware?

**Motivation.** Kumar et al. needed a 40 GB A100 for a 6.7B model. The organisations that most need private code
models (small companies, universities, regulated teams) often have only developer laptops. If fine-tuning or
personalized inference does not fit on that hardware, the privacy argument does not matter in practice.

- **RQ3.1** What time and memory does one federated round of code-LLM fine-tuning need on a 4–6 GB consumer GPU?
- **RQ3.2** Does serving a personalized code model add noticeable completion latency (time to first token) over the base model?
- **RQ3.3** How much data must a project exchange per round, compared with the size of its code and of the full model?

*How we answer it:* measured VRAM, s/step, round time (≈84 min for 6 clients already measured), time to first token,
upload bytes per round; rank as the size knob.

---

## Cluster layer

### RQ4 — Does collaboration help code generation only between similar codebases, and can the system find similar codebases on its own?

**Motivation.** Federated learning on non-IID data is known to hurt a shared model. Code is extremely non-IID: a Flask
project and a pandas project share syntax but almost no APIs or idioms. Kumar et al. split one dataset across clients,
so their clients were similar by construction. In practice, an organisation does not know in advance which teams'
code will help each other.

- **RQ4.1** Does federating across dissimilar domains (web + scientific in one model) hurt code generation compared with
  federating within a domain?
- **RQ4.2** Do the learned model updates themselves reveal which codebases are similar? That is, does grouping
  projects by update similarity recover the domain split, or a better one, without anyone inspecting the code?
- **RQ4.3** At which federated round does a cluster's code model reach its best performance, and does regrouping
  between rounds change that? (This is Kumar et al.'s RQ3 applied to clustered federation.)

*How we answer it:* one global cluster vs. domain clusters vs. update-similarity clusters over 5 rounds (the
clustering ablation is the evidence). We report per-client edit similarity per round and agreement of the found clusters
with the domain labels.

### RQ5 — How should knowledge from several projects' adapters be merged into one shared code model?

**Motivation.** Merging LoRA adapters trained on different codebases is not straightforward. Averaging the two factors
separately introduces cross-terms that no client learned, and the exact alternatives either widen the adapter with
every client (FLoRA) or restrict what clients can learn (FFA-LoRA). It is not known which of these losses matters for
*code generation quality*, as opposed to mathematical fidelity.

- **RQ5.1** How faithfully does each merging strategy preserve what the individual projects learned?
- **RQ5.2** Does a more faithful merge actually produce better code completion, or does generation quality tolerate
  approximation?
- **RQ5.3** What does each strategy cost in adapter size and merge time as the number of projects grows?

*How we answer it:* naive (FedIT), FFA-LoRA, FLoRA, SVD-exact. Reconstruction error is already measured; edit
similarity and perplexity of each merged model on held-out code are still to be done.

---

## Security library

### RQ6 — Does an adapter trained on proprietary code leak that code, and what does a formal privacy guarantee cost in code-generation quality?

**Motivation.** "No code leaves the organisation" is true for the raw files, but the adapter that does leave was
trained on them. Code LLMs are known to memorize and regurgitate training code, including secrets and licensed code.
Kumar et al. assume that sharing adapter weights is private, and LLaMA-Reviewer does not consider leakage at all. If
the shared adapters leak, the motivation for federated code models weakens.

- **RQ6.1** Can an honest-but-curious aggregator tell from a shared adapter whether a given file was in a project's
  training code (membership inference), or extract verbatim code from it?
- **RQ6.2** How much in-project completion quality is lost when clients train with differential privacy, across
  privacy budgets?
- **RQ6.3** Does differential privacy at a usable budget actually reduce the leakage measured in RQ6.1?

*How we answer it:* a loss-based membership-inference attack and a verbatim-extraction probe against non-DP and DP
adapters (attack AUC, TPR at 1 % FPR); the ε sweep (ε = 1–8) as evidence for RQ6.2.
*Status:* RQ6.2 has an experiment config. RQ6.1 and RQ6.3 need attack code, which is not in the repo.

---

## State Registry

### RQ7 — Can a continuously federated code model be updated without ever making developers' code completion worse?

**Motivation.** Federated training does not run once. It runs in rounds, as projects change. Any round can produce a
model that is worse for a project, or one that improves the project's own code while degrading general coding ability.
An assistant that gets worse after an update loses developer trust. Prior FedLLM work, Kumar et al. included, reports
the best round in hindsight, which assumes the right round can be chosen after the fact. A deployed assistant has no
hindsight and must decide each round whether to ship the new model.

- **RQ7.1** How often does a federated round produce a code model that is worse than the one currently deployed, for
  its own project or in general ability?
- **RQ7.2** Can a deployment rule that checks both in-project improvement and general-ability regression catch those
  bad rounds without blocking the good ones?
- **RQ7.3** How does the quality developers actually receive under that rule compare with the best-round-in-hindsight
  quality reported in prior work?

*How we answer it:* replay every candidate recorded in the registry audit trail (and in the sweeps). Compute the
counterfactual quality of what was rejected, and compare the two-sided gate with one-sided gates and with "always deploy".

---

## Evaluation service

### RQ8 — How can a code-generation model's quality on a private codebase be measured when that codebase has no benchmark and no tests?

**Motivation.** Public code benchmarks (HumanEval, MBPP) measure general functional correctness on toy problems, not
whether a model completes *this project's* code well. Private repositories rarely have a tests-per-function benchmark,
and their code cannot be sent out for evaluation. Every RQ above, and every deployment decision in RQ7, depends on a
cheap metric that can be computed in-house. Whether such metrics agree with what developers care about has not been established.

- **RQ8.1** Do the cheap in-house signals (held-out perplexity, next-line edit similarity, exact match) rank models the
  same way as each other?
- **RQ8.2** Do improvements on those signals come with gains or losses in functional correctness on standard benchmarks?
- **RQ8.3** How large must a held-out slice of a project be for these signals to separate real improvements from noise?

*How we answer it:* rank correlation (Spearman/Kendall) of the three signals across every model from RQ1–RQ7, and the
noise band from repeated seeds as a function of held-out size. This needs no extra GPU time.

---

## Recommended set for the paper

Following Kumar et al. (4 RQs) and LLaMA-Reviewer (4 RQs with sub-questions), use four headline RQs and move the rest
into Discussion:

| Paper RQ | Source | Remaining work |
|---|---|---|
| RQ1 Can a code LLM learn a project's code without the code leaving it, and how close is it to central training? | RQ1 | local-only and centralized runs |
| RQ2 Does collaboration help only between similar codebases, and can the system find them? | RQ4 (+ RQ5 as a sub-question) | clustering ablation, about 42 GPU-h |
| RQ3 How should shared and personal code knowledge be combined? | RQ2 | α/β sweep, about 1.5 GPU-h |
| RQ4 Does the shared adapter leak code, and what does preventing it cost? | RQ6 | ε sweep, plus attack code |

Report RQ3 (resources), RQ7 (safe updates) and RQ8 (measurement) as findings in the Discussion, as Kumar et al. do with
time and memory. RQ7 is strong enough to lead a separate SE paper on safely deploying federated code assistants.
