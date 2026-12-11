# Federated LoRA and clustered FL: study notes for P2

For Prasanth (P2, CLASP: cluster aggregation and client clustering). Week 2 reading list: FedIT, FFA-LoRA, FLoRA (Mon Nov 23); FedSA-LoRA, IFCA (Tue Nov 24).

---

## 0. Read this first: sources and how much was checked

### 0.1 The five papers (titles, authors, venues checked)

| Short name | Exact title | Authors | Year and venue | Where to read it |
|---|---|---|---|---|
| **FedIT** | *Towards Building the Federated GPT: Federated Instruction Tuning* | ICASSP version (8): Jianyi Zhang, Saeed Vahidian, Martin Kuo, Chunyuan Li, Ruiyi Zhang, Tong Yu, Guoyin Wang, Yiran Chen. arXiv v2 also lists Yufan Zhou (9). Cite the ICASSP list. | arXiv May 2023 (2305.05644). The paper's own footnote says a condensed version was accepted at **ICASSP 2024** (pp. 6915–6919). | arxiv.org/abs/2305.05644 |
| **FFA-LoRA** | *Improving LoRA in Privacy-preserving Federated Learning* | Youbang Sun, Zitao Li, Yaliang Li, Bolin Ding | **ICLR 2024** | arxiv.org/abs/2403.12313 |
| **FLoRA** | *FLoRA: Federated Fine-Tuning Large Language Models with Heterogeneous Low-Rank Adaptations* | Ziyao Wang, Zheyu Shen, Yexiao He, Guoheng Sun, Hongyi Wang, Lingjuan Lyu, Ang Li | **NeurIPS 2024** | arxiv.org/abs/2409.05976 |
| **FedSA-LoRA** | *Selective Aggregation for Low-Rank Adaptation in Federated Learning* | Pengxin Guo, Shuang Zeng, Yanran Wang, Huijie Fan, Feifei Wang, Liangqiong Qu | **ICLR 2025** | arxiv.org/abs/2410.01463 |
| **IFCA** | *An Efficient Framework for Clustered Federated Learning* | Avishek Ghosh, Jichan Chung, Dong Yin, Kannan Ramchandran | **NeurIPS 2020**. The arXiv comment says "preliminary results appeared at NeurIPS 2020". An extended version appeared in IEEE Trans. Information Theory (2022); that is from the IEEE listing, not from arXiv. | arxiv.org/abs/2006.04088 |

**Names that are easy to mix up.** Keep these apart:

- **FLoRA (Wang et al., NeurIPS 2024)** is the *stacking* method in these notes.
- **"Flora: Low-Rank Adapters Are Secretly Gradient Compressors" (Hao et al., ICML 2024)** is a different paper about memory-efficient training. It is not about federated learning.
- **FedSA-LoRA** (selective aggregation: share A, keep B) is not FedDPA, FedSA (other papers), or SLoRA.
- **FFA-LoRA** ("Federated Freeze-A") is not FedPara, FedLoRA, or FlexLoRA.

### 0.2 How much of each paper was checked

I read the arXiv HTML versions of all five. Parts of each long paper were read word for word. The rest came from a machine-extracted summary that I could not check line by line. Every reported number in these notes carries one of two labels:

- **[verified]**: read in the paper text, with the section, equation or table given.
- **[check PDF]**: taken from the extracted part. It is probably right, but open the PDF and check it before you put it on a slide.

Every **teaching example** is marked **(teaching example, invented)**. None of those numbers come from a paper.

---

# PART 1: Foundations

## 1.1 Weights, training, gradients, frozen parameters

**Weights.** A neural network is a big function `y = f(x; θ)`.

- `x` is the input (for us, the tokens of a code file).
- `y` is the output (a probability for each possible next token).
- `θ` ("theta") is the list of all **parameters** (also called weights). These are plain numbers stored in matrices. deepseek-coder-1.3b has about 1.3 billion of them.

**Loss.** A number that measures how wrong the model is on some data. For next-token prediction it is the cross-entropy: the average of `−log(probability the model gave to the correct next token)`. Lower is better. We write `L(θ)`.

**Gradient.** `∇L(θ)` ("nabla L") is a list with one entry per parameter. Entry `i` says how much the loss rises if you nudge parameter `i` up a little. Pointing "uphill", it tells you which way is downhill.

**Training (gradient descent).** Repeat:

$$\theta \leftarrow \theta - \eta \, \nabla L(\theta)$$

- `η` (eta) is the **learning rate**, a small step size such as 1e-4.
- In plain English: *move every parameter a small step in the direction that lowers the loss*. One such step is a **training step** (or optimizer step).
- In practice we use small random batches of data and the Adam optimizer, but the idea is the same.

**Frozen parameters.** A parameter is **frozen** if we never apply the update rule to it. It keeps its starting value forever. We may still need its value for the forward pass, but we neither compute nor store its gradient. Freezing saves memory and compute, and it means there is less to send over the network.

## 1.2 Matrices: shapes and multiplication

A **matrix** is a grid of numbers. Its **shape** is `rows × columns`. `ℝ^{m×n}` ("real m-by-n") means "an m-by-n grid of real numbers".

**Multiplication rule.** `C = X Y` only works when the *inner* sizes match:

```
X : (m × r)     Y : (r × n)     C = X Y : (m × n)
         ^            ^
         └── must match ┘
```

Entry `C[i, j]` = (row `i` of X) · (column `j` of Y) = `Σ_t X[i,t] · Y[t,j]`.

**Example (teaching example, invented).** A tall-thin matrix times a short-wide one:

```
B = [1]   (2×1)      A = [3  4]   (1×2)
    [2]

BA = [1·3  1·4] = [3  4]    (2×2)
     [2·3  2·4]   [6  8]
```

Look at the result: row 2 is exactly 2 × row 1. Every row is a multiple of one pattern, `[3 4]`. That is what "**rank 1**" means.

**Rank.** The rank of a matrix is the number of genuinely independent directions in it, meaning the number of independent rows (which always equals the number of independent columns). In the example, `BA` is 2×2 but has rank 1.

- Fact: if `B` has `r` columns, then `B A` has rank **at most** `r`.
- It can be *less*, for example if two columns of B are identical.

**Sum and scale.**

- `X + Y` adds entry by entry, and both must have the same shape.
- `c·X` multiplies every entry by the number `c`.
- `(X + Y) Z = XZ + YZ` (the distributive law). Several proofs later rely on this.
- **But** `(X₁+X₂)(Y₁+Y₂) = X₁Y₁ + X₂Y₂ + X₁Y₂ + X₂Y₁`. The last two **cross terms** are where all the trouble in federated LoRA comes from.

**Size of a matrix (Frobenius norm).** `‖X‖_F = sqrt(sum of squares of all entries)`. We use it to measure "how far apart" two matrices are: `‖X − Y‖_F`.

**SVD (singular value decomposition).** Any matrix can be written as `X = U S Vᵀ`.

- `U` and `V` have orthonormal columns. Think of them as perpendicular unit "directions".
- `S` is diagonal, holding the **singular values** `σ₁ ≥ σ₂ ≥ … ≥ 0`. Each `σ` says how strong the matrix is in that direction.
- The number of non-zero `σ`s is the rank.
- **Eckart–Young theorem:** the best rank-r approximation of X (smallest `‖X − X_r‖_F`) is obtained by keeping only the top `r` singular values. The error you are left with is `sqrt(σ_{r+1}² + σ_{r+2}² + …)`.

## 1.3 LoRA: `W = W₀ + s·B·A`

The LoRA paper is Hu et al., *"LoRA: Low-Rank Adaptation of Large Language Models"*, ICLR 2022. The formula and the initialization are in its Section 4.1.

Take one weight matrix inside the model, for example the query projection of one attention layer:

- `W₀ ∈ ℝ^{d_out × d_in}`: the **pre-trained** weight, which is **frozen**.
- `B ∈ ℝ^{d_out × r}`: a trainable "up" matrix, tall and thin.
- `A ∈ ℝ^{r × d_in}`: a trainable "down" matrix, short and wide.
- `r`: the **rank**, much smaller than `d_out` and `d_in` (CLASP uses r = 16 and d = 2048).
- `α` (alpha): a hyper-parameter. `s = α / r` is the **scaling factor**.

$$W = W_0 + s\,BA, \qquad h = W x = W_0 x + s\,B(Ax)$$

In plain English: *keep the big pretrained matrix fixed and add a small correction `ΔW = s·B·A` that is forced to have rank ≤ r*. During the forward pass:

1. `A` squeezes the input from `d_in` numbers down to `r` numbers.
2. `B` expands those back up to `d_out` numbers.
3. The result is added to what `W₀` produces.

**Why it saves so much (teaching example, invented, using CLASP-like sizes).** With `d_out = d_in = 2048`:

- A full update would be `2048 × 2048 = 4,194,304` numbers.
- LoRA at r = 16 trains `16 × (2048 + 2048) = 65,536` numbers, which is **1.56 %** of that.

**Roles of A and B.**

- `A` (r × d_in) picks out `r` directions of the *input* to pay attention to. It is a "feature extractor".
- `B` (d_out × r) says what to *write into* the output for each of those `r` features.

**Initialization (LoRA §4.1).**

- `A` starts random Gaussian.
- `B` starts at **zero**.
- So `BA = 0` at the start, and the model behaves exactly like the pretrained one at step 0.
- Note the asymmetry: at step 0 only B gets a non-zero gradient, because A's gradient is multiplied by B, which is 0. Both FFA-LoRA and FedSA-LoRA exploit this asymmetry between A and B.

**Scaling `s = α/r`.**

- In CLASP α = 16 and r = 16, so s = 1.
- Why it exists: if you change r, the size of the update would change too. Dividing by r keeps it roughly stable, so you don't have to re-tune the learning rate.
- *Consequence we use later:* if a method changes the rank, for example by stacking 3 rank-16 adapters into one rank-48 adapter, then α must be changed to keep `s` the same (α = 48). Otherwise the update silently shrinks by 3×.

**Rank vs factor width.** These are two different things:

- **Factor width** = the number of columns of B (= rows of A). It is the "r" written in the adapter's config, and it determines memory and communication cost.
- **Actual rank** of `BA` = the number of independent directions. It is always ≤ the factor width, and it can be smaller.

Example (teaching example, invented): `B = [[1, 1], [0, 0]]` has width 2, but its two columns are identical, so `BA` has rank 1 whatever A is. Keep this distinction in mind for FLoRA (§2.3).

## 1.4 Federated learning (FL)

Symbols:

- `K` clients, indexed `k = 1..K`. In CLASP a client is one software project: flask, requests, werkzeug, numpy, pandas, scikit-learn.
- Client `k` holds a private dataset `D_k` with `n_k` examples, and has a local loss `L_k(θ)`. **Data never leaves the client.**
- `n = Σ_k n_k` is the total amount of data.
- `p_k = n_k / n` is the **client weight**. The weights add up to 1, so bigger clients count more. CLASP uses training tokens as `n_k` (DESIGN.md §3).
- `t = 1, 2, …, T` indexes **communication rounds**.

**The global objective** (FedAvg: McMahan et al., *"Communication-Efficient Learning of Deep Networks from Decentralized Data"*, AISTATS 2017):

$$\min_\theta \; F(\theta) = \sum_{k=1}^{K} p_k \, L_k(\theta)$$

In plain English: *find one model that is good on everybody's data, where each client's loss counts in proportion to how much data it has*.

**One round of FedAvg:**

1. **Broadcast.** The server sends the current global model `θ^t` to the participating clients.
2. **Local training.** Each client starts from `θ^t` and runs `τ` local steps (or epochs) of gradient descent on its own data. The result is `θ_k^{t+1}`.
3. **Upload.** Each client sends `θ_k^{t+1}` (or the change `Δ_k = θ_k^{t+1} − θ^t`) to the server.
4. **Aggregate.** $\theta^{t+1} = \sum_k p_k\, \theta_k^{t+1}$. In plain English: the new global model is the weighted average of the client models.

**Non-IID data.** "IID" means independent and identically distributed: every client's data looks like a random sample of the same pool. In real FL it doesn't.

- flask code looks different from numpy code.
- In FedIT's experiment, one client may hold only "brainstorming" instructions.

With non-IID data, each client's local steps pull the model toward *its own* optimum (**client drift**). The average of these drifted models can be worse than any of them. More local steps means more drift. FedProx (which CLASP uses, μ = 0.01) adds a penalty `μ/2·‖θ − θ^t‖²` to the local loss. The penalty keeps each client close to the round's starting point.

## 1.5 Global, cluster and personal models

| Kind | How many | Trained on | Good when |
|---|---|---|---|
| **Global** model | 1 | everyone (weighted) | clients are similar |
| **Cluster** model | one per cluster `j = 1..J` | clients in cluster j | clients fall into a few groups, such as "web" vs "scientific" in CLASP |
| **Personal** model | one per client | that client's own data, sometimes with shared parts | each client is unique; risk of overfitting small data |

The five papers sit at different points on this table:

- **FedIT, FLoRA:** global.
- **FFA-LoRA:** global (with a fixed shared A).
- **FedSA-LoRA:** partly personal (A global, B personal).
- **IFCA:** cluster.
- **CLASP:** cluster models. Clusters start from project labels and can be re-clustered dynamically.

---

# PART 2: The papers, one at a time

**Shared notation for Part 2** (each paper uses its own letters; I translate them into these):

- `W₀`: frozen base weight. `B_k, A_k`: client k's LoRA factors after local training.
- `p_k`: client weights. `ΔW_k = B_k A_k`: client k's update. (The scale `s` is the same for every client, so I leave it out of the aggregation algebra.)
- **The ideal (exact) aggregate**, which we will keep comparing against:

$$\Delta W^\star = \sum_k p_k\, B_k A_k$$

In plain English: *what plain FedAvg would produce if the clients had sent full ΔW matrices*.

---

## 2.1 FedIT: *Towards Building the Federated GPT: Federated Instruction Tuning*

### 1. Problem

Instruction tuning (teaching an LLM to follow instructions) needs lots of diverse, high-quality instruction data. That data is expensive, and often private or proprietary; the paper's example is pharmaceutical instructions (§1). Can many users jointly instruction-tune an LLM *without pooling their instructions*?

### 2. Why existing approaches struggle

- Centralized tuning needs everyone to upload their data.
- Training on only your own data is limited and narrow (the paper's "Local" baselines).
- Full fine-tuning in FL is too heavy for clients with limited compute and bandwidth.

### 3. Main idea

Combine **FedAvg** with **LoRA**. Each client tunes only a small LoRA adapter on its private instructions, and the server averages the adapters. The paper calls itself *"the first exploration of FL-based instruction tuning for LLMs"* (Abstract) **[verified]**. It also releases a framework called **Shepherd** (github.com/JayZhang42/FederatedGPT-Shepherd) **[verified]**.

### 4. Client side

| | |
|---|---|
| Trains | LoRA factors `A_k, B_k` on **all linear layers, rank 8** (§4.1) **[verified]** |
| Freezes | the whole base LLM (LLaMA-7B): "The model remains frozen during training" (§4.1) **[verified]** |
| Keeps locally | its instruction data |
| Uploads | both `A_k` and `B_k` (§3.3: clients "only need to transmit the B and A matrices") **[verified]** |

### 5. Server side

- **Receives:** `A_k, B_k` from the sampled clients.
- **Computes:** FedAvg on each factor *separately*.
- **Redistributes:** the averaged `Ā, B̄`.

The paper says only "FedAvg" (§3.3, §3.4). Its Algorithm 1 writes `Aggregate(Δw_n)` with no weight formula, and the paper has **no numbered equations** **[verified]**. The usual FedAvg weights are `p_k = n_k/n`.

### 6. Full process across rounds

1. **Initialization.** The server holds the LLaMA-7B base and a LoRA adapter with `A` random Gaussian and `B = 0` (§4.1 **[verified]**).
2. **Each round:**
   - The server randomly selects 5 of 100 clients (5 %).
   - Each client does 1 local epoch (Adam, batch size 32, learning rate 1.5e-4, max input length 512).
   - Each client uploads `A_k, B_k`.
   - The server averages them and sends `Ā, B̄` back. Clients continue from those.
3. **Stop** after **20 rounds** (§4.1 **[verified]**).

### 7. Math

$$\bar A = \sum_k p_k A_k, \qquad \bar B = \sum_k p_k B_k, \qquad W_{\text{new}} = W_0 + s\,\bar B\,\bar A$$

In plain English: *average the A's, average the B's, multiply the two averages*.

**The catch** (pointed out later by FFA-LoRA §3 and FLoRA §2):

$$\bar B\,\bar A = \Big(\sum_k p_k B_k\Big)\Big(\sum_j p_j A_j\Big) = \sum_k p_k^2\, B_k A_k \;+\; \sum_{k\neq j} p_k p_j\, B_k A_j \;\neq\; \sum_k p_k B_k A_k$$

Two things go wrong:

- **(a)** Each client's own term gets weight `p_k²` instead of `p_k`.
- **(b)** **Cross terms** `B_k A_j` appear. These mix client k's "write" matrix with client j's "read" matrix, a pairing that no client ever trained.

So **mean(B) × mean(A) ≠ mean(B A)** in general. Equality holds only in special cases: all A's equal, all B's equal, or a single client.

### 8. Pseudocode

```text
server: A ← Gaussian, B ← 0   (base W0 frozen everywhere)
for round t = 1..T:
    S ← random sample of clients
    for k in S (in parallel):
        A_k, B_k ← (A, B)
        train A_k, B_k on D_k for one epoch, W0 frozen
        send A_k, B_k
    A ← Σ p_k A_k ;  B ← Σ p_k B_k          # factor-wise FedAvg
    broadcast A, B
```

### 9. Worked example (teaching example, invented)

Two clients with `n₁ = 100` and `n₂ = 300`, so `p₁ = 0.25` and `p₂ = 0.75`. Rank 1, 2×2 matrices:

```
B₁ = [1]  A₁ = [1 0]   →  B₁A₁ = [1 0]
     [0]                          [0 0]
B₂ = [0]  A₂ = [0 1]   →  B₂A₂ = [0 0]
     [1]                          [0 1]
```

**Exact** aggregate: `ΔW* = 0.25·B₁A₁ + 0.75·B₂A₂`

```
ΔW* = [0.25  0   ]
      [0     0.75]
```

**FedIT**: `B̄ = 0.25·B₁ + 0.75·B₂ = [0.25; 0.75]` and `Ā = 0.25·A₁ + 0.75·A₂ = [0.25, 0.75]`, so

```
B̄Ā = [0.25·0.25  0.25·0.75] = [0.0625  0.1875]
     [0.75·0.25  0.75·0.75]   [0.1875  0.5625]
```

Check it against the expansion:

- Diagonal: `p₁² = 0.0625` and `p₂² = 0.5625`. These should have been 0.25 and 0.75.
- Off-diagonal `0.1875 = p₁p₂`. These come from the cross terms `B₁A₂` and `B₂A₁`, which no client trained.

The relative error is `‖B̄Ā − ΔW*‖_F / ‖ΔW*‖_F`:

- difference `= [[−0.1875, 0.1875], [0.1875, −0.1875]]`
- norm `= sqrt(4 × 0.1875²) = 0.375`
- `‖ΔW*‖_F = sqrt(0.0625 + 0.5625) = 0.7906`
- error `= 0.375 / 0.7906 ≈ 47 %`

### 10. Findings, limitations, assumptions

**Setup [verified]:**

- LLaMA-7B, Databricks-dolly-15k.
- 100 clients with non-IID instruction categories. The paper's Figure 2 shows imbalanced category mixes per shard.
- GPT-4 judges the answers pairwise on 20 unseen Vicuna questions. Each pair is rated 3 times.

**Table 3 [verified]** reports (baseline score, FedIT-model "Shepherd-7B" score, ratio):

| Baseline | Baseline score | Shepherd-7B score | Ratio |
|---|---|---|---|
| Centralized model (all data) | 142.2 | 130.7 | **0.919** |
| LLaMA (no tuning) | 114.0 | 131.7 | 1.155 |
| Local-1 | 120.0 | 131.0 | 1.092 |
| Local-2 | 116.1 | 129.0 | 1.111 |
| Local-3 | 121.3 | 131.8 | 1.087 |

So FedIT beats every single-client model and the untuned base, but stays below centralized training.

**Table 2 [verified]:** 17.9 M adapter parameters (0.26 %), 23 GB GPU memory on one Titan RTX.

**Limitations:**

- The authors attribute the gap to centralized training to clients' "substantially different distributions" (§4.2) **[verified]**.
- §5 lists privacy attacks, malicious clients, and personalization as open problems.
- Evaluation is small: 20 questions, judged by GPT-4.
- My observation, not the paper's claim: factor-wise averaging is mathematically inexact, as §7 above shows. Later papers attack exactly this.

---

## 2.2 FFA-LoRA: *Improving LoRA in Privacy-preserving Federated Learning*

### 1. Problem

Make LoRA work reliably in FL **with differential privacy (DP)**. DP-SGD clips each gradient and adds Gaussian noise so that no single training example can be identified.

### 2. Why vanilla LoRA struggles (§3 names three "discordances")

1. **Heterogeneity + many local steps → inexact aggregation.** Eq. (3) **[verified]**, for 2 equal-weight clients:

   $$W_0 + \tfrac12(B_1+B_2)\cdot\tfrac12(A_1+A_2) \;\neq\; W_0 + \tfrac12(B_1A_1 + B_2A_2)$$

   The paper says the gap grows when there are many local steps and when clients' data differ.

2. **DP noise gets amplified.** If both factors receive noise `ξ_B, ξ_A`:

   $$(B+\xi_B)(A+\xi_A) = BA + \xi_B A + B\,\xi_A + \xi_B\,\xi_A$$

   The last term is noise × noise. It is not Gaussian, and it adds extra error **[verified]**. In their SST-2 example, LoRA ends up with "approximately 3 times more noise" than full fine-tuning **[verified]**.

3. **Sensitivity to the scaling α.** A larger α helps accuracy but raises variance (§3, prose only) **[verified]**.

### 3. Main idea

**Freeze A.** Keep the random initial `A₀` fixed for the whole training, on **every** client, and train and send only `B`.

### 4. Client side

| | |
|---|---|
| Trains | `B_k` only (zero-initialized) |
| Freezes | `W₀` **and** `A₀` (random Gaussian, identical on every client) |
| Keeps locally | data |
| Uploads | `B_k` only, **half** the parameters of LoRA (Intro, Table 3) **[verified]** |

### 5. Server side

- **Receives:** the `B_k`.
- **Computes:** `B̄ = Σ p_k B_k`.
- **Redistributes:** `B̄`. `A₀` is never sent again, because everybody already has it.

### 6. Full process

1. **Init.** The server draws `A₀` (Gaussian) once and sets `B = 0`. Every client must end up with the *same* `A₀`, for example sent once at the start or generated from a shared random seed.
2. **Each round:**
   - Clients start from `B̄`.
   - They run local steps (DP-SGD in the private setting) on `B` only.
   - They upload `B_k`.
   - The server averages them.
3. **Stop** after T rounds. The experiments use 1000 rounds with 10 local steps each **[verified]**.

### 7. Math: why a shared A makes averaging exact

Eq. (4) **[verified]**, in general form:

$$\sum_k p_k\, B_k A_0 \;=\; \Big(\sum_k p_k B_k\Big) A_0 \;=\; \bar B\, A_0$$

In plain English: *A₀ is common to every term, so it factors out (the distributive law from §1.2). Averaging B alone then gives exactly the average update.* There are no cross terms, because every client's B was trained against the same A.

**Why the shared A is essential.** If the clients had *different* A's (A₁ ≠ A₂), then `B̄ A₁` mixes B₂ with A₁, the cross-term problem again. The identity only works because A is identical. That is why FFA is a **training** change, not just a server change. You cannot apply FFA's server step to adapters that were trained with A unfrozen. CLASP's `aggregate_ffa` refuses exactly that case (Part 4).

**DP bonus.** Noise now enters only through B: `(B + ξ_B)A₀ = BA₀ + ξ_B A₀`. That is linear in the noise, and there is no noise × noise term.

**α and learning rate.** Theorem 1 / Eq. (5) **[verified]** shows that FFA-LoRA corresponds to the limit α → ∞ of vanilla LoRA, provided the learning rate is rescaled. So FFA-LoRA has one fewer hyper-parameter to tune. (The extraction noted an apparent inconsistency in the appendix proof's learning-rate scaling. Treat the exact constants carefully.)

### 8. Pseudocode

```text
server: A0 ← Gaussian (seeded, shared with all clients), B ← 0
for t = 1..T:
    for k in S:
        B_k ← B
        repeat τ steps:  B_k ← B_k − η·(clipped grad wrt B_k + DP noise)   # A0 never changes
        send B_k
    B ← Σ p_k B_k
final adapter: (B, A0)
```

### 9. Worked example (teaching example, invented)

Shared `A₀ = [1 1]` (1×2). Equal weights 0.5 and 0.5. After local training:

```
B₁ = [1]  → B₁A₀ = [1 1]       B₂ = [0]  → B₂A₀ = [0 0]
     [0]           [0 0]            [2]           [2 2]
```

- Exact: `ΔW* = 0.5·[[1,1],[0,0]] + 0.5·[[0,0],[2,2]] = [[0.5, 0.5],[1, 1]]`
- FFA: `B̄ = [0.5; 1]`, so `B̄A₀ = [[0.5, 0.5],[1, 1]]`. **Identical. Error 0 %.**

The price shows in the result: every row of the update is a multiple of `[1 1]`. The update can only ever "read" the input direction(s) chosen by the random A₀. That restricts what can be learned. In return, aggregation is exact.

### 10. Findings, limitations, assumptions

**Setup [verified]:**

- RoBERTa-Large on GLUE (MNLI, SST-2, QQP, QNLI).
- 3 clients with fixed, skewed label splits such as [0.1, 0.9] / [0.9, 0.1] / [0.5, 0.5] (not Dirichlet).
- Rank 8, α = 8, 1000 rounds × 10 local steps, batch size 200.
- DP with δ = 1e-5 and ε ∈ {6, 3, 1}.
- 20 runs per setting.
- Also LLaMA-7B on GSM-8K.

**Table 1 [verified]** (accuracy %, mean ± std), a few entries:

| Setting | Method | MNLI-m | SST-2 | QNLI |
|---|---|---|---|---|
| non-private | LoRA | 82.03 ± 10.7 | 94.32 ± 2.1 | 88.95 ± 6.7 |
| non-private | FFA-LoRA | 85.05 ± 1.1 | 94.32 ± 1.7 | 90.35 ± 1.9 |
| ε = 6 | LoRA | 39.46 ± 14.3 | 93.70 ± 0.5 | 84.99 ± 1.1 |
| ε = 6 | FFA-LoRA | 78.81 ± 0.8 | 93.73 ± 0.3 | 87.27 ± 1.0 |
| ε = 1 | LoRA | 33.80 ± 1.6 | 92.14 ± 0.6 | 78.93 ± 6.8 |
| ε = 1 | FFA-LoRA | 75.05 ± 1.3 | 92.46 ± 0.5 | 81.53 ± 1.4 |

Read it as follows:

- Under DP, vanilla LoRA collapses on MNLI (about 34–39 %, close to chance for 3 classes), while FFA-LoRA holds about 75–79 %.
- The standard deviations are also much smaller with FFA-LoRA, which is the "more stable" claim.
- On GSM-8K: FFA-LoRA 17.12 % vs LoRA 15.68 % (§5.3) **[verified]**.

**Limitations and assumptions:**

- A is random and never learned, so expressiveness is limited. At very low rank FFA can lose: Table 4, non-private, r = 2: 88.56 vs LoRA's 91.76 **[verified]**.
- Only 3 clients (cross-silo).
- Every client must share the exact same A₀.
- The smoothness guarantee in the analysis relies on A being fixed and bounded (App. A.1).

---

## 2.3 FLoRA: *Federated Fine-Tuning LLMs with Heterogeneous Low-Rank Adaptations*

### 1. Problem

Two problems:

- **(a)** FedIT's factor averaging adds "mathematically inaccurate aggregation noise" (Abstract) **[verified]**.
- **(b)** Clients with different hardware want **different LoRA ranks** (heterogeneous LoRA). Factor averaging can't even add a rank-4 B to a rank-64 B, because the shapes don't match.

### 2. Why existing approaches struggle

- **FedIT (Eq. 3)** averages factors. Eq. (6) **[verified]** writes out the 2-client product `p₀²B₀A₀ + p₁²B₁A₁ + p₀p₁(B₀A₁ + B₁A₀)` and underlines the cross term as **noise**.
- **Zero-padding** (pad every client up to the largest rank, then average) handles different ranks but still averages factors. In their Table 1 it can fail badly (below).

### 3. Main idea

**Don't average the factors. Stack them.** Put all the B's side by side and all the A's on top of each other. Then the product of the stacked matrices is *exactly* the weighted sum of the client products, with no cross terms.

### 4. Client side

| | |
|---|---|
| Trains | its own LoRA `A_k ∈ ℝ^{r_k×n}`, `B_k ∈ ℝ^{m×r_k}` (rank `r_k` may differ per client) |
| Freezes | base weights |
| Keeps locally | data |
| Uploads | `A_k, B_k` |

### 5. Server side

**Receives** all `A_k, B_k`. **Computes** the stacking, Eq. (11) **[verified]**:

$$A = p_1A_1 \oplus p_2A_2 \oplus \dots \oplus p_KA_K \;\;(\text{stack vertically}),\qquad B = B_1 \oplus B_2 \oplus \dots \oplus B_K \;\;(\text{side by side})$$

The weights are `p_k = len(D_k) / Σ len(D_k)`, Eq. (12) **[verified]**. The paper says `p_k` should multiply **only one** of A_k or B_k "to avoid squaring the factor"; Eq. (11) puts it on A. **Redistributes** the stacked `A, B` to all clients.

### 6. Full process across rounds (§3.2 [verified], with one caveat)

1. **Init.**
   - The server sends the pretrained `W` to all K clients.
   - Each client picks its own rank "based on the complexity of local data and available local resources".
2. **Local fine-tuning.** Each client trains its LoRA, then sends it.
3. **Stacking.** The server applies Eq. (11).
4. **Update local models.**
   - The server sends the stacked `A, B` back.
   - Clients "update the local models using BA". In other words, they merge `W ← W + s·BA` into their copy of the weights.
5. **Next round.** Clients **initialize fresh local LoRA modules each round** (§3.2 and the Figure 3 caption: "initialized and optimized each round") and repeat.

*Caveat:* the text I read does not say exactly what values the fresh modules start from. Presumably LoRA's usual Gaussian A and zero B, but that is not stated.

### 7. Math: why stacking is exact

Eq. (10) **[verified]** is the block-multiplication identity:

$$\underbrace{[\,B_1 \;|\; B_2\,]}_{m\times(r_1+r_2)}\;\underbrace{\begin{bmatrix}A_1\\A_2\end{bmatrix}}_{(r_1+r_2)\times n} = B_1A_1 + B_2A_2$$

In plain English: *multiplying "side-by-side" by "on top of each other" pairs each B only with its own A*. Column block k of B only ever meets row block k of A, so no cross terms can appear. With the weights on A:

$$BA = \sum_k B_k (p_k A_k) = \sum_k p_k B_k A_k = \Delta W^\star \quad\text{(exact)}$$

**Factor width.** The stacked factors have width `Σ_k r_k`.

- In the homogeneous case (same rank r everywhere) that is `K·r`. Three rank-16 clients give width **48**.
- The download therefore grows with the number of clients.
- The paper acknowledges this "potentially lead[s] to larger communication overhead in each round", but argues that the overhead is negligible next to the full model (§3.2) **[verified]**.

**Why this width must be reported.** If you say "FLoRA has 0 % error at rank 16", that is misleading. FLoRA's *output* is a width-48 adapter, so it is compared against rank-16 methods while using 3× the factor size. A fair table states the output width, as the CLASP harness does ("FLoRA 0.0 % (rank 48)").

**Width vs actual rank.** The width is `Σ r_k`, but the *actual* rank of `BA` can be smaller.

- Teaching example, invented: two clients with identical updates `B₁ = B₂ = [1; 0]`, `A₁ = A₂ = [1 0]`.
- Stacked: `B = [[1, 1], [0, 0]]` (width 2) and `A = [[0.5, 0], [0.5, 0]]`.
- `BA = [[1, 0], [0, 0]]`, which is rank 1.
- Width 2 is the *cost*; rank 1 is the *information*. The actual rank can be checked by counting non-zero singular values.

**Scaling.** Stacking K adapters at the same α/r changes `r` to `K·r`. So you must either scale α by K or fold the scale into the factors, or the effective update shrinks. (This is a practical implementation point, not something the paper states.)

### 8. Pseudocode

```text
server: send W to all clients
for t = 1..T:
    for k in S:
        init fresh LoRA (A_k Gaussian, B_k = 0) with client rank r_k
        train A_k, B_k on D_k (W frozen)
        send A_k, B_k
    A ← vstack(p_k · A_k for k)    # (Σ r_k) × n
    B ← hstack(B_k for k)          # m × (Σ r_k)
    broadcast A, B
    each client: W ← W + s·B·A      # merge, then next round starts fresh LoRA
```

### 9. Worked example (teaching example, invented)

Same clients as the FedIT example (p₁ = 0.25, p₂ = 0.75):

```
A = [0.25·A₁] = [0.25  0   ]      B = [B₁ | B₂] = [1 0]
    [0.75·A₂]   [0     0.75]                       [0 1]

BA = [0.25  0   ]  =  ΔW*   → error 0 %, but width 2 (= K·r = 2·1)
     [0     0.75]
```

FedIT had 47 % error on the same input; FLoRA has 0 % at twice the factor width.

### 10. Findings, limitations, assumptions

**Setup [verified]:**

- TinyLlama 1.1B, Llama-7B, Llama2-7B. LoRA on self-attention only.
- 10 clients, non-IID as in FedIT.
- Homogeneous rank 16, or heterogeneous ranks [64, 32, 16, 16, 8, 8, 4, 4, 4, 4] (sum 160).
- QA benchmark: MMLU, training on Dolly, Alpaca, Wizard. Chat benchmark: MT-bench, training on Wizard, ShareGPT.

**Table 1 [verified]** (a few entries):

| Model | Method | Ranks | MMLU (Dolly) | MT-bench (Wizard) |
|---|---|---|---|---|
| TinyLlama | FedIT | homog. | 16.35 | 2.92 |
| TinyLlama | FLoRA | homog. | 30.80 | 3.13 |
| TinyLlama | Zero-padding | heterog. | 15.76 | 1.56 |
| TinyLlama | FLoRA | heterog. | 18.45 | 3.14 |
| Llama-7B | FedIT | homog. | 29.67 | 3.07 |
| Llama-7B | FLoRA | homog. | 30.99 | 4.21 |
| Llama-7B | Zero-padding | heterog. | 26.46 (Alpaca: **7.97**) | 3.51 |

FLoRA beats FedIT on MT-bench "by at least 0.2" for TinyLlama and Llama (text) **[verified]**.

**Limitations:**

- The download per round grows with `Σ r_k` (§3.2) **[verified]**.
- Only Llama-family models were tested: §4.1 says "We employ three Llama-based models" (TinyLlama 1.1B, Llama 7B, Llama2 7B) **[verified, §4.1]**. The Appendix C limitation wording was not read verbatim.
- The stacked width grows without bound unless the stacked adapter is merged into W each round, which is why the method merges and re-initializes.
- Exactness is per round. It says nothing about whether the merged model is *good*.

---

## 2.4 FedSA-LoRA: *Selective Aggregation for Low-Rank Adaptation in Federated Learning*

### 1. Problem

With non-IID clients, one global LoRA fits nobody perfectly. Can we tell which LoRA parts carry **shared, general** knowledge and which carry **client-specific** knowledge, and only share the general part?

### 2. Why existing approaches struggle

- FedIT averages everything, so it is both inexact (Eq. 1 in this paper) and one-size-fits-all.
- FFA-LoRA freezes A, so A never learns anything.
- Personalized methods such as FedDPA add a second LoRA module per client, which costs more parameters.

### 3. Main idea

They observe an **asymmetry**:

- After federated training, the clients' **A** matrices are very similar to each other.
- The **B** matrices differ, and they differ more as data gets more non-IID. Figure 2 shows this: cosine similarity across 3 clients on RTE, at IID, Dir(1) and Dir(0.5) **[verified]**.

So the method **shares A (averages it) and keeps B personal**.

**Theory.** Lemma 1 (§3) **[verified]** looks at a simplified least-squares setting:

- With A fixed to Q, the optimal B is `B* = ΔW E[xxᵀ] Qᵀ (Q E[xxᵀ] Qᵀ)⁻¹` (Eq. 4). It **depends on the data distribution**, through `E[xxᵀ]`.
- With B fixed to an invertible U, the optimal A is `A* = U⁻¹ ΔW` (Eq. 5). It **does not depend on the data**.

Remark 1: "A learns general knowledge, B client-specific knowledge". In plain English: *in this simplified model, the best A is the same for everyone, while the best B is tailored to each client's inputs*.

### 4. Client side

| | |
|---|---|
| Trains | **both** `A_k` and `B_k` (W₀ frozen) |
| Freezes | `W₀` |
| Keeps locally | `B_k`, which is **never sent**, and the data |
| Uploads | `A_k` only |

### 5. Server side

- **Receives:** the `A_k`.
- **Computes:** `Ā = (1/m) Σ_k A_k`, a plain average over the m clients as written in §4.1 **[verified]**. A data-size weighted version would be the usual variant.
- **Redistributes:** `Ā`.

Each client's model after aggregation is `W₀ + s·B_k Ā` (Eq. 2) **[verified]**. That is a **personal** model.

### 6. Full process

1. **Init.** `A` is random Gaussian (the same global A everywhere), and each client's `B_k = 0` (§4.1) **[verified]**.
2. **Each round:**
   - The client sets `A ← Ā` and keeps its own `B_k`.
   - It trains both for some local steps.
   - It uploads `A_k`. The server averages and sends back `Ā`.
3. **At the end** there is **no single global model**: client k's model is `(B_k, Ā)`. It is evaluated on that client's data.

*My observation, not stated in the paper:* each round, client k's B_k was trained to work with its own A_k, but then A_k is swapped for Ā. So there is a small mismatch at the start of each round, which local training then repairs.

**Extensions.**

- **FedSA-rsLoRA:** the same split, but with rsLoRA's scaling.
- **FedSA-VeRA:** in VeRA the A and B matrices are frozen random, and small scaling vectors are trained. Only the vector paired with A ("A_d") is shared; "B_b" stays local (§4.1) **[verified]**.

### 7. Math

Objective (personalized FL): each client wants its own loss to be low, and the A part is tied across clients:

$$\min_{A,\;\{B_k\}} \;\sum_k p_k\, L_k\big(W_0 + s\,B_k A\big)$$

Aggregation:

$$\bar A^{t+1} = \frac1m \sum_k A_k^{t+1}, \qquad B_k^{t+1} \text{ stays on client } k$$

The paper's Eq. (1) is the FedIT inexactness, `(1/m)ΣB_i · (1/m)ΣA_i ≠ (1/m)Σ B_iA_i`. FedSA *sidesteps* it: it never claims to average `B_kA_k`, because the B's are deliberately not averaged.

**Convergence.** Under Assumptions 1–3 (smoothness, bounded gradients, bounded factor norms), Theorem 1 gives a non-convex convergence bound. §4.2: "an O(1/√T) convergence rate towards the stationary solution under smooth and non-convex conditions"; Eq. (6) bounds the average squared gradient norm by (2/(c_A+c_B))·√(DM/T) **[verified, §4.2 / Eq. 6]**.

### 8. Pseudocode

```text
server: A ← Gaussian; each client: B_k ← 0
for t = 1..T:
    for k in S:
        A_k ← A                         # B_k is the client's own, from last round
        train A_k, B_k on D_k for τ steps
        send A_k                        # B_k never leaves
    A ← mean_k A_k
    broadcast A
client k's model: W0 + s·B_k·A
```

### 9. Worked example (teaching example, invented)

Equal weights. After local training: `A₁ = [1 0]`, `A₂ = [0 1]`, `B₁ = [1; 0]`, `B₂ = [0; 1]`.

- Server: `Ā = [0.5 0.5]`.
- Client 1's model update: `B₁Ā = [1;0]·[0.5 0.5] = [[0.5, 0.5],[0, 0]]`.
- Client 2's model update: `B₂Ā = [[0, 0],[0.5, 0.5]]`.

The two clients now have **different** models. Asking "what is the aggregation error vs ΔW*?" is the wrong question for FedSA, because there is no single aggregate to compare against. The right comparison is each client's accuracy on its own test data.

### 10. Findings, limitations, assumptions

**Setup:**

- RoBERTa-large on GLUE: 3 clients, Dirichlet α = 0.5. Rank 8, LoRA on W_q and W_v, 1000 rounds × 10 local steps; scaling α = 16, batch 128, SGD **[verified, §5.1]**.
- LLaMA3-8B on GSM8K and CodeSearchNet (a *code* task, relevant for us) **[verified, §5.3]**.

**Results [verified, Table 1, Table 2, §5.3]:**

- Table 1 averages: LoRA 89.33, FFA-LoRA 89.39, FedDPA-LoRA 89.47, **FedSA-LoRA 90.43**.
- CodeSearchNet: LoRA 58.34, FFA-LoRA 58.57, FedSA-LoRA 59.66 (§5.3 text, single run).
- Table 2: FedSA communicates 0.39 M parameters per round vs LoRA's 0.78 M (half), and reaches the RTE target (80.94%, i.e. 95% of LoRA's accuracy) in 91 rounds vs 167; FFA-LoRA needs 229.

The gains on GLUE are about 1 point. Only Table 1 reports mean ± std (3 runs); §5 says all other results are single runs, so the CodeSearchNet and Table 2 numbers have no error bars.

**Limitations and assumptions:**

- The lemma is for a linear least-squares toy model, not a transformer.
- The result is personal models. You can't promote one "global" adapter.
- A client that joins late has no trained B.
- The evaluation protocol (per-client vs shared test set) is not stated in the main text (§5.1–5.3 read in full); treat it as unspecified.

---

## 2.5 IFCA: *An Efficient Framework for Clustered Federated Learning*

### 1. Problem

Clients come from **k different distributions** (for example, MNIST images rotated 0°, 90°, 180° or 270°), but nobody tells the server which client belongs to which group. One global model is a bad compromise, while training only on your own data uses too little of it. **Learn k cluster models and the cluster memberships at the same time.**

### 2. Why existing approaches struggle

- A single global model averages incompatible groups.
- **One-shot clustering** (§4.1) **[verified]**: each client trains alone, the server runs k-means on the local solutions once, then runs FL inside each cluster. It clusters *once*, from noisy local models, and can never fix a wrong assignment.
- Hierarchical or pairwise clustering methods are expensive.

### 3. Main idea

**Alternate two steps, like k-means.**

- **(a) Assign.** Each client tries all k current cluster models on its own data and picks the one with the **lowest loss**.
- **(b) Update.** Each cluster model is improved using only the clients that picked it.

Repeat every round. Wrong assignments get fixed as the models improve.

### 4. Client side (Algorithm 2, §4.2) [verified]

| | |
|---|---|
| Receives | all k models `θ_1..θ_k` |
| Computes | the loss `F_i(θ_j)` of each model on its local data; picks `ĵ = argmin_j F_i(θ_j)` |
| Trains | only model `θ_ĵ`: one gradient (option I) or τ local steps (option II) |
| Uploads | the one-hot choice `s_i` (with `s_{i,j} = 1` if `j = ĵ`, else 0) plus a gradient `g_i` or a model `θ̃_i` |
| Keeps locally | data |

### 5. Server side

- **Receives:** the choices and updates.
- **Computes:** each cluster's update from its own members only.
- **Redistributes:** all k models again.

### 6. Full process

1. **Init.**
   - The k models start from random initial values `θ_j^(0)`.
   - The theory needs these to be reasonably close to the true cluster optima (Assumption 1 **[verified]**).
   - In practice, the paper uses random initialization with a few restarts.
2. **Each round t:**
   - The server broadcasts `{θ_j^(t)}`.
   - A random subset `M_t` of clients participates.
   - Each client estimates its cluster and computes its update.
   - The server updates each θ_j from its members.
3. **After T rounds:** return the k models. Each client uses the model with the lowest loss on its data.

### 7. Math

**Setup (§3) [verified].**

- There are `m` worker machines split into k hidden clusters `S_1*..S_k*`.
- Cluster j's data come from distribution `D_j`. The population loss is `F^j(θ) = E_{z~D_j}[f(θ; z)]`.
- **Goal:** find `θ_j* = argmin_θ F^j(θ)` for every j.
- Machine i's empirical loss is `F_i(θ) = (1/n) Σ_{z∈Z_i} f(θ; z)`.

**Cluster estimate:**

$$\hat j_i = \arg\min_{j\in[k]} F_i\big(\theta_j^{(t)}\big)$$

In plain English: *"which of the k models fits my data best?"*

**Option I, gradient averaging:**

$$\theta_j^{(t+1)} = \theta_j^{(t)} - \frac{\gamma}{m}\sum_{i\in M_t} s_{i,j}\, \nabla F_i\big(\theta_j^{(t)}\big)$$

Each model takes a gradient step using only the gradients of the clients that chose it. Note the division is by `m`, the number of machines, not by the cluster size.

**Option II, model averaging:**

$$\theta_j^{(t+1)} = \frac{\sum_{i\in M_t} s_{i,j}\,\tilde\theta_i}{\sum_{i\in M_t} s_{i,j}}$$

Each model becomes the plain average of the locally trained models of its members.

**Weight sharing (§4.3) [verified].**

- All clusters share the lower layers. Only the last layer(s) are cluster-specific and get IFCA treatment.
- The server sends one shared body plus k heads, which saves communication.
- The paper also suggests a second saving: once memberships are stable, send each client only its own cluster's model.

**Theory (§5) [verified for the conditions; Theorem 2 uses step size γ = 1/L; other constants not transcribed].**

- For a linear model with squared loss (Theorem 1), and for strongly convex smooth losses (Theorem 2), IFCA converges **exponentially fast** to near the true θ_j*.
- This needs good initialization and enough separation Δ between the clusters.
- The analysis uses gradient averaging with full participation and fresh data each step.

### 8. Pseudocode (Option II)

```text
init θ_1..θ_k randomly (several restarts in practice)
for t = 1..T:
    broadcast θ_1..θ_k
    for client i in M_t:
        ĵ ← argmin_j  loss(θ_j on D_i)
        θ̃_i ← τ local steps from θ_ĵ on D_i
        send (ĵ, θ̃_i)
    for j = 1..k:
        members ← {i : ĵ_i = j}
        if members nonempty: θ_j ← mean(θ̃_i for i in members)
```

### 9. Worked example (teaching example, invented)

**Setup.**

- A scalar model θ with loss `f = (θ − y)²`.
- k = 2 clusters. Current models: `θ₁ = 0` and `θ₂ = 10`.
- Four clients:

| Client | Data y | Loss at θ₁ = 0 | Loss at θ₂ = 10 | Picks |
|---|---|---|---|---|
| a | {1, 3} | (1 + 9)/2 = **5** | (81 + 49)/2 = 65 | 1 |
| b | {7, 9} | (49 + 81)/2 = 65 | (9 + 1)/2 = **5** | 2 |
| c | {0, 2} | (0 + 4)/2 = **2** | (100 + 64)/2 = 82 | 1 |
| d | {11, 13} | (121 + 169)/2 = 145 | (1 + 9)/2 = **5** | 2 |

**Option II.** Suppose local training goes all the way to each client's own optimum, its data mean: a → 2, b → 8, c → 1, d → 12.

- `θ₁ = (2 + 1)/2 = 1.5`
- `θ₂ = (8 + 12)/2 = 10`

**Option I** with γ = 0.5 and m = 4. The gradient of `(θ − y)²` averaged over a client's data is `2(θ − ȳ)`.

- At θ₁ = 0: client a's gradient is 2(0 − 2) = −4, and client c's is 2(0 − 1) = −2.
- So `θ₁ = 0 − (0.5/4)(−4 − 2) = 0.75`. The model moves toward its members' data.

### 10. Findings, limitations, assumptions

**Synthetic experiments (§6.1):** success-probability plots for linear models (Figure 3): success improves with larger separation R and with more data (m·n), over 40 trials **[verified, §6.1 / Fig. 3]**.

**Table 1 [verified]** (test accuracy % ± std, IFCA / global model / local model):

- Rotated MNIST (k = 4), (m, n) = (4800, 50): 94.20 / 86.74 / 63.32 (also 2400,100: 95.05 / 88.65 / 73.66; 1200,200: 95.25 / 89.73 / 80.05).
- Rotated CIFAR (k = 2), (m, n) = (200, 500): 81.51 / 77.87 / 33.97. (CIFAR is the last column of Table 1, confirmed.)

**Table 2 [verified]:** FEMNIST (mean ± std over 5 runs): IFCA (k = 2) 87.99, IFCA (k = 3) 87.89, one-shot (k = 2) 87.41, global 84.45, local 75.85.

Overall, the paper reports IFCA beating baselines by 5–8 % on its MNIST and CIFAR benchmarks (abstract) **[verified]**.

**Limitations and assumptions:**

- The number of clusters k must be chosen in advance.
- Each round downloads k models (k× communication, reduced by weight sharing), and each client evaluates k models.
- The theory needs good initialization, cluster separation, and convex losses.
- Neural networks are outside the theory and are supported only by the experiments.
- Hard assignment: a client belongs to exactly one cluster.

---

# PART 3: Diagrams

## Diagram 1: one federated LoRA round (FedIT-style)

```mermaid
flowchart LR
    S0["Server<br/>W0 frozen<br/>global A, B"] -->|"1. broadcast A, B"| C1
    S0 -->|"1. broadcast A, B"| C2
    S0 -->|"1. broadcast A, B"| C3
    subgraph Clients["Clients: data never leaves"]
      C1["Client 1<br/>2. train A1, B1 on D1<br/>W0 frozen"]
      C2["Client 2<br/>2. train A2, B2 on D2"]
      C3["Client 3<br/>2. train A3, B3 on D3"]
    end
    C1 -->|"3. upload A1, B1"| AGG
    C2 -->|"3. upload A2, B2"| AGG
    C3 -->|"3. upload A3, B3"| AGG
    AGG["Server: 4. aggregate<br/>weights p_k = n_k / n<br/>(rule differs per method)"] -->|"next round"| S0
```

*What it shows:* the four steps of every round in Part 2. The papers differ only in **what is uploaded** in step 3 and **what rule** runs in step 4.

## Diagram 2: naive factor averaging vs FLoRA stacking (K = 3 clients, rank r, module m×n)

```text
NAIVE (FedIT)                                   FLoRA (stacking)
-------------                                   ----------------
B̄ = p1·B1 + p2·B2 + p3·B3      (m × r)          B = [ B1 | B2 | B3 ]            (m × 3r)
Ā = p1·A1 + p2·A2 + p3·A3      (r × n)
                                                     ┌ p1·A1 ┐
B̄ Ā   (m × n), rank ≤ r                         A =  │ p2·A2 │                (3r × n)
   = Σ p_k² B_k A_k                                  └ p3·A3 ┘
   + Σ_{k≠j} p_k p_j B_k A_j  ← cross terms     B A = Σ p_k B_k A_k             (m × n)
   ≠ Σ p_k B_k A_k                                  = ΔW*  exact, rank ≤ 3r
                                                factor width 3r = cost grows with K

CLASP SVD-exact = FLoRA's stacked product, then compressed:
   ΔW* = B A  →  SVD = U S Vᵀ  →  keep top r:  B' = U_r √S_r (m×r),  A' = √S_r V_rᵀ (r×n)
   width back to r; error = sqrt(Σ_{j>r} σ_j²) / sqrt(Σ_j σ_j²)
```

*What it shows:*

- Naive keeps the width at r but is **wrong** (cross terms, squared weights).
- Stacking is **exact** but its width grows to K·r.
- CLASP's SVD sits in between: it starts from the exact sum and keeps the **best possible** rank-r part.

## Diagram 3: who holds what (W₀ is frozen and never sent in all of these)

```text
                   A (r × d_in)                     B (d_out × r)
               ┌──────────────────────────┐     ┌──────────────────────────┐
FedIT / LoRA   │ trained · uploaded ·     │     │ trained · uploaded ·     │
               │ averaged (shared)        │     │ averaged (shared)        │
               ├──────────────────────────┤     ├──────────────────────────┤
FFA-LoRA       │ FROZEN random A0         │     │ trained · uploaded ·     │
               │ identical on all clients │     │ averaged (shared)        │
               │ never sent after init    │     │ → exact: B̄ A0            │
               ├──────────────────────────┤     ├──────────────────────────┤
FedSA-LoRA     │ trained · uploaded ·     │     │ trained · KEPT LOCAL     │
               │ averaged (shared)        │     │ PERSONAL (never sent)    │
               └──────────────────────────┘     └──────────────────────────┘
Result:  FedIT/FFA → one global adapter.   FedSA → one adapter per client: (B_k, Ā).
```

*What it shows:* FFA and FedSA treat A and B in *opposite* ways.

- **FFA** stops A from learning so that the shared B averages exactly.
- **FedSA** lets A learn and shares it, while keeping the client-specific B private.

Both rely on the same observation: A and B behave asymmetrically.

## Diagram 4: IFCA round

```mermaid
flowchart TD
    S["Server holds k cluster models<br/>θ1 ... θk"] -->|"broadcast ALL k models"| C
    C["Each participating client i"] --> E["Evaluate loss F_i(θj) for every j<br/>on local data"]
    E --> P["Pick ĵ = argmin_j F_i(θj)<br/>(one-hot s_i)"]
    P --> T["Train only θĵ locally<br/>(gradient or τ steps)"]
    T -->|"send (ĵ, update)"| G["Server groups updates by ĵ"]
    G --> A1["Cluster 1: average members' updates → θ1"]
    G --> A2["Cluster 2: average members' updates → θ2"]
    G --> Ak["... cluster k → θk"]
    A1 --> S
    A2 --> S
    Ak --> S
```

*What it shows:* the client decides its own cluster by *loss*, every round. The server only ever averages within a cluster. Compare CLASP (Part 4), where the **server** decides clusters from update *directions*.

---

# PART 4: Connecting the papers to CLASP

## 4.0 What I inspected in the code (Nov 24, branch `integration/demo`)

- `services/cluster/src/cluster/aggregation.py`. The `aggregate_ffa`, `aggregate_flora` and `aggregate(method, …)` dispatch are **uncommitted working-tree changes** (from `git diff`).
- `services/cluster/src/cluster/clustering.py`
- `services/cluster/src/cluster/federation.py`
- `experiments/aggregation-baselines/DESIGN.md` and `RESULTS.md`

Some important facts:

- `MultiClusterFederation` (the multi-round loop) calls only `aggregate_svd` or `aggregate_naive` (`federation.py`, around line 205). **FFA and FLoRA exist only in the one-round harness** (`aggregate()` / `run_harness.py`), not in the multi-round loop.
- A search of `services/` found **no freeze-A training option** in the edge trainer. DESIGN.md §5 says FFA needs its own training run. *(Update, Nov 25: the toy simulation now has one, `ToyLoRAModel(freeze_a=True)` with `aggregation="ffa"`, in `run_round` and `MultiClusterFederation`; see RESULTS.md. The real edge trainer still doesn't.)*
- **Nothing for FedSA-LoRA or IFCA exists in the code.**
- In CLASP, `delta_w()` returns `B @ A` *without* the α/r scale. That is fine because `ensure_compatible` requires all clients to have the same rank and α.

## 4.1 CLASP's SVD aggregation, explained

`aggregate_svd` is the dense reference; `aggregate_svd_lowrank` gives the same result faster. For one (layer, module):

1. **Exact weighted update aggregate:** $\Delta W^\star = \sum_k c_k\, B_k A_k$, with $c_k = w_k/\sum w$, where the w are client training tokens.
2. **SVD:** $\Delta W^\star = U S V^\top$.
3. **Rank truncation:** keep the top `r` singular values:

   $$B' = U_r\sqrt{S_r}, \qquad A' = \sqrt{S_r}\,V_r^\top$$

   The `√S` is split evenly between the two factors.

The fast version never forms the 2048×2048 matrix. It builds exactly FLoRA's stack, `Bcat = [c₁B₁ | … | c_KB_K]` and `Acat = [A₁; …; A_K]` (note: CLASP puts the weight on **B**; FLoRA puts it on **A**, which gives the same product). It then takes QR decompositions of both and runs the SVD on a tiny `Kr × Kr` core. So:

> **CLASP SVD-exact = FLoRA stacking + Eckart–Young compression back to rank r.**

**Why "exact" aggregation still has truncation error.**

- "Exact" describes step 1: the average is computed exactly, with no cross terms.
- But the sum of K rank-r matrices can have rank up to K·r. Three rank-16 clients give up to 48 independent directions.
- Step 3 forces the result back into width r. That throws away the singular values `σ_{r+1}, …`, and the error left over is

  $$\text{err} = \frac{\|\Delta W' - \Delta W^\star\|_F}{\|\Delta W^\star\|_F} = \sqrt{\frac{\sum_{j>r}\sigma_j^2}{\sum_j \sigma_j^2}}$$

  This is exactly what `aggregate_svd_lowrank` returns per module.
- Eckart–Young says no rank-r method can do better, so the error is **minimal** at rank r, not zero.
- The only way to avoid it is to keep more width (FLoRA) or to have all clients' updates lie in the same r-dimensional space (FFA's shared A guarantees this on the input side).

**Worked example (teaching example, invented)** comparing naive, FLoRA and SVD on the same input. Equal weights:

- Client 1: `B₁ = [2; 0]`, `A₁ = [1 0]`, so `B₁A₁ = [[2, 0],[0, 0]]`.
- Client 2: `B₂ = [0; 1]`, `A₂ = [0 1]`, so `B₂A₂ = [[0, 0],[0, 1]]`.

**Reference:** `ΔW* = 0.5(B₁A₁ + B₂A₂) = [[1, 0],[0, 0.5]]`, with `‖ΔW*‖_F = sqrt(1 + 0.25) = 1.118`.

**Naive:**

- `B̄ = [1; 0.5]`, `Ā = [0.5 0.5]`.
- `B̄Ā = [[0.5, 0.5],[0.25, 0.25]]`.
- Difference from `ΔW*` = `[[−0.5, 0.5],[0.25, −0.25]]`, with norm `sqrt(0.625) = 0.791`.
- **Error 70.7 %.**

**FLoRA:** `B = [[2, 0],[0, 1]]` and `A = [[0.5, 0],[0, 0.5]]`, so `BA = ΔW*`. **Error 0 % at width 2.**

**SVD, r = 1:**

- `ΔW*` is already diagonal, so its singular values are 1 and 0.5.
- Keep the top one: `ΔW' = [[1, 0],[0, 0]]`.
- Error = `0.5 / 1.118` = `sqrt(0.25/1.25)` = **44.7 %** at width 1.

So naive 70.7 % > SVD 44.7 % > FLoRA 0 % (but 2× the width). This is the same ordering CLASP measured on real data (below).

**CLASP's own measurement** (RESULTS.md, Sat Nov 21; CLASP data, not from any paper). These are relative Frobenius errors on real round-1 web-cluster adapters (flask, requests, werkzeug; 96 modules):

| Method | Mean error | Output width |
|---|---|---|
| naive | 33.0 % (max 39.2 %) | 16 |
| SVD-exact | 17.2 % (max 22.8 %) | 16 |
| FLoRA | 0.0 % | 48 |
| FFA | not applicable (A was not frozen in training) | |

The status is preliminary: 1 round, 1 seed, 3 of the 6 clients.

## 4.2 How the reconstruction reference is calculated

`layerwise_exact_average_error` (`aggregation.py`) computes, for each (layer, module):

1. `ref = Σ_k c_k · (B_k @ A_k)`. This is the dense exact weighted average of the clients' **own products**, via `exact_average_delta`. It is built from each client's actual `B_k A_k`, never from averaged factors.
2. `rel = ‖merged.B @ merged.A − ref‖_F / ‖ref‖_F`.
3. Report the mean and max over all modules (96 for a 24-layer, 4-module adapter).

**What the reference *is*:** the update plain FedAvg would apply if clients had sent full ΔW matrices.

**What it is *not*:**

- It is not "the best model". FedAvg's average is itself only an approximation of centralized training, especially on non-IID data.
- It is not a test of accuracy.

## 4.3 Each paper: full algorithm vs aggregation component vs CLASP adaptation

**FedIT**

| | |
|---|---|
| **Full algorithm** | FedAvg loop with LoRA adapters, client sampling, one global adapter |
| **Aggregation component** | factor-wise weighted mean of A and B |
| **In CLASP** | This *is* CLASP's `naive` baseline (`aggregate_naive`), which is also selectable in `MultiClusterFederation(aggregation="naive")`. Use it as the "what practitioners commonly do" baseline. CLASP runs it per cluster, with FedProx clients. |

**FFA-LoRA**

| | |
|---|---|
| **Full algorithm** | frozen shared random A₀, train/send B only, optionally with DP-SGD |
| **Aggregation component** | mean of B, which is exact *because* A is shared |
| **In CLASP** | The server side exists: `aggregate_ffa` raises an error if any client's `lora_A` differs, so it can't silently degrade to naive. Still missing: (1) an edge training mode that freezes `lora_A` and uses a shared seeded A₀ per cluster; (2) wiring into the multi-round loop. Also relevant to the DP track (P3): noise on B only enters linearly. Caveat (DESIGN.md §7): FFA changes training *and* aggregation, so a quality difference mixes both effects. |

**FLoRA**

| | |
|---|---|
| **Full algorithm** | per-client (possibly different) ranks; stack; broadcast; clients merge `BA` into W and start fresh LoRA each round |
| **Aggregation component** | stacking (exact, width Σr_k) |
| **In CLASP** | `aggregate_flora` exists (one-round harness only). It scales α by K so that α/rank stays the same. To use it multi-round you would have to merge into the base each round or accept growing width, and the registry promotes fixed-format adapters. The useful adaptation is to report FLoRA as the **zero-error, K× width reference** next to SVD, and to note that SVD = FLoRA + optimal compression. Heterogeneous ranks would also be possible, but `ensure_compatible` currently requires identical rank/α. |

**FedSA-LoRA**

| | |
|---|---|
| **Full algorithm** | train A and B, share/average A, keep B personal |
| **Aggregation component** | mean of A only |
| **In CLASP** | Not implemented. A possible adaptation: inside each cluster, average A and keep each project's B as a per-client personal adapter. This conflicts with CLASP's design of promoting one adapter per cluster, so it would be a "personalization" ablation. A research idea worth testing (untested): FedSA says B carries client-specific information, so clustering on B-similarity, or on ΔW as CLASP does now, might separate clients better than clustering on A. |

**IFCA**

| | |
|---|---|
| **Full algorithm** | k cluster models; each client picks the lowest-loss model every round; within-cluster averaging |
| **Aggregation component** | average only among clients that chose cluster j |
| **In CLASP** | CLASP's clustering is *different*. `ClusterAssigner` starts from project labels (web/scientific), then after round `recluster_after_round` the **server** runs k-means (k = 2) on the **cosine similarity of the clients' updates** ΔW (computed from the LoRA factors without forming ΔW, `update_gram`). It falls back to static labels when the result is untrustworthy (too few clients, tiny clusters, weak separation). Aggregation is already within-cluster (same as IFCA's step b). An IFCA-style adaptation: send each client both cluster adapters, let it compute held-out loss for each, and assign it to the lower-loss one. Costs: k× download and k evaluation passes on the edge laptop. It would make a clean third arm for the static-vs-dynamic ablation ("loss-based" vs "direction-based"). IFCA's weight-sharing variant corresponds naturally to CLASP's frozen base: the base is the shared layers, and the cluster adapters are the cluster-specific parts. |

## 4.4 Three cautions for interpreting CLASP's aggregation numbers

1. **Reconstruction error is not prediction accuracy.**
   - The error measures distance in weight space, against the exact average of *this* round's updates.
   - The directions that truncation drops (small σ) might be noise, which would be harmless or even helpful, or they might be important for a rare client.
   - The network is non-linear, so a 17 % weight error has no fixed accuracy cost.
   - This is why DESIGN.md H1c is a *separate* hypothesis that needs quality metrics (perplexity, completion metrics).
2. **One-round checks don't establish multi-round quality.**
   - The harness aggregates the *same* round-1 client adapters four ways.
   - In a real run, the aggregate becomes the next round's starting point, so trajectories diverge.
   - Errors can compound, or be corrected by the next round's training. Clients may also drift differently from different starting points.
   - FLoRA's "0 %" is per round, and its multi-round behaviour depends on the merge-and-reinit procedure.
   - Only full multi-round runs with several seeds (planned: 3 seeds, mean ± 95 % CI) can support a quality claim.
3. **Fair comparison requires equal width or a reported width.**
   - SVD and naive are compared at width 16.
   - FLoRA always needs its width (48 for 3 clients, 96 for 6) stated next to its error, plus the communication bytes.

---

# PART 5: Comparison and faculty preparation

## 5.1 Comparison table

Notation: module `m × n` (d_out × d_in), rank `r`, K clients. Communication is counted per module per round.

| | FedIT | FFA-LoRA | FLoRA | FedSA-LoRA | IFCA | CLASP SVD-exact |
|---|---|---|---|---|---|---|
| **Trainable per client** | A, B: r(m+n) | B only: rm | A_k, B_k: r_k(m+n) | A, B: r(m+n) | its chosen model θ_ĵ | A, B: r(m+n) |
| **Frozen** | W₀ | W₀, A₀ | W₀ (merged each round) | W₀ | none required | W₀ |
| **Shared** | A, B | B (A₀ fixed and common) | everything (stacked) | A | the cluster model (plus shared layers in the weight-sharing variant) | A, B (via ΔW) |
| **Personal** | none | none | none | B_k | the cluster *choice* | none (cluster-level) |
| **Aggregation rule** | ΣpA, ΣpB separately | ΣpB | stack [B_k], [p_kA_k] | mean A | within-cluster mean of models or gradients | SVD_r(Σ p B_k A_k) |
| **Exact vs ΔW\*?** | no (cross terms) | yes, iff A shared | yes | not applicable (no single aggregate) | not applicable (different object) | best possible at rank r |
| **Output factor width** | r | r | Σr_k (= Kr) | r | n/a | r |
| **Upload / client** | r(m+n) | rm | r_k(m+n) | rn | 1 model + one-hot | r(m+n) |
| **Download / client** | r(m+n) | rm | (Σr_k)(m+n) | rn | k models (or shared + k heads) | r(m+n) |
| **Main limitation** | inexact aggregation | A never learns; must share A₀; training change | width and download grow with K | no global model; toy-model theory | k fixed in advance; k× download; needs init | truncation error with diverse clients; SVD compute |

## 5.2 Short spoken explanations (about 30 seconds each)

**FedIT.** "FedIT asks whether many users can instruction-tune an LLM without sharing their instructions. Each client trains a small LoRA adapter on its own data with the base LLaMA frozen, and the server averages the adapters with FedAvg. In their GPT-4 evaluation the federated model beats every single-client model, but stays below centralized training. Later work showed that averaging A and B separately isn't mathematically the same as averaging the updates BA. That flaw is what the next papers fix."

**FFA-LoRA.** "FFA-LoRA studies LoRA under differential privacy. They show three problems: averaging A and B separately is inexact, DP noise gets multiplied when both factors are noisy, and LoRA is sensitive to its scaling factor. Their fix is simple: freeze the random A, identical on all clients, and train only B. Because A is common, averaging B is exactly averaging the updates, noise enters only linearly, and communication halves. Under DP it stays stable where vanilla LoRA collapses, for example on MNLI."

**FLoRA.** "FLoRA keeps both factors trainable but changes how the server combines them. Instead of averaging, it stacks the clients' B matrices side by side and their A matrices on top of each other. The product of the stacks is exactly the weighted sum of the clients' updates, and clients can even use different ranks. The cost is that the stacked adapter's width is the sum of the client ranks, so the download grows with the number of clients. That's why we always report its width."

**FedSA-LoRA.** "FedSA-LoRA observes that after federated training, the A matrices look alike across clients while the B matrices differ. A small least-squares lemma supports this: the best A doesn't depend on the data distribution, the best B does. So they share and average only A and keep each client's B private. That gives every client a personalized model, at half the communication of LoRA, and they report small but consistent gains over LoRA and FFA-LoRA."

**IFCA.** "IFCA handles clients that come from several hidden groups. The server keeps k models. Every round each client tests all k on its own data, joins the one with the lowest loss, and trains only that one; the server then averages within each cluster. It's essentially k-means run inside federated learning. With good initialization it provably converges fast for convex losses, and it beats global and local-only models on rotated MNIST and CIFAR. The costs are choosing k in advance and downloading k models."

## 5.3 Likely faculty questions, with answers

1. **Why is mean(B)·mean(A) not equal to mean(BA)?**
   Expand the product of the sums: `(ΣpB)(ΣpA) = Σp²BA + Σ_{k≠j} p_k p_j B_kA_j`. The own terms get squared weights, and cross terms appear that pair one client's B with another client's A. Those pairs were never trained together. Equality needs all A's equal, all B's equal, or a single client. *(Teaching example in §2.1: 47 % error.)*

2. **Why does FFA need A to be frozen *and* shared? Isn't frozen enough?**
   Exactness comes from factoring A out: `Σp B_k A = (ΣpB_k)A`. That works only if every term contains the *same* A. If each client froze a *different* random A, the identity fails and you are back to cross terms. Freezing keeps A from drifting during training; sharing makes it the same across clients. You need both.

3. **If FLoRA is exact, why not always use it?**
   Its output width is Σr_k. With 6 rank-16 clients the download is width 96, 6× the size, and it keeps growing with more clients unless you merge into the base each round. "Exact" doesn't mean "better model". It only means it reproduces this round's average update.

4. **What is the difference between factor width and rank?**
   Width is the number of columns of B (the storage and communication cost). Rank is the number of independent directions in BA (the information). Rank ≤ width. For example, stacking two identical client updates gives width 2r but rank r.

5. **SVD-exact still has 17 % error. Isn't "exact" a misnomer?**
   "Exact" refers to the averaging step (no cross terms). The 17 % is the truncation step: three rank-16 updates sum to as many as 48 directions, and we keep the strongest 16. Eckart–Young proves no rank-16 adapter can be closer. So the claim is "optimal at fixed rank", not "lossless".

6. **How exactly is your error computed?**
   Per (layer, module): `‖B'A' − Σ c_k B_kA_k‖_F / ‖Σ c_k B_kA_k‖_F`, where the reference is built from each client's own product and `c_k` are normalized token weights. Then take the mean and max over 96 modules. For SVD this equals `sqrt(Σ_{j>r}σ_j² / Σσ_j²)`.

7. **Does lower reconstruction error mean better accuracy?**
   Not necessarily. It is a weight-space distance to this round's average, not a measure of predictions. Dropped directions could be noise or could matter, and the network is non-linear. That's why accuracy (perplexity and completion metrics) is a separate hypothesis with its own runs.

8. **Your numbers are from one round. Why isn't that enough?**
   In real training the aggregate seeds the next round, so methods follow different trajectories, and errors can compound or be corrected. A one-round check isolates the server step (good for a mechanism claim). Model quality needs full multi-round runs over several seeds with confidence intervals.

9. **How is CLASP's clustering different from IFCA?**
   IFCA: the client picks the cluster with the lowest *loss*, every round, from k models it downloads. CLASP: the server groups clients by the *direction* (cosine similarity) of their LoRA updates, using k-means. It starts from project labels and falls back to them if the result is weak. CLASP needs no extra downloads; IFCA's criterion is tied directly to the loss. An IFCA-style arm is a possible ablation.

10. **FedSA keeps B personal. How would you evaluate it fairly against global methods?**
    Use each client's held-out data. Report personalized accuracy per client, and also how a *new* client fares (it has no trained B). Comparing a personal model with a global model on the same per-client tests is legitimate, but say so explicitly.

11. **Why do FFA-LoRA and FedSA-LoRA treat A and B differently?**
    LoRA is asymmetric. B starts at 0 and A is random, and the two play different roles (A "reads" input directions, B "writes" outputs). FFA uses this to freeze A cheaply. FedSA's lemma says the optimal A is distribution-independent while the optimal B depends on the data, so A is the part worth sharing.

12. **Why should a client's weight be applied to only one factor when stacking?**
    `B·A` multiplies the two. Putting `p_k` on both gives `p_k²`, the same squared-weight error as naive averaging. CLASP puts it on B and FLoRA on A, which gives the same product.

13. **How do you choose α when stacking?**
    LoRA scales by α/r. Stacking K adapters multiplies the width by K, so α must also be multiplied by K (as `aggregate_flora` does), or the effective update shrinks by K.

## 5.4 Understanding checks (answers below; try them first)

**FedIT**

- Q1. Two clients with equal weights. `B₁ = [1; 1]`, `A₁ = [1 0]`, `B₂ = [1; 1]`, `A₂ = [0 1]`. Is FedIT's aggregate exact?
- Q2. In FedIT's Table 3, what does the relative score 0.919 against the centralized model mean?

**FFA-LoRA**

- Q3. Two clients froze A, but each used a different random seed. Can the server use FFA aggregation? Why or why not?
- Q4. Why does FFA-LoRA's DP noise not create a noise × noise term?

**FLoRA**

- Q5. Six clients with ranks 16, 16, 16, 8, 8, 4. What is the stacked width, and what is the maximum possible rank of BA for a 2048×2048 module?
- Q6. Where must the client weight p_k go, and what happens if you put it on both factors?

**FedSA-LoRA**

- Q7. After training, how many different adapters exist across 3 clients, and which part is identical?
- Q8. Why is "reconstruction error against ΣpB_kA_k" not a meaningful metric for FedSA?

**IFCA**

- Q9. Cluster models `θ₁ = 0` and `θ₂ = 4`, loss `(θ − y)²`. A client has data {1, 2}. Which cluster does it pick?
- Q10. Why does IFCA cost more downloads than FedAvg, and what does the weight-sharing variant change?

### Answers

- **A1.** Yes, here it happens to be exact, because B₁ = B₂. Then `ΣpB_k A_k = B(ΣpA_k) = B̄Ā` (B factors out, mirroring FFA). Check: the exact aggregate is `0.5([[1,0],[1,0]] + [[0,1],[0,1]]) = [[0.5,0.5],[0.5,0.5]]`, and naive gives `[1;1]·[0.5 0.5]`, which is the same. Exactness needs one factor shared.
- **A2.** GPT-4 rated the FedIT model at 91.9 % of the centralized model's total score (130.7 / 142.2). Federated training gets close to pooling all the data, but not all the way.
- **A3.** No. With A₁ ≠ A₂, `ΣpB_kA_k ≠ (ΣpB_k)A_?`. There is no single A to factor out. CLASP's `aggregate_ffa` raises an error in exactly this case. The fix is a shared seed or sending A₀ once.
- **A4.** Only B is trained, so only B gets noise: `(B + ξ)A₀ = BA₀ + ξA₀`. A₀ is fixed and noise-free, so the noise enters linearly. With both factors trained you get `ξ_Bξ_A`.
- **A5.** The width is 16+16+16+8+8+4 = **68**. The maximum rank is min(68, 2048, 2048) = 68. The actual rank could be lower if the client updates overlap.
- **A6.** On exactly one factor (FLoRA uses A). On both, each client's term becomes `p_k² B_kA_k`, which reintroduces the squared-weight error. (Stacking still avoids cross terms, but the weights would be wrong.)
- **A7.** Three different adapters `(B_k, Ā)`. All three share the identical `Ā`; each B_k is different.
- **A8.** FedSA never intends to produce `ΣpB_kA_k`. Each client deliberately keeps its own B. The right metric is each client's accuracy on its own data.
- **A9.** Loss at 0 = (1 + 4)/2 = 2.5. Loss at 4 = (9 + 4)/2 = 6.5. It picks **cluster 1**.
- **A10.** Each client must evaluate every cluster model, so the server sends k models instead of 1. With weight sharing, the common layers are sent once and only the k small cluster-specific heads are multiplied. Once assignments are stable, the server can send each client only its own cluster's model.

---

## Appendix: verification checklist before the faculty presentation

Checked on Fri Nov 27, 2026 against the arXiv full texts (FedSA-LoRA HTML v3, FLoRA HTML v1, IFCA PDF latest version):

- FedSA-LoRA: Table 1 and 2 numbers, the Theorem 1 rate, the experimental setup: **done**. Evaluation protocol (per-client vs shared test): not stated in the main text.
- IFCA: Table 1 (CIFAR column is (m, n) = (200, 500)), Table 2, Figure 3: **done**. Theorem constants beyond γ = 1/L: not transcribed.
- FLoRA: models are Llama-based (§4.1) and the "at least 0.2" MT-bench claim (§4.2): **done**. Note: FedIT / Zero-padding / FLoRA numbers are in **Table 1**, not Tables 3 and 4 (Table 3 is FLoRA + AdaLoRA, Table 4 is Llama2). Appendix C wording and Tables 3–4 not read verbatim.

Still open (do this in a browser before using it on a slide):

- FFA-LoRA Appendix A.2: the learning-rate scaling in the Theorem 1 proof. The theorem statement (Eq. 5, α_LoRA → ∞ limit) has no learning-rate condition; §4 only says the learning rate must be "scaled accordingly" with α. The exact form (η/α or η/α²) could not be read.
- FLoRA Appendix C, Tables 3 and 4.

Everything marked **[verified]** was read in the arXiv HTML text, with the section, equation or table given.
