# CLASP P2 work notes: FFA-LoRA simulation

**Student:** Prasanth (P2)  
**Responsibility:** Cluster aggregation and client clustering  
**Work recorded:** 25 November 2026  
**Scope:** Implementing and evaluating the shared-frozen-A training mechanism in CLASP's small simulator.

## 1. What I worked on

I implemented an FFA-LoRA baseline in CLASP's synthetic-data simulator. Every client receives the same corresponding A matrix, keeps it frozen, and trains only B. The server averages the trained B matrices and preserves A for the next round.

I compared this baseline with naive factor averaging and CLASP's SVD aggregation over multiple communication rounds. I checked whether A stayed unchanged, whether the server preserved the weighted client-update average, and whether prediction loss decreased.

This work tests the training and aggregation mechanism. It does not reproduce the paper's full language-model experiments or establish code-generation accuracy.

## 2. Paper followed and my adaptation

**Paper:** *Improving LoRA in Privacy-preserving Federated Learning*  
**Authors:** Youbang Sun, Zitao Li, Yaliang Li, and Bolin Ding  
**Venue:** ICLR 2024  
**Source:** [Original paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/4e243e95c913b367775d71d7182b99d9-Paper-Conference.pdf)

Section 4 describes freezing the pretrained weights and randomly initialized A while training B. Equation (4) shows why averaging B with a common A reproduces the average of the represented client updates.

My adaptation uses small linear models and synthetic regression data. It retains the existing simulator's FedProx penalty. It uses no differential-privacy mechanism and no pretrained code-generation model.

## 3. Why this baseline was needed

My earlier real-adapter comparison could not apply FFA-LoRA because the clients had different trained A matrices. Freezing those different matrices afterward would not reproduce the method.

The dedicated simulation creates the correct condition from the start: a shared A that never changes during training or aggregation. This lets me compare a method that changes client training with methods that train both factors and change the server's aggregation rule.

## 4. Mathematical idea

For one adapted module, define:

| Symbol | Meaning | Shape in this experiment |
|---|---|---|
| W0 | Frozen base weight matrix | 64 by 64 |
| A0 | Shared, frozen adapter factor | 16 by 64 |
| B | Trainable adapter factor | 64 by 16 |
| r | Adapter factor width | 16 |
| alpha | LoRA scaling configuration | 16 |
| s = alpha / r | Effective multiplier for the adapter correction | 1 |
| W | Effective weight used for prediction | 64 by 64 |

The effective weight is:

$$
W = W_0 + sBA_0.
$$

The base weight remains fixed. Training changes the correction through B. A still participates in multiplication even though the optimizer cannot change it.

| Parameter | Ordinary LoRA mode | FFA-LoRA mode |
|---|---|---|
| W0 | Frozen | Frozen |
| A | Trainable | Frozen |
| B | Trainable | Trainable |

### Initialization and what “Gaussian” means

For this simulator, each entry of A0 is sampled from a Gaussian distribution with mean zero and standard deviation 0.02:

$$
(A_0)_{uv} \sim \mathcal{N}(0,\,0.02^2).
$$

Here u and v identify a row and column. The second argument in this mathematical notation is the variance, so it is 0.02 squared. NumPy's `rng.normal(0.0, 0.02, ...)` takes the standard deviation directly.

A distribution is a rule for generating numbers. It is not a larger matrix from which a smaller matrix is extracted. A 16 by 64 matrix contains 1,024 sampled entries. Their finite-sample average does not have to be exactly zero.

The seed makes initialization repeatable. The dimensions, seed, and standard deviation 0.02 are choices in this experiment; they are not universal numerical requirements of FFA-LoRA.

B is initialized to zero, so the initial correction is zero. B is initialized this way once at the beginning of a run. Later rounds start from the latest server-averaged B.

All clients receive the same A0 for a corresponding module. Different modules can have different A0 matrices.

### Why averaging B works

Let i index a client, let C be the number of participating clients, let n_i be its example count, and let B_i be its factor after local training. Define the normalized client weight p_i and the reference update D:

$$
p_i = \frac{n_i}{\sum_{j=1}^{C}n_j},
\qquad
D = \sum_{i=1}^{C}p_i(sB_iA_0).
$$

The index j also runs over participating clients. The weights sum to one. D is the exact weighted average of the clients' adapter corrections relative to W0; it is not an ideal model learned from all the data.

The server computes a weighted mean B, written as B-bar:

$$
\bar B = \sum_{i=1}^{C}p_iB_i.
$$

Its represented correction is:

$$
s\bar BA_0
=s\left(\sum_{i=1}^{C}p_iB_i\right)A_0
=\sum_{i=1}^{C}p_i(sB_iA_0)
=D.
$$

Because A0 is common, it can be taken outside the weighted sum. This is the reason for sharing A, in addition to freezing it.

For ordinary LoRA, clients can finish with different A_i and B_i. Separately averaging both factors generally gives a different result:

$$
\left(\sum_i p_iB_i\right)\left(\sum_i p_iA_i\right)
\ne \sum_i p_iB_iA_i.
$$

Multiplying the factor averages introduces products between factors from different clients. Those cross-client products are absent from the desired weighted update average.

### Small solved example

These are handpicked teaching numbers, not samples from the simulator's Gaussian initialization or measured results. Use two equally weighted clients and s = 1:

$$
A_0=\begin{bmatrix}1&2\end{bmatrix},\qquad
B_1=\begin{bmatrix}2\\0\end{bmatrix},\qquad
B_2=\begin{bmatrix}0\\2\end{bmatrix}.
$$

Their corrections are:

$$
B_1A_0=\begin{bmatrix}2&4\\0&0\end{bmatrix},\qquad
B_2A_0=\begin{bmatrix}0&0\\2&4\end{bmatrix}.
$$

The exact average is:

$$
D=\frac12B_1A_0+\frac12B_2A_0
=\begin{bmatrix}1&2\\1&2\end{bmatrix}.
$$

FFA first averages B:

$$
\bar B=\frac12(B_1+B_2)=\begin{bmatrix}1\\1\end{bmatrix}.
$$

Then:

$$
\bar BA_0=\begin{bmatrix}1&2\\1&2\end{bmatrix}=D.
$$

The two calculations agree without increasing factor width.

## 5. Implementation work

| Area | Implemented behavior | Source |
|---|---|---|
| Initialization | Seeded Gaussian A and zero B | [adapter_format.py](C:/CLASP-demo/services/cluster/src/cluster/adapter_format.py) |
| Model | `freeze_a=True` creates A with `requires_grad=False`; base weights are also frozen | [client.py](C:/CLASP-demo/services/cluster/src/cluster/client.py) |
| Optimizer | SGD receives only parameters whose `requires_grad` is true | [client.py](C:/CLASP-demo/services/cluster/src/cluster/client.py) |
| Local check | Compare A immediately before and after training; raise an error if it changes in FFA mode | [client.py](C:/CLASP-demo/services/cluster/src/cluster/client.py) |
| Aggregation | Check compatibility and corresponding A values, average B, and copy A | [aggregation.py](C:/CLASP-demo/services/cluster/src/cluster/aggregation.py) |
| Round integration | Support `aggregation="ffa"` and check that the server preserves A across a round | [simulation.py](C:/CLASP-demo/services/cluster/src/cluster/simulation.py) |
| Multiple clusters | Accept FFA in the multi-cluster simulator; the existing test uses static assignments | [federation.py](C:/CLASP-demo/services/cluster/src/cluster/federation.py) |
| Experiment | Run FFA, naive, and SVD for three seeds; record loss, error, A drift, and width | [run_ffa_sim.py](C:/CLASP-demo/experiments/aggregation-baselines/run_ffa_sim.py) |

Loading the server's adapter establishes shared A values. Using the same seed alone is not the mechanism on which the broadcast relies.

The server compares client A values with numerical tolerance. That comparison alone cannot prove that A was frozen during training; the client-side optimizer restriction and before/after checks provide that evidence. The experiment additionally records drift relative to the initial A0 across rounds.

### One communication round

```text
Server: shared A0 and current B
              |
        Copy adapter to each client
              |
Clients: train B on their own data
         W0 and A0 stay frozen
              |
        Return adapter payloads
              |
Server: check shared A0, average B
              |
        Use the result in the next round
```

The experiment runs in one process. It does not measure real network communication.

## 6. Experiment configuration

| Setting | Value |
|---|---|
| Simulated clients | 6; all participate each round |
| Data | Synthetic non-IID regression |
| Examples per client | 64 |
| Input and output dimensions | 64 |
| Model | Four chained linear maps with LoRA corrections |
| Base weights | Randomly initialized, shared across clients for a seed, and frozen |
| A and B shapes per module | 16 by 64; 64 by 16 |
| Local and output factor width | 16 |
| LoRA alpha and effective scaling | 16; s = 1 |
| Communication rounds | 8 |
| Local SGD steps per round | 20 |
| FedProx coefficient | 0.01 |
| Seeds | 0, 1, 2 |
| Methods | FFA, naive, SVD |
| Selected learning rates | FFA: 50.0; naive: 2.0; SVD: 2.0 |

The module names correspond to q/k/v/o projections, but this toy network does not implement a complete transformer attention block. Its base weights are not taken from DeepSeek-Coder.

The synthetic data generator uses a common target linear mapping plus a small client-specific perturbation. Clients therefore have slightly different target mappings. Within a seed, each method starts from the same data, base weights, and initial adapter.

Since every client has 64 examples, its aggregation weight is:

$$
p_i=\frac{64}{6\times64}=\frac16.
$$

This experiment uses example counts. The earlier real-web adapter harness used training-token counts.

### Local training objective

Let L_task,i be client i's mean squared prediction error. Let theta_i denote its trainable factors, flattened into one vector, and theta_g their values at the beginning of the round. Let mu = 0.01 be the FedProx coefficient. The local objective is:

$$
L_{\mathrm{local},i}
=L_{\mathrm{task},i}
+\frac{\mu}{2}\lVert\theta_i-\theta_g\rVert_2^2.
$$

The squared Euclidean norm sums squared parameter differences. The penalty discourages large departures from the received adapter. In FFA mode, theta contains B only; in ordinary mode, it contains A and B.

FedProx is an existing CLASP simulator choice, not the defining feature of FFA-LoRA.

## 7. How I measured the results

### Prediction loss: does the model fit its task?

Let n be the number of examples and d the output dimension. For example a and output coordinate b, let y_ab be the target and y-hat_ab the prediction. Mean squared error is:

$$
\mathrm{MSE}=\frac{1}{nd}\sum_{a=1}^{n}\sum_{b=1}^{d}
(\hat y_{ab}-y_{ab})^2.
$$

After aggregation, the script evaluates the shared adapter on each client's data and averages the six client MSE values. Lower is better. These are training-data losses, with no held-out test split. The reported evaluation MSE excludes the FedProx penalty.

### Reconstruction error: did aggregation preserve the client corrections?

For a module, let D be the exact weighted average of that round's client corrections and let D-hat be the correction represented by the server's output. Define:

$$
e=\frac{\lVert\hat D-D\rVert_F}{\lVert D\rVert_F}.
$$

The Frobenius norm is the square root of the sum of squared matrix entries. Multiplying e by 100 gives a percentage. It is a reconstruction difference, not prediction accuracy.

The reference is calculated directly from the clients' trained factors. It is not a ground-truth target weight matrix, an optimizer gradient, or the change since the beginning of the round. In this simulator it is the weighted average of the final adapter corrections relative to W0.

The script averages the four module errors for each round, then averages those values over eight rounds and three seeds. This is an average of relative errors, not one norm over all concatenated matrices. Per-round maximum module errors are also saved.

Reported module averages are rounded to six decimal places before the experiment summary is computed. FFA's reported zero is consistent with exactness in real arithmetic, subject to floating-point and reporting precision.

Each mode uses its own clients' updates as its reference. After the modes' trajectories diverge, the references differ. This is a comparison of complete simulated training modes, not only different aggregators applied to one common set of adapters.

### A drift: did freezing persist?

The client checks the largest absolute entry change during local training:

$$
\max_{u,v}|(A_{\mathrm{after}})_{uv}-(A_{\mathrm{before}})_{uv}|.
$$

The experiment also compares local and server A matrices against their corresponding initial A0 matrices across modules and rounds. FFA requires zero drift. Changes to A are expected in naive mode; SVD can also change the factor representation without the change alone indicating a defect.

## 8. Saved results

Source: [ffa_sim.json](C:/CLASP-demo/experiments/aggregation-baselines/results/ffa_sim.json). The saved report timestamp is **25 November 2026, 05:18:52 UTC (10:48:52 IST)**. The recorded total runtime for all nine runs is 10.1 seconds; it is not a per-round aggregation time.

| Method | Initial MSE, mean | Final MSE, mean +/- SD | Mean reconstruction error | Output factor width |
|---|---:|---:|---:|---:|
| FFA-LoRA | 2.0360 | 0.6953 +/- 0.0260 | 0.00% reported | 16 |
| Naive factor averaging | 2.0360 | 0.1078 +/- 0.0029 | 4.24% | 16 |
| SVD aggregation | 2.0360 | 0.0985 +/- 0.0019 | 1.19% | 16 |

Final MSE is the mean over the three seed-level final losses. SD is calculated using `numpy.std` with its default `ddof=0`. It describes variation across these three runs and is not a confidence interval. The reconstruction-error column is averaged across modules, rounds, and seeds as described above.

Output width 16 means the stored factors have inner dimension 16. It bounds the represented correction's matrix rank; it does not establish that its actual rank is exactly 16.

### Loss after each round

The following values are means over the three seeds, recomputed from the saved report:

| Round | FFA MSE | Naive MSE | SVD MSE |
|---|---:|---:|---:|
| 0: before training | 2.0360 | 2.0360 | 2.0360 |
| 1 | 1.5080 | 0.8454 | 0.6715 |
| 2 | 1.2347 | 0.3903 | 0.3243 |
| 3 | 1.0643 | 0.2596 | 0.2172 |
| 4 | 0.9462 | 0.1970 | 0.1699 |
| 5 | 0.8590 | 0.1617 | 0.1431 |
| 6 | 0.7916 | 0.1378 | 0.1242 |
| 7 | 0.7381 | 0.1208 | 0.1098 |
| 8 | 0.6953 | 0.1078 | 0.0985 |

FFA's maximum recorded local A drift and maximum server A drift are both **0.0**, across all three seeds and all eight training rounds.

## 9. Interpretation

FFA preserved its own weighted client-update average and its prediction loss fell. In these saved runs, naive and SVD produced lower final training loss.

These observations are compatible: exact aggregation preserves what clients learned, but does not guarantee that the learned corrections fit the task best.

Fixing A limits the available corrections at each module. With the teaching matrix A0 = [1, 2], every row of BA0 must have the form [b, 2b] for a scalar b. It cannot represent an arbitrary two-element row. This restriction is a plausible contributor to FFA's higher loss here. The experiment does not isolate it from learning rate, training duration, initialization, or the synthetic task.

SVD first forms the exact weighted correction average and then keeps a rank-at-most-16 approximation. Truncation can discard information, so an exact aggregation step can still lead to nonzero reconstruction error after compression.

The results do not show that FFA is generally worse, that SVD will generate better code, or that the ranking will persist on unseen data.

## 10. Learning-rate tuning and challenges

Source: [ffa_sim_lr_sweep.json](C:/CLASP-demo/experiments/aggregation-baselines/results/ffa_sim_lr_sweep.json).

| Method | Tested learning rates | Best tested rate | Mean final MSE at that rate |
|---|---|---:|---:|
| FFA | 2, 5, 10, 20, 50, 100 | 50 | 0.6953 |
| Naive | 0.5, 1, 2, 5, 10 | 2 | 0.1078 |
| SVD | 0.5, 1, 2, 5, 10 | 2 | 0.0985 |

The saved sweep marks FFA at 100, and naive/SVD at 5 and 10, as invalid/diverged. These are the best tested grid points, not proven optimal learning rates. Selection used final training MSE on these same seeds, so there is no independent validation estimate.

The sweep file's top-level configuration contains older naive/SVD learning-rate values of 5.0. Its per-rate results show 2.0 as the best tested value; the final experiment configuration correctly uses 2.0. The notes use the final experiment configuration and the sweep's per-rate entries.

In FFA, B's gradient depends on the fixed A values. Their small initialization scale affects training, so the same learning rate need not work equally well across modes. The observed difference in best rates does not establish initialization scale as the only cause. A learning rate of 50 applies to this small experiment and should not be copied into a language-model trainer.

| Challenge | How it was handled |
|---|---|
| Existing real adapters had different trained A matrices | Use a dedicated shared-frozen-A simulation |
| Freezing had to persist during local training | Exclude A from SGD and check its values after training |
| Shared A had to survive communication rounds | Broadcast the server adapter; preserve and check A after aggregation |
| Some learning rates diverged | Record invalid runs in the sweep and compare finite results |
| Zero error could be mistaken for perfect predictions | Report reconstruction error separately from MSE |
| A communication estimate could be mistaken for measured savings | State the payload calculation and actual serialization behavior separately |

## 11. Communication: calculation versus measurement

Per module, A contains 16 times 64 = 1,024 values and B contains 64 times 16 = 1,024 values. Across four modules:

| Payload | Raw factor-value count per client per round |
|---|---:|
| B only, sufficient after sharing A0 | 4,096 |
| Both A and B | 8,192 |

The script reports 4,096 for FFA as the theoretical B-only payload. Its current generic `fit()` response still contains both factors, and the driver obtains the trained model's full adapter. Therefore, this experiment has not demonstrated a halving of actual transferred bytes.

FFA halves the trainable factor count for these square modules. Actual B-only serialization, initial sharing costs, protocol overhead, and network measurements remain separate work.

## 12. Correctness checks

The eight tests in [test_ffa_simulation.py](C:/CLASP-demo/services/cluster/tests/test_ffa_simulation.py) check:

1. A and base weights are frozen; only B is included in the FFA optimizer.
2. Ordinary mode still trains A.
3. Local FFA training changes B and leaves A unchanged.
4. Deliberately enabling A training triggers the freeze check.
5. Shared-A aggregation reproduces the exact weighted correction average.
6. Client adapters with differing trained A matrices are rejected.
7. Freezing persists over multiple rounds while loss falls.
8. FFA works in the static multi-cluster simulation.

Nine additional tests cover the aggregation baselines in [test_aggregation_baselines.py](C:/CLASP-demo/services/cluster/tests/test_aggregation_baselines.py).

**Verification while preparing these notes, 25 November 2026:** all 17 tests passed in 27.46 seconds. Pytest reported two third-party Typer/Click deprecation warnings. The numerical experiment was not rerun for this document; the result tables were checked against the existing saved JSON report.

To repeat these checks:

```powershell
Set-Location C:\CLASP-demo\services\cluster
& C:\CLASP-demo\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_ffa_simulation.py tests/test_aggregation_baselines.py
```

## 13. Faculty demonstration

Show the paper's Section 4 and Equation (4), then the client's freeze flag and optimizer filtering, then the server's shared-A check and B averaging. Finally show the experiment results and distinguish MSE from reconstruction error.

To run the experiment again:

```powershell
Set-Location C:\CLASP-demo\services\cluster
& C:\CLASP-demo\.venv\Scripts\python.exe C:\CLASP-demo\experiments\aggregation-baselines\run_ffa_sim.py
```

The command retrains the synthetic clients and replaces [ffa_sim.json](C:/CLASP-demo/experiments/aggregation-baselines/results/ffa_sim.json) with a new report. It does not train the actual code-generation model.

### Short explanation I can give

> My task was to implement the FFA-LoRA baseline in CLASP's simulator. I followed the shared-frozen-A rule from the ICLR 2024 paper. Every client receives the same A, trains only B, and the server averages B. I checked that A stayed unchanged across rounds.
>
> I compared six synthetic clients over eight rounds and three seeds. FFA reported zero reconstruction error, and its mean training MSE decreased from 2.0360 to 0.6953. Naive and SVD reached 0.1078 and 0.0985. Exact aggregation therefore did not guarantee the lowest prediction loss in this experiment.
>
> This validates the mechanism in the simulator. It does not yet measure held-out code-generation quality, differential privacy, or actual network savings.

## 14. Next work

1. Add and verify frozen-A training in the actual edge language-model trainer.
2. Distribute the same corresponding A matrices to clients before training begins.
3. Implement a B-only payload and measure real communication bytes.
4. Add separate training, validation, and held-out evaluation data; tune on validation data.
5. Compare methods over multiple language-model rounds, seeds, and client distributions, recording prediction quality, reconstruction error, factor width, time, and communication separately.
6. Evaluate clustering as a separate component; this single-group comparison does not establish dynamic clustering quality.

This work implements a published baseline. It does not by itself constitute a new aggregation algorithm or a complete reproduction of the paper.
