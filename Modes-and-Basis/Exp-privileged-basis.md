# Why does the trained GPT-2 residual basis beat random bases?

In GPT-2 small, a per-dimension cut of the residual stream loses less information in the trained basis than in a random rotated basis. We tested if a small set of large-magnitude dimensions explains this advantage. We rotated all dimensions except a fixed set and measured how much of the rotation cost disappeared. A full random rotation raises the cut KL (a loss measure defined below) 3.1 to 3.8 times. We call the log of that ratio the rotation cost. Fixing the 5 to 13 largest dimensions removes 59% to 78% of that cost, and fixing the top 32 removes 94% to 95%. Fixing random dimensions or high-kurtosis dimensions removes little, so the advantage comes from dimensions with a large mean magnitude.

## Background

The residual stream of a transformer has 768 dimensions in GPT-2 small. An orthogonal rotation of the stream, folded into every weight that writes or reads it, gives the same model function. So in principle no basis of the stream is special. A basis that is special for the trained weights is called a "privileged basis".

The parent experiment, [Exp-rotation-basis](Exp-rotation-basis), found a result it did not plan. It cut the input of 7 layer-1 MLP neurons dimension by dimension. The trained basis gave a mean KL of 0.0008 nats. Each of 10 random rotations gave at least 0.0021 nats. This page asks why.

Terms used on this page:

- Reader neuron: one MLP neuron. Its pre-activation is a dot product of a weight column w with the normalised residual n. So it is a sum of 768 terms h_d = w_d n_d.
- Hit: one of the 50 tokens with the largest post-GELU activation of a neuron in the dataset.
- Per-dimension 90% cut: at one hit, keep the fewest terms h_d that carry 90% of the positive sum and 90% of the negative sum. The kept count was about 392 to 401 dimensions (median) in all bases.
- Mean ablation: each dropped term takes its dataset mean value instead of its value at the hit.
- KL: the Kullback-Leibler divergence KL(clean || patched) of the next-token distribution at the hit, in nats. "Patched" means the neuron gets the cut pre-activation. A low KL means the cut kept the information the model uses.
- Rotated basis: we compute the terms as (R w)_d (R n)_d for an orthogonal matrix R. The total sum does not change, only the split into terms. A Haar rotation is a uniformly random orthogonal matrix.
- Mean |x_d|: the mean absolute value of residual dimension d over all tokens, before layer norm. An outlier dimension has a large mean |x_d|.
- Excess kurtosis: a measure of heavy tails of a dimension. It is a second, different way to define an outlier.

Earlier work describes a privileged residual basis (Elhage et al. 2023) and outlier dimensions of large magnitude (Dettmers et al. 2022, Bondarenko et al. 2021). The run doc cites these from memory and has not checked them.

## Question and prediction

Hypothesis: the trained basis beats random bases because a few outlier dimensions keep their own axis. If a rotation leaves those dimensions fixed, most of the advantage stays.

Each rotation type T gets a cost A_T = log(mean KL of type T / mean KL in the trained basis). A_T = 0 means no cost. The share explained by the fixed set is S = 1 - A_nonout / A_full. S = 1 means fixing the set removes all of the rotation cost. S = 0 means it removes none.

First test (outlier set), pass criteria:

- Replication (Q0): the full rotation cost A_full is above 0 (CI lower bound above 0) in at least 2 of 3 layers. This checks that the parent result holds on more neurons.
- Main claim (Q1): S has a CI lower bound above 0.5 in at least 2 of 3 layers. This tests if the outlier set carries most of the cost.
- Outliers alone (Q2, secondary): a rotation inside the outlier set only has a cost of at least half the full cost (A_out / A_full lower bound above 0.5). This tests if mixing the outlier axes among themselves breaks the advantage.
- Random control (Q3): fixing the same number of random dimensions leaves at least half the cost (A_randfix / A_full lower bound above 0.5). Without it, any fixed set might explain the effect.

The main claim passes only if Q0, Q1 and Q3 pass.

Second test (size sweep), pass criteria:

- Function check (F): a model with rotated weights gives the same log-probs as the unrotated model, max difference below 1e-6. This replaces a broken check of the first test.
- Reproduction (C): recomputed KL values differ from the saved first-test values by less than 1%.
- Outliers explain all (S1): for some set size k, the top-k mean |x| set has an S lower bound above 0.9 in at least 2 of 3 layers, and the random control holds at the same k.
- Kurtosis as a definition (S2): for some k, the top-k kurtosis set has an S lower bound above 0.5 in at least 2 of 3 layers. The prior expectation was that S2 fails.
- Sweep (S3): S against k, descriptive only.

## Method

1. We ran GPT-2 small on 200,000 WikiText-103 training tokens in windows of 64 tokens. We skipped position 0, which left 196,875 tokens per layer.
2. We picked 20 random MLP neurons in each of layers 1, 5 and 9 (60 in total). Each neuron gave 50 hits, so 1,000 hits per layer.
3. For each layer, we computed mean |x_d| and kurtosis of the residual stream that enters that MLP. We fixed the outlier set before any KL was computed: the dimensions with mean |x_d| above 5 times the median, with at least 2 and at most 16 dimensions.
4. We built four rotation types, 20 seeds each. All rotations keep the all-ones vector fixed, so layer norm centering and scale do not change.
   - Full: a Haar rotation of all dimensions.
   - Fixed outliers ("nonout"): the outlier dimensions stay, the rest get a Haar rotation.
   - Outliers only ("out"): only the outlier dimensions get a Haar rotation among themselves.
   - Fixed random ("randfix"): the same number of random non-outlier dimensions stay, the rest get a Haar rotation.
5. For each hit and basis, we made the 90% cut, patched the neuron in the unrotated model and measured KL.
6. We computed A_T, S and their 95% bootstrap CIs. Each bootstrap draw resamples hits and rotation seeds.
7. Second test: we fixed sets of size k = 1, 2, 4, 8, 16, 32, chosen by top mean |x_d| or by top kurtosis. The random control used k dimensions from outside the mean |x| top 32. We also ran checks F and C.

Why rotate activations and not weights: the per-dimension terms depend only on R w and R n, and the patch uses the unrotated model. Check F builds the full weight-rotated model once, to show that the rotated basis gives the same function.

Exact settings:

- Model: GPT-2 small (HF `gpt2`), plain-torch port with layer norm weights folded into the readers.
- Neurons (random draw with numpy seed equal to the layer number):
  - Layer 1: 84, 106, 263, 440, 762, 788, 837, 954, 1255, 1297, 1444, 1563, 1687, 1975, 2307, 2517, 2537, 2661, 2902, 2904.
  - Layer 5: 3, 69, 138, 149, 165, 401, 457, 851, 874, 1174, 1252, 1433, 1575, 1750, 1927, 2047, 2458, 2469, 2998, 3069.
  - Layer 9: 40, 81, 349, 876, 1286, 1343, 1844, 1967, 2041, 2192, 2211, 2379, 2449, 2637, 2657, 2803, 2804, 2817, 2839, 2935.
- Rotation seeds: 1 to 20 per type (first test), 1 to 10 per type (sweep). Random fixed set seed: rotation seed + 500.
- Bootstrap: 2,000 draws, seed 0.
- Setup checks (first test): the folded port matches Hugging Face GPT-2 in float64 with max abs log-prob error 6.6e-13. Patching a neuron with its own value changes log-probs by at most 2.3e-4 (float32).

## Results

### The trained basis advantage replicates on 60 neurons

A full rotation raises the mean cut KL 3.1 to 3.8 times in all three layers (Q0 pass, 3 of 3). All 20 full rotations are worse than the trained basis in every layer. All 60 neurons have a higher full-rotation KL than trained-basis KL.

| layer | mean KL, trained basis (nats) | full rotation cost A_full | KL factor, exp(A_full) (derived) |
|---|---|---|---|
| 1 | 6.7e-5 | 1.338 [1.232, 1.439], 95% bootstrap CI | 3.81 |
| 5 | 7.7e-5 | 1.297 [1.177, 1.419] | 3.66 |
| 9 | 1.05e-4 | 1.121 [1.059, 1.185] | 3.07 |

The cost column is a log ratio, so 1.3 means a KL about 3.7 times larger.

### Fixing the outlier set removes most of the cost, random dimensions remove almost none

The outlier sets have 13, 7 and 5 dimensions:

- Layer 1: 64, 87, 101, 266, 288, 326, 373, 393, 447, 480, 640, 745, 756. The largest dimension has 32.9 times the median mean |x_d|.
- Layer 5: 64, 87, 266, 326, 373, 393, 447.
- Layer 9: 64, 266, 373, 447, 481.
- The top kurtosis dimensions (for example 590, 554 and 62 in layer 1) do not overlap these sets. The two criteria pick different dimensions.

| layer | share removed by fixed outliers, S | cost with outliers only rotated, A_out / A_full | cost with random dims fixed, A_randfix / A_full |
|---|---|---|---|
| 1 | 0.776 [0.715, 0.846] | 0.001 [-0.037, 0.044] | 0.979 [0.907, 1.054] |
| 5 | 0.750 [0.653, 0.851] | 0.026 [0.006, 0.047] | 0.961 [0.878, 1.059] |
| 9 | 0.588 [0.546, 0.626] | -0.015 [-0.033, -0.001] | 0.977 [0.927, 1.031] |

Each row reads as follows. Fixing the outliers removes 59% to 78% of the cost (Q1 pass, 3 of 3). Fixing the same number of random dimensions leaves 96% to 98% of the cost (Q3 pass, 3 of 3). The main claim passes. Rotating only the outlier dimensions among themselves costs nothing (Q2 fail, 0 of 3). So the advantage comes from keeping the outliers apart from the other dimensions, not from their exact axes. The remaining cost with fixed outliers (A_nonout 0.30, 0.33, 0.46) stays above 0, largest in layer 9.

### Larger sets of high-magnitude dimensions remove almost all of the cost, kurtosis sets do not

![S against set size per layer](images/privileged_basis_sweep.png)

*Share of the full rotation cost removed (S) against the number k of fixed dimensions, with 95% bootstrap CI bands. In all three layers, the top mean |x| set rises to 0.94 to 0.95 at k = 32, while random sets stay near 0 and kurtosis sets reach at most 0.30. The dashed line is the 0.9 pass line of S1.*

Read each panel from left to right: a higher line means the fixed set explains more of the advantage. The mean |x| curve rises smoothly with k and does not jump at one set size.

- Function check F passes. The weight-rotated model differs from the unrotated model by at most 5.7e-13 (full), 1.2e-12 (fixed outliers), 2.6e-13 (outliers only) and 7.4e-13 (fixed random) in log-probability.
- Reproduction check C passes. The recomputed mean KL equals the first-test value, relative difference 0.0, in all 3 layers.
- With seeds 1 to 10, A_full is 1.287 [1.174, 1.393] (layer 1), 1.322 [1.191, 1.463] (layer 5) and 1.128 [1.044, 1.212] (layer 9).
- S1 fails by its rule. Only layer 9 at k = 32 has a lower bound above 0.9 (0.901). Layer 1 at k = 32 reaches 0.887, and layer 5 reaches 0.897 at k = 16 and 0.872 at k = 32.
- S2 fails. The best kurtosis lower bound is 0.233 (layer 9, k = 32). The top-32 sets by mean |x| and by kurtosis share only 4, 4 and 6 dimensions.
- The random control keeps 95% to 103% of the full cost at every k (S from -0.035 to 0.068).

## Worked example

Layer 9 neuron 2379 shows a case that goes against the layer mean. Its values are means over its 50 hits and 20 seeds (all derived from the per-hit KL file):

1. Trained basis: KL 2.08e-4 nats.
2. Full rotation: KL 6.51e-4 nats, 3.13 times larger. Its cost is log 3.13 = 1.14.
3. Fixed outliers (64, 266, 373, 447, 481): KL 4.33e-4 nats, 2.08 times larger. Its cost is log 2.08 = 0.73.
4. Share removed: S = 1 - 0.73 / 1.14 = 0.36.
5. Outliers only rotated: KL 1.79e-4 nats, 0.86 times the trained basis (derived), so no cost. Fixed random dimensions: KL 6.47e-4 nats, almost the full cost.

For this neuron, the 5 outliers remove only 36% of the cost, against 59% for the layer 9 mean. Per neuron, S in layer 9 ranges from 0.36 to 1.19 (derived). The control pattern is the same as the mean: rotating only the outliers costs nothing, and fixing random dimensions removes nothing.

## What this means

The trained GPT-2 residual basis is privileged for per-dimension cuts, and dimensions with a large mean |x| carry this privilege. The effect spreads over about 16 to 32 dimensions, not over the 5 to 13 found by the first-test rule. The cap of 16 and the 5 times median rule understated the outlier share. Kurtosis does not define the relevant dimensions. By the pre-registered rule, we cannot say "outliers only". We can say that fixing the top 32 mean |x| dimensions removes 94% to 95% of the log cost (lower bounds 0.87 to 0.90).

For the project, this means per-dimension cuts of the residual stream depend on the basis. A circuit found dimension by dimension is partly a property of the trained basis. Earlier work already shows a privileged basis (the run reviews also name QuaRot and SpinQuant, two rotation-based quantization methods). The new part is narrow: circuit cuts depend on it, and magnitude matters more than kurtosis.

The basis question continues in [Exp-rotation-tail](Exp-rotation-tail) and [Exp-topk-basis](Exp-topk-basis).

## Limits

- Absolute KL values are small, about 1e-4 nats in the trained basis. The result matters for per-dimension circuit methods, not for model output in general.
- One model (GPT-2 small), three layers, 20 neurons per layer, one cut rule (90%) and one ablation (mean).
- S1 fails by a small margin in two layers. A basis effect outside the top 32 mean |x| dimensions may remain.
- The first notebook has a broken function check. It prints 21.67 instead of about 1e-12. Its key filter matched the attention output biases and not the attention output weights. The experiment never runs a rotated model, so results do not change. Check F in the second notebook replaces it.
- The first full run started after a laptop crash killed the first attempt after a smoke run. The resumed run used the unchanged code. Smoke numbers are not used.
- The sweep used 10 seeds per type instead of 20, to save compute.
- In layer 9, rotating only the outliers lowers the cost slightly (A_out CI [-0.036, -0.001]). The run doc does not explain this.

## Run details

- Date: 2026-11-16 (both tests).
- Hardware: Mac (chip and memory not recorded). Colab not used.
- Wall time: not recorded.
- Ledger: C31 and its round-3 update in `docs/thesis/ledger.md`.
- Run doc: `docs/thesis/runs/privileged_basis.md`.
- First test: notebook `experiments/privileged_basis/privileged_basis.ipynb`, code `playground/privileged_basis/` (`build.py`, `cells.py`), data `playground/privileged_basis/figdata/` (`kl.npz`, `outlier_stats.npz`, `summary.json`).
- Sweep: notebook `experiments/privileged_basis/privileged_basis_round3.ipynb`, code `playground/privileged_basis/round3/cells3.py`, data `playground/privileged_basis/round3/figdata/` (`sweep_partial.npz`, `confirm_kl.npz`, `summary.json`).
- Figure script: `playground/privileged_basis/plot_wiki_sweep.py`.
