# Do a neuron's small activations matter, and does the choice of strong tokens change the answer?

We studied 200 MLP neurons in GPT-2 small, in layers 1 and 5. For each neuron we removed its output on chosen sets of tokens and measured how much the next-token prediction changed. The tokens below the 90th percentile of activation size carry 0.38 (layer 1) and 0.27 (layer 5) of the full effect under mean ablation. At equal size, a sample of tokens chosen by gradient attribution does not explain more of the effect than a sample chosen by activation size. The answer to "how much of the effect sits in the top tokens" changes a lot with the cut rule, so a single cut rule is not a safe basis for such a claim.

## Background

Our project groups the strongest activations of a neuron into clusters. We call these strongest activations the neuron's "hits". The hit set comes from a cut on the sorted activations. This cut throws away most tokens. The run asks if that is safe, and if a different way to choose hits is better.

Terms on this page:

- **Neuron activation**: the value after the GELU of an MLP neuron. The neuron adds this value times its output weight row to the residual stream.
- **Ablation**: we replace the activation with a fixed baseline on a set of tokens (a "mask") and keep it unchanged elsewhere. **Mean ablation** uses the neuron's mean activation on 400 fit windows (the 80% document split of WikiText-103 train, not the test windows). **Zero ablation** uses 0. Mean ablation is the primary baseline.
- **KL score of a mask**: the mean, over all 4,096 evaluation positions, of the Kullback-Leibler divergence KL(clean || ablated) between the next-token distributions. Units are nats per token. **Total KL** is the score when the mask holds all positions.
- **Coverage** (also called **share**) of a mask: its KL score divided by total KL. A share of 0.5 means that ablation on these tokens alone gives half the KL of ablation on all tokens.
- **Deviation** of a token: the absolute distance between its activation and the ablation baseline.
- **High and low tokens**: a cut on the deviation splits tokens into a high region (deviation at or above the cut) and a low region (the rest). The **low share** is the share of the low mask.
- **Kneedle**: a rule that finds the "elbow" of a sorted curve. It takes the point with the largest distance from the straight line between the first and the last value.
- **Integrated gradients (IG)**: an attribution method. It averages the gradient of a loss along a straight path from the baseline to the real activation, and multiplies by the activation minus the baseline. It gives one score per token.
- **Jaccard**: the size of the intersection of two token sets divided by the size of their union. 1 means equal sets, 0 means no common token.

The "top" group neurons come from earlier damage arrays of the project (ledger entries C15 and C17). These arrays rank neurons by first-order mean-ablation damage. This page does not define that damage score further.

## Question and prediction

We asked three questions and set four pass rules before the run. Question 1 has two rules (1a, 1b).

1. **The two samples differ** (1a). The activation sample and the attribution sample differ if the median Jaccard over neurons is below 0.5. This tests if the choice of method changes which tokens count as hits.
2. **Attribution covers more** (1b). Attribution covers more KL if the paired difference (size-matched attribution coverage minus activation coverage) has a 95% bootstrap confidence interval (CI) above 0 in each layer. Size matching removes the advantage of a larger set.
3. **Low tokens carry effect** (2). The low region carries signal if the mean low share at the p90 cut has a CI lower bound of at least 0.10 in a layer. It is negligible if the upper bound is below 0.05. Between these values the result is mixed.
4. **Cut rules agree** (3). The cut rules agree if the median pairwise Jaccard of the high sets is at least 0.5 for every pair, and the mean low share differs by less than 0.10 between any two cuts, in each layer. This tests if the answer to question 3 depends on an arbitrary cut.

## Method

1. We chose units. Per layer we took the top 50 neurons by damage and 50 random neurons from the rest. The random group shows whether the result holds for typical neurons and not only for the strongest ones.
2. We built the data. WikiText-103 train gave 1M tokens in 128-token windows. We split the windows 80/20 by document. Neuron means came from 400 training windows. All measures used 32 test windows (4,096 tokens).
3. For each neuron we built token sets:
   - **Activation sample**: kneedle over the positive activations.
   - **Attribution sample**: kneedle over the absolute IG scores. IG used the summed next-token loss and 16 steps, from the matching baseline to the real activation.
   - **Size-matched attribution sample**: the n tokens with the largest absolute IG score, with n the size of the activation sample.
   - **Random control**: n random tokens (seed equal to the neuron index in the notebook code, the run doc says seed 0). It shows the coverage that any set of that size gets by chance.
   - **High and low regions** under four cuts on the deviation: p90 (the top 10% of tokens), kneedle, p97.5 (the top 2.5%), and "half range" (deviation at least min + 0.5 × (max - min)). The task did not define "raw range". The half-range rule is our reading of it.
4. We computed the KL score of each set under mean and zero ablation.
5. We averaged over neurons per layer and computed bootstrap CIs.

KL does not add over masks. So we also report the low share plus the high share. A sum above 1 means the two regions overlap in effect.

Exact settings:

- Model: GPT-2 small. Layers 1 and 5.
- Random neuron draw: numpy seed 0. Document split: seed 0. Test windows: the first 32 of a seed-0 permutation.
- IG: 16 midpoint steps. Position 127 of each window has no next-token target, so its IG score is 0. KL still counts all 128 positions.
- Bootstrap over neurons: 2,000 resamples, seed 0, percentile 95% CI.

Neuron members:

- Layer 1 top: 342, 220, 3018, 962, 125, 73, 1675, 2519, 1288, 1303, 2882, 2324, 824, 879, 79, 3071, 1523, 2730, 2971, 590, 432, 2696, 632, 57, 1524, 2424, 1263, 3037, 1271, 1013, 2143, 2067, 1886, 1825, 858, 2006, 880, 2537, 1823, 1462, 2397, 968, 2846, 278, 139, 416, 2981, 2956, 1571, 2553.
- Layer 1 random: 8, 16, 24, 49, 67, 88, 103, 126, 230, 247, 274, 382, 532, 537, 789, 814, 843, 918, 932, 1200, 1233, 1295, 1472, 1529, 1546, 1613, 1652, 1655, 1690, 1702, 1841, 1890, 1920, 1925, 1968, 1985, 2041, 2055, 2213, 2224, 2330, 2462, 2479, 2568, 2582, 2610, 2634, 2765, 2839, 2943.
- Layer 5 top: 464, 506, 1888, 1878, 2070, 303, 2087, 33, 345, 1121, 2920, 2362, 1790, 2720, 1145, 1531, 432, 2073, 312, 1096, 866, 1907, 1057, 2807, 2715, 1866, 2526, 1245, 93, 2728, 1753, 120, 2603, 2473, 359, 2201, 81, 3016, 2874, 1553, 2538, 1296, 2903, 815, 2224, 422, 649, 29, 2796, 2180.
- Layer 5 random: 151, 160, 179, 241, 277, 324, 459, 604, 607, 612, 703, 726, 912, 957, 1018, 1117, 1212, 1231, 1257, 1351, 1367, 1454, 1561, 1730, 1735, 1766, 1898, 1926, 1947, 2031, 2049, 2141, 2316, 2330, 2340, 2378, 2394, 2417, 2513, 2609, 2652, 2716, 2718, 2742, 2753, 2843, 2881, 2884, 2932, 3035.

## Results

All values are means over 100 neurons per layer with a 95% bootstrap CI, unless they say median. Total mean-ablation KL per neuron is small: min 5.4e-06, median 4.6e-05, max 0.039 nats per token.

### The activation sample and the attribution sample pick different tokens

The two samples share about a fifth of their tokens. The median Jaccard is 0.18 to 0.22 in every cell, below the 0.5 limit. Rule 1a passes.

### Attribution does not cover more KL at equal size

| Baseline, layer | median Jaccard | activation sample coverage | attribution sample coverage | size-matched attribution coverage | random set coverage | size-matched minus activation |
|---|---|---|---|---|---|---|
| mean, L1 | 0.184 | 0.487 [0.444, 0.528] | 0.585 [0.540, 0.635] | 0.504 [0.465, 0.546] | 0.051 [0.039, 0.066] | 0.017 [-0.017, 0.054] |
| mean, L5 | 0.220 | 0.552 [0.516, 0.587] | 0.576 [0.542, 0.609] | 0.468 [0.435, 0.501] | 0.023 [0.019, 0.027] | -0.084 [-0.097, -0.070] |
| zero, L1 | 0.176 | 0.440 [0.402, 0.481] | 0.530 [0.483, 0.583] | 0.455 [0.413, 0.503] | 0.046 [0.037, 0.056] | 0.015 [-0.021, 0.058] |
| zero, L5 | 0.192 | 0.428 [0.386, 0.468] | 0.429 [0.393, 0.465] | 0.353 [0.316, 0.391] | 0.021 [0.017, 0.025] | -0.075 [-0.085, -0.065] |

Coverage is a fraction of total KL. Brackets hold the 95% bootstrap CI. In layer 1 the CI of the last column includes 0, so the run shows no difference. In layer 5 the size-matched attribution sample covers less. Rule 1b fails. The attribution sample without size matching covers more, but it holds more tokens. Under mean ablation the median sizes are 198 (L1) and 192 (L5) tokens, against 129 and 95 for the activation sample, out of 4,096. The activation sample and the size-matched attribution sample cover 9.5 to 24 times more KL than a random set of equal size (derived from the table: coverage divided by random set coverage).

The split by group goes in opposite directions in layer 1 (mean ablation). For the top 50 neurons the difference is 0.082 [0.024, 0.149]. For the random 50 it is -0.047 [-0.068, -0.025]. This split was exploratory.

### Low tokens carry a large part of the effect

| Baseline, layer | low share, p90 cut | high share, p90 cut | low plus high, p90 cut | low share, kneedle cut |
|---|---|---|---|---|
| mean, L1 | 0.378 [0.328, 0.431] | 0.731 [0.685, 0.778] | 1.109 [1.068, 1.159] | 0.346 [0.303, 0.392] |
| mean, L5 | 0.267 [0.240, 0.297] | 0.824 [0.791, 0.856] | 1.091 [1.072, 1.113] | 0.293 [0.266, 0.324] |
| zero, L1 | 0.435 [0.385, 0.485] | 0.659 [0.611, 0.708] | 1.094 [1.051, 1.144] | 0.416 [0.362, 0.468] |
| zero, L5 | 0.451 [0.409, 0.496] | 0.619 [0.572, 0.663] | 1.070 [1.044, 1.100] | 0.518 [0.461, 0.574] |

Shares are fractions of total KL. Every CI lower bound is far above 0.10, so rule 2 passes in both layers. The sum column is 1.07 to 1.11, so the two regions overlap in effect by 7% to 11%. Per token, the high region is denser. Under mean ablation in layer 1, the median high region holds 410 tokens and gives 0.73 of total KL. The 3,686 low tokens give 0.38. That is about 17 times more KL per token in the high region (derived from mean shares and median sizes: (0.731 / 410) / (0.378 / 3,686) = 17.4).

Random neurons have a larger low share than top neurons at the p90 cut in all four cells. In layer 5 under mean ablation the gap is small (0.280 against 0.255) and the CIs overlap. The largest gap is zero, L5: random 0.573 [0.522, 0.621] against top 0.329 [0.276, 0.383]. Zero ablation gives a larger low share than mean ablation, most in layer 5 (0.451 against 0.267). Under zero ablation, a token with a small nonzero activation counts as low but still changes the output.

### The low share depends on the cut rule

![Per-neuron low share under four cut rules, layers 1 and 5, mean ablation](images/sampling_lowact_low_share_by_cut.png)

*Each dot is one neuron: blue for the 50 top neurons, orange for the 50 random neurons. Each black bar is the mean of one group. Group means rise from 0.26 to 0.41 at p90 and kneedle to 0.55 to 0.68 at half range, in both layers. The spread between neurons is wide at every cut, and a share can exceed 1 because KL does not add over masks.*

| Layer (mean ablation) | median high-set size in tokens: p90, kneedle, p97.5, half range | mean low share: p90, kneedle, p97.5, half range | median Jaccard, p90 and kneedle | median Jaccard, other pairs |
|---|---|---|---|---|
| L1 | 410, 420, 103, 62 | 0.378, 0.346, 0.553, 0.611 | 0.764 | 0.15 to 0.44 |
| L5 | 410, 380, 103, 38 | 0.267, 0.293, 0.427, 0.610 | 0.666 | 0.09 to 0.36 |

Only p90 and kneedle agree. They pick similar sets and their low shares differ by about 0.03 under mean ablation. The p97.5 and half-range cuts keep 4 to 11 times fewer tokens (derived from the median sizes in the table), and the low share rises. The spread of the low share across cuts is 0.27 (L1) and 0.34 (L5) under mean ablation (derived). Rule 3 fails. Zero ablation shows the same pattern: the low share goes from 0.435 (p90) to 0.631 (half range) in L1, and from 0.451 to 0.703 in L5.

A p97.5 cut leaves about half of the ablation effect (0.43 to 0.55 under mean ablation) outside the kept set. The run doc says the Goodfire sparsity test uses a p97.5 cut. This page does not describe that test.

### Verdicts

| Rule | Result |
|---|---|
| The two samples differ (1a) | pass, median Jaccard 0.18 to 0.22 |
| Attribution covers more at equal size (1b) | fail: no difference in L1, reversed in L5 |
| Low tokens carry effect (2) | pass, mean ablation 0.27 to 0.38, zero ablation 0.44 to 0.45 |
| Cut rules agree (3) | fail, only kneedle and p90 agree |

## Worked example

Single neurons differ a lot from the mean. Two layer-1 neurons show the range (mean ablation, values from the per-neuron KL table in the notebook, shares derived).

Neuron 2041 (random group) has a p90 low share close to the layer-1 median (0.433, against a median of 0.42 to 0.43). Its total KL is 2.27e-05 nats per token. The low tokens give a share of 0.433 and the high tokens give 0.555. The activation sample covers 0.441, the size-matched attribution sample covers 0.339, and the random set covers 0.059. Here the low tokens carry almost as much as the top 10%, and attribution does worse than activation.

Neuron 2730 (top group) has the largest total KL of all 200 neurons, 0.039 nats per token. This is about 1,700 times the KL of neuron 2041 (derived). Its p90 low share is 0.003 and its high share is 1.01. At p97.5 its low share is still only 0.205. Here almost all effect sits in the high tokens, against the mean. The size-matched attribution sample covers 0.531 against 0.421 for the activation sample.

The mean low share therefore mixes two kinds of neuron. Strong neurons can put almost all effect in their top tokens. Weak neurons, with total KL near 1e-05 nats, spread a large share over the low tokens. The page cannot tell if that spread is real effect or noise (see Limits).

## What this means

Low activations carry a real total effect, but much less per token than high activations. A cut that keeps only the top tokens of a neuron drops a large part of its effect. The size of that part depends on the cut rule. So a claim of the form "the top X% carries the signal" needs a stated cut and a check under other cuts. Attribution sampling did not cover more KL than activation sampling at equal size in this run.

The run had four weak points: effects near the noise floor, random neurons with very small effects, shares that do not add, and IG on a loss scored by KL. [Exp-lowact-rerun](Exp-lowact-rerun) repeats the test with fixes: top-damage neurons, a noise floor, 32k tokens, IG on KL and a Shapley split.

## Limits

- Total KL per neuron is small (median 4.6e-05 nats per token). Many shares are ratios of small numbers. They are exact for this evaluation set, but the set has only 4,096 tokens from 32 windows. No noise floor was measured.
- The random neurons add mostly small effects. Random neurons have a larger low share than top neurons at the p90 cut, so they raise the mean low share.
- KL does not add over masks. Low and high shares overlap by about 10%, so "0.38 of the effect" has no single meaning.
- IG targets the summed next-token loss, but the score is KL. An IG on KL could cover more. This mismatch can explain the layer-5 fail of rule 1b.
- Layer-1 neuron 2765 (random group) has no positive activation on the evaluation tokens. Its activation sample is empty (size 0).
- The 200 neuron indices are fixed constants in the Colab notebook. The rule that picked them ran locally, outside the notebook.
- One model, two layers.

## Run details

- Date: 15 and 16 November 2026 (run doc).
- Hardware: Colab T4 GPU. Compute units: not recorded.
- Wall time: 108 minutes for 200 neurons. A local 4-neuron test on a Mac (MPS), shared with other jobs, took about 85 s per neuron. The Mac chip and memory are not recorded.
- Ledger id: C23, status "partly supported".
- Run bug: the activation kneedle crashed on neuron 2765 after 97 neurons. The fix gives an empty sample for an empty positive set. The 97 finished rows stayed in memory and the run went on, so the layer-1 cell output shows two passes.
- Notebook: `experiments/sampling_lowact/sampling_lowact.ipynb`.
- Code: `playground/sampling_lowact/cells_colab.py`, `playground/sampling_lowact/cells.py`. Figure: `playground/sampling_lowact/plot_wiki.py` (reads the per-neuron KL table from the notebook output, saved as `playground/sampling_lowact/per_neuron_kl.txt`).
- Run doc: `docs/thesis/runs/sampling_lowact.md`.
