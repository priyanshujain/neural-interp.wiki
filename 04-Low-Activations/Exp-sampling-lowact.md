# Exp-sampling-lowact: hit sampling and low activations in GPT-2 small

## Summary

- What: we compared activation sampling with attribution sampling, and measured the ablation effect of low activations.
- Verdict: partly supported. Low activations carry signal, but attribution sampling does not win at equal size, and the cut choice matters.
- Lesson: a "top X%" statement about a neuron depends on the cut, and KL shares over masks do not add.

Status: partly supported. Ledger: C23. Round: 1. Date: 2026-11-15 to 2026-11-16.

## What we set out to do

Mode clustering works on the "hits" of a neuron, its strongest activations. We asked two questions. Does a sample chosen by attribution differ from a sample chosen by activation, and does it explain more of the effect? Do the many small activations below the hit cut carry any causal effect? A third question tested if the result depends on the cut method.

## Hypothesis

Pre-registered thresholds, mean ablation primary:

- 1a: the activation and attribution samples differ if the median Jaccard over neurons is below 0.5.
- 1b: attribution sampling covers more KL if the paired difference (size-matched attribution coverage minus activation coverage) has a bootstrap 95% CI above 0 in each layer.
- 2: low activations carry signal if the mean low share at the p90 cut has a CI lower bound of at least 0.10 in a layer. They are negligible if the upper bound is below 0.05.
- 3: the cut methods agree if the median pairwise Jaccard of high sets is at least 0.5 for every pair, and the mean low share differs by less than 0.10 between any two cuts.

"Raw range" as a cut is our own reading of an undefined term in the task.

## Experiment design

- Model: GPT-2 small, MLP neurons of layers 1 and 5. The activation `a` is the post-GELU value.
- Units: per layer, the top 50 neurons by first-order mean-ablation damage (C15 and C17 arrays), and 50 random neurons from the rest (numpy seed 0). Total 200 neurons.
- Data: WikiText-103 train, 1M tokens in 128-token windows, 80/20 document split with seed 0. Neuron means come from 400 fit windows. The eval set is 32 test windows (4,096 tokens).
- Ablation: mean ablation is primary, zero ablation is secondary.
- Metric: score of a mask = mean over all 4,096 positions of KL(clean || ablated). Coverage = score(mask) / total KL.
- Cuts: kneedle (`elbow_index`), p90, p97.5, raw range (`min + 0.5 * (max - min)`).
- Control: a random token set with the size of the activation sample.
- Statistics: bootstrap over neurons, 2,000 resamples, seed 0, percentile 95% CI.

## Implementation

The activation sample is kneedle over the positive activations (`ElbowSelector(side="positive")`). The attribution sample uses integrated gradients (IG) of the summed next-token loss for the neuron activation. IG uses 16 midpoint steps from the ablation baseline to the real activation, at all positions at once. Per token, `attr_t = (a_t - b) * mean_alpha dL/da_t`. The size-matched sample takes the top n tokens by |attr|, with n the activation sample size.

For part 2, the deviation is `dev_t = |a_t - b|`. The low region is dev below the cut. Low share = score(low mask) / total KL.

Code and notebook: experiments/sampling_lowact/sampling_lowact.ipynb, playground/sampling_lowact/cells_colab.py, playground/sampling_lowact/cells.py. Compute: Colab T4, 108 minutes for 200 neurons. A 4-neuron local test on Mac MPS took about 85 s per neuron.

## Results

Part 1, activation against attribution sampling:

| Baseline, layer | Jaccard (median) | act cover | attr cover | attr top-n cover | random cover | top-n minus act |
|---|---|---|---|---|---|---|
| mean, L1 | 0.184 | 0.487 [0.444, 0.528] | 0.585 [0.540, 0.635] | 0.504 [0.465, 0.546] | 0.051 [0.039, 0.066] | 0.017 [-0.017, 0.054] |
| mean, L5 | 0.220 | 0.552 [0.516, 0.587] | 0.576 [0.542, 0.609] | 0.468 [0.435, 0.501] | 0.023 [0.019, 0.027] | -0.084 [-0.097, -0.070] |
| zero, L1 | 0.176 | 0.440 [0.402, 0.481] | 0.530 [0.483, 0.583] | 0.455 [0.413, 0.503] | 0.046 [0.037, 0.056] | 0.015 [-0.021, 0.058] |
| zero, L5 | 0.192 | 0.428 [0.386, 0.468] | 0.429 [0.393, 0.465] | 0.353 [0.316, 0.391] | 0.021 [0.017, 0.025] | -0.075 [-0.085, -0.065] |

Median sample sizes (mean baseline): activation 129 (L1) and 95 (L5) of 4,096 tokens. Attribution kneedle: 198 and 192. Both samples cover 10 to 25 times more KL than a random set of equal size.

Part 2, low activations:

| Baseline, layer | low share, p90 | high share, p90 | low + high, p90 | low share, kneedle |
|---|---|---|---|---|
| mean, L1 | 0.378 [0.328, 0.431] | 0.731 [0.685, 0.778] | 1.109 [1.068, 1.159] | 0.346 [0.303, 0.392] |
| mean, L5 | 0.267 [0.240, 0.297] | 0.824 [0.791, 0.856] | 1.091 [1.072, 1.113] | 0.293 [0.266, 0.324] |
| zero, L1 | 0.435 [0.385, 0.485] | 0.659 [0.611, 0.708] | 1.094 [1.051, 1.144] | 0.416 [0.362, 0.468] |
| zero, L5 | 0.451 [0.409, 0.496] | 0.619 [0.572, 0.663] | 1.070 [1.044, 1.100] | 0.518 [0.461, 0.574] |

Per token, the high region is denser. In mean, L1, 410 high tokens give 0.73 of total KL and 3,686 low tokens give 0.38. That is about 17 times more KL per token.

Part 3, cut robustness (mean baseline):

| Layer | median high n: p90, knee, p97.5, raw | low share: p90, knee, p97.5, raw | median Jaccard p90-knee | other pairs |
|---|---|---|---|---|
| L1 | 410, 420, 103, 62 | 0.378, 0.346, 0.553, 0.611 | 0.764 | 0.15 to 0.44 |
| L5 | 410, 380, 103, 38 | 0.267, 0.293, 0.427, 0.610 | 0.666 | 0.09 to 0.36 |

Verdicts:

| Threshold | Result |
|---|---|
| 1a, samples differ | pass, median Jaccard 0.18 to 0.22 |
| 1b, attribution covers more KL at equal size | fail, L1 no difference, L5 reversed |
| 2, low region carries signal | pass, mean 0.27 to 0.38, zero 0.44 to 0.45 |
| 3, cut methods agree | fail, only kneedle and p90 agree |

Exploratory split: in L1 top-50 neurons, top-n minus act is 0.082 [0.024, 0.149]. In L1 random neurons it is -0.047 [-0.068, -0.025]. Total mean-ablation KL per neuron: min 5.4e-06, median 4.6e-05, max 0.039 nats per token.

## Deviations and bugs

- The Colab notebook could not import `neural_interp`. It holds the 200 neuron indices as constants and a copy of `elbow_index`.
- Crash: layer-1 neuron 2765 (random group) has no positive activation on the eval tokens. The activation kneedle crashed on an empty list after 97 neurons. Fix: an empty positive set gives an empty sample. A temporary recovery cell skipped the 97 finished neurons. The layer-1 output shows two passes.
- The recovery cell has no `%%time` line.
- Position 127 of each window has no next-token target, so its IG attribution is 0.

## What we learned

Low activations carry a real total effect, but little per token. The round-1 review named four flaws. Effects sat near the noise floor, with a median total KL of 4.6e-05 nats on only 4,096 tokens. Random neurons added mostly floor values. Low plus high shares summed to 1.07 to 1.11, so "0.38 of the effect" is ambiguous. Test 1b mixed objectives: IG on loss, scored by KL. That mismatch can explain the layer-5 fail. The cut result is robust in one sense: a p97.5 cut, as in the Goodfire sparsity test, leaves about half of the effect outside the kept set.

## Follow-ups

The review asked for a rerun with top-damage neurons only, a noise floor, at least 32k tokens, IG on KL and a Shapley split. That is [Exp-lowact-rerun](Exp-lowact-rerun).
