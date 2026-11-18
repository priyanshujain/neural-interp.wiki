# Do weak activations still matter when we change the ablation baseline?

An earlier run showed that weak activations of a GPT-2 small neuron carry a real part of its effect. That run used mean ablation only, and mean ablation could create this result by itself. We repeat the measurement under mean, zero and resample ablation, on two data splits. For the 50 most damaging neurons per layer, the 90% of positions nearest the baseline hold 0.207 to 0.309 of the neuron's effect. The pre-registered test passes in all 12 cells (3 ablation types, 2 layers, 2 splits). So the per-neuron result does not depend on mean ablation, but a later check shows that it does not hold for the summed effect of a layer.

![Per-neuron low share under three ablation types](images/lowact_baselines_share_by_type.png)

*Each dot is one neuron (data seed 0): blue for the 50 top-damage neurons, orange for 35 random neurons. Black bars are group means. The top-neuron means stay above 0.2 in both layers and under all three ablation types. Single neurons range from below 0 to about 0.85. The dashed line at 0.15 is the pass threshold, which applies to the lower CI bound of the top-group mean, not to single neurons.*

## Background

GPT-2 small is a 12-layer transformer. Each layer has a multilayer perceptron (MLP) block with 3,072 neurons. A neuron's activation `a` is its value after the GELU nonlinearity, at the input of the MLP output projection. GELU never outputs less than about -0.17. For the 100 top-damage neurons, 74% (layer 1) and 78% (layer 5) of positions fall between -0.17 and 0 on average (derived from saved activations).

To ablate a neuron at a position, we replace its activation `a_t` with a replacement value `r_t`. The effect of the ablation is v(S): we replace the activation at the positions in set S only. Then we take the mean, over all 32,768 evaluation positions, of the KL divergence (Kullback-Leibler divergence, in nats per position, where a nat is the natural-log unit of information) from the clean next-token distribution to the ablated one.

We sort positions by their distance from the baseline, `dev_t = |a_t - r_t|`. A cut splits them in two sets. The high set H holds the positions at or above the cut. The low set L holds the rest. Ablation effects do not add exactly, so v(L) + v(H) is not v(all). We split the effect with the two-player Shapley value: the low part is phi_L = 0.5 (v(L) + v(all) - v(H)). The **low share** is s_L = phi_L / v(all). It is the fraction of the neuron's effect that comes from positions near the baseline.

We use three cuts: p90 (H is the 10% of positions farthest from the baseline), p97.5 (H is the top 2.5%), and kneedle (the knee of the sorted deviation curve). At p97.5, s_L is the effect that a sample of only the top 2.5% of positions misses.

A **top-damage neuron** is a neuron whose ablation hurts the model most, by the damage score of the first round of this project (the parent run doc defines it). The parent run [Exp-lowact-rerun](Exp-lowact-rerun) took the top 50 per layer in layers 1 and 5. Under mean ablation, the 90% of positions nearest the mean held 0.269 [0.206, 0.333], 95% bootstrap CI, of the effect in layer 1 and 0.207 [0.166, 0.253] in layer 5. A review then said that this result can come from mean ablation itself: positions near the mean get small patches by construction.

## Question and prediction

Hypothesis: for top-damage neurons, positions near the baseline hold a real part of the effect under any of the three ablation types. One cell is one ablation type, one layer and one data split, so there are 12 cells. All 12 must pass.

- Low share at p90 (primary): the mean s_L at p90 has a lower CI bound of at least 0.15. This tests that the 90% of positions nearest the baseline hold at least 15% of the effect.
- Sample miss at p97.5 (primary): the mean s_L at p97.5 has a lower CI bound of at least 0.30. This tests that a sample of the top 2.5% of positions misses at least 30% of the effect.
- Noise floor: a neuron counts only if v(all) is at least 10 times the larger of two floors. This removes neurons whose effect is noise.

A random group of neurons gets the same tests, but only as a description. No claim depends on it.

## Method

1. Data. We use WikiText-103 train, 1M tokens, in 128-token windows. Documents go 80/20 into a fit set and a test set. The baseline mean comes from the first 400 fit windows. The evaluation set is the first 256 test windows (32,768 tokens) of a random order.
2. Second split. Split seed 0 is the parent run's data. Split seed 1 uses seed 1 for the document split and the evaluation order. Both splits come from the same 1M tokens, so they share documents. Seed 1 tests the split, not new text.
3. Ablation types. Each type gives a different false explanation a chance to show.
   - Mean ablation: `r_t` is the neuron's fit mean b. This is the parent run's baseline.
   - Zero ablation: `r_t = 0`. This baseline is not near the bulk of the activations by construction.
   - Resample ablation: `r_t` is the same neuron's clean activation at another evaluation position. One random permutation per split, shared by all neurons, with no position mapped to itself. This baseline comes from real data, not from a summary value.
   Each type uses its own `dev_t` for the cuts. So the low set is a different set of positions for each type.
4. Neurons. The top group is the parent run's 50 top-damage neurons per layer. The random group is 50 other neurons per layer, drawn with a fixed seed. The random group checks if the pattern is special to top-damage neurons.
5. Noise floor. Per layer and split, we measure two floors. The first is the KL with a hook that changes nothing. The second is a 10% random mask of mean ablation on a null neuron, the neuron with the lowest damage (layer 1: 588, layer 5: 416).
6. Reuse. The seed-0 mean-ablation top-group values are the parent run's saved results. Before the main run, we recomputed layer 1 neuron 342 on the new hardware. It gave v(all) = 1.9457034628e-04 nats, equal to all printed digits.

Top group, layer 1: 342, 220, 3018, 962, 125, 73, 1675, 2519, 1288, 1303, 2882, 2324, 824, 879, 79, 3071, 1523, 2730, 2971, 590, 432, 2696, 632, 57, 1524, 2424, 1263, 3037, 1271, 1013, 2143, 2067, 1886, 1825, 858, 2006, 880, 2537, 1823, 1462, 2397, 968, 2846, 278, 139, 416, 2981, 2956, 1571, 2553.

Top group, layer 5: 464, 506, 1888, 1878, 2070, 303, 2087, 33, 345, 1121, 2920, 2362, 1790, 2720, 1145, 1531, 432, 2073, 312, 1096, 866, 1907, 1057, 2807, 2715, 1866, 2526, 1245, 93, 2728, 1753, 120, 2603, 2473, 359, 2201, 81, 3016, 2874, 1553, 2538, 1296, 2903, 815, 2224, 422, 649, 29, 2796, 2180.

Random group that ran (35 per layer, seed 0 only), layer 1: 8, 16, 24, 49, 67, 88, 103, 124, 230, 247, 274, 382, 532, 537, 790, 815, 843, 918, 933, 1200, 1234, 1295, 1472, 1529, 1547, 1614, 1652, 1656, 1690, 1703, 1841, 1891, 1921, 1925, 1968. Layer 5: 8, 16, 24, 51, 68, 88, 104, 126, 229, 246, 273, 383, 536, 541, 792, 818, 845, 918, 933, 1201, 1235, 1294, 1470, 1525, 1544, 1611, 1649, 1653, 1686, 1699, 1837, 1889, 1920, 1924, 1967. The other 15 drawn neurons per layer did not run (see Limits).

Exact settings:
- Model: Hugging Face `gpt2`, fp32 without TF32, batch 64.
- Evaluation: 256 windows of 128 tokens, 32,768 positions per split.
- Random group draw: `np.random.default_rng(0).choice` from neurons outside the top 50 and the null neuron, without replacement.
- Null-neuron floor: mask seeds 0, 1, 2.
- Bootstrap: over neurons, 2,000 resamples, seed 0, percentile 95% CI.
- No integrated gradients in this run.

## Results

### The noise floor passes in every cell

The no-change hook gives KL 0.0 in all four (layer, split) pairs. The null-neuron floor is 2.44e-09 (layer 1) and 8.26e-08 (layer 5) nats for split seed 0, and 1.03e-09 and 8.39e-08 for split seed 1. No neuron fails in any cell. The smallest top-group v(all) is 1.65e-05 nats (split seed 1, mean, layer 1). The smallest random-group v(all) is 9.16e-08 nats (layer 1, mean), 37 times the layer-1 floor.

### The low share passes in all 12 cells

Top 50 neurons per layer, mean s_L over neurons with its 95% bootstrap CI, median in round brackets.

| split seed | ablation | layer | low share at p90 [CI] (median) | low share at p97.5 [CI] (median) | pass |
|---|---|---|---|---|---|
| 0 | mean | 1 | 0.269 [0.206, 0.333] (0.231) | 0.533 [0.460, 0.603] (0.554) | yes |
| 0 | mean | 5 | 0.207 [0.166, 0.253] (0.175) | 0.455 [0.396, 0.514] (0.519) | yes |
| 0 | zero | 1 | 0.269 [0.214, 0.327] (0.226) | 0.545 [0.476, 0.612] (0.560) | yes |
| 0 | zero | 5 | 0.283 [0.231, 0.340] (0.239) | 0.513 [0.457, 0.566] (0.516) | yes |
| 0 | resample | 1 | 0.309 [0.253, 0.367] (0.328) | 0.631 [0.571, 0.684] (0.687) | yes |
| 0 | resample | 5 | 0.240 [0.199, 0.281] (0.237) | 0.566 [0.512, 0.615] (0.614) | yes |
| 1 | mean | 1 | 0.271 [0.207, 0.336] (0.254) | 0.535 [0.462, 0.605] (0.560) | yes |
| 1 | mean | 5 | 0.211 [0.167, 0.258] (0.167) | 0.454 [0.394, 0.513] (0.499) | yes |
| 1 | zero | 1 | 0.272 [0.216, 0.331] (0.243) | 0.548 [0.480, 0.613] (0.558) | yes |
| 1 | zero | 5 | 0.285 [0.233, 0.343] (0.254) | 0.511 [0.453, 0.567] (0.519) | yes |
| 1 | resample | 1 | 0.306 [0.249, 0.365] (0.311) | 0.626 [0.568, 0.679] (0.665) | yes |
| 1 | resample | 5 | 0.240 [0.198, 0.281] (0.226) | 0.562 [0.507, 0.613] (0.615) | yes |

The smallest p90 lower bound is 0.166 (seed 0, mean, layer 5), above 0.15. The smallest p97.5 lower bound is 0.394 (seed 1, mean, layer 5), above 0.30. The second split changes no mean by more than 0.006 (derived; the largest change is resample, layer 1, p97.5). The run doc says 0.004, which the saved values do not support. Zero ablation gives about the same share as mean ablation in layer 1 and a larger share in layer 5 (0.283 against 0.207). At p90, resample gives the largest share in layer 1, and zero gives the largest in layer 5.

The kneedle cut gives similar values. Top group, split seed 0, mean s_L in layers 1 and 5: mean 0.255 and 0.207, zero 0.257 and 0.296, resample 0.213 and 0.183. Split seed 1 is within 0.017 of seed 0 (derived). Under resample the kneedle cut puts more positions in H (median 4,068 to 4,591, against 3,277 for p90), so its low share is smaller.

### A high position still carries 18 to 42 times the effect of a low one

The low share is a total over many positions. Per position, the effect ratio rho is (high share per high position) / (low share per low position). Median rho at p90, top group, split seed 0, layers 1 and 5:

| ablation | layer 1 | layer 5 |
|---|---|---|
| mean | 20.6 | 41.9 |
| zero | 24.1 | 25.5 |
| resample | 18.5 | 29.7 |

Split seed 1 gives 19.9 and 38.4 (mean), 20.9 and 24.8 (zero), 20.0 and 30.9 (resample). So each strong position matters much more, but there are 9 times as many weak positions (derived: 90% against 10%). Under mean and zero ablation, 1 to 4 neurons per cell have phi_L below 0 at p90. Under resample, none do.

### Other measures

Non-additivity is (v(L) + v(H)) / v(all) - 1 at p90. It shows how far the two parts are from adding up. Split seed 0, layers 1 and 5: mean 0.132 [0.072, 0.199] and 0.080 [0.059, 0.102], zero 0.141 [0.066, 0.230] and 0.074 [0.049, 0.099], resample 0.054 [0.017, 0.094] and -0.024 [-0.034, -0.015]. Resample ablation is closest to additive.

Median top-group v(all), split seed 0, layers 1 and 5, in nats per position: mean 1.10e-04 and 9.88e-05, zero 1.14e-04 and 1.06e-04, resample 3.00e-04 and 1.65e-04.

### Random neurons show the same pattern

Random group, split seed 0, 35 neurons per layer, description only.

| ablation | layer | median v(all) (nats) | low share at p90 [CI] (median) | low share at p97.5 [CI] (median) | median rho at p90 |
|---|---|---|---|---|---|
| mean | 1 | 1.90e-05 | 0.330 [0.262, 0.395] (0.433) | 0.501 [0.404, 0.591] (0.663) | 11.8 |
| mean | 5 | 3.19e-05 | 0.208 [0.158, 0.264] (0.138) | 0.379 [0.307, 0.454] (0.352) | 56.2 |
| zero | 1 | 2.34e-05 | 0.488 [0.439, 0.533] (0.483) | 0.664 [0.606, 0.718] (0.711) | 9.6 |
| zero | 5 | 4.81e-05 | 0.507 [0.442, 0.570] (0.543) | 0.647 [0.578, 0.708] (0.696) | 7.6 |
| resample | 1 | 3.46e-05 | 0.325 [0.261, 0.387] (0.436) | 0.551 [0.457, 0.640] (0.718) | 11.7 |
| resample | 5 | 5.42e-05 | 0.223 [0.178, 0.272] (0.175) | 0.465 [0.393, 0.540] (0.488) | 42.4 |

All six random cells also clear the thresholds. Random neurons have 2.2 to 8.7 times smaller median v(all) than top neurons (derived from the two tables). In layer 1, their low share is larger than the top group's under all three types. Under zero ablation, the random low share is about 0.5 in both layers. In layer 5 under mean and resample, the median is below the mean (0.138 and 0.175), so a few neurons lift the mean. In layer 1 under mean ablation, the random neurons split in two groups (derived from saved per-neuron values): 12 of 35 lie between 0.02 and 0.10, and 23 lie between 0.23 and 0.57. The figure shows this gap.

### Zero ablation adds a constant shift

Zero ablation sets a neuron to 0, but its typical weak activation is slightly below 0. The fit mean b of the top neurons has a median of 0.008 (layer 1) and -0.015 (layer 5), and ranges from -0.09 to 0.20 (layer 1) and -0.06 to 1.87 (layer 5) (derived from saved values). So b is not near -0.05 for most top neurons. The offset is small for them, and zero and mean ablation give the same layer-1 share (0.269). The random group gives zero ablation a larger share (about 0.5, against 0.2 to 0.33 under mean). The offset may explain part of this, but this run does not test it. Zero ablation therefore cannot carry a claim about weak activations alone.

### A post hoc check: the summed effect of a layer

A review asked a second question after the run: what share of the summed effect of all 50 neurons comes from weak positions? This is the weighted share, sum of phi_L over neurons divided by sum of v(all). It comes from the child run [Exp-lowact-weighted](Exp-lowact-weighted), on the same saved results. At p90, split seed 0, it is 0.019 (mean), 0.025 (zero) and 0.083 (resample) in layer 1, and 0.110, 0.493 and 0.170 in layer 5. The child run reports split seed 1 within 0.025 of seed 0. In layer 1, one neuron (2730) holds 0.456 of the summed v(all) and has almost no low-region effect. So the weighted point estimate is small in layer 1, even though the per-neuron mean is 0.27 to 0.31. The 95% CIs are wide (for example 0.083 [0.054, 0.250] for resample in layer 1), and the child run's pre-registered thresholds failed.

## Worked example

Layer 1 neuron 2730 has the largest v(all) of the 50 top neurons in layer 1, and its low share at p90 is near zero (derived: 3rd lowest of 50). It goes against the group mean. Its values, split seed 0:

| ablation | v(all) (nats) | low share at p90 | low share at p97.5 |
|---|---|---|---|
| mean | 0.0377 | -0.004 | 0.317 |
| zero | 0.0431 | -0.003 | 0.338 |
| resample | 0.0620 | 0.053 | 0.565 |

1. Its v(all) under mean ablation is 0.0377 nats, about 340 times the layer-1 median of 1.10e-04 (derived).
2. At p90, the 90% of positions nearest the baseline give a share near zero under mean and zero ablation. All of its effect sits in the top 10%.
3. At p97.5, the low share rises to 0.317 to 0.565. So the top 2.5% of positions alone does not hold all of its effect; positions between the top 2.5% and the top 10% matter.
4. The child run reports its activations: the 50% quantile is -0.106 and the 99% quantile is 2.80. It fires on capitalised word starts after a sentence or heading boundary.

For contrast, layer 1 neuron 342 has a low share at p90 of 0.440 (mean), 0.417 (zero) and 0.461 (resample). Neuron 342 sits above the group median of 0.231 (derived: rank 36 of 50). The group mean of 0.269 averages many neurons between these two. The figure shows that single neurons range from below 0 to about 0.8, so the mean describes the group, not any single neuron.

## What this means

The parent result does not come from mean ablation. Under zero and resample ablation, a typical top-damage neuron still gets 0.21 to 0.31 of its effect from the 90% of positions nearest the baseline. A sample of only the top 2.5% of positions misses 0.45 to 0.63 of it (top group, all 12 cells). So a method that keeps only the strongest activations of a neuron misses a large part of that neuron's effect.

The claim is per neuron. The post hoc check shows that the summed effect of layer 1 sits at strong activations, because one neuron dominates it. "Most of the summed MLP effect of a layer sits at weak activations" is false in layer 1. The weighted share got its own pre-registered test in [Exp-lowact-weighted](Exp-lowact-weighted). The per-neuron claim in a larger model is in [Exp-second-model-lowact](Exp-second-model-lowact).

## Limits

- The random group ran for 35 of 50 neurons per layer, on split seed 0 only. The 4-unit compute cap ended the run. The pre-registration allowed seed 0 only, not fewer neurons.
- One model and two layers.
- Split seed 1 reuses the same 1M tokens with a new document split. It is not a replication on new text.
- Zero ablation mixes a constant offset with real weak-activation effects.
- Resample uses one permutation per split. The variance from the permutation is unknown.
- Each type uses its own deviation for the cuts, so the three types measure slightly different position sets.
- The bootstrap is over neurons, not over text windows.
- Under mean and zero ablation, 1 to 4 neurons per cell have a negative low share, so the share is not a fraction for every neuron.
- The weighted-share result is post hoc here. Its own pre-registered test failed its thresholds because the CIs are wide.

## Run details

- Date: 16 November 2026.
- Hardware: Colab L4 GPU, fp32 without TF32.
- Wall time: about 2 h. The timed slice gave 10 s per neuron and type in layer 1 and 8 s in layer 5.
- Compute: about 3.9 Colab units against a 4-unit cap. The balance went from 194.16 to 189.31, but another runtime was active during the first hour.
- Ledger id: C37.
- Code: `playground/lowact_baselines/build_nb.py`, `analyze.py`, `examples.py`. Figure: `playground/lowact_baselines/plot_wiki.py`.
- Outputs: `playground/lowact_baselines/summary.json`, `figdata/lowact_baselines.npz`, `figdata/neuron_table.json`, `figdata/examples.json`. Checkpoints in R2 `runs/lowact_baselines/ck/` and `playground/lowact_baselines/ck/`.
- Notebook: `experiments/lowact_baselines/lowact_baselines.ipynb`.
- Run doc: `docs/thesis/runs/lowact_baselines.md`.
