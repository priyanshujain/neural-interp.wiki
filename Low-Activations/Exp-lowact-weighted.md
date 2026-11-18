# Do weak activations still matter when we weight each neuron by its effect size?

Earlier runs showed that a typical high-effect MLP neuron in GPT-2 gets 0.21 to 0.31 of its effect from its weakest 90% of positions. This run asks the same question for a whole layer: we sum the effect over 50 neurons, so big neurons count more. We used saved data from GPT-2 small and GPT-2 medium and made no new forward passes. In the early layers the weighted share from the weakest 90% of positions is only 0.019 to 0.083. One or two neurons hold most of the layer effect, and at p90 those neurons act almost only at strong activations. The confidence intervals are wide, so all three pre-registered tests fail, and the result is a point estimate only.

![Two panels. Panel a: cumulative share of summed effect against neuron rank for six cells. Panel b: weighted share with CI and per-neuron mean share for six cells.](images/lowact_weighted_share.png)

*Panel a: in the early layers (blue), the top 3 neurons hold 0.79 to 0.84 of the summed effect (derived). In the later layers (gray), the effect is spread over many neurons. Line style marks the ablation kind and model: solid is small mean, dotted is small resample, dashed is medium mean. Panel b: in the early layers the weighted share W (blue dots) is far below the per-neuron mean share (gray squares). The dotted line is the 0.15 threshold of the tests.*

## Background

A cell is one layer, one model and one ablation kind. "Small L1" means GPT-2 small, layer 1. "Medium L2" means GPT-2 medium, layer 2. An MLP neuron in GPT-2 has one scalar activation `a` per token position: the value after the GELU, before the output projection. Most interpretability work explains a neuron by its strongest activations. A "low activation" in this project is a position where `a` is near the ablation baseline, defined below. The question is how much of a neuron's effect on the model output comes from these positions.

**Effect.** To ablate a neuron at a set of positions, we replace its activation with a baseline value there. Its effect v(S) is the mean, over all evaluation positions, of the KL divergence (in nats) between the clean next-token distribution and the ablated one, when the neuron is ablated at the positions in S. v(all) is the effect when we ablate it at every position.

**Baselines (ablation kinds).** Mean ablation sets `a` to the neuron's mean on a separate fit set. Zero ablation sets `a` to 0. Resample ablation sets `a` to the same neuron's clean activation at another random evaluation position.

**Low and high regions.** For each position, the distance is |a minus the baseline|. At cut p90, the high region H is the 10% of positions with the largest distance, and the low region L is the other 90%. At cut p97.5 (written p975 below), H is the top 2.5% and L is the other 97.5%.

**Low share of one neuron.** Ablation of L and of H does not add up to v(all) exactly. So the earlier runs split v(all) with a two-player Shapley value: phi_L = 0.5 (v(L) + v(all) minus v(H)). The split is exact: phi_L plus phi_H equals v(all). The per-neuron low share is s_L = phi_L / v(all).

**Earlier result.** [Exp-lowact-baselines](Exp-lowact-baselines) found that for the top 50 neurons in GPT-2 small, the mean s_L at p90 is 0.207 to 0.309 over 12 cells (2 layers, 3 ablation kinds, 2 data seeds). [Exp-second-model-lowact](Exp-second-model-lowact) did the same in GPT-2 medium. A review then noted after the fact: weighted by effect size, the early-layer low share is only 0.019 to 0.083. This run tests that remark with a pre-registration.

**Weighted share.** W = (sum of phi_L over the neurons) / (sum of v(all) over the neurons). A mean of s_L gives each neuron one vote. W gives each neuron a vote in proportion to its effect.

## Question and prediction

Hypothesis: in early layers, strong activations carry most of the summed MLP effect, and this is not due to one neuron. In later layers, weak activations carry a real part of the summed effect. The run doc wrote these tests on 2026-11-16, before any computation. All tests use cut p90, under mean and under resample ablation.

- **Early layers small (W1).** Pass if the upper CI bound of W is below 0.15 in GPT-2 small layer 1 and GPT-2 medium layer 2. This tests the main claim directly.
- **Not one neuron (W2).** Pass if the upper CI bound of W stays below 0.15 in both early layers after we remove the neuron with the largest v(all). A sum can depend on one outlier, and this test removes that explanation.
- **Later layers not small (W3).** Pass if the lower CI bound of W is at least 0.15 in GPT-2 small layer 5 and GPT-2 medium layer 10. This tests that the early-layer result is specific to early layers.

Cut p975 is descriptive only. Zero ablation is reported but carries no claim, because GELU outputs are not centred on 0 (a known offset problem from an earlier review round).

## Method

1. We loaded the saved per-neuron checkpoints of three earlier runs. Each checkpoint holds the per-position KL for ablation of all, low and high positions, at each cut.
2. We took the top 50 neurons per layer by "damage". Damage is a first-order estimate of the loss change under mean ablation: the mean over fit tokens of |(b minus a) times dLoss/da|, with b the neuron mean.
3. We applied the noise floor test of the earlier runs (F0). A neuron counts only if its v(all) is at least 10 times the larger of two floors. One floor is the KL of a hook that writes `a` back unchanged. The other is the effect of a random 10% mask on the lowest-damage neuron. All 50 neurons passed in every cell.
4. For each cell, we computed W, W without the top neuron, and the mean and median of s_L over the same neurons. The per-neuron mean is the control: it shows how much of the gap comes only from the weighting.
5. We computed a percentile bootstrap CI for W over neurons.
6. For the neuron with the largest v(all) in each cell, a second script collected activation quantiles and the top contexts.

GPT-2 medium has mean-ablation checkpoints only. So the medium cells use mean ablation only, and W1 to W3 for medium use mean only. The run doc stated this limit before the run.

Neuron groups (top 50 by damage, all passed F0):

- GPT-2 small layer 1: 57, 73, 79, 125, 139, 220, 278, 342, 416, 432, 590, 632, 824, 858, 879, 880, 962, 968, 1013, 1263, 1271, 1288, 1303, 1462, 1523, 1524, 1571, 1675, 1823, 1825, 1886, 2006, 2067, 2143, 2324, 2397, 2424, 2519, 2537, 2553, 2696, 2730, 2846, 2882, 2956, 2971, 2981, 3018, 3037, 3071.
- GPT-2 small layer 5: 29, 33, 81, 93, 120, 303, 312, 345, 359, 422, 432, 464, 506, 649, 815, 866, 1057, 1096, 1121, 1145, 1245, 1296, 1531, 1553, 1753, 1790, 1866, 1878, 1888, 1907, 2070, 2073, 2087, 2180, 2201, 2224, 2362, 2473, 2526, 2538, 2603, 2715, 2720, 2728, 2796, 2807, 2874, 2903, 2920, 3016.
- GPT-2 medium layer 2: 112, 333, 451, 588, 717, 729, 778, 1112, 1121, 1122, 1208, 1228, 1470, 1516, 1526, 1640, 1817, 1841, 1940, 1942, 1966, 2014, 2081, 2107, 2229, 2279, 2499, 2705, 2718, 2790, 2813, 2932, 3025, 3125, 3155, 3162, 3185, 3331, 3372, 3521, 3524, 3574, 3603, 3647, 3711, 3806, 3834, 3939, 4000, 4083.
- GPT-2 medium layer 10: 8, 75, 89, 121, 132, 169, 231, 270, 339, 442, 570, 829, 842, 1132, 1140, 1221, 1289, 1341, 1376, 1542, 1576, 1592, 1701, 1970, 2066, 2235, 2255, 2410, 2673, 2676, 2689, 2810, 2900, 3044, 3049, 3157, 3189, 3246, 3281, 3346, 3390, 3396, 3550, 3609, 3628, 3646, 3713, 3819, 3941, 4023.

Exact settings:

- Models: GPT-2 small (layers 1 and 5 of 12), GPT-2 medium (layers 2 and 10 of 24).
- Text: WikiText-103 train, 128-token windows, 80/20 document split. Evaluation set: 256 test windows, 32,768 positions.
- Neuron means: first 400 fit windows.
- Data seed 0 for all cells. Data seed 1 (GPT-2 small only) as a check.
- Bootstrap: 2,000 resamples over neurons, numpy seed 0, percentile 95% CI.
- No new forward passes.

## Results

### The early-layer weighted share is small, but its CI is wide

In the early layers, W at p90 is 0.019 to 0.083, against a per-neuron mean share of 0.269 to 0.309.

| Cell | Ablation | W at p90 [95% CI] | W at p90, no top neuron | W at p975 | W at p975, no top neuron | Per-neuron s_L at p90, mean / median |
| --- | --- | --- | --- | --- | --- | --- |
| small L1 | mean | 0.019 [0.004, 0.137] | 0.038 [0.012, 0.179] | 0.301 [0.230, 0.351] | 0.287 [0.207, 0.404] | 0.269 / 0.231 |
| small L1 | resample | 0.083 [0.054, 0.250] | 0.110 [0.055, 0.300] | 0.541 [0.437, 0.596] | 0.520 [0.409, 0.625] | 0.309 / 0.328 |
| small L1 | zero | 0.025 [0.006, 0.166] | 0.048 [0.014, 0.230] | 0.323 [0.252, 0.401] | 0.311 [0.229, 0.473] | 0.269 / 0.226 |
| small L5 | mean | 0.110 [0.041, 0.236] | 0.175 [0.113, 0.251] | 0.281 [0.130, 0.500] | 0.431 [0.349, 0.515] | 0.207 / 0.175 |
| small L5 | resample | 0.170 [0.093, 0.283] | 0.226 [0.164, 0.293] | 0.441 [0.270, 0.626] | 0.579 [0.508, 0.634] | 0.240 / 0.237 |
| small L5 | zero | 0.493 [0.079, 0.661] | 0.385 [0.057, 0.635] | 0.657 [0.204, 0.834] | 0.540 [0.158, 0.802] | 0.283 / 0.239 |
| medium L2 | mean | 0.024 [0.010, 0.127] | 0.071 [0.041, 0.152] | 0.048 [0.021, 0.230] | 0.134 [0.077, 0.273] | 0.308 / 0.275 |
| medium L10 | mean | 0.274 [0.170, 0.417] | 0.322 [0.216, 0.443] | 0.472 [0.323, 0.663] | 0.556 [0.429, 0.694] | 0.418 / 0.455 |

All values are shares of effect (no unit), data seed 0, 50 neurons per cell (49 without the top neuron). Read each row as: of the summed KL effect of the 50 neurons, this share comes from the low region. In every cell except small L5 zero, W is below the per-neuron mean. Data seed 1 is within 0.025 of seed 0 in every W at p90, for example small L1 mean 0.017 [0.003, 0.141] and small L1 resample 0.085 [0.056, 0.243].

At p975 in small L1, W is 0.301 (mean) and 0.541 (resample). So the top 2.5% of positions carries 0.459 to 0.699 of the summed effect (derived: 1 minus W).

### All three tests fail

| Test | Result | Reason |
| --- | --- | --- |
| Early layers small (W1) | fail | Mean passes in both early layers (upper bounds 0.137 and 0.127). Small L1 resample has upper bound 0.250. |
| Not one neuron (W2) | fail | Without the top neuron, upper bounds are 0.179 (small L1 mean), 0.300 (small L1 resample) and 0.152 (medium L2 mean). |
| Later layers not small (W3) | fail | Medium L10 passes (lower bound 0.170). Small L5 fails: lower bounds 0.041 (mean) and 0.093 (resample). |

The CIs are wide because a few neurons hold most of the sum. A bootstrap sample that drops or repeats such a neuron moves W a lot.

### One or two neurons hold most of the early-layer effect

In small L1 (mean), the two largest neurons hold 0.456 (#2730) and 0.293 (#1825) of the summed v(all), so 0.749 together (derived). Both have s_L near 0 at p90 (minus 0.004 and minus 0.003). This explains why W without the top neuron is still only 0.038: the second neuron has the same profile. Without both, W rises to 0.086 (mean) and 0.185 (resample), above the 0.15 threshold (derived). So the weighted share is small mainly under mean ablation, and the top two neurons do not explain all of it. In medium L2, one neuron (#3574) holds 0.678 of the sum, with s_L 0.002 at p90. In the later layers, the top neuron holds less: 0.329 in small L5 (#464) and 0.152 in medium L10 (#1221). Panel a of the figure shows the full curves.

The run doc and ledger name one dominant neuron per early layer. The data show a second one in small L1. The dominant neurons also favour some token types, but no single token covers more than 20 of the top 1%. In the top 1% of positions (about 328 of 32,768, derived):

- small L1 #2730: the most frequent tokens are " It" (20), " One" (7), " After" (6), " Other" (6). The top contexts are capitalised words after a sentence end or heading, for example "... delay the project . [[ Working]]" (activation 3.70).
- medium L2 #3574: the most frequent tokens are " Kil" (19), " Cre" (10), " Rh" (8). These are first pieces of words that the tokenizer splits, for example "... the severed heads of [[ sacr]]" (activation 8.02).
- small L5 #464: the five top contexts are all the word after an open quote, for example 'hit the children with " [[ a]]' (activation 6.32).
- medium L10 #1221: 246 of the top-1% tokens are a newline. The top contexts are newlines after a heading, for example " = Shaoguan incident = [[\n]]".

## Worked example

Take small L1 under mean ablation. Neuron #2730 has a mean activation b of 0.090. Its activation quantiles (1, 10, 50, 90, 99%, max) are minus 0.170, minus 0.161, minus 0.106, 0.406, 2.80 and 3.93. Its v(all) is 0.0377 nats per position. Its s_L is minus 0.004 at p90, so its weakest 90% of positions carry no net effect. At p975 its s_L is 0.317.

Now take #3018, one of the two neurons in the middle of the s_L ranking for this cell. Its v(all) is 6.28e-05 nats per position and its phi_L at p90 is 1.60e-05, so s_L is 0.255. This neuron matches the per-neuron result: a quarter of its effect is in the low region. But #2730 has about 600 times its effect (derived: 0.0377 / 6.28e-05). In the sum, #2730 counts 600 times as much, so W follows #2730 and not #3018.

This case does not hold in every layer. In medium L10 the median s_L is 0.455 and the top neuron holds only 0.152 of the sum, so W (0.274) stays closer to the per-neuron mean (0.418).

## What this means

The per-neuron share and the weighted share answer two different questions. Per neuron: a typical top-damage neuron gets 0.2 to 0.4 of its effect from its weakest 90% of positions. Per layer: in early layers, one or two neurons with almost no low-region effect hold most of the summed effect. So most of the early-layer MLP effect sits at strong activations. The pre-registered CIs do not support a firm claim for W in either direction. The project ledger marks this claim as refuted as pre-registered. The paper uses the per-neuron wording only.

The run doc compares these numbers with four papers. Oikarinen and Weng (ICML 2024) report that a neuron's highest activation range holds "a very small percentage" of its causal effect. Our per-neuron numbers put 0.58 to 0.79 of the effect in the top 10% (derived: 1 minus the per-neuron mean). That agrees in direction but is much larger than the under-2% figure that our review cited. We did not check that figure in their paper. Possible causes are a different effect metric, a different definition of the top range and a different model. Goodfire ("Neurons as an Interpretable Basis", November 2026) ablate the weakest 92.2% of activations of all neurons in Qwen3.6 35B-A3B and see a 2.9% loss rise. That is closest to W, and our early-layer W points the same way. But W is a sum of single-neuron effects, not a joint ablation, so it cannot test their number. O'Mahony, Nikolov and O'Sullivan (arXiv 2411.10019) argue that mid-range activations carry information that extreme ones miss. That agrees with the per-neuron result. Paulo et al. 2024 find that explanations fit top quantiles better than low quantiles. That measures explanation fit, not causal effect.

No later experiment uses this run yet. Related pages: [Exp-lowact-rerun](Exp-lowact-rerun), [Exp-lowact-baselines](Exp-lowact-baselines), [Exp-second-model-lowact](Exp-second-model-lowact).

## Limits

- The bootstrap resamples neurons, not text windows. With a few dominant neurons, the CI is wide and the tests cannot pass.
- GPT-2 medium has mean ablation only. Medium resample and zero cells do not exist.
- W covers only the top 50 damage neurons per layer, not the full layer. Neurons outside this group can change the sum.
- W sums single-neuron ablations. It says nothing about joint ablation of many neurons.
- Small L5 under zero ablation gives W 0.493, an outlier. Zero ablation carries no claim because of the GELU offset.
- The token descriptions of the dominant neurons come from the top 1% of positions only.

## Run details

- Ledger id: C42.
- Pre-registration date: 2026-11-16 (run doc). Run date: not recorded.
- Hardware: not recorded. The run reads saved checkpoints and makes no forward passes.
- Wall time: not recorded.
- Code: `playground/lowact_weighted/weighted.py`, `contexts.py`, `build_nb.py`. Figure script: `playground/lowact_weighted/plot_wiki.py`.
- Inputs: `playground/lowact_rerun/ck_256` (small, mean), `playground/lowact_baselines/ck` (small, zero and resample), `playground/second_model/ck` (medium, mean).
- Outputs: `playground/lowact_weighted/summary.json`, `figdata/weighted.npz`, `figdata/top_neuron_contexts.json`.
- Notebook: `experiments/lowact_weighted/lowact_weighted.ipynb`.
- Run doc: `docs/thesis/runs/lowact_weighted.md`.
