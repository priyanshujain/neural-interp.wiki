# Do a neuron's ordinary activations carry a real share of its effect?

Interpretability work often explains a neuron by its strongest activations only. We test how much of a neuron's causal effect that sample misses. We took the 50 most damaging MLP (multilayer perceptron) neurons in each of layers 1 and 5 of GPT-2 small. We replaced each neuron's value with its mean and measured the change in the model's predictions on 32,768 tokens. The 90% of positions where the neuron stays nearest its mean hold 0.269 of the effect in layer 1 and 0.207 in layer 5. A sample of the top 2.5% of positions misses about half of the effect (0.533 and 0.455). So an explanation from top activations alone leaves out a material part of what the neuron does.

## Background

An earlier run, [Exp-sampling-lowact](Exp-sampling-lowact), asked the same question. It found that tokens below the 90th percentile carry 0.38 (layer 1) and 0.27 (layer 5) of the effect. A review found five weak points in that run. The neuron set included neurons with almost no effect. The run had no noise floor and few evaluation tokens. Its attribution method used a different objective from the effect it scored. Its attribution sample did not beat the activation sample. Its split of the effect into two regions did not add up to the total. This rerun fixes all five.

Terms used on this page:

- **Activation a.** The value of one MLP neuron after the GELU nonlinearity, at one token position.
- **Mean ablation.** We set a to its mean b (measured on separate fit text) at chosen positions. Then we run the rest of the model.
- **Effect v(S).** The KL divergence (Kullback-Leibler divergence) from the clean next-token distribution to the ablated one, in nats. We ablate the positions in set S and average KL over all 32,768 positions. v(all) is the effect of ablating every position.
- **Deviation.** At each position, the distance |a - b| of the activation from its mean.
- **High region H and low region L.** We pick a cut on the deviation. Positions at or above the cut form H. All other positions form L. The "low activations" of a neuron are the positions in L.
- **Cuts.** p90 is the 90th percentile of the deviation, so H holds 10% of positions. p97.5 puts 2.5% of positions in H. Kneedle is the elbow of the sorted deviation curve; it put a median of 3,332 positions (layer 1) and 3,158 (layer 5) in H.
- **Low share s_L.** The fraction of v(all) that belongs to L, by the Shapley split in the Method section.
- **Damage.** The total ablation effect of a neuron, measured in the earlier run. We use it only to choose neurons.

There are no prompts. The text is ordinary Wikipedia text (WikiText-103), cut into 128-token windows.

## Question and prediction

Hypothesis: the low region of a strong neuron holds a material share of its effect, so a sparse sample of top activations misses it. The tests were fixed before the run, per layer:

- **Above the noise floor (F0).** The smallest v(all) among the 100 neurons is at least 10 times the larger of the two noise floors (Method, step 2). Without this, a share could be a ratio of two noise values.
- **Low activations carry signal (C1).** The mean s_L at p90 has a 95% CI (confidence interval) low end of at least 0.10. This is the main claim.
- **A sparse sample misses a material share (C2).** For p97.5 and for kneedle, the mean s_L has a CI low end of at least 0.10. This checks that the result does not depend on one cut.
- **Effect per token (C3).** We report the ratio rho of the per-token effect of H to the per-token effect of L. No threshold.
- **Attribution beats activation size (C4).** At equal sample size, the positions with the largest IG attribution cover more of v(all) than the positions with the largest activation. IG (integrated gradients) is a gradient-based attribution method, defined in the Method section. The mean difference has a CI above 0. This tests whether "top activation" is a poor proxy for "top effect".
- **Two splits agree (C5).** We report the IG low share minus the Shapley low share at p90. No threshold.

## Method

1. **Choose neurons.** Per layer, we took the 50 neurons with the largest damage in the earlier run. The earlier run mixed in weak neurons. Their shares were ratios of tiny numbers.
2. **Measure the noise floor.** First, a hook writes each activation back unchanged; its KL shows numerical noise. Second, we took the neuron with the lowest damage in each layer (layer 1: neuron 588, layer 5: neuron 416). We ablated a random 10% of its positions with seeds 0, 1 and 2. This shows the effect of a neuron that does almost nothing.
3. **Measure the effect.** For each neuron and cut, we measured v(all), v(L) and v(H) on 256 test windows (32,768 tokens). The earlier run used fewer tokens.
4. **Split the effect exactly.** Effects do not add: v(L) + v(H) is not equal to v(all). So we treat L and H as two players and use the Shapley value: phi_L = 0.5 × (v(L) + v(all) - v(H)), and phi_H = v(all) - phi_L. The two parts sum to v(all) by construction. Then s_L = phi_L / v(all). The earlier run used v(L) / v(all), which counts the overlap twice. The per-token ratio is rho = (phi_H / number of H positions) / (phi_L / number of L positions).
5. **Attribute with IG on the same objective.** IG (integrated gradients) assigns a share of an output change to each input along a straight path. Our objective is the summed KL over positions as a function of the neuron's values. The path goes from b to a at all positions at once. Each position gets attr = (a - b) × mean gradient along the path. The earlier run used IG on a different objective, so its attributions did not match the KL effect.
6. **Compare samples at equal size.** The activation sample is the elbow rule on a (positive side). The IG sample is the same number of positions with the largest |attr|. Coverage is v(sample) / v(all).

Exact settings:

- Model: GPT-2 small (Hugging Face `gpt2`). Activation: input of `mlp.c_proj`.
- Data: WikiText-103 train, 1M tokens, 128-token windows, 80/20 split by document with seed 0. Means b from the first 400 fit windows. Test set: the first 256 test windows of a seed-0 permutation.
- IG: 16 midpoint steps.
- Statistics: bootstrap over neurons, 2,000 resamples, seed 0, percentile CI. Second CI: bootstrap over the 256 windows, 1,000 resamples, seed 0 ("window CI").
- Speed-up: the run caches the residual stream (the hidden state between blocks) at the input of layer l and runs only blocks l to 11. A check gave a maximum logit difference of 0.0 against the full model.
- Precision fp32 without TF32. Batch 64 windows for forward passes, 32 for IG.
- Neurons, layer 1: 342, 220, 3018, 962, 125, 73, 1675, 2519, 1288, 1303, 2882, 2324, 824, 879, 79, 3071, 1523, 2730, 2971, 590, 432, 2696, 632, 57, 1524, 2424, 1263, 3037, 1271, 1013, 2143, 2067, 1886, 1825, 858, 2006, 880, 2537, 1823, 1462, 2397, 968, 2846, 278, 139, 416, 2981, 2956, 1571, 2553.
- Neurons, layer 5: 464, 506, 1888, 1878, 2070, 303, 2087, 33, 345, 1121, 2920, 2362, 1790, 2720, 1145, 1531, 432, 2073, 312, 1096, 866, 1907, 1057, 2807, 2715, 1866, 2526, 1245, 93, 2728, 1753, 120, 2603, 2473, 359, 2201, 81, 3016, 2874, 1553, 2538, 1296, 2903, 815, 2224, 422, 649, 29, 2796, 2180.

## Results

### The effects are far above the noise floor

The weakest neuron's effect is 332 to 7,363 times the floor, so the floor test passes. The identity hook gives KL 0.0 in both layers. The null-neuron floor is 2.44e-09 nats per token in layer 1 and 8.26e-08 in layer 5. The smallest v(all) is 1.80e-05 nats in layer 1 and 2.74e-05 in layer 5. The median v(all) is 1.10e-04 (layer 1) and 9.88e-05 (layer 5). No neuron is excluded.

### Low positions hold a fifth to a quarter of the effect

The main claim passes in both layers.

![Per-neuron low share at three cuts, and IG against activation coverage](images/lowact_rerun_shares.png)

Panel A: each dot is one neuron's Shapley low share, and the black bar is the layer mean; all six means are above the dashed 0.10 threshold. Panel B: each dot is one neuron; dots above the dashed line mean the IG sample covers more effect than the activation sample of the same size.

| Layer | Mean low share at p90 [95% bootstrap CI] | Median | Window CI | Neurons with window CI low end at least 0.10 |
|---|---|---|---|---|
| 1 | 0.269 [0.206, 0.333] | 0.231 | [0.266, 0.274] | 31 of 50 |
| 5 | 0.207 [0.166, 0.253] | 0.175 | [0.204, 0.212] | 29 of 50 |

The low region is 90% of positions and holds about a quarter (layer 1) and a fifth (layer 5) of the effect. Neurons vary widely: panel A shows p90 shares from -0.02 to 0.76. The window CIs are much narrower than the neuron CIs, so the choice of neuron drives most of the variance.

### A sparser sample misses more

Both other cuts pass in both layers.

| Layer | Cut | Median positions in H | Mean low share [CI] | Window CI |
|---|---|---|---|---|
| 1 | kneedle | 3,332 | 0.255 [0.193, 0.322] | [0.253, 0.262] |
| 1 | p97.5 | 820 | 0.533 [0.460, 0.603] | [0.529, 0.542] |
| 5 | kneedle | 3,158 | 0.207 [0.164, 0.256] | [0.203, 0.212] |
| 5 | p97.5 | 820 | 0.455 [0.396, 0.514] | [0.451, 0.460] |

Kneedle lands near p90 (about 10% of 32,768 positions) and gives about the same share. A sample of the top 2.5% of positions misses about half of the effect.

### Per token, a high position matters 20 to 40 times more

At p90 the median rho is 20.6 (layer 1) and 41.9 (layer 5). At p97.5 it is 31.4 and 34.5. The mean rho is not usable: layer 1 gives -62 [-253, 100] and layer 5 gives 81 [43, 126]. The cause is a phi_L near zero or below zero: 4 neurons in layer 1 and 1 in layer 5 have phi_L < 0 at p90. Each low position matters less, but L has 9 times as many positions as H, so L still holds a sizeable share.

The non-additivity at p90, (v(L) + v(H)) / v(all) - 1, is 0.132 [0.072, 0.199] in layer 1 and 0.080 [0.059, 0.102] in layer 5. The earlier run's single-region share overstated the low share by this amount. The Shapley split removes this error.

### Top attribution covers more than top activation

C4 passes in both layers.

| Layer | Median sample size (positions) | Activation sample coverage [CI] | IG sample coverage [CI] | Difference [CI] |
|---|---|---|---|---|
| 1 | 814 | 0.427 [0.371, 0.488] | 0.682 [0.630, 0.734] | 0.255 [0.212, 0.304] |
| 5 | 727 | 0.506 [0.456, 0.563] | 0.623 [0.578, 0.671] | 0.117 [0.102, 0.132] |

In panel B, 99 of 100 neurons lie above the line (derived from the figure data). The one exception is layer-5 neuron 464, where both samples cover 1.04 of v(all). Coverage can exceed 1 because effects do not add. Even the IG sample covers only 62% to 68% of the effect with about 2.5% of positions.

### The two exact splits agree

The IG low share at p90 is 0.268 [0.205, 0.332] in layer 1 and 0.207 [0.166, 0.252] in layer 5. IG minus Shapley is -0.0004 [-0.0019, 0.0010] and 0.00006 [-0.0003, 0.0004]. The largest IG completeness error (sum of attributions against -v(all)) is 0.0027 in layer 1 and 0.00066 in layer 5. The run doc gives a likely reason for the agreement: KL is close to quadratic at these small changes. For a quadratic objective, straight-line IG for a group equals the two-player Shapley value. So this is a consistency check, not separate evidence.

## Worked example

We use the first neuron in the list, layer 1 neuron 342 (top damage rank). It sits above the mean, so we also show a neuron against it.

1. Ablating all positions gives v(all) = 1.946e-04 nats per token.
2. At p90, H has 3,277 positions. Ablating only L gives v(L) = 1.241e-04. Ablating only H gives v(H) = 1.473e-04.
3. These do not add: v(L) + v(H) is 1.395 times v(all) (derived).
4. phi_L = 0.5 × (1.241e-04 + 1.946e-04 - 1.473e-04) = 0.857e-04 (derived). So s_L = 0.440, against a layer mean of 0.269.
5. Per token, rho = 11.4: an H position carries 11.4 times the effect of an L position. The 29,491 L positions still hold 44% of the total.
6. The activation sample has 840 positions and covers 0.277 of v(all). The IG sample of 840 positions covers 0.790.

Layer 1 neuron 73 goes the other way. Its v(all) is 7.70e-03, 40 times that of neuron 342 (derived). Ablating its H alone gives 7.95e-03, more than v(all), and L alone gives 7.03e-05. Its s_L is -0.012: almost all of its effect sits in its top 10%. The layer mean of 0.269 is an unweighted mean over neurons, so neuron 73 counts the same as neuron 342.

## What this means

For strong neurons in GPT-2 small, an explanation built from top activations misses a fifth to a half of the causal effect, by the cut. The effect per low token is tiny (about 1e-05 of v(all)), but there are many such tokens. The claim is about total effect mass, not about meaning in single low activations. Top activation is also a weak proxy for top effect: an attribution sample of the same size covers more.

The run caused three follow-ups. [Exp-lowact-baselines](Exp-lowact-baselines) repeats it with zero and resample ablation and random neurons. [Exp-second-model-lowact](Exp-second-model-lowact) repeats it on a second model. [Exp-lowact-weighted](Exp-lowact-weighted) weights neurons by effect size. In layer 1, neuron 2730 holds 0.456 of the summed effect, and the weighted p90 low share under mean ablation is 0.019 [0.004, 0.137], against 0.269 unweighted.

## Limits

- Top-damage neurons only, 2 layers, 1 model, 1 data seed.
- Mean ablation only. The share depends on the baseline b.
- The mean over neurons is unweighted. Neurons with large effects can have low shares (neuron 73 above). The weighted follow-up shows this changes the early-layer answer.
- The mean rho is unstable because phi_L is near zero or negative for 5 neurons. Use the median.
- The IG and Shapley agreement is close to a mathematical identity here. It does not confirm the result.
- The run has no clusters or modes, so it says nothing about what the low activations encode.

## Run details

- Date: 16 November 2026.
- Hardware: Colab L4 GPU, about 1 h 55 min, 2.90 compute units (balance 197.06 to 194.16). Statistics ran on the Mac (chip and memory not recorded).
- Ledger: C33 (C29 is the earlier entry for the same run and still says "not run").
- Code: `playground/lowact_rerun/run.py`, `analyze.py`, `tail_check.py`. Figure: `playground/lowact_rerun/plot_wiki.py`.
- Data: `playground/lowact_rerun/summary.json`, `playground/lowact_rerun/figdata/lowact_rerun.npz`, checkpoints in `playground/lowact_rerun/ck_256/`.
- Notebook: `experiments/lowact_rerun/lowact_rerun.ipynb`.
- Run doc: `docs/thesis/runs/lowact_rerun.md`.
- Parent: [Exp-sampling-lowact](Exp-sampling-lowact).
