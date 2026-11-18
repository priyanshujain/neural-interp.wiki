# Do ordinary activations carry a neuron's effect in a larger model too?

In GPT-2 small, a neuron's 90% of token positions closest to its mean hold a fifth to a quarter of its ablation effect. We repeated the same test on GPT-2 medium, on 50 high-impact MLP neurons in each of layers 2 and 10. All pre-registered tests pass. The near-mean 90% of positions hold a mean share of 0.308 [0.243, 0.376], 95% bootstrap CI, in layer 2. In layer 10 the share is 0.418 [0.361, 0.471]. So a sample of only the strongest activations misses even more of a neuron's effect in the larger model. The claim holds per neuron: in layer 2, the few neurons with the largest effect act almost only through their strongest activations.

## Background

The earlier run [Exp-lowact-rerun](Exp-lowact-rerun) tested GPT-2 small layers 1 and 5. There, the near-mean 90% of positions held a mean share of 0.269 [0.206, 0.333] of the effect in layer 1. In layer 5 the share was 0.207 [0.166, 0.253]. A review asked if this result holds in a second, larger model. This page answers that question. The same run also tested neurons for the indirect object identification (IOI) task. That part is on [Exp-second-model-ioi-neurons](Exp-second-model-ioi-neurons).

Terms on this page:

- **Neuron activation.** The output of the GELU nonlinearity in an MLP layer, for one neuron at one token position.
- **Mean ablation.** We replace the activation with its mean over a fit set of text. The mean is the neuron's typical value.
- **Effect v(S).** We mean-ablate the neuron only at the positions in set S. v(S) is the mean KL divergence (in nats per token) between the next-token distributions of the clean and the ablated model, over all evaluation positions. v(all) ablates at every position. It is the neuron's total effect.
- **Deviation.** At each position, the absolute distance between the activation and the neuron's mean.
- **Cut, high positions, low positions.** A cut is a deviation threshold. High positions have a deviation at or above the cut. Low positions are the rest. We call activations at low positions "low activations": they are near the mean, not small in value.
- **The three cuts.** p90 marks the top 10% of positions by deviation as high. p97.5 marks the top 2.5%. Kneedle puts the cut at the elbow of the sorted deviation curve.
- **Low share s_L.** The part of v(all) that belongs to the low positions. The low and high parts do not add up exactly, because the KL divergence is not additive. We use a two-player Shapley split to divide v(all) exactly: phi_L = 0.5 * (v(L) + v(all) - v(H)), and s_L = phi_L / v(all). Here v(L) ablates only the low positions and v(H) only the high positions.
- **Per-token ratio rho.** The high part per high position, divided by the low part per low position. rho = 10 means one high position carries 10 times the effect of one low position.
- **Non-additivity.** (v(L) + v(H)) / v(all) - 1. It is 0 if the two parts add up exactly.

## Question and prediction

Hypothesis: in GPT-2 medium, low activations also hold a material share of a neuron's mean-ablation effect. The tests and thresholds are those of the GPT-2 small run, per layer:

- **Noise floor** (F0). The smallest v(all) must be at least 10 times the larger of two floors. The floors measure how large a KL comes from numerical noise or from an inactive neuron. This test makes sure that the measured effects are real.
- **Low share at p90** (C1). The mean s_L over neurons at p90 needs a CI lower bound of at least 0.10. This is the main test of the hypothesis.
- **Sparse samples miss effect** (C2). At p97.5 and at kneedle, the mean s_L needs a CI lower bound of at least 0.10. Then a sample of only the high positions misses a material share.
- **Per token** (C3). We report rho and the per-token shares. This test has no threshold.
- **Replication rule.** The result replicates if the noise floor, the p90 test and both cuts of the sparse-sample test pass in both layers.

## Method

1. **Model.** GPT-2 medium (Hugging Face `gpt2-medium`): 24 layers, 1,024 residual dimensions, 4,096 MLP neurons per layer. It has the same tokenizer, training data and recipe as GPT-2 small. So this run tests scale, not a new training run.
2. **Layers.** Layers 2 and 10 are the GPT-2 small layers 1 and 5 scaled to 24 layers (1/12 and 5/12 of depth).
3. **Neuron selection.** Per layer, we rank all neurons by first-order mean-ablation damage. Damage is the mean over tokens of |(mean - activation) * d(loss)/d(activation)|, with the language-model loss. We keep the top 50.
4. **Data.** WikiText-103 train text in 128-token windows, split 80/20 by document. Fit windows give the neuron means. Evaluation windows give all effects.
5. **Floors.** The identity floor writes the activation back unchanged. It measures numerical noise. The null floor ablates a random 10% of positions on the neuron with the lowest damage. It measures the effect of an inactive neuron.
6. **Shapley split.** Per neuron and cut, we measure v(all), v(L) and v(H), then compute s_L and rho.
7. **Statistics.** We bootstrap over neurons for the main CI. A second bootstrap over evaluation windows checks that the result does not depend on a few windows of text.

Exact settings:

- Damage ranking on the first 64 fit windows (8,192 tokens), disjoint from the evaluation set.
- Neuron means from the first 400 fit windows.
- Evaluation set: the first 256 test windows of a seed-0 permutation, 32,768 tokens.
- Null floor: 10% random masks, seeds 0, 1, 2.
- Neuron bootstrap: 2,000 resamples, seed 0, 95% percentile CI.
- Window bootstrap: 1,000 resamples over the 256 windows, all neurons together.
- No integrated gradients split. The GPT-2 small run had one, but it costs about 3 times the Shapley split per neuron.

## Results

### The effects are far above the noise floor

The noise floor test passes in both layers, and no neuron is excluded.

| layer | identity floor (nats per token) | null floor (nats per token) | null neuron | smallest v(all) (nats per token) | smallest v(all) / null floor | median v(all) (nats per token) |
|---|---|---|---|---|---|---|
| 2 | 0.0 | 1.81e-09 | 1533 | 1.14e-05 | 6,264 | 3.46e-05 |
| 10 | 0.0 | 8.80e-08 | 3991 | 2.67e-05 | 304 | 4.83e-05 |

The weakest selected neuron has at least 304 times the effect of the null floor. The threshold is 10 times.

### Low activations hold a larger share than in GPT-2 small

The low share passes its threshold at all three cuts in both layers.

| layer | cut | high positions (median count) | mean s_L [95% CI] | median s_L | window CI | GPT-2 small mean s_L (layer 1 / layer 5) |
|---|---|---|---|---|---|---|
| 2 | p90 | 3,277 | 0.308 [0.243, 0.376] | 0.275 | [0.302, 0.317] | 0.269 / 0.207 |
| 2 | kneedle | 2,975 | 0.311 [0.247, 0.379] | 0.307 | [0.305, 0.320] | 0.255 / 0.207 |
| 2 | p97.5 | 820 | 0.513 [0.427, 0.597] | 0.574 | [0.508, 0.522] | 0.533 / 0.455 |
| 10 | p90 | 3,277 | 0.418 [0.361, 0.471] | 0.455 | [0.414, 0.423] | 0.269 / 0.207 |
| 10 | kneedle | 4,467 | 0.377 [0.317, 0.434] | 0.370 | [0.373, 0.382] | 0.255 / 0.207 |
| 10 | p97.5 | 820 | 0.667 [0.602, 0.723] | 0.734 | [0.662, 0.672] | 0.533 / 0.455 |

Read each row as: if you keep only the high positions of this cut, you miss the share s_L of the neuron's effect. The window CI comes from the second bootstrap, over evaluation windows. All lower CI bounds are 0.243 or more, against the threshold 0.10. A sample of the top 2.5% of positions misses 51% (layer 2) and 67% (layer 10) of the effect. Layer 10 shows the largest increase over GPT-2 small layer 5. The GPT-2 small values come from [Exp-lowact-rerun](Exp-lowact-rerun).

The result also holds for most single neurons. At p90, a per-neuron window CI has a lower end of at least 0.10 for 32 of 50 neurons (layer 2) and 44 of 50 (layer 10).

### One high position carries 11 to 24 times the effect of one low position

At p90 the median rho is 23.7 in layer 2 and 10.8 in layer 10. In GPT-2 small the median rho at p90 was 20.6 (layer 1) and 41.9 (layer 5). So in the middle layer, a high position matters less, relative to a low one, than in GPT-2 small.

| layer | low part per low position (share of v(all)) [95% CI] | high part per high position (share of v(all)) [95% CI] |
|---|---|---|
| 2 | 1.05e-05 [8.2e-06, 1.3e-05] | 2.11e-04 [1.9e-04, 2.3e-04] |
| 10 | 1.42e-05 [1.2e-05, 1.6e-05] | 1.78e-04 [1.6e-04, 1.9e-04] |

The high part per position is about 20 times the low part in layer 2 and 13 times in layer 10 (derived). These ratios of means differ from the medians above.

The mean rho is not a usable summary. It is 314 [120, 568] in layer 2 and 263 [42, 598] in layer 10. A few neurons have a very small low part, and their rho is very large. No neuron has a negative low part. Non-additivity at p90 is 0.044 [0.012, 0.075] in layer 2 and -0.011 [-0.026, 0.003] in layer 10. So the two parts differ from v(all) by 4.4% on average in layer 2 and by 1.1% in layer 10.

### The share holds per neuron, not for the summed effect in layer 2

This check is post hoc. It was not pre-registered, and it has no CIs. The mean s_L counts each neuron once. A share weighted by effect asks a different question: what part of the summed effect of all 50 neurons comes from low positions. It is the sum of phi_L over the sum of v(all).

![Low share against total effect per neuron](images/second_model_lowact_share_vs_effect.png)

*Each dot is one of the 50 selected neurons. The labels mark the two neurons with the largest effect in each layer. The x-axis is its total effect v(all) on a log scale; the two panels have different x ranges. The y-axis is its low share at p90. The dashed line is the mean over neurons. The dotted line is the effect-weighted share. In layer 2, the neurons with the largest effect sit near 0, so the weighted share falls far below the mean.*

| layer | cut | mean s_L over neurons | effect-weighted s_L | GPT-2 small effect-weighted s_L |
|---|---|---|---|---|
| 2 | p90 | 0.308 | 0.024 | 0.019 (layer 1) |
| 10 | p90 | 0.418 | 0.274 | 0.110 (layer 5) |
| 2 | p97.5 | 0.513 | 0.048 | 0.301 (layer 1) |
| 10 | p97.5 | 0.667 | 0.472 | 0.281 (layer 5) |

In layer 2, the top 5 neurons by effect hold 87% of the summed v(all) (derived). All 5 have s_L at p90 below 0.011. The rank correlation between v(all) and s_L at p90 is -0.71 in layer 2 and -0.30 in layer 10 (derived, Spearman, n = 50). In layer 10 the top 5 hold only 46% of the summed v(all) (derived). So the many small-effect neurons give the high mean share. The few large-effect neurons in layer 2 act almost only through their high positions. The GPT-2 small weighted values come from the run doc, which took them from the lowact_rerun figure data.

## Worked example

Layer 2 neuron 3574 goes against the mean. It has the largest total effect in the layer and the 10th highest damage score. Values at p90 (derived from the per-neuron checkpoint):

1. v(all) = 1.64e-02 nats per token. This is about 476 times the layer median of 3.46e-05 (derived).
2. The p90 cut marks 3,277 of 32,768 positions as high.
3. Ablation at the 3,277 high positions only gives v(H) = 1.637e-02. This is almost all of v(all).
4. Ablation at the 29,491 low positions only gives v(L) = 9.7e-06.
5. phi_L = 0.5 * (9.7e-06 + 1.643e-02 - 1.637e-02) = 3.59e-05.
6. s_L = 3.59e-05 / 1.643e-02 = 0.002. At p97.5, s_L = 0.007.
7. rho at p90 is about 4,100. One high position carries about 4,100 times the effect of one low position.

For this neuron, a sample of the top 10% of positions captures 99.8% of its effect. The mean over the 50 neurons is 0.308, because most neurons have small total effects and large low shares. The figure shows both groups. Large neurons do not all behave like neuron 3574. Layer 10 neuron 1221 has the largest v(all) in its layer (7.57e-04) and s_L 0.001 at p90, like 3574. Layer 10 neuron 2673 has the highest damage score and the second largest v(all) in its layer (4.89e-04). Its s_L is 0.537 at p90 and 0.799 at p97.5.

## What this means

The per-neuron claim replicates in a model with twice the depth, and the low share is larger than in GPT-2 small. For a typical high-impact neuron, a sparse sample of its strongest activations misses 31% (layer 2) to 42% (layer 10) of its effect with the p90 cut. This does not hold for the summed effect of the top-50 set in layer 2. There a few neurons dominate and act through their high positions. The project wording must therefore be "per neuron". The effect-weighted share got its own pre-registered test in [Exp-lowact-weighted](Exp-lowact-weighted). [Exp-lowact-baselines](Exp-lowact-baselines) tests the same claim under other ablation types in GPT-2 small.

## Limits

- GPT-2 medium is from the same family, training data and recipe as GPT-2 small. This run tests scale, not an independent training run.
- Only top-damage neurons, two layers, mean ablation and one data seed. The damage ranking uses only 8,192 fit tokens.
- The effect-weighted share is post hoc and has no CIs.
- The mean rho is not usable. Only the median rho is a stable summary.
- Non-additivity in layer 2 is above 0 (CI [0.012, 0.075]). The Shapley split divides this overlap equally between low and high positions.

## Run details

- Date: 16 November 2026 (run doc). The ledger lists round 4 as 2026-11-16 and 2026-11-17.
- Hardware: Colab L4 GPU, fp32, no TF32, for the effects. The statistics ran on the Mac (chip and memory not recorded).
- Wall time: about 45 minutes on Colab. The Shapley split took 22 s per neuron in layer 2 and 16 s in layer 10.
- Compute units: about 1.1, an estimate. Another agent held a Colab assignment at the same time, and the two spent 2.54 units together.
- Ledger id: C38 (round 4).
- Code: `playground/second_model/make_lowact_nb.py`, `playground/second_model/analyze_lowact.py`, `playground/second_model/smoke_damage.py`. Figure: `playground/second_model/plot_wiki_lowact.py`.
- Notebook: `experiments/second_model/second_model_lowact.ipynb`.
- Outputs: `playground/second_model/figdata/lowact_summary.json` (per-neuron table), `playground/second_model/figdata/lowact_medium.npz`. Checkpoints: `playground/second_model/ck/` and Cloudflare R2 `runs/second_model/ck/`.
- Run doc: `docs/thesis/runs/second_model.md`.
