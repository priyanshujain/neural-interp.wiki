# Exp-second-model-lowact: low activations in GPT-2 medium

## Goal

We test if the low-activation claim of [Exp-lowact-rerun](Exp-lowact-rerun) holds in a second, larger model. GPT-2 medium uses the same tokenizer as GPT-2 small. It also shares the training data and recipe, so it tests scale, not a new training run.

## Hypothesis

Same tests as lowact_rerun, per layer:

- Floor test: the smallest v(all) is at least 10 times the larger floor.
- Test 1: mean s_L at p90 has a CI lower bound of at least 0.10.
- Test 2: for p97.5 and kneedle, mean s_L has a CI lower bound of at least 0.10.
- Test 3: rho and per-token shares, no threshold.
- Replication rule: the claim replicates if the floor test, Test 1 and Test 2 pass in both layers.

The KL-weighted share is a post hoc check.

## Setup

- Model: GPT-2 medium (HF `gpt2-medium`, 24 layers, 4,096 neurons per layer).
- Units: MLP layers 2 and 10, the GPT-2 small layers 1 and 5 scaled to 24 layers. Per layer, the top 50 neurons by first-order mean-ablation damage, `damage_n = mean |(b_n - a_n) * dLoss/da_n|` on 64 fit windows. n = 100.
- Data: as lowact_rerun, 32,768 eval tokens.
- Ablation: mean only. No IG, since it costs about 3 times the Shapley split.
- Statistics: bootstrap over neurons, 2,000 resamples, seed 0. Window bootstrap, 1,000 resamples.

## Implementation

The method is the two-player Shapley split of [Exp-lowact-rerun](Exp-lowact-rerun): `phi_L = 0.5 * (v(L) + v(all) - v(H))`, `s_L = phi_L / v(all)`. The damage selection used a forward pass from layer 0 with the LM loss. The top-50 sets are stored in figdata/lowact_medium.npz (`L2_neurons`, `L10_neurons`).

Code: playground/second_model/make_lowact_nb.py, playground/second_model/analyze_lowact.py, playground/second_model/smoke_damage.py. Notebook: experiments/second_model/second_model_lowact.ipynb. Outputs: playground/second_model/figdata/lowact_summary.json, playground/second_model/figdata/lowact_medium.npz. Compute: Colab L4, fp32, about 45 minutes, about 1.1 units. The Shapley split took 22 s per neuron in layer 2 and 16 s in layer 10. Statistics ran on the Mac.

## Results

The floor test passes in both layers. The identity hook gives KL 0.0. The null floor is 1.81e-09 (L2, neuron 1533) and 8.80e-08 (L10, neuron 3991). The smallest v(all) is 1.14e-05 (6,264 times the floor) and 2.67e-05 (304 times). No neuron is excluded.

Test 1 and Test 2 pass in both layers:

| layer | cut | median n_H | mean s_L [CI] | median s_L | window CI | GPT-2 small (L1 / L5) |
|---|---|---|---|---|---|---|
| 2 | p90 | 3,277 | 0.308 [0.243, 0.376] | 0.275 | [0.302, 0.317] | 0.269 / 0.207 |
| 2 | kneedle | 2,975 | 0.311 [0.247, 0.379] | 0.307 | [0.305, 0.320] | 0.255 / 0.207 |
| 2 | p97.5 | 820 | 0.513 [0.427, 0.597] | 0.574 | [0.508, 0.522] | 0.533 / 0.455 |
| 10 | p90 | 3,277 | 0.418 [0.361, 0.471] | 0.455 | [0.414, 0.423] | 0.269 / 0.207 |
| 10 | kneedle | 4,467 | 0.377 [0.317, 0.434] | 0.370 | [0.373, 0.382] | 0.255 / 0.207 |
| 10 | p97.5 | 820 | 0.667 [0.602, 0.723] | 0.734 | [0.662, 0.672] | 0.533 / 0.455 |

Test 3: at p90 the median rho is 23.7 (L2) and 10.8 (L10). The mean rho is not usable (314 and 263). No neuron has phi_L < 0. Non-additivity at p90 is 0.044 [0.012, 0.075] (L2) and -0.011 [-0.026, 0.003] (L10).

Large neurons have a tiny low share. L2 neuron 3574: v(all) 1.64e-02, s_L 0.002 at p90. L10 neuron 2673 (damage rank 0) is the exception: s_L 0.537 at p90.

Post hoc, KL-weighted low share (no CIs): 0.024 (L2) and 0.274 (L10) at p90, 0.048 and 0.472 at p97.5. GPT-2 small: 0.019 (L1) and 0.110 (L5) at p90.

## What we learned

The per-neuron claim replicates and grows with scale. In the middle layer a high token carries only about 11 times the effect of a low one, against 42 in GPT-2 small layer 5. The weighted check repeats the GPT-2 small pattern: in early layers a few large neurons act almost only through high activations. The neuron-mean share comes from the many small-effect neurons. So the claim holds per neuron, not for the summed effect of the top-50 set in early layers. The weighted share gets its own test in [Exp-lowact-weighted](Exp-lowact-weighted). See also [Exp-lowact-baselines](Exp-lowact-baselines).
