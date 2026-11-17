# Exp-lowact-rerun: low activations in GPT-2 small, rerun with review fixes

## Summary

- What: we split each neuron's mean-ablation KL between low and high positions with an exact Shapley split, on 32,768 tokens.
- Verdict: supported. Positions below p90 hold 0.21 to 0.27 of the effect, and IG on KL beats activation sampling.
- Lesson: activation-sampled explanations miss a fifth to a quarter of a neuron's effect, though per token high positions matter 20 to 40 times more.

Status: supported (scoped). Ledger: C29 (round 2, unverified), C33 (round 3, supported). Rounds: 2 and 3. Date: 2026-11-16.

![Low activations](images/figA1_low_activations.png)

## What we set out to do

The round-1 review of [Exp-sampling-lowact](Exp-sampling-lowact) asked for five fixes. These are top-damage neurons only, a noise floor, at least 32k eval tokens, IG on KL, and a split that handles non-additivity.

## Hypothesis

Pre-registered, mean ablation, per layer:

- F0, floor: the smallest v(all) over the 100 neurons is at least 10 times the larger of the numerical floor and the null-neuron floor.
- C1: mean Shapley low share s_L at p90 has a bootstrap CI lower bound of at least 0.10.
- C2: for p97.5 and for kneedle, mean s_L has a CI lower bound of at least 0.10. Then a sparse sample misses a material share.
- C3: report the per-token density ratio rho. No threshold.
- C4: IG on KL covers more than activation sampling at equal size. The mean difference has a CI above 0.
- C5: report the IG low share minus the Shapley low share at p90. No threshold.

## Experiment design

- Model: GPT-2 small (HF `gpt2`), MLP layers 1 and 5, post-GELU input of `mlp.c_proj`.
- Units: per layer, the top 50 neurons by the round-1 `damage` arrays. No random group. n = 100.
- Data: WikiText-103 train, 1M tokens, 128-token windows, 80/20 document split with seed 0. Means from 400 fit windows. Eval set: 256 test windows (32,768 tokens).
- Ablation: mean ablation only. Zero ablation was dropped to save compute.
- Score: v(S) = mean over all positions of KL(clean || ablated) with mask S.
- Cuts: p90, kneedle, p97.5 on `dev_t = |a_t - b|`.
- Noise floor: identity hook, a null neuron (lowest damage) with a 10% random mask over seeds 0 to 2, and a window bootstrap.
- Statistics: bootstrap over neurons, 2,000 resamples, seed 0. Window bootstrap with 1,000 resamples as a second CI.

## Implementation

The Shapley split treats the low region L and the high region H as two players. `phi_L = 0.5 * (v(L) + v(all) - v(H))`, `phi_H = v(all) - phi_L`, and `s_L = phi_L / v(all)`. The split is exact: the two parts sum to v(all). The density ratio is `rho = (phi_H / n_H) / (phi_L / n_L)`.

IG on KL uses `F(x) = sum over positions of KL(clean || model with the neuron set to x)`. The path goes from b to a at all positions, 16 midpoint steps. `attr_t = (a_t - b) * mean_alpha dF/da_t`. The IG low share is the sum of attr over L over the total sum.

To save time, run.py caches the residual stream at the input of layer l and runs only blocks l to 11. A check gave a max logit difference of 0.0 (tail_check.py). It saves one checkpoint per neuron.

Code: playground/lowact_rerun/run.py, playground/lowact_rerun/analyze.py, playground/lowact_rerun/tail_check.py. Notebook: experiments/lowact_rerun/lowact_rerun.ipynb. Figure data: playground/lowact_rerun/figdata/lowact_rerun.npz, playground/lowact_rerun/summary.json. Compute: Colab L4, about 1 h 55 min, 2.90 units (balance 197.06 to 194.16). Statistics ran on the Mac.

## Round 2: blocked

A laptop crash killed the first attempt. No results existed. A smoke test (16 windows, 2 neurons per layer) ran on the Mac. One forward and backward pass of 16 windows took 2.5 s on the shared Mac GPU. The full run needed about 800 s per neuron, so about 22 hours. The Colab cap of 1.5 units did not cover it. C29 stayed unverified. The round-2 review said IG is 80% of the cost and suggested Shapley first.

## Round 3: results

F0 passes in both layers. The identity hook gives KL 0.0. The null-neuron floor is 2.44e-09 (L1) and 8.26e-08 (L5). The smallest v(all) is 1.80e-05 in L1 (7,363 times the floor) and 2.74e-05 in L5 (332 times). No neuron is excluded.

C1 passes in both layers:

| layer | mean s_L [CI] | median | window CI | neurons with window CI low end >= 0.10 |
|---|---|---|---|---|
| 1 | 0.269 [0.206, 0.333] | 0.231 | [0.266, 0.274] | 31 of 50 |
| 5 | 0.207 [0.166, 0.253] | 0.175 | [0.204, 0.212] | 29 of 50 |

C2 passes for both cuts in both layers:

| layer | cut | median n_H | mean s_L [CI] | window CI |
|---|---|---|---|---|
| 1 | kneedle | 3,332 | 0.255 [0.193, 0.322] | [0.253, 0.262] |
| 1 | p97.5 | 820 | 0.533 [0.460, 0.603] | [0.529, 0.542] |
| 5 | kneedle | 3,158 | 0.207 [0.164, 0.256] | [0.203, 0.212] |
| 5 | p97.5 | 820 | 0.455 [0.396, 0.514] | [0.451, 0.460] |

C3: at p90 the median rho is 20.6 (L1) and 41.9 (L5). The mean rho is unstable: L1 -62 [-253, 100], L5 81 [43, 126]. Four neurons in L1 and one in L5 have phi_L < 0. Non-additivity at p90 is 0.132 [0.072, 0.199] (L1) and 0.080 [0.059, 0.102] (L5). The round-1 share overstated the low share by this amount.

C4 passes in both layers:

| layer | median n | activation coverage | IG top-n coverage | difference |
|---|---|---|---|---|
| 1 | 814 | 0.427 [0.371, 0.488] | 0.682 [0.630, 0.734] | 0.255 [0.212, 0.304] |
| 5 | 727 | 0.506 [0.456, 0.563] | 0.623 [0.578, 0.671] | 0.117 [0.102, 0.132] |

C5: the IG low share at p90 is 0.268 [0.205, 0.332] (L1) and 0.207 [0.166, 0.252] (L5). IG minus Shapley is -0.0004 [-0.0019, 0.0010] and 0.00006 [-0.0003, 0.0004]. IG completeness error is at most 0.0027.

## Deviations and bugs

- A laptop crash killed the first attempt before results. run.py then got per-neuron checkpoints and the tail-only forward.
- Round 3 moved to a Colab L4 with a 6-unit cap. Phase 1 ran the floor and Shapley split. Phase 2 ran IG and coverage sets.
- A timed slice gave 10 s per neuron for Shapley and 48 s for IG. So IG ran on all 100 neurons, and no subset was needed.
- Batch 64 for forward passes and 32 for IG. Precision stayed fp32 without TF32.
- The notebook installs `neural-interp` from GitHub main. Neuron indices are constants.
- Statistics ran on the Mac from R2 checkpoints, to keep L4 time short.
- Two notebook cells have 17 lines, above the 15-line rule. We did not rerun to fix this.

## What we learned

The fixes turned a fragile round-1 result into a clean one. Effects are hundreds to thousands of times above the floor. The Shapley split removes the non-additivity problem. IG on KL fixes the objective mismatch of round 1, and now IG wins at equal size. The review set the wording: the claim is about aggregate mass, not about meaning in low activations. C5 is close to a mathematical identity for a near-quadratic KL, so it is a consistency check, not evidence. Limits: top-damage neurons only, mean ablation only, one model, one data seed.

## Follow-ups

The round-3 review asked for other ablation baselines and random neurons: [Exp-lowact-baselines](Exp-lowact-baselines). It also asked for a second model: [Exp-second-model-lowact](Exp-second-model-lowact).
