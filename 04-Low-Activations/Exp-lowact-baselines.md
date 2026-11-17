# Exp-lowact-baselines: low-activation share under zero, mean and resample ablation

## Summary

- What: we repeated the low-activation Shapley split under mean, zero and resample ablation, on two split seeds, plus random neurons.
- Verdict: supported per neuron in all 12 cells. A post hoc check showed the layer-sum wording is false in early layers.
- Lesson: the per-neuron share is not a property of mean ablation, but one or two neurons dominate the summed effect.

Status: supported (per neuron). Ledger: C37. Round: 4. Date: 2026-11-16.

![Low activations](images/figA1_low_activations.png)

## What we set out to do

The round-3 review said the [Exp-lowact-rerun](Exp-lowact-rerun) result may be a property of mean ablation. Positions near the mean get small patches by construction. The review also asked for random neurons and a second data seed.

## Hypothesis

Pre-registered primary claim, top group: in each of 12 cells (3 ablation types x 2 layers x 2 data seeds), mean s_L at p90 has a CI lower bound of at least 0.15, and mean s_L at p97.5 has a CI lower bound of at least 0.30. In words: "positions near the baseline hold at least 15% of a neuron's ablation effect, and a p97.5 sample misses at least 30%." The random group uses the same thresholds as a descriptive test only.

The effect-weighted share was post hoc, from the round-4 review.

## Experiment design

- Model: GPT-2 small, MLP layers 1 and 5, post-GELU input of `mlp.c_proj`.
- Top group: the same top-50 damage neurons per layer as lowact_rerun.
- Random group: 50 neurons per layer from outside the top 50 and the null neuron, `np.random.default_rng(0).choice`.
- Data seeds: seed 0 is the lowact_rerun data. Seed 1 uses seed 1 for the document split and the eval permutation. Each has 32,768 eval tokens.
- Ablation types: mean (`r_t = b`), zero (`r_t = 0`), resample (`r_t = a_{pi(t)}`, one random permutation of eval positions per seed, shared by all neurons).
- Score and split: as lowact_rerun. Cuts p90, kneedle, p97.5 on `dev_t = |a_t - r_t|`. No IG.
- Floor: identity hook and null neuron (L1: 588, L5: 416) per layer and seed.
- Statistics: bootstrap over neurons, 2,000 resamples, seed 0.

## Implementation

Each type sets `a_t` to a replacement `r_t` at the masked positions. The Shapley low share is `s_L = phi_L / v(all)` with `phi_L = 0.5 * (v(L) + v(all) - v(H))`. The seed-0 mean-ablation top-group values reuse the lowact_rerun checkpoints. A reproduction check on L1 neuron 342 gave v(all) = 1.9457034628e-04, the same to all printed digits.

Code: playground/lowact_baselines/build_nb.py, playground/lowact_baselines/analyze.py, playground/lowact_baselines/examples.py. Notebook: experiments/lowact_baselines/lowact_baselines.ipynb. Outputs: playground/lowact_baselines/summary.json, playground/lowact_baselines/figdata/lowact_baselines.npz, figdata/neuron_table.json, figdata/examples.json. Compute: Colab L4, fp32 without TF32, about 2 h, about 3.9 units against a 4-unit cap. A timed slice gave 10 s per neuron and type in L1 and 8 s in L5.

## Results

Floor passes in every cell. The identity hook gives KL 0.0. The smallest top-group v(all) is 1.65e-05. The smallest random-group v(all) is 9.16e-08, 37 times the L1 floor.

Primary claim holds in all 12 cells. Top 50 neurons, mean s_L with CI, median in brackets:

| seed | type | layer | s_L p90 [CI] (median) | s_L p97.5 [CI] (median) | pass |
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

The smallest p90 lower bound is 0.166. Seed 1 changes no mean by more than 0.004. Median rho at p90 (seed 0): mean 20.6 and 41.9, zero 24.1 and 25.5, resample 18.5 and 29.7. Under resample, no neuron has phi_L < 0.

Random group (seed 0, 35 neurons per layer, descriptive):

| type | layer | median v(all) | s_L p90 [CI] (median) | s_L p97.5 [CI] (median) | median rho p90 |
|---|---|---|---|---|---|
| mean | 1 | 1.90e-05 | 0.330 [0.262, 0.395] (0.433) | 0.501 [0.404, 0.591] (0.663) | 11.8 |
| mean | 5 | 3.19e-05 | 0.208 [0.158, 0.264] (0.138) | 0.379 [0.307, 0.454] (0.352) | 56.2 |
| zero | 1 | 2.34e-05 | 0.488 [0.439, 0.533] (0.483) | 0.664 [0.606, 0.718] (0.711) | 9.6 |
| zero | 5 | 4.81e-05 | 0.507 [0.442, 0.570] (0.543) | 0.647 [0.578, 0.708] (0.696) | 7.6 |
| resample | 1 | 3.46e-05 | 0.325 [0.261, 0.387] (0.436) | 0.551 [0.457, 0.640] (0.718) | 11.7 |
| resample | 5 | 5.42e-05 | 0.223 [0.178, 0.272] (0.175) | 0.465 [0.393, 0.540] (0.488) | 42.4 |

Post hoc (round-4 review): the KL-weighted low share at p90 is 0.019 (mean), 0.025 (zero), 0.083 (resample) in L1, and 0.110, 0.493, 0.170 in L5. Seed 1 is within 0.007.

Examples: L5 n29 (top activations on "British", "England", "naval") has low-region positions on "Lieutenant", "fleet", "Japanese". These are close to the top theme. For L5 n2526 the low examples show no clear theme.

## Deviations and bugs

- Budget cut: only 35 of 50 random neurons per layer ran, seed 0 only. The 4-unit cap ended the run. The top group is complete.
- Four run cells were added on Colab during the run.
- Two Colab `run_cell` calls of about 30 minutes lost their MCP connection. The kernel kept running, and we checked progress in R2.
- The pre-registration did not fix which contexts to show.
- Another agent's runtime was active during the first hour, so the balance drop (194.16 to 189.31) is shared.

## What we learned

The per-neuron result does not depend on mean ablation: zero and resample give the same or larger shares. Zero ablation cannot carry a claim about low activations. GELU outputs sit mostly between -0.17 and 0, so zero ablation shifts every position by a constant offset. The weighted check changed the reading. In early layers one neuron holds about half the summed effect and acts almost only at high activations. So "for a typical top-damage neuron, the near-baseline 90% hold 21% to 31% of its effect" holds. "Most of the summed MLP effect in a layer sits at low activations" is false in early layers. Seed 1 reuses the same 1M tokens, so it is a split seed, not a data replication.

## Follow-ups

The round-4 review asked for a pre-registered weighted share with CIs: [Exp-lowact-weighted](Exp-lowact-weighted). The same claim in a larger model: [Exp-second-model-lowact](Exp-second-model-lowact).
