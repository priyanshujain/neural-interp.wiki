# Exp-lowact-weighted: effect-weighted low-activation share

## Summary

- What: we pre-registered the KL-weighted low share with CIs, from saved checkpoints of GPT-2 small and medium.
- Verdict: refuted as pre-registered. W1, W2 and W3 all fail their CI thresholds.
- Lesson: the point estimates show early layers are dominated by one high-activation neuron, but heavy tails make the CIs too wide for a firm claim.

Status: refuted. Ledger: C42. Round: 5. Date: 2026-11-16.

![Low activations](images/figA1_low_activations.png)

## What we set out to do

[Exp-lowact-baselines](Exp-lowact-baselines) and [Exp-second-model-lowact](Exp-second-model-lowact) found a post hoc pattern. Weighted by effect size, the early-layer low share is only 0.02 to 0.08. The round-4 review asked for a pre-registered test with CIs, with and without the top neuron. It also asked us to engage Oikarinen and Weng 2024 and Goodfire 2026.

## Hypothesis

Pre-registered before any computation:

- W1: in early layers (small L1, medium L2), the weighted low share at p90 is small under mean and resample ablation. Pass if the upper CI of W is below 0.15 in both early layers.
- W2: the early-layer result is not one neuron. Pass if the upper CI of W without the largest neuron is below 0.15.
- W3: in later layers (small L5, medium L10), W is not small. Pass if the lower CI of W is at least 0.15 in both.
- p97.5 is descriptive. Zero ablation is reported but carries no claim.

## Experiment design

- Models: GPT-2 small (L1, L5) and GPT-2 medium (L2, L10).
- Units: top-50 damage neurons per layer that pass the F0 floor (all 50 pass in every cell).
- Data: saved checkpoints only, no new forward passes. 256 windows of 128 tokens (32,768 positions). Seed 0 split, seed 1 as a check for GPT-2 small.
- Metric: `W = sum_i phiL_i / sum_i v(all)_i`, with `phiL_i = 0.5 (v(low) + v(all) - v(high))`.
- Control: the per-neuron mean share for the same neurons.
- Statistics: bootstrap over neurons, 2,000 resamples, seed 0.

## Implementation

The script reads the per-neuron checkpoints and sums phi_L and v(all) over neurons in each cell. "No top" drops the neuron with the largest v(all). A second script pulls the top contexts of the dominant neurons.

Code: playground/lowact_weighted/weighted.py, playground/lowact_weighted/contexts.py, playground/lowact_weighted/build_nb.py. Notebook: experiments/lowact_weighted/lowact_weighted.ipynb. Inputs: playground/lowact_rerun/ck_256, playground/lowact_baselines/ck, playground/second_model/ck. Outputs: playground/lowact_weighted/summary.json, figdata/weighted.npz, figdata/top_neuron_contexts.json. Compute: Mac only, no GPU.

## Results

| cell | kind | W p90 [95% CI] | no top p90 | W p975 | no top p975 | per-neuron p90 mean / median |
| --- | --- | --- | --- | --- | --- | --- |
| small L1 | mean | 0.019 [0.004, 0.137] | 0.038 [0.012, 0.179] | 0.301 [0.230, 0.351] | 0.287 [0.207, 0.404] | 0.269 / 0.231 |
| small L1 | resample | 0.083 [0.054, 0.250] | 0.110 [0.055, 0.300] | 0.541 [0.437, 0.596] | 0.520 [0.409, 0.625] | 0.309 / 0.328 |
| small L1 | zero | 0.025 [0.006, 0.166] | 0.048 [0.014, 0.230] | 0.323 [0.252, 0.401] | 0.311 [0.229, 0.473] | 0.269 / 0.226 |
| small L5 | mean | 0.110 [0.041, 0.236] | 0.175 [0.113, 0.251] | 0.281 [0.130, 0.500] | 0.431 [0.349, 0.515] | 0.207 / 0.175 |
| small L5 | resample | 0.170 [0.093, 0.283] | 0.226 [0.164, 0.293] | 0.441 [0.270, 0.626] | 0.579 [0.508, 0.634] | 0.240 / 0.237 |
| small L5 | zero | 0.493 [0.079, 0.661] | 0.385 [0.057, 0.635] | 0.657 [0.204, 0.834] | 0.540 [0.158, 0.802] | 0.283 / 0.239 |
| medium L2 | mean | 0.024 [0.010, 0.127] | 0.071 [0.041, 0.152] | 0.048 [0.021, 0.230] | 0.134 [0.077, 0.273] | 0.308 / 0.275 |
| medium L10 | mean | 0.274 [0.170, 0.417] | 0.322 [0.216, 0.443] | 0.472 [0.323, 0.663] | 0.556 [0.429, 0.694] | 0.418 / 0.455 |

Seed 1 (small only) is within 0.025 of seed 0 in every W at p90.

Verdicts:

| Test | Result |
|---|---|
| W1 | fail. Mean passes in both early layers (upper CI 0.137 and 0.127). Small L1 resample has upper CI 0.250. |
| W2 | fail. No top: small L1 mean upper CI 0.179, resample 0.300, medium L2 mean 0.152. |
| W3 | fail. Medium L10 passes (lower CI 0.170). Small L5 fails (0.041 mean, 0.093 resample). |

Dominant neurons:

- GPT-2 small L1 #2730: v(all) 0.0377, 0.456 of the summed v(all). s_L -0.004 at p90. It fires on capitalised word starts after a sentence or heading boundary (" It", " One", " After").
- GPT-2 medium L2 #3574: v(all) 0.0164, 0.678 of the summed v(all). s_L 0.002 at p90. It fires on the first subword piece of a split word (" Kil", " Cre", " Rh").
- Later layers: small L5 #464 holds 0.329 of the sum. Medium L10 #1221 holds 0.152.

## Deviations and bugs

- GPT-2 medium has mean-ablation checkpoints only, so medium zero and resample cells are not computed. The pre-registration stated this limit.
- The bootstrap is over neurons, not text windows. The CI is wide where one neuron dominates.

## What we learned

The point estimates are clear. In early layers W at p90 is 0.02 to 0.08, against a per-neuron mean of 0.27 to 0.31. Heavy tails in v(all) make the CIs wide, so the pre-registered thresholds fail. The per-neuron share and the weighted share answer two different questions. Per neuron, a typical top-damage neuron gets 0.2 to 0.4 of its effect from the low 90%. Summed over an early layer, one neuron with almost no low-region effect holds 0.46 or 0.68 of the total.

Prior work: our per-neuron share agrees in direction with Oikarinen and Weng 2024 but is far larger than the under-2% figure the review cited (not checked in their paper body). Our W in early layers agrees with Goodfire (2.9% loss rise after ablation of the 92.2% weakest activations). But W is a sum of single-neuron effects, not a joint ablation. O'Mahony et al. (arXiv 2411.10019) agree qualitatively with the per-neuron result.

## Follow-ups

The paper uses the per-neuron wording only, as appendix D.1. The round-6 review rated C42 as "refuted on CI", descriptive only. Per-neuron results: [Exp-lowact-rerun](Exp-lowact-rerun), [Exp-lowact-baselines](Exp-lowact-baselines), [Exp-second-model-lowact](Exp-second-model-lowact).
