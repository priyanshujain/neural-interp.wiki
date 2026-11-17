# Exp: privileged_basis

## Summary

What: we test if large-magnitude residual dimensions explain why the trained GPT-2 basis beats random bases for per-dimension cuts.
Verdict: supported in direction. Round 2 main claim passes in 3 of 3 layers. Round 3 S1 fails by a small margin.
Lesson: the basis privilege is a mean |x| effect over about 16 to 32 dimensions, not a kurtosis effect.

Status: partly supported (supported in direction, S1 failed) | Ledger: C31, C31 update | Rounds: 2 and 3 | Date: 2026-11-16

## What we set out to do

[Exp-rotation-basis](Exp-rotation-basis) found, unplanned, that the identity residual basis gives lower per-dimension 90% cut KL than all 10 random rotations (0.0008 against at least 0.0021). Prior work describes a privileged residual basis and outlier dimensions of large magnitude (Elhage et al. 2023, Dettmers et al. 2022, Bondarenko et al. 2021). Review round 1 proposed this test: rotate only the non-outlier subspace and compare with a full rotation.

## Hypothesis

Round 2, pre-registered (2026-11-16, before any run):

- Q0 (replication): A_full > 0 with the CI lower bound above 0, in at least 2 of 3 layers.
- Q1 (main claim): the advantage comes from outlier dimensions. In at least 2 of 3 layers where Q0 holds, the CI lower bound of S is above 0.5.
- Q2 (secondary): the outlier rotation alone breaks it. A_out / A_full has CI lower bound above 0.5 in at least 2 of 3 layers.
- Q3 (control): fixing |O_L| random dimensions does not remove the advantage. A_randfix / A_full has CI lower bound above 0.5 in at least 2 of 3 layers.
- The main claim passes only if Q0, Q1 and Q3 pass.

Round 3, pre-registered (before any round-3 run):

- R3-F: the weight-rotated model matches the unrotated folded model, max abs diff below 1e-6 for all 4 rotation types.
- R3-C: recomputed mean KL differs from the saved round-2 value by less than 1% relative.
- S1: for some k, mabs S(k) has CI lower bound above 0.9 in at least 2 of 3 layers, and randfix(k) / full has CI lower bound above 0.5 at the same k.
- S2: for some k, kurt S(k) has CI lower bound above 0.5 in at least 2 of 3 layers. The prior was that S2 fails.
- S3: descriptive sweep of S(k).

## Experiment design

Common to both rounds:

- Model: GPT-2 small, plain-torch folded port from playground/rotation_basis/.
- Data: the same 200,000 wikitext-103 train tokens, windows of 64, position 0 excluded. 196,875 tokens per layer.
- Readers: MLP neurons in layers 1, 5 and 9. 20 random neurons per layer (numpy seed = layer).
- Hits: top 50 post-GELU activations per neuron. n = 1,000 hits per layer, 3,000 in total.
- Cut: per-dimension 90% on `h = (R w) * (R n)`, with mean ablation of dropped dimensions.
- Metric: KL(clean || patched) of the next-token distribution at the hit position.
- Statistic: `A_T = log(mean KL of type T / mean KL in identity basis)`. `S = 1 - A_nonout / A_full`.
- Bootstrap: 2,000 resamples of hits and rotations, seed 0.

Round 2:

- Outlier set O_L: dimensions with mean |x_d| above 5 times the median, clamped to between 2 and 16 dimensions.
- Rotation types, seeds 1 to 20 each: full (Haar on the 767-dim complement of all-ones), nonout (O_L fixed, Haar elsewhere), out (Haar inside O_L only), randfix (|O_L| random non-outlier dimensions fixed, seed = rotation seed + 500).

Round 3:

- Sweep of k in {1, 2, 4, 8, 16, 32}. Two fixed-set definitions: mabs (top k by mean |x_d|) and kurt (top k by excess kurtosis).
- Control randfix(k): k random dimensions outside the mabs top 32.
- Seeds 1 to 10 per type, for compute.

## Implementation

- All rotations fix the all-ones vector, so LN centering and sigma stay the same.
- The experiment rotates activations, not weights. It computes the cut on `(R w) * (R n)` and patches the unrotated model. R is orthogonal to 4e-15, so the sum of h does not change.
- Round 3 R3-F builds the weight-rotated model to show the function is the same. wte, wpe, attention and MLP output weights and biases are right-multiplied by `R^T`. Attention qkv, MLP input and unembed are left-multiplied by R.
- Round 2 notebook: experiments/privileged_basis/privileged_basis.ipynb. Code: playground/privileged_basis/ (build.py, cells.py). Figure data: playground/privileged_basis/figdata/ (kl.npz, outlier_stats.npz, summary.json).
- Round 3 notebook: experiments/privileged_basis/privileged_basis_round3.ipynb. Code: playground/privileged_basis/round3/cells3.py. Data: playground/privileged_basis/round3/figdata/ (sweep_partial.npz, confirm_kl.npz, summary.json).
- Compute: Mac only. No Colab in either round. The round-3 sweep was about 580 forward sets at about 15 s each.

## Results

### Round 2

Folded port vs HF in float64: max abs logprob error 6.6e-13. Own-value patch: max error 2.3e-4 (float32).

Outlier sets O_L:

- Layer 1, 13 dims (64, 87, 101, 266, 288, 326, 373, 393, 447, 480, 640, 745, 756). Top ratio 32.9.
- Layer 5, 7 dims (64, 87, 266, 326, 373, 393, 447).
- Layer 9, 5 dims (64, 266, 373, 447, 481).
- Top kurtosis dimensions (for example 590, 554, 62 in layer 1) do not overlap these sets.

Mean KL in the identity basis: 6.7e-5 (layer 1), 7.7e-5 (layer 5), 1.05e-4 (layer 9).

| layer | A_full | A_nonout | A_out | A_randfix | S | A_out/A_full | A_randfix/A_full |
|---|---|---|---|---|---|---|---|
| 1 | 1.338 [1.232, 1.439] | 0.300 [0.195, 0.396] | 0.001 [-0.049, 0.058] | 1.309 [1.197, 1.420] | 0.776 [0.715, 0.846] | 0.001 [-0.037, 0.044] | 0.979 [0.907, 1.054] |
| 5 | 1.297 [1.177, 1.419] | 0.325 [0.181, 0.477] | 0.034 [0.007, 0.061] | 1.246 [1.096, 1.426] | 0.750 [0.653, 0.851] | 0.026 [0.006, 0.047] | 0.961 [0.878, 1.059] |
| 9 | 1.121 [1.059, 1.185] | 0.462 [0.411, 0.517] | -0.017 [-0.036, -0.001] | 1.095 [1.037, 1.157] | 0.588 [0.546, 0.626] | -0.015 [-0.033, -0.001] | 0.977 [0.927, 1.031] |

- A full rotation raises the mean cut KL by a factor of 3.1 to 3.8. All 20 full rotations are worse than identity in every layer. All 60 neurons have higher full-rotation KL than identity KL.
- Q0 pass (3 of 3). Q1 pass (3 of 3, S lower bounds 0.715, 0.653, 0.546). Q3 pass (3 of 3, random fixed dims leave 96% to 98% of the effect). Main claim passes.
- Q2 fails (0 of 3). A rotation inside the outlier subspace alone does not raise KL.

### Round 3

- R3-F pass. Max abs log-prob diff: full 5.7e-13, nonout 1.2e-12, out 2.6e-13, randfix 7.4e-13. The old check still prints 21.67.
- R3-C pass. Relative difference 0.0 for identity, full (seeds 1 to 10) and nonout (seeds 1 to 3) in all 3 layers.
- A_full with seeds 1 to 10: layer 1 1.287 [1.174, 1.393], layer 5 1.322 [1.191, 1.463], layer 9 1.128 [1.044, 1.212].

S(k) with 95% bootstrap CI:

| layer | set | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 |
|---|---|---|---|---|---|---|---|
| 1 | mabs | 0.001 [-0.108, 0.107] | 0.138 [0.012, 0.258] | 0.217 [0.111, 0.315] | 0.578 [0.490, 0.658] | 0.838 [0.784, 0.897] | 0.948 [0.887, 1.010] |
| 1 | kurt | 0.018 [-0.094, 0.134] | 0.011 [-0.090, 0.107] | -0.008 [-0.123, 0.105] | 0.019 [-0.098, 0.133] | 0.020 [-0.083, 0.130] | 0.020 [-0.094, 0.136] |
| 1 | randfix | -0.035 [-0.171, 0.115] | -0.027 [-0.155, 0.095] | -0.002 [-0.121, 0.127] | 0.058 [-0.061, 0.175] | -0.026 [-0.151, 0.088] | 0.025 [-0.091, 0.142] |
| 5 | mabs | 0.110 [-0.027, 0.222] | 0.291 [0.207, 0.375] | 0.448 [0.367, 0.523] | 0.824 [0.730, 0.913] | 0.943 [0.897, 0.990] | 0.940 [0.872, 1.002] |
| 5 | kurt | 0.019 [-0.094, 0.121] | -0.016 [-0.129, 0.095] | -0.033 [-0.144, 0.069] | 0.002 [-0.103, 0.095] | 0.146 [0.055, 0.236] | 0.112 [0.024, 0.192] |
| 5 | randfix | -0.017 [-0.113, 0.083] | -0.015 [-0.111, 0.079] | 0.054 [-0.047, 0.149] | -0.007 [-0.107, 0.101] | 0.068 [-0.032, 0.176] | 0.035 [-0.065, 0.124] |
| 9 | mabs | 0.176 [0.110, 0.238] | 0.302 [0.245, 0.355] | 0.571 [0.525, 0.615] | 0.786 [0.742, 0.830] | 0.907 [0.866, 0.950] | 0.940 [0.901, 0.979] |
| 9 | kurt | 0.007 [-0.073, 0.078] | 0.010 [-0.064, 0.078] | 0.003 [-0.078, 0.079] | 0.013 [-0.063, 0.080] | 0.198 [0.115, 0.274] | 0.300 [0.233, 0.362] |
| 9 | randfix | 0.021 [-0.057, 0.095] | 0.034 [-0.063, 0.119] | 0.004 [-0.070, 0.069] | 0.048 [-0.027, 0.115] | 0.048 [-0.025, 0.115] | 0.051 [-0.025, 0.116] |

- S1 fails by the registered rule. Only layer 9 at k = 32 has a mabs lower bound above 0.9 (0.901). Layer 1 at k = 32 reaches 0.887. Layer 5 at k = 16 reaches 0.897.
- S2 fails. The best kurt lower bound is 0.233 (layer 9, k = 32). The mabs and kurt top-32 sets share only 4, 4 and 6 dimensions.
- The randfix control keeps 95% to 103% of A_full at every k.

No figure exists for this experiment. No modes were fitted, so no cluster report exists.

## Deviations and bugs

Round 2:

- D1: a laptop crash killed the first attempt after the smoke run. The full run had not started. The resumed run used the unchanged code. Smoke numbers are not used.
- D2: `jupyter nbconvert` was not installed. The run used `jupyter execute --inplace`. No code change.
- D3 (bug): the sanity print "rotated model vs HF float64" gave 21.67, not about 1e-12. The filter `k[:2] in ["o", "bo"]` never matched keys such as `o5`. So the check rotated the attention output biases and not the attention output weights. The experiment itself never runs a rotated model, so results were not affected. The bug was left in the executed notebook, and round 3 fixed the check.

Round 3:

- R3-D1: the first execution failed in the last cell. `json.dump` could not write a numpy float32. The sweep KLs were already saved. We cast to float and ran again, reusing the 540 saved sweep entries. No threshold, set or seed changed.
- R3-D2: the mabs and kurt sets come from the round-2 statistics, as registered.
- Round 3 reduced seeds from 20 to 10, as pre-registered, for compute.
- The round-2 review linked "Q2 fail" to A_nonout. In the registration Q2 is A_out / A_full. Round 3 kept Q2 as registered and tested A_nonout through the sweep.

## What we learned

- The advantage comes from keeping large-magnitude dimensions apart from the bulk, not from the exact outlier axes. Mixing outliers among themselves costs nothing (Q2 fail).
- Fixing more mean |x| dimensions removes more of the effect, smoothly with k. At k = 32 the point estimate of S is 0.94 to 0.95 in all layers.
- Kurtosis does not explain the effect. Fixing the top 32 kurtosis dimensions removes at most 30%.
- The paper cannot say "outliers only". It can say that fixing the top 32 mean |x| dimensions removes 94% to 95% of the log effect (lower bounds 0.87 to 0.90).
- The round-2 cap of 16 and the 5x median rule (5 to 13 dimensions) understated the outlier share.
- Reviews note that prior work (outlier dimensions, privileged basis, QuaRot, SpinQuant) already shows a privileged basis. The new part is narrow: per-dimension circuit cuts depend on it, and magnitude matters more than kurtosis.
- A sanity check that prints a wrong number must be fixed before results go out. D3 cost a full round of review doubt.

## Follow-ups

- Review round 3 lists k = 64 with 20 seeds as optional and of low value. It was not run.
- Review round 6 lists C31 for the paper: "Fixing the 32 largest-magnitude dimensions removes 0.94 to 0.95 of the rotation cost", with the S1 miss stated.
- Origin: [Exp-rotation-basis](Exp-rotation-basis).
