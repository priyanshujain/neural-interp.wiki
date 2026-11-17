# Exp: inception_k

## Goal

The paper said that neuron inputs are dense in GPT-2 and Pythia but sparse in InceptionV1, because of ReLU zeros. Nobody had measured this. Our first case study, mixed4e:55, looked sparse. This run measures net-fidelity k in InceptionV1 with the same rule as the GPT-2 census.

## Hypothesis

- H1 (the paper claim): InceptionV1 inputs are sparse. Pass if, for 50 random mixed4e channels under the mean baseline, the median of median k is at most 50 AND at least 50% of channels have median k at most 50. Also reported for mixed4b and mixed4e:55.
- H2: the zero baseline gives smaller k than the mean baseline. Pass if the per-channel ratio median k(zero) / median k(mean) has median below 1 over the 50 random mixed4e channels.
- H3: ReLU-like thresholding matters in GPT-2. Pass if clamping layer-0 MLP outputs at 0 lowers the median of median k under the mean baseline by at least 30%.
- Reading: if H3 fails while H2 passes, sparsity comes from the zero baseline plus ReLU zeros together.

## Setup

- Model: Lucid InceptionV1 (inception5h weights), plain-torch port.
- Images: the 2,000 reference images of the mixed4e:55 run. Shorter side 256, centre crop 224, `x * 255 - 117`.
- Units: mixed4e:55. 50 random mixed4e channels out of 832 (seed 0, excluding 55). 50 random mixed4b channels out of 512 (seed 1). Pre-activation: branch conv output before ReLU.
- Writers: one input channel at one spatial offset of the branch conv. mixed4e: 528 (1x1 and pool), 1,440 (3x3), 800 (5x5). mixed4b: 508, 1,008, 600, 508. The bias is not a writer.
- Hits: top 200 positive pre-activations per channel over all images and positions.
- Baselines: mean (primary, `d_w = c_w - mean(c_w)`), zero (secondary, `d_w = c_w`).
- Metric: net-fidelity k. Sort `d_w` by |d_w|. k is the smallest count so that the partial sum stays within 10% of the full sum for every larger count. Median k per channel over its hits.
- Bootstrap: 95% CI over channels, 2,000 resamples, seed 0. For mixed4e:55, CI over its 200 hits.
- GPT-2 comparison (H3): layer 1, all 3,072 neurons, census setup (1M WikiText-103 tokens, windows of 128, top 200 positive pre-activations, 3,099 writers). Variant (a) unchanged. Variant (b) clamps layer-0 MLP outputs at 0. (b) is a counterfactual decomposition, not a forward pass of a changed model. Check: (a) must reproduce the census (median 236, 5.2%) within 5%.

## Implementation

- The writer contribution is `c_w = W[c, i, dy, dx] * input[i, y+dy, x+dx]`. The sum over writers plus bias equals the pre-activation. Zero-padding positions are writers with `c_w = 0`.
- The port reproduces saved mixed4e:55 activations on 64 images with max error 0.0.
- Code: playground/inception_k/ (inception.py port, full_inception.py, full_gpt2.py, gpt2_census.py, analyse.py, smoke.py, make_nb.py).
- Notebook: experiments/inception_k/inception_k.ipynb. It loads the saved arrays and recomputes summaries and CIs, not forward passes.
- Figure data: playground/inception_k/figdata/ (inception_k.npz, inception_meta.json, inception_summary.json, inception_hits.pt, gpt2_l1_k.npz, gpt2_l1_summary.json).
- Compute: Mac (MPS). Inception: 2,000 images, 101 channels, 160 s. GPT-2: 6,206 fit windows, 267 s.

## Results

All hits have pre-activation at least 45.8. Writer sums reproduce the pre-activation within 0.0051 (float32). GPT-2 decomposition error: 2.3e-5. 33 of 3,072 GPT-2 layer-1 neurons have no positive pre-activation in their top 200, so group statistics use n = 3,039.

Mean baseline unless marked. Brackets are bootstrap 95% CIs.

| unit set | n | median k | share k <= 50 | median k / writers | zero baseline median k |
|---|---|---|---|---|---|
| mixed4e:55 (over hits) | 200 hits | 14.5 [13, 16] of 528 | 96% [93, 98.5] | 0.028 [0.025, 0.030] | 13 [12, 15] |
| mixed4e random | 50 ch | 122 [63.5, 208.5] | 28% [16, 40] | 0.166 [0.102, 0.214] | 61.5 [39.7, 155] |
| mixed4b random | 50 ch | 144 [104.5, 186] | 8% [2, 16] | 0.220 [0.197, 0.246] | 71.75 [50.5, 84] |
| GPT-2 L1 (this run) | 3,039 | 238 of 3,099 | 5.1% | 0.077 | 1,233 |
| GPT-2 L1 (paper) | | 236 of 3,099 | 5.2% | 0.076 | |
| GPT-2 L5 (paper) | | 1,574 of 15,435 | 0.13% | 0.102 | |
| Pythia L1 (paper) | | 382 of 3,086 | 1.9% | 0.124 | |
| Pythia L5 (paper) | | 1,834 of 15,422 | 0.03% | 0.119 | |

Median k by branch. mixed4e random: 1x1 39 (n 19), 3x3 372 (n 18), 5x5 167 (n 8), pool 107 (n 5). mixed4b: 1x1 79.5, 3x3 268, 5x5 136, pool 109.5.

Share of writers exactly 0 at hits: median 46% (mixed4e), 41% (mixed4b), 70% (mixed4e:55).

| test | result | verdict |
|---|---|---|
| H1 mixed4e random | median k 122, 28% at k <= 50 | fail |
| H1 mixed4b random | median k 144, 8% | fail |
| H1 mixed4e:55 | median k 14.5, 96% | pass |
| H2 | ratio k(zero)/k(mean): 0.56 [0.48, 0.69] mixed4e, 0.49 [0.41, 0.58] mixed4b | pass |
| H3 reproduction | 238 vs 236 (+0.8%), 5.1% vs 5.2% | pass |
| H3 | clamping lowers mean-baseline k from 238 to 192 (-19%, bar -30%) | fail |

Under the zero baseline, clamping lowers GPT-2 median k from 1,233 to 108.5. Share k <= 50 rises from 1.7% to 11.2%. Clamping makes 82% of writers exactly 0 at hits.

## What we learned

- The vision contrast is refuted. Small k comes from exact zeros plus a zero baseline, not from the modality.
- mixed4e:55 is an outlier, not typical. It is a 1x1 channel with 70% exact-zero writers.
- In absolute count, Inception k is smaller than GPT-2 k. As a share of writers it is larger: 17% to 22% against 8% to 12% for the language models.
- The 1x1 branch is much sparser than the 3x3 and 5x5 branches. The writer count per branch drives k.
- ReLU zeros alone change k little under a mean baseline. A zero baseline halves k. Exact zeros plus a zero baseline together give small k.
- The paper's sparsity section was an untested story built on one channel. It needs a rewrite with mixed4e:55 as an outlier.
