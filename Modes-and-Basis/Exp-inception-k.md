# Are the inputs of InceptionV1 channels sparse, and does that come from ReLU or from the baseline?

An earlier draft of our paper claimed that neuron inputs are sparse in the image model InceptionV1 but dense in GPT-2 and Pythia, because of ReLU zeros. Nobody had measured this claim. We measured how many inputs carry each channel's activation in InceptionV1, with the same rule as our GPT-2 census. Random mixed4e channels need a median of 122 inputs, and only 28% of them need at most 50. So InceptionV1 inputs are not sparse in general, and the claim fails. Only mixed4e:55, our first case study, is sparse (14.5 inputs). In GPT-2, clamping at zero alone lowers the count by 19%, but clamping together with a zero reference point lowers it from 1,233 to 108.5.

## Background

InceptionV1 (GoogLeNet) is an image classifier built from "mixed" blocks. Each block runs four convolution branches in parallel (1x1, 3x3, 5x5, and a pool branch) and stacks their output channels. A channel read at one spatial position is one number, and we call it a unit here. mixed4e:55 is channel 55 of the 1x1 branch of block mixed4e. It fires for cats and for cars. Our earlier work on it ([Exp-mixed4e-55-modes](Exp-mixed4e-55-modes)) used it as the main example. It looked sparse in its inputs, and the paper draft generalised this to the whole model.

In GPT-2 small, the census ([Exp-sparse-neuron-census](Exp-sparse-neuron-census)) measured the same quantity for all 3,072 layer-1 neurons. The median neuron needed 236 of 3,099 writers, and only 5.2% of neurons needed at most 50.

Terms used on this page:

- **Writer.** One input term of a unit's pre-activation (the value before ReLU). In InceptionV1, a writer is one input channel at one spatial offset of the branch convolution. Its contribution is `c_w = W[c, i, dy, dx] * input[i, y+dy, x+dx]`: the weight times the input value. The sum of all contributions plus the bias equals the pre-activation. The bias is not a writer. In GPT-2 layer 1, the writers are the earlier heads, layer-0 MLP neurons, embeddings and the bias, read through the neuron's input weights (3,099 writers).
- **Writer count per branch.** mixed4e: 528 for the 1x1 and pool branches, 160 x 9 = 1,440 for 3x3, 32 x 25 = 800 for 5x5. mixed4b: 508, 112 x 9 = 1,008, 24 x 25 = 600, 508.
- **Hit.** One of the 200 image positions where a channel has its largest positive pre-activations, over all images and positions. Several hits can come from one image.
- **Baseline.** The reference point that each contribution is measured from. The mean baseline uses `d_w = c_w - mean(c_w)`, with the mean over all positions of all images. The zero baseline uses `d_w = c_w`.
- **k (net-fidelity k).** On one hit, sort the writers by the size of `d_w`, largest first. k is the smallest count such that the partial sum stays within 10% of the full sum for every larger count. A small k means a few writers carry the net activation, and the rest cancel or are small. We report the median k over a channel's 200 hits.
- **Exact zero.** A writer whose contribution is exactly 0, because its input is a ReLU output at zero or a zero-padding position.

## Question and prediction

The question: is InceptionV1 input sparse, and if so, is ReLU the cause? The run tested three hypotheses, fixed before any k was computed.

- **Random channels are sparse (H1).** Over 50 random mixed4e channels, under the mean baseline, the median of median k is at most 50, and at least 50% of channels have median k at most 50. This is the paper claim itself. We report the same test for 50 random mixed4b channels and for mixed4e:55.
- **The zero baseline shrinks k (H2).** The per-channel ratio median k (zero) / median k (mean) has a median below 1 over the 50 mixed4e channels. If true, part of the sparsity comes from the reference point, not from the model.
- **ReLU zeros alone shrink k (H3).** In GPT-2 layer 1, we replace the layer-0 MLP outputs by `max(a, 0)`, so negative GELU outputs become exact zeros, as with ReLU. Pass if this lowers the median of median k under the mean baseline by at least 30%. This tests whether exact zeros alone, in a language model, give vision-like sparsity.

The run doc fixed the reading in advance: if H3 fails while H2 passes, sparsity comes from the zero baseline plus ReLU zeros together.

## Method

1. We ported Lucid InceptionV1 (inception5h weights) to plain PyTorch. The port reproduces the saved mixed4e:55 activations of the earlier run on 64 images with max error 0.0. This check removes the risk that a port bug changes k.
2. We ran the 2,000 reference images of the mixed4e:55 run through the port. Preprocessing matches that run: shorter side 256, centre crop 224, `x * 255 - 117`.
3. We drew the channels. Random channels avoid a choice biased toward our case study, and mixed4b is a second layer, so a result is not specific to one block.
4. For each channel we took its 200 hits and computed every writer contribution. We checked that the writer sum plus bias equals the pre-activation.
5. We computed k on each hit under both baselines, then the group statistics with bootstrap CIs.
6. For H3 we reran the GPT-2 layer-1 census setup on the same hits with two writer variants: (a) unchanged, (b) layer-0 MLP outputs clamped at 0. Variant (b) is a counterfactual decomposition, not a forward pass of a changed model: hits and normalisation scales come from the real model. Variant (a) must reproduce the census (median 236, 5.2%) within 5%. This check shows that the GPT-2 pipeline is the same as before.

Exact settings:

- mixed4e: 50 of 832 channels, channel 55 excluded, numpy `default_rng` seed 0. mixed4b: 50 of 512 channels, seed 1.
- Hits: top 200 positive pre-activations per channel. Mean baseline over all 2,000 x 196 positions (both layers are 14 x 14).
- k tolerance: 10%.
- Bootstrap: 95% CI over channels, 2,000 resamples, seed 0. For mixed4e:55 alone, the CI is over its 200 hits.
- GPT-2: small, layer 1, all 3,072 neurons, 1M WikiText-103 tokens, windows of 128 tokens, 80/20 document split with seed 0, fit set (6,206 windows), top 200 positive pre-activations, 3,099 writers with frozen layer-norm scale.

Channels in each group (branch in brackets):

- mixed4e random, 1x1 (19): 60, 23, 73, 66, 212, 223, 32, 18, 13, 214, 4, 139, 103, 27, 2, 242, 143, 6, 246. 3x3 (18): 401, 400, 435, 318, 515, 555, 443, 499, 537, 483, 512, 332, 348, 505, 436, 540, 448, 395. 5x5 (8): 688, 666, 582, 692, 644, 620, 656, 592. Pool (5): 724, 749, 773, 704, 808.
- mixed4b random, 1x1 (18): 149, 9, 67, 61, 66, 147, 60, 117, 41, 141, 13, 101, 59, 131, 129, 31, 122, 16. 3x3 (18): 351, 219, 246, 263, 190, 252, 251, 378, 237, 221, 261, 382, 364, 195, 200, 308, 224, 160. 5x5 (9): 445, 406, 386, 442, 398, 411, 418, 393, 385. Pool (5): 483, 451, 500, 492, 497.

## Results

Quality checks first. All Inception hits have a pre-activation of at least 45.8. Writer sums reproduce the pre-activation within 0.0051 (float32). The GPT-2 decomposition error is 2.3e-5. 33 of the 3,072 GPT-2 neurons have no positive pre-activation among their top 200, so the GPT-2 statistics use 3,039 neurons.

### Random InceptionV1 channels are not sparse (H1 fails)

Random channels in both layers need far more than 50 writers, and only mixed4e:55 passes.

![Per-channel median k](images/inception_k_channels.png)

*Panel A: each dot is one channel, coloured by branch. Most 3x3 and 5x5 channels lie far above the k = 50 line, and only 1x1 channels fall below it often. mixed4e:55 is the lowest point. Panel B: each mark is one random channel, a circle for mixed4e and a square for mixed4b. Marks below the diagonal need fewer writers under the zero baseline. Most marks lie below it, but some channels lie above, mostly 5x5 and 3x3.*

Under the mean baseline (95% bootstrap CI in brackets):

| Unit set | Count | Median k (writers) | Share with k at most 50 | Median k as share of writers | Median k, zero baseline (writers) |
|---|---|---|---|---|---|
| mixed4e:55 | 200 hits | 14.5 [13, 16] of 528 | 96% [93, 98.5] of hits | 0.028 [0.025, 0.030] | 13 [12, 15] |
| mixed4e random | 50 channels | 122 [63.5, 208.5] | 28% [16, 40] | 0.166 [0.102, 0.214] | 61.5 [39.7, 155] |
| mixed4b random | 50 channels | 144 [104.5, 186] | 8% [2, 16] | 0.220 [0.197, 0.246] | 71.75 [50.5, 84] |
| GPT-2 L1 (this run) | 3,039 neurons | 238 of 3,099 | 5.1% | 0.077 | 1,233 |
| GPT-2 L1 (census) | | 236 of 3,099 | 5.2% | 0.076 | |
| GPT-2 L5 (paper draft) | | 1,574 of 15,435 | 0.13% | 0.102 | |
| Pythia L1 (paper draft) | | 382 of 3,086 | 1.9% | 0.124 | |
| Pythia L5 (paper draft) | | 1,834 of 15,422 | 0.03% | 0.119 | |

L1 and L5 mean layer 1 and layer 5. Pythia is a second open language model family. The share column counts channels for InceptionV1 rows and neurons for language model rows, except mixed4e:55, which counts hits.

mixed4e random fails both parts of the bar: median 122 writers against 50, and 28% against 50%. mixed4b fails by a wider margin. In absolute count, InceptionV1 needs fewer writers than GPT-2 layer 1 (122 to 144 against 238). As a share of writers, InceptionV1 is denser: 17% to 22% against 8% to 12% for the language model rows.

### The branch type sets k

The 1x1 branch is much sparser than the other branches, and mixed4e:55 is a 1x1 channel.

| Branch | mixed4e channels | mixed4e median k (writers) | mixed4b channels | mixed4b median k (writers) |
|---|---|---|---|---|
| 1x1 | 19 | 39 of 528 | 18 | 79.5 of 508 |
| 3x3 | 18 | 372 of 1,440 | 18 | 268.25 of 1,008 |
| 5x5 | 8 | 167.25 of 800 | 9 | 136 of 600 |
| Pool | 5 | 107 of 528 | 5 | 109.5 of 508 |

The 3x3 branch has the most writers and the largest k. Writer count does not explain everything: the 1x1 and pool branches both have 528 writers in mixed4e, but k is 39 against 107 (derived from the table). The share of exactly-zero writers at hits differs in the same direction. Its median is 46% (mixed4e random), 41% (mixed4b random) and 70% (mixed4e:55).

### The zero baseline roughly halves k (H2 passes)

The median per-channel ratio k (zero) / k (mean) is 0.56 [0.48, 0.69] for mixed4e and 0.49 [0.41, 0.58] for mixed4b. The ratio is not below 1 for every channel. Under the zero baseline, k is larger for 10 of 50 mixed4e channels and 4 of 50 mixed4b channels (derived). Panel B shows these as the marks above the diagonal. Of the 14, 6 are 5x5 channels and 3 are 3x3 (derived), with the rest 1x1 or pool.

### ReLU zeros alone change GPT-2 k little (H3 fails)

The reproduction passes: 238 writers against 236 (+0.8%), and 5.1% against 5.2%. Clamping then makes 82% of writers exactly zero at hits, but k moves much less than the bar.

| GPT-2 layer-1 writers | Median k, mean baseline (writers) | Share k at most 50, mean baseline | Median k, zero baseline (writers) | Share k at most 50, zero baseline |
|---|---|---|---|---|
| (a) unchanged GELU | 238 | 5.1% | 1,233 | 1.7% |
| (b) clamped at 0 | 192 | 9.7% | 108.5 | 11.2% |

Under the mean baseline, clamping lowers k by 19%, below the 30% bar. Under the zero baseline, clamping lowers k from 1,233 to 108.5 writers. So the large drop needs both factors at once: exact zeros and a zero baseline. This is the reading the run doc fixed in advance for "H3 fails, H2 passes".

## Worked example

mixed4e:688 is a 5x5 channel with 800 writers. Its median k under the mean baseline is 129.5 writers, close to the mixed4e group median of 122. Over its 200 hits, k runs from 34 (10th percentile) to 248 (90th percentile) writers. Only 17.5% of its hits need at most 50 writers. Its hits have pre-activations from 975.1 to 1,773.3. At a typical hit, 21% of its writers are exactly zero (median over hits), far below the 70% of mixed4e:55.

This channel goes against the H2 mean. Under the zero baseline, its median k rises to 231.5 writers, and only 5.5% of hits need at most 50. The zero baseline gives a smaller k on only 25% of its hits. The author's reading, not tested: few exact zeros leave the zero baseline little to remove, and the offsets that the mean baseline cancels add up. The group median still falls under the zero baseline. This run did not test why.

Compare mixed4e:55: k runs from 6 to 35 writers (10th to 90th percentile) under the mean baseline. Under the zero baseline, 99.5% of its hits need at most 50 writers. (All values in this section are derived from the per-hit arrays.)

## What this means

The paper draft's contrast between sparse vision inputs and dense language inputs is refuted. The draft built the contrast on one channel, and that channel is an outlier: a 1x1 channel with 70% exactly-zero writers. A typical InceptionV1 channel needs a larger share of its writers than a GPT-2 layer-1 neuron. In GPT-2, small k appears only when exact zeros meet a zero baseline. This suggests, but the run did not test in InceptionV1, that small k in image models comes from the same two factors and not from the image domain. For mixed4e:55 the two baselines give almost the same k (14.5 and 13), so the baseline does not explain that channel. For the larger project, mixed4e:55 cannot stand for InceptionV1 neurons in claims about input sparsity. The ledger decision (C28) is to rewrite the sparsity section of the paper with mixed4e:55 as an outlier.

## Limits

- Only two blocks (mixed4e, mixed4b) and 50 random channels per block. Other layers can differ.
- Hits are top activations only. k at typical positions is not measured.
- The GPT-2 clamp is a counterfactual decomposition, not a retrained or rerun model. It shows the effect of zeros on the bookkeeping, not on the network's behaviour.
- The GPT-2 L5 and Pythia rows come from the paper draft, as quoted in the run doc. They were not rerun, and the current draft does not contain these numbers.
- The per-branch statements rest on 5 to 19 channels per branch, with no CI.
- The run had a restart: a laptop crash stopped the first attempt before any full-scale k. The resumed run used the same code. Smoke tests on 200 images and 11 units printed k values before the full run, and the run doc states that they changed no rule.

## Run details

- Date: pre-registration written 2026-11-16. Run date: not recorded.
- Hardware: Mac (MPS), no Colab. Chip and memory: not recorded.
- Wall time: InceptionV1 160 s (2,000 images, 101 channels, 200 hits each). GPT-2 267 s (6,206 fit windows).
- Ledger id: C28.
- Code: `playground/inception_k/` (`inception.py` port, `run_inception.py`, `full_inception.py`, `full_gpt2.py`, `gpt2_census.py`, `analyse.py`). Figure script: `playground/inception_k/plot_wiki.py`.
- Data: `playground/inception_k/figdata/`.
- Notebook: `experiments/inception_k/inception_k.ipynb`. It loads the saved arrays and recomputes summaries and CIs, not forward passes.
- Run doc: `docs/thesis/runs/inception_k.md`.
- Related: [Exp-mixed4e-55-modes](Exp-mixed4e-55-modes), [Exp-net-fidelity](Exp-net-fidelity), [Exp-sparse-neuron-census](Exp-sparse-neuron-census).
