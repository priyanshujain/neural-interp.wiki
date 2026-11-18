# Do a few inputs carry a neuron's net value once cancellation counts?

We asked whether a handful of inputs explain each strong firing of a GPT-2 small layer-1 neuron. Earlier metrics counted only inputs that push the neuron up, and these needed hundreds of inputs. Here we counted how many of the largest inputs, positive and negative, reach the neuron's net value within 10%. On 7 neurons, only 1 met the bar of at most 50 inputs (neuron 1823, median 34 of 3,099). The claim is refuted: for most of these neurons, input is dense even after cancellation counts.

## Background

GPT-2 small is a 12-layer transformer. Each layer has an MLP (multi-layer perceptron) block with 3,072 neurons. The pre-activation of a neuron is its value before the GELU nonlinearity.

A layer-1 neuron reads the residual stream after LayerNorm. The residual stream is the sum of the outputs of all earlier parts. So the pre-activation splits exactly into one term per earlier part. We call each part a writer. Layer-1 neurons have 3,099 writers: the token embedding, the position embedding, the 24 attention heads of layers 0 and 1, the 3,072 layer-0 MLP neurons, and one bias term. The term of writer w on one token is its contribution c_w.

Most writers in GPT-2 are never zero. So each c_w holds a large constant part on every token. We therefore subtract each writer's mean contribution over the fit tokens: d_w = c_w minus its mean. The sum of d_w over all writers is then the pre-activation minus its mean. We call this sum the net value.

A hit is one of the 2,000 tokens with the highest positive pre-activation for a neuron. A mode is a group of hits whose d_w vectors are similar, found by a density-based clustering (a forest of density peaks over a weighted Jaccard distance, which compares two vectors by their element-wise minima and maxima). Each mode is a group of firings with similar causes.

This experiment follows [Exp-mode-compactness](Exp-mode-compactness). There, 90% of the positive d_w mass on one hit needed a median of 380 to 600 writers, per neuron. Positive mass is the sum of the positive d_w values. That count ignores cancellation. Many writers could push up and down by similar amounts while a few carry the net value.

## Question and prediction

Hypothesis: on each hit, the few writers with the largest |d_w| reproduce the net value, although positive mass is spread over hundreds of writers.

- Net-fidelity k (metric 1). Sort one hit's writers by |d_w|, largest first, and add them in that order. k is the smallest count after which the running sum stays within 10% of the net value for every larger count. A small k means a few writers explain the hit.
- Pass criterion: median k over test hits at most 50, on at least 5 of 7 neurons. This tests the hypothesis directly: 50 is under 2% of the 3,099 writers.
- Non-hit control: the same k on random tokens that are not hits. It shows whether hits are special or whether any token gives the same k.
- Fixed ranking (metric 2): k when writers are sorted by a fixed order learned on fit hits, not by each hit's own values. Two orders: per mode, and for the whole neuron. This asks whether one reusable writer list works. It has no threshold.

## Method

1. Data: 1,000,000 tokens of WikiText-103, cut into 7,812 windows of 128 tokens from 274 articles. We split the articles 80/20 into a fit set and a test set. The split is by article, so test text is never seen during the fit.
2. Neurons: the 7 layer-1 neurons from [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation): 2882, 824, 79, 2730, 1823, 278 and 675. That experiment picked them from a screen of 70 neurons. Mean ablation (replacing a neuron's activation by its mean) of each one changes the model output on its mode tokens.
3. For each neuron, we took the top 2,000 hits on the fit set and on the test set, and computed d_w for each hit.
4. Exactness check: the sum of c_w plus the constant term must equal the hooked pre-activation. The largest error was 8.1e-6, under the 1e-3 limit.
5. We found modes on the fit hits and kept modes with at least 10% of hits. Each test hit took the mode of its nearest fit hit.
6. We computed k per test hit (metric 1), then the same k on 2,000 random non-hit test tokens (the control).
7. For metric 2, we ranked writers by mean |d_w| over the fit hits of each mode, and over all fit hits of the neuron. We scored test hits in kept modes with each fixed order.

Exact settings:

- Tolerance 10% of |net value|. Pass line: median k at most 50.
- Article split: numpy generator seed 0. Control tokens: seed equal to the neuron index in the list (0 to 6).
- Clustering: 5 neighbours, peak share 0.8, minimum mode size 10% of hits.

## Results

### Only 1 of 7 neurons passes

The median k is at most 50 for neuron 1823 only. Neuron 2730 is close at 62. The other 5 need 142 to 685 writers.

![Net-fidelity k per neuron for test hits and random non-hits](images/net-fidelity_k_hits_vs_controls.png)

Each row is one neuron. The blue dot is the median k over 2,000 test hits, and the orange dot is the median over 2,000 random non-hit test tokens. Each line spans the 10th to the 90th percentile. Only one blue dot lies left of the dashed pass line.

| Neuron | Median k (writers) | 10th to 90th percentile k | Hits with k at most 50 | Pass |
|---|---|---|---|---|
| 2882 | 685 | 398 to 929 | 0.1% | no |
| 824 | 328 | 171 to 487 | 0.1% | no |
| 79 | 291 | 157 to 499 | 0.3% | no |
| 2730 | 62 | 16 to 156 | 43.1% | no |
| 1823 | 34 | 15 to 149 | 63.8% | yes |
| 278 | 142 | 21 to 593 | 30.7% | no |
| 675 | 169.5 | 63 to 325 | 4.8% | no |

2882, 824 and 79 almost never get below 50 writers. 2730, 1823 and 278 get below 50 on 31% to 64% of hits, but their spread is wide. Neuron 675 fits neither group: 4.8% of its hits get below 50 and 40.7% get below 100.

### Hits need fewer writers than non-hits, but the control is biased

On every neuron, the median k of hits is below the median k of non-hits. The gap is small for 2882 (685 against 750) and large for the others (for example 34 against 1,351 on 1823).

This comparison is not fair. The tolerance is 10% of the net value, and non-hits have a much smaller net value. So the tolerance is tighter on non-hits, which probably raises their k. We did not test this.

| Neuron | Median non-hit k (writers) | Median hit net value (absolute) | Median non-hit net value (absolute) | Hit to non-hit ratio (derived) |
|---|---|---|---|---|
| 2882 | 750 | 1.52 | 0.84 | 1.8 |
| 824 | 1,467 | 3.23 | 0.46 | 7.1 |
| 79 | 1,732 | 3.07 | 0.29 | 10.5 |
| 2730 | 856 | 4.01 | 0.46 | 8.7 |
| 1823 | 1,351 | 3.81 | 0.38 | 9.9 |
| 278 | 1,275.5 | 2.14 | 0.42 | 5.1 |
| 675 | 1,528.5 | 4.48 | 0.34 | 13.0 |

The net value is in pre-activation units. The ratio column is our own division of the two medians. Hit net values are 1.8 to 13.0 times larger than non-hit net values (derived). The ledger says 2 to 10 times, which the logged medians do not support. The control therefore cannot show that hits are special.

### A fixed writer list needs more writers than each hit's own order

A fixed order per mode beats the whole-neuron order on 5 of 7 neurons. Both fixed orders need more writers than each hit's own order on most neurons. The gap is large on 2730, 1823 and 278, and small on 2882, 824 and 79.

| Neuron | Hits in kept modes | Median k, mode order | Median k, neuron order | Median k, own order (all hits) |
|---|---|---|---|---|
| 2882 | 1,973 | 799 | 786 | 685 |
| 824 | 1,453 | 353 | 467 | 328 |
| 79 | 1,614 | 332 | 328 | 291 |
| 2730 | 748 | 317 | 353 | 62 |
| 1823 | 612 | 183 | 360 | 34 |
| 278 | 1,878 | 424 | 674 | 142 |
| 675 | 2,000 | 157 | 176 | 169.5 |

The mode order loses on 2882 (799 against 786) and on 79 (332 against 328), by small margins. The own-order column covers all 2,000 hits, not only hits in kept modes. For 675, the own order (169.5) is above the mode order (157). So "own order is always best" does not hold on every neuron. The k definition requires the sum to stay inside the tolerance, so a different order can give a smaller k.

## Worked example

Neuron 278 shows why one median per neuron hides a lot. Its median k is 142, so it fails. Yet 30.7% of its hits need at most 50 writers, and 10% of hits need at most 21. At the other end, 10% of hits need 593 or more. So some firings of 278 have a few-writer cause and others do not.

On the fit hits, one writer stands out: attention head 7 of layer 1. This head holds a mean share of 11.5% and 15.2% of the positive d_w mass in the two modes of 278 (from the mode-compactness run log). With a fixed order, the median k rises to 424 (mode order) and 674 (neuron order). On this neuron, one fixed list of writers does not fit every hit.

The run saved no per-hit values. So this example works at the level of one neuron, not one token.

## What this means

Cancellation does not rescue the "few inputs" view for most of these neurons. Three neurons (2882, 824, 79) need hundreds of writers on almost every hit. Three (2730, 1823, 278) reach the net value with few writers on 31% to 64% of hits. Neuron 675 sits between the two groups. The claims ledger (entry C14) names their dominant writers: layer-0 MLP neuron 2184 for 2730, and layer-1 head 7 for 1823 and 278. These names come from the mode-compactness log, not from this run.

A neuron-level input explanation fits the second group. It does not fit the first. The next questions were how common the few-writer kind is in the whole layer, and whether it matters more. See [Exp-sparse-neuron-census](Exp-sparse-neuron-census) and [Exp-sparse-input-importance](Exp-sparse-input-importance).

## Limits

- Seven neurons in one layer of one model. The 7 neurons come from a screen of 70 neurons, so they are not a random sample.
- The 10% tolerance and the bar of 50 writers are our own choices.
- The non-hit control is biased by the smaller net value of non-hits. No scale-matched control was run.
- The split into two kinds is a reading after the run. It has no pre-set criterion. In the mode-compactness log, 824 and 79 also have one mode with a single writer near 18% to 19% share (layer-0 MLP neuron 1422). So a "dominant writer" alone does not separate the two groups.
- No per-hit data was saved, so we cannot show a single token.

## Run details

- Date: 2026-11-15 (ledger).
- Hardware: Mac, MPS backend (notebook output). Chip and memory: not recorded.
- Wall time: 2.97 minutes from start to the last cell (notebook output).
- Ledger id: C14 in `docs/thesis/ledger.md`. No separate run doc exists in `docs/thesis/runs/`. Summary in `docs/thesis/gpt2_writer_runs.md`.
- Notebook: `docs/implementation/mode_ablation/net_fidelity_c14.ipynb`, copy in `experiments/mode_ablation/net_fidelity_c14.ipynb`.
- Code and log: `playground/mode_ablation/cells_c14.py`, `playground/mode_ablation/run_c14.log`.
- Figure script: `playground/net_fidelity/plot_wiki.py` (values copied from the notebook output).
