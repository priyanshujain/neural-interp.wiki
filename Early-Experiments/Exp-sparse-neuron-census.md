# How many GPT-2 layer-1 neurons get their input from only a few sources?

We split each GPT-2 small layer-1 neuron's input into 3,099 additive parts, one per upstream component. For each neuron, we counted how many of the largest parts reproduce its input within 10% on its strongest activations. Before the run, we set a bar: the "few sources" kind is common if at least 25% of neurons need at most 50 parts. Only 5.2% of measured neurons (157 of 3,039) reach that bar, so the kind is rare. Neurons that need fewer parts have a larger estimated effect on the model loss (Spearman -0.34), but this run does not rule out a scale explanation.

## Background

GPT-2 small is a 12-layer transformer. Each layer has an MLP (multilayer perceptron) block with 3,072 neurons. The input of an MLP neuron is its pre-activation: the value before the GELU (Gaussian error linear unit) nonlinearity.

The residual stream at a token position is a sum of the outputs of earlier components. We call each such component a **writer**. For a layer-1 neuron, the writers are the token embedding, the position embedding, the 24 attention heads of layers 0 and 1, the 3,072 MLP neurons of layer 0, and one constant term for all biases. That gives 3,099 writers. LayerNorm (the normalisation before the MLP) is linear once we freeze its per-token scale. With that scale frozen, the pre-activation is exactly a sum of one number per writer, its **contribution**.

A raw contribution in GPT-2 is almost never zero, because GELU neurons and heads always output something. So we subtract each writer's mean contribution over the fit tokens (defined below). We call the result the **mean-baseline contribution**. Its sum over writers equals the pre-activation minus its mean.

A **hit** is one token where the neuron has one of its largest positive pre-activations.

**Net-fidelity k** is the metric of this page. Sort a hit's mean-baseline contributions by absolute size. k is the smallest count such that the sum of the top k contributions is within 10% of the sum of all contributions, and stays within 10% for every larger count. A small k means a few writers carry the net input and the rest cancel or are small. **Median k** of a neuron is the median of k over its hits.

The parent experiment, [Exp-net-fidelity](Exp-net-fidelity), measured k on 7 neurons from [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation). Only neuron 1823 passed (median k 34 on test hits). Neurons 2730 (62) and 278 (142) were close. Neurons 2882 (685), 824 (328), 79 (291) and 675 (170) were far above 50. Seven neurons cannot tell us how common each kind is, so this run measures the whole layer.

## Question and prediction

This run asks a question. It does not test a claim. What share of layer-1 neurons has a small median k?

- **Common sparse kind.** At least 25% of neurons have median k at most 50. A share this large would make a few-writer explanation useful for a large part of the layer.

We also report three numbers with no threshold: the share at median k at most 10 and at most 100, the rank correlation of median k with estimated damage, and the writer type with the largest contribution in each sparse neuron.

## Method

1. Data: 1M tokens of WikiText-103 (train split), in windows of 128 tokens. We split the windows 80/20 by document into a fit set and a test set. This run uses only the fit set.
2. Hits: for each of the 3,072 layer-1 neurons, the top 200 pre-activations over the fit set. We keep only positive values.
3. Contributions: for each hit, the 3,099 mean-baseline contributions. As a check, the sum of raw contributions plus the bias must match the hooked pre-activation.
4. k: net-fidelity k per hit, then the median per neuron.
5. Damage: a first-order estimate of how much the loss changes if the neuron is replaced by its mean. Per token, it is the absolute value of (mean pre-activation minus actual pre-activation) times the gradient of the language-model cross-entropy loss with respect to the pre-activation. We average it over all fit tokens. Its unit is nats of loss per token (derived from the code: summed cross-entropy divided by the number of fit tokens). This is a Taylor estimate, not a real ablation.
6. Spearman rank correlation of median k against damage, over measured neurons.
7. Top writer of each sparse neuron: the writer with the largest sum of absolute mean-baseline contribution over that neuron's hits. We count these writers by type (layer-0 head, layer-1 head, layer-0 MLP neuron, embedding or bias).

The mean baseline exists because raw contributions carry a constant offset on every token. Without it, every writer looks active on every hit. [Exp-mode-compactness](Exp-mode-compactness) shows this effect.

Exact settings:

- Model: Hugging Face `gpt2` (GPT-2 small), run on PyTorch 2.14.1 with the MPS (Metal) backend.
- Document split: numpy permutation with seed 0.
- Hits per neuron: 200. Tolerance: 10%. Report cut-offs: k at most 10, 50 and 100.
- Windows: 7,812 of 128 tokens from 274 documents. The split gives 6,206 fit windows and 1,606 test windows (run log). The 6,206 fit windows hold 794,368 tokens (derived).

## Results

### The few-writer kind is rare

5.2% of measured neurons have median k at most 50. The 25% bar fails.

| Measure | Value |
|---|---|
| Neurons measured | 3,039 of 3,072 |
| Median k at most 10 | 0.16% (5 neurons) |
| Median k at most 50 | 5.17% (157 neurons) |
| Median k at most 100 | 13.79% (419 neurons) |
| Median k, 10th / 25th / 50th / 75th / 90th percentile | 84 / 142 / 236 / 365.5 / 492 writers |
| Median k, lowest and highest | 9 and 1,617 writers (derived from saved arrays) |
| Largest error of contribution sum against hooked pre-activation | 2.3e-5 |

The neuron counts for 10 and 100 are derived from the saved per-neuron array. Over all 3,072 neurons, the share at most 50 is 5.11%. A typical neuron needs 236 of its 3,099 writers to reproduce its net input within 10%.

33 neurons have no positive value among their top 200 fit-set pre-activations, so they have no hits and no median k. These are neurons 146, 172, 443, 463, 588, 613, 615, 636, 656, 697, 713, 903, 907, 1234, 1411, 1637, 1638, 1708, 1903, 1910, 2058, 2095, 2194, 2200, 2274, 2360, 2400, 2448, 2511, 2541, 2709, 2814 and 2858. A further 16 neurons have between 1 and 199 positive hits (derived: 49 with fewer than 200, minus 33), and their median uses only those hits.

![Histogram of median k and scatter of median k against damage](images/sparse_neuron_census_k_damage.png)

Panel A: most neurons have a median k between about 100 and 500 writers, and the blue bars left of the dashed line at 50 are a small share. Panel B: neurons with median k at most 50 (blue) sit higher on average than the rest, but the clouds overlap.

### Low median k goes with higher estimated damage

The Spearman correlation of median k against first-order damage is -0.34 (p 7.6e-83, n 3,039). The median damage of the 157 sparse neurons is 0.0071 nats per token. The median damage of the other measured neurons is 0.0042 nats per token (both derived). Panel B shows the spread: many sparse neurons have low damage, and many dense neurons have high damage.

A larger pre-activation gives a wider 10% tolerance, which can lower k. So the correlation can come from scale. This run does not test that. [Exp-sparse-input-importance](Exp-sparse-input-importance) tests it.

### The top writer of a sparse neuron is most often a layer-1 head

| Top writer type | Sparse neurons |
|---|---|
| Attention head of layer 1 (the same layer) | 85 |
| MLP neuron of layer 0 | 55 |
| Attention head of layer 0 | 17 |

The three counts sum to 157. A layer-1 head is the top writer for 54% of sparse neurons (derived). The table counts writer types, not single writers: the run log does not say how many sparse neurons share the same head. "Top writer" means the largest summed contribution, not a share of the net value.

<details><summary>The 157 neurons with median k at most 50</summary>

28, 35, 51, 57, 74, 98, 99, 106, 110, 125, 138, 189, 203, 214, 217, 220, 231, 240, 295, 297, 302, 327, 342, 361, 377, 378, 416, 421, 432, 440, 458, 460, 477, 481, 496, 536, 577, 580, 581, 589, 596, 602, 610, 632, 634, 666, 674, 706, 742, 788, 807, 810, 837, 853, 866, 876, 879, 898, 904, 916, 944, 962, 969, 982, 989, 990, 1013, 1122, 1142, 1143, 1145, 1149, 1256, 1309, 1353, 1381, 1386, 1404, 1409, 1480, 1486, 1490, 1502, 1513, 1525, 1587, 1592, 1623, 1653, 1673, 1689, 1696, 1709, 1764, 1773, 1776, 1786, 1809, 1822, 1823, 1824, 1893, 1912, 1938, 1948, 1970, 1992, 1997, 2025, 2035, 2079, 2099, 2121, 2175, 2193, 2248, 2257, 2304, 2308, 2314, 2323, 2353, 2363, 2367, 2373, 2392, 2401, 2409, 2420, 2424, 2507, 2519, 2521, 2553, 2564, 2566, 2573, 2643, 2657, 2661, 2696, 2717, 2770, 2771, 2780, 2798, 2803, 2827, 2846, 2863, 2866, 2953, 2963, 2976, 3018, 3061, 3071.

</details>

## Worked example

We take the 7 neurons of the parent experiment. We did not choose them for this page. Their values come from the saved census arrays. Damage rank 1 is the neuron with the highest damage among 3,039. Median absolute net input is the median over the neuron's hits of the absolute sum of its mean-baseline contributions (pre-activation units).

| Neuron | Median k (writers) | Damage (nats per token) | Damage rank | Median absolute net input |
|---|---|---|---|---|
| 1823 | 27 | 0.0171 | 39 | 5.60 |
| 2730 | 67 | 0.0239 | 18 | 4.70 |
| 278 | 67 | 0.0165 | 44 | 4.00 |
| 675 | 175 | 0.0149 | 57 | 5.18 |
| 79 | 148 | 0.0261 | 15 | 4.57 |
| 824 | 186 | 0.0267 | 13 | 4.55 |
| 2882 | 572 | 0.0279 | 11 | 1.85 |

Neuron 1823 is the only one in the sparse group: 27 of its 3,099 writers reproduce its net input on a typical hit. Neuron 2882 goes against the mean trend. It needs 572 writers, far above the layer median of 236, yet it has the highest damage of the seven. Its median absolute net input (1.85) is the smallest of the seven, which fits the scale concern above. All seven have damage above the layer median of 0.0042 nats per token (derived), so this group cannot show the correlation by itself. The median k values differ from the parent page. This run uses the top 200 fit-set hits, and the parent used the top 2,000 test-set hits (from the parent code). The sources do not say which difference causes the large gaps, for example neuron 278 (142 in the parent, 67 here).

## What this means

A writer-level explanation of the form "a few causes drive this neuron" fits about 5% of GPT-2 layer 1. The other 95% need dozens to hundreds of writers to explain their net input within 10%. This limits any per-neuron input explanation in this model.

The correlation with damage is the one positive lead. It caused [Exp-sparse-input-importance](Exp-sparse-input-importance), which controls for scale. Later runs repeat the census in layer 5, with real ablation ([Exp-sparse-input-importance](Exp-sparse-input-importance)), at other tolerances and in Pythia-160m ([Exp-robustness-tolerance-pythia](Exp-robustness-tolerance-pythia)).

## Limits

- One model, one layer, one tolerance (10%). The 50-writer cut and the 25% bar are our choices.
- k depends on the number of writers. Compare median k only within a layer.
- Damage is a first-order estimate, not a measured ablation.
- The Spearman correlation is not controlled for scale or for how sparsely a neuron fires.
- 33 neurons have no hits, and 16 more have fewer than 200 hits.
- The top-writer table gives types only. It does not show which head, or how large that writer's share is.

## Run details

- Ledger id: C15 in `docs/thesis/ledger.md`. Run date: 2026-11-15. No run doc exists for this experiment. The ledger entry and the run log are the sources.
- Hardware: Mac, MPS backend. Chip and memory: not recorded.
- Wall time: 3.9 minutes to the end of the census, from the run log.
- Notebook: `docs/implementation/mode_ablation/census_c15.ipynb`, copy in `experiments/mode_ablation/census_c15.ipynb`.
- Code: `playground/mode_ablation/cells_c15.py`. Log: `playground/mode_ablation/run_c15.log`. Saved per-neuron arrays: `playground/mode_ablation/c15_neurons.npz` (median k, damage, median absolute net input, variance). The C16 script `cells_c16.py` wrote this file from a rerun of the census. Its median k and Spearman match the C15 log exactly (derived).
- Figure script: `playground/sparse_neuron_census/plot_wiki.py`.
