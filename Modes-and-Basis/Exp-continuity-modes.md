# Are a unit's modes separate regions, or cuts through one continuum?

We split the strongest inputs of a neuron or attention head into groups ("modes"). This page asks if the modes are separate regions with empty space between them, or arbitrary cuts through one smooth cloud. A first run (continuity_modes) said "mostly discrete", but its random baselines were too weak. A second run (continuity_v2) used baselines that copy the data's density. Against that baseline, 22% of mode pairs in 8 attention heads are discrete ([0.071, 0.404], 95% bootstrap CI), so the heads are mostly continuous. For GPT-2 neurons no fair baseline could be built, so the question stays open there. The first run also failed its test that a hit between two modes is a blend of the two mode outputs.

## Background

Our pipeline describes a unit (one neuron or one attention head) by its "hits": the 2,000 inputs where the unit's score is largest. Each hit gets a "hit vector". This vector splits the unit's score exactly over the "writers": the model parts that add into the residual stream (the running sum of vectors that each layer reads and writes). In GPT-2 layer 1 there are 3,099 writers, in layer 5 there are 15,435.

A clustering step then groups the hits into "modes". It uses weighted Jaccard distance between hit vectors, a density-peak forest (each tree grows from a local density peak), and soft membership (each hit gets a probability per mode). A hit with high membership entropy sits between modes and is a "mixed hit".

In the vision channel mixed4e:55 (channel 55 of layer mixed4e in InceptionV1, [Exp-mixed4e-55-modes](Exp-mixed4e-55-modes)), the run docs describe two large regions joined by a thin bridge, about 41 modes, and 5,218 of 14,240 hits whose most probable mode differs from their tree. That picture raises two questions. Are modes real regions or cuts through a continuum? And does a mixed hit act as a blend of its two modes?

Terms on this page:

- Density at a point: rho = -log10(d5 + c). d5 is the distance to the 5th nearest hit, c is half the smallest nonzero d5. Units are "log10 density units".
- Valley depth: walk from one mode's peak to the other mode's peak. Valley depth is the lower peak's density minus the lowest density on the walk. A deep valley means empty space between the modes.
- Graph path: the walk follows the shortest path in the graph that links each hit to its 5 nearest neighbours. This gives the primary valley depth. Straight path: the walk follows the straight line between the two mode centres (secondary).
- Disconnected pair: the two peaks have no path in that graph.
- Null: synthetic hits with some structure removed, passed through the same pipeline. A real pair is "discrete" if its valley is deeper than the 95th percentile (q95) of null valleys of its family.
- Family: GPT-2 layer 1 neurons, GPT-2 layer 5 neurons, or layer 1 heads of a two-layer attention-only model.

## Question and prediction

Hypothesis: modes are mostly continuous. We wrote down in advance that GPT-2 neuron families should be mostly continuous (continuity_modes), and that no family is mostly discrete against density-matched nulls (continuity_v2).

Criteria, both runs:

- Continuity verdict: the share of discrete pairs per family, with a 95% bootstrap CI over units. "Mostly continuous" if the upper bound is below 0.5, "mostly discrete" if the lower bound is above 0.5, else "undecided". The bootstrap resamples units, because pairs of one unit are not independent.
- Mixture test (continuity_modes only): for each mode pair, take its mixed hits. Check if a hit's membership share toward mode B rises with the position of its output effect on the line from mode A's mean effect to mode B's mean effect. A pair passes if the rank correlation (Spearman) is positive with permutation p below 0.05. The claim "mixed hits are mixtures" needs a passing share of at least 0.5 with a CI lower bound above 0.05.

A neuron writes its activation times one fixed output vector. So all neuron effects lie on one line, and the neuron mixture test only asks if membership tracks activation size. Only the head test can show a blend of two output directions. The run doc states this before the run.

## Method

Run 1, continuity_modes:

1. Units. GPT-2 small layer 1: 37 neurons, the 7 neurons of the mode-ablation study ([Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation)) plus 30 more by estimated ablation damage. GPT-2 small layer 5: the top 30 neurons by estimated damage. Attention-only model `callummcdougall/attn_only_2L_half` (2 layers, no LayerNorm): layer 1 heads H0 to H11.
2. Hits. GPT-2: top 2,000 hits by pre-activation. Heads: top 2,000 positions by the head output's score toward the true next token, split over 14 writers.
3. Modes. Keep modes with at least 5% of hits, at most the 6 largest. Test all pairs of kept modes.
4. Nulls. Shuffle: permute each writer column on its own, which removes all joint structure. Gaussian: one Gaussian with the hits' mean and covariance, which removes clusters. Gaussian mixture: one Gaussian per mode, a fairer reference that keeps per-mode spread (descriptive only).
5. Rule. A pair is discrete if its graph valley beats the shuffle q95 and the Gaussian q95.
6. Mixture test as above, on pairs with at least 10 mixed hits. A mixed hit has entropy above 0.5 bits, modes A and B as its top two, and the second with probability at least 0.1.

The independent review after run 1 named the weak point: shuffle and single-Gaussian nulls destroy density structure, so any clustered data beats them. It also asked for one rule for disconnected pairs and one attention-only checkpoint. Run 2 fixes these.

Run 2, continuity_v2:

1. Same GPT-2 neurons and the same saved hit vectors.
2. New heads: `NeelNanda/Attn_Only_2L512W_C4_Code` (2 layers, 8 heads, LayerNorm), layer 1 heads H0 to H7. This is the checkpoint of the induction run ([Exp-induction-trace](Exp-induction-trace)). The hit score is the direct logit attribution to the true next token: the head output, scaled by the frozen final LayerNorm, dotted with the true token's unembedding. The score splits over 11 writers.
3. Density-matched nulls, 2 draws per unit. GMM-norm: one Gaussian per mode, then each row is rescaled to the length (L1 norm) of a real hit of that mode. Weighted Jaccard depends on length, so this keeps the density profile closer. Shell shuffle: split hits into 10 density bands, and shuffle columns inside each band.
4. Density check. A null counts only if the median KS statistic between real and null log10(d5) is at most 0.2. KS is the largest gap between two cumulative distributions. A null with fewer than 50 finite valleys drops out.
5. Disconnected pairs are counted apart. They never count as discrete or continuous and never enter a threshold.
6. The mixture test was not repeated.

Exact settings:

- 2,000 hits per unit. Clustering: forest k = 5, membership k = 5, peak share 0.8.
- Bootstrap: 2,000 resamples over units, seed 0. Null seed 0 (run 1), seeds 0 and 1 (run 2). 1,000 permutations in the mixture test.
- GPT-2 layer 1 neurons: 2882, 824, 79, 2730, 1823, 278, 675, 342, 220, 3018, 962, 125, 73, 1675, 2519, 1288, 1303, 2324, 879, 3071, 1523, 2971, 590, 432, 2696, 632, 57, 1524, 2424, 1263, 3037, 1271, 1013, 2143, 2067, 1886, 1825.
- GPT-2 layer 5 neurons: 464, 506, 1888, 1878, 2070, 303, 2087, 33, 345, 1121, 2920, 2362, 1790, 2720, 1145, 1531, 432, 2073, 312, 1096, 866, 1907, 1057, 2807, 2715, 1866, 2526, 1245, 93, 2728.
- Writer split check: sum error at most 8.6e-06 (GPT-2) and 5.7e-06 (run 1 heads), 8.6e-07 relative (run 2 heads).

## Results

### Run 1: against weak nulls, layer 5 and heads look discrete

| Family | Units | Median trees per unit | Median kept modes | Median share of mixed hits | Units with no pair | Pairs |
|---|---|---|---|---|---|---|
| GPT-2 layer 1 | 37 | 22 | 4 | 0.47 | 7 | 255 |
| GPT-2 layer 5 | 30 | 44 | 4 | 0.75 | 4 | 173 |
| Attention-only heads (run 1) | 12 | 8.5 | 4 | 0.49 | 2 | 90 |

Graph valley depth, quartiles (25th, 50th, 75th percentile) in log10 density units, with null pair counts:

| Family | Real | Shuffle null | Gaussian null | Mixture null |
|---|---|---|---|---|
| Layer 1 | 0.038, 0.109, 0.380 | 0.026, 0.029, 0.040 (21 pairs) | 0.007, 0.016, 0.025 (94) | 0.040, 0.081, 0.172 (261) |
| Layer 5 | 0.220, 0.264, 0.329 | 0.002, 0.002, 0.003 (33) | 0.000, 0.003, 0.011 (76) | 0.030, 0.096, 0.170 (221) |
| Heads | 0.175, 0.316, 0.429 | 0.057, 0.076, 0.119 (37) | 0.041, 0.056, 0.080 (96) | 0.079, 0.140, 0.228 (89) |

Real valleys are far deeper than the shuffle and Gaussian valleys. The mixture null sits much closer to the real data.

| Family | Discrete share, graph path [95% CI] | Verdict | Discrete share, straight path | Share at or above mixture-null median |
|---|---|---|---|---|
| Layer 1 | 0.00 [0.00, 0.00] | degenerate | 0.55 [0.36, 0.74] | 0.54 [0.33, 0.74] |
| Layer 5 | 0.99 [0.97, 1.00] | mostly discrete | 0.94 [0.88, 0.97] | 0.86 [0.74, 0.94] |
| Heads | 0.79 [0.58, 0.95] | mostly discrete | 0.67 [0.37, 0.86] | 0.88 [0.75, 0.97] |

Against the shuffle and Gaussian nulls, nearly all layer 5 pairs (0.99) and most head pairs (0.79) count as discrete. This refutes the prior for layer 5. Against the mixture null, which keeps per-mode spread, 0.54 (layer 1), 0.86 (layer 5) and 0.88 (heads) of pairs are as deep as its median. That is a much weaker separation.

The layer 1 verdict is degenerate. 2 of the 21 layer 1 shuffle null pairs are disconnected, so the shuffle q95 is infinite and no pair can pass. With the q95 over the 19 finite values, layer 1 gives 0.73 [0.56, 0.88]. With the Gaussian null alone, 0.77 [0.60, 0.91]. These checks were not planned in advance. 42 layer 1 pairs and 24 layer 5 pairs have no graph path.

### Run 1: mixed hits are not mixtures

| Family | Pairs tested | Passing share [95% CI] | Median Spearman | Median share of hits between the two modes | Median distance off the A to B line (in units of the A to B distance) |
|---|---|---|---|---|---|
| Layer 1 | 48 | 0.15 [0.06, 0.29] | 0.045 | 0.08 | not applicable |
| Layer 5 | 79 | 0.14 [0.08, 0.19] | 0.034 | 0.09 | not applicable |
| Heads | 26 | 0.46 [0.25, 0.67] | 0.142 | 0.77 | 1.00 |

The test fails in all three families. For neurons, membership barely tracks activation size, and most mixed hits lie outside the activation range of the two modes. For heads, 77% of mixed hits project between the two mode effects. But they sit as far off the A to B line as the full A to B distance, so the output is not a blend.

### Run 2: no density-matched null exists for GPT-2

Median KS statistic over null draws (density match needs log10(d5) KS at most 0.2):

| Family | Units | Real pairs | GMM-norm, d5 | Shell, d5 | GMM-norm, graph degree | Shell, graph degree |
|---|---|---|---|---|---|---|
| Layer 1 | 37 | 255 | 0.514 | 0.638 | 0.047 | 0.090 |
| Layer 5 | 30 | 173 | 0.433 | 0.901 | 0.051 | 0.159 |
| Heads (run 2) | 8 | 85 | 0.187 | 0.236 | 0.024 | 0.038 |

Only GMM-norm on heads passes the density check. Both nulls copy the neighbour count per hit (degree) but not the neighbour distance (d5). The shell null on heads also has only 42 finite pairs, under 50. So layer 1 and layer 5 get "no valid null".

### Run 2: attention heads are mostly continuous

With GMM-norm as the only valid null (q95 0.254 log10 density units), 0.224 [0.071, 0.404] of the 85 head pairs are discrete. The upper bound is below 0.5, so the verdict is "mostly continuous". The straight path gives 0.165 [0.066, 0.284], also mostly continuous.

![Valley depth of real head mode pairs against the GMM-norm null](images/continuity_modes_heads_valleys.png)

Each dot is one mode pair. The grey column is the pooled null, and the dashed line is its 95th percentile. Dark dots are discrete pairs, and the count under each head is discrete pairs out of all pairs. 10 of the 19 discrete pairs come from one head, L1H6 (derived from figure data). Most real pairs lie above the null median but below its tail: 0.871 [0.780, 0.938] of pairs are at or above the GMM-norm median (the shell null gives 0.824 [0.694, 0.915], but it has too few pairs).

Disconnected pairs (share of pairs [95% CI], pair count):

| Family | Real | GMM-norm null | Shell null |
|---|---|---|---|
| Layer 1 | 0.165 [0.049, 0.314], 255 | 0.285 [0.157, 0.434], 484 (138 infinite) | 0.000, 104 |
| Layer 5 | 0.139 [0.053, 0.239], 173 | 0.285 [0.161, 0.425], 452 (129 infinite) | 0.019 [0.000, 0.058], 106 |
| Heads | 0.000, 85 | 0.000, 105 | 0.000, 42 |

GMM-norm disconnects more pairs than the real data on GPT-2. Heads have no disconnected pair.

For GPT-2 the comparison is descriptive only. The share of connected real pairs at or above the null median is 0.516 [0.302, 0.738] (GMM-norm) and 0.751 [0.573, 0.905] (shell) in layer 1. In layer 5 it is 0.899 [0.788, 0.973] and 0.987 [0.966, 1.000]. Layer 5 valleys sit well above both nulls, but neither null has the real density profile. So "layer 5 is mostly discrete" is untested, not refuted.

## Worked example

Head L1H6 of the run 2 model goes against the mean: 10 of its 15 pairs are discrete. It has 17 trees and 6 kept modes. Its pair of mode 0 (35.1% of hits) and mode 1 (14.1%) has a graph valley of 0.354, above the null q95 of 0.254.

The cluster report shows what the two modes hold. Mode 0 has 471 confident hits (entropy below 0.5 bits). Nine of its top 10 hits are the comma inside WikiText (Wikipedia text) number tokens, for example "with 1 @[[,]]" with next token '@'. Mode 1 has 37 confident hits. Its top hits are the first part of a rare name, for example "Upsilon[[ And]]" with next token 'rom', and "Shik[[am]]" with next token 'aru'. Brackets mark the hit token. These two contexts are far apart in input.

Head L1H7 shows the opposite: 0 of its 10 pairs are discrete, all valleys between 0.076 and 0.227. Its 5 kept modes have 0, 0, 0, 0 and 2 confident hits, so its modes are soft cuts with no clear core. The family share of 22% mixes heads like these two.

## What this means

Against fair baselines, head modes are mostly cuts through a continuum, with some heads (L1H6) as exceptions. The run 1 "mostly discrete" result came from weak nulls: uneven density puts mode peaks on high spots, so a deep valley can appear without a gap. For GPT-2 neurons the question has no answer, because we could not build a null that matches 2,000-dimensional hit vectors.

The project dropped neuron mode continuity (ledger C30). The mode-ablation study showed that a neuron's modes share one output, so their continuity has no causal consequence. The causal question about modes moved to heads: [Exp-head-modes-gpt2](Exp-head-modes-gpt2).

## Limits

- The verdict covers only 8 heads with 11 writers, so the CI is wide. Only 2 null draws per unit.
- Both run 2 nulls fail the density check on GPT-2 (KS 0.43 to 0.90).
- GMM-norm disconnects about 28% of GPT-2 pairs, against 14% to 16% in real data. The finite null pool may then lean to shallower pairs.
- The shell null gives 0 or 1 modes in most units, so its pool is small (42 to 106 pairs).
- Of 284 kept modes in run 2, 73 have no confident hit. Many head modes have fewer than 10.
- Run 1 heads come from a different checkpoint (12 heads, no LayerNorm) and cannot be pooled with run 2 heads.
- The neuron mixture test is one-dimensional by design.
- The head mixture test has 26 pairs from the run 1 checkpoint. Its passing share 0.46 [0.25, 0.67] spans 0.5. The "not a blend" claim for heads rests mainly on the off-line distance.
- Weighted Jaccard is not length-normalised, so hits with the same pattern but different size are far apart.
- Run 2 reuses the run 1 GPT-2 hit vectors, so any run 1 extraction error carries over.
- Run 1 changed the threshold code during analysis, before the final summary: infinite null values now enter the quantile as infinity (this caused the degenerate layer 1 result).

## Run details

- Run 1 (continuity_modes, ledger C24): 2026-11-15 and 2026-11-16. Mac (chip and memory not recorded), MPS (Apple GPU backend) for model passes, CPU for distances. Wall time not recorded. Run doc: `docs/thesis/runs/continuity_modes.md`. Code: `playground/continuity_modes/`. Notebook: `experiments/continuity_modes/continuity_modes.ipynb`. The attention-only model needs a BOS (beginning-of-sequence) token at position 0: without it the loss is 14.3 nats, with it 1.75 nats on a repeated text and 5.23 nats on WikiText. The float16 checkpoint was cast to float32. The head constant writer holds layer 0 b_O (through W_V) and b_V.
- Run 2 (continuity_v2, ledger C30): 2026-11-16. Mac (M3 Pro, memory not recorded), MPS for head passes, CPU for distances. Wall time not representative: the CPU was shared with another run. A laptop crash killed the first attempt during head extraction. The resumed run skipped heads already on disk. Port check: next-token loss on 32 windows 5.00 nats, against 5.08 in the induction run. Run doc: `docs/thesis/runs/continuity_v2.md`. Code and figure data: `playground/continuity_v2/`. Cluster reports: `playground/continuity_v2/cluster_report/`. Notebook: `experiments/continuity_v2/continuity_v2.ipynb`.
- Figure script: `playground/continuity_v2/plot_wiki_heads.py`.
