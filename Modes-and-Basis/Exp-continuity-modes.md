# Exp: continuity_modes and continuity_v2

## Goal

The pipeline splits each unit's hits into modes with DensityPeakForest and SoftMembership. mixed4e:55 showed two large worlds joined by a thin bridge. We test if modes are real separate regions or cuts through a continuum. We also test if a hit between two modes acts as a blend of the two mode effects.

## Hypothesis

continuity_modes:

- Continuity: share of discrete pairs per family, with a cluster bootstrap CI. "Mostly continuous" if the upper bound is below 0.5. "Mostly discrete" if the lower bound is above 0.5. Prior: GPT-2 neuron families are mostly continuous.
- Mixtures: per family, the share of pairs that pass (Spearman rho > 0, permutation p < 0.05) is at least 0.5, and its lower bound is above 0.05.
- A neuron writes `act * W_out`, so the neuron mixture test only asks if membership tracks activation size.

continuity_v2:

- Same verdict rule against density-matched nulls. Prior: no family is mostly discrete.
- The mixture test was not repeated.

## Setup

continuity_modes:

- Units: GPT-2 small layer 1, 37 neurons (7 neurons from the output-channel study and 30 more by damage rank). Layer 5, 30 neurons by damage rank. attn-only-2l (`callummcdougall/attn_only_2L_half`, no LayerNorm) layer 1 heads H0 to H11.
- Hits: top 2,000 per unit. GPT-2 hit vector: `c_w = (W_in[r] * gamma) · center(out_w) / sigma`, 3,099 writers (L1) or 15,435 (L5). Head hit vector: the head's logit score to the true next token, split over 14 writers.
- Modes: collapse_copies, weighted_jaccard, DensityPeakForest(k=5), SoftMembership(k=5, peak_share=0.8). Kept modes: share at least 5%, at most 6.
- Density: `rho(q) = -log10(d5(q) + c)`.
- Valley depth: V_g on the 5-NN graph shortest path between mode roots (primary). V_s on the straight line between mode centres (secondary).
- Nulls: column shuffle, single Gaussian, Gaussian mixture (descriptive). Threshold: q95 of pooled null pair values per family.
- Discrete pair: V_g above the shuffle q95 and the Gaussian q95.
- Mixture test: mixed hits have entropy above 0.5 bits. `q = p_B / (p_A + p_B)`. Position `t = (e - e_A) · (e_B - e_A) / |e_B - e_A|^2`. Spearman(q, t) with 1,000 permutations.
- Bootstrap: 2,000 resamples over units, seed 0.

continuity_v2:

- GPT-2 units: the same 37 and 30 neurons. continuity_modes hit vectors reused unchanged.
- Heads: `NeelNanda/Attn_Only_2L512W_C4_Code` (2 layers, 8 heads, LayerNorm), layer 1 heads H0 to H7. This is the induction_trace checkpoint.
- Head hits: direct logit attribution to the true next token, top 2,000. Hit vector split over 11 writers.
- Nulls, 2 draws per unit (seeds 0, 1): GMM-norm (per-mode Gaussian, rows rescaled to real L1 norms) and shell shuffle (shuffle columns inside 10 density deciles).
- Density match: median KS on log10(d5) at most 0.2. A null pool with fewer than 50 finite values drops out.
- Disconnected pairs are counted apart and never enter a threshold.

## Implementation

- continuity_modes code: playground/continuity_modes/ (cells_extract.py, cells_analyze.py, cells_heads.py, run_extract.py, run_analyze.py, results.jsonl, summary.json, units/). Notebook: experiments/continuity_modes/continuity_modes.ipynb.
- continuity_v2 code: playground/continuity_v2/ (build.py, cells.py, run_nb.py, results.jsonl, summary.json, units/, figdata/, cluster_report/). Notebook: experiments/continuity_v2/continuity_v2.ipynb.
- attn-only-2l needs a BOS token at position 0. Without it the loss is 14.3 nats. With it, 1.75 nats on a repeated text and 5.23 on WikiText. The float16 checkpoint was cast to float32.
- The head constant writer holds layer-0 b_O (through W_V) and b_V.
- Compute: Mac (M3 Pro). MPS for model passes, CPU for distances.

## Results

### continuity_modes

Writer split sum error at most 8.6e-06 (GPT-2) and 5.7e-06 (heads).

| Family | Units | Median trees | Median kept modes | Median share of mixed hits | Units with no pair | Pairs |
|---|---|---|---|---|---|---|
| GPT-2 layer 1 | 37 | 22 | 4 | 0.47 | 7 | 255 |
| GPT-2 layer 5 | 30 | 44 | 4 | 0.75 | 4 | 173 |
| attn-only-2l L1 heads | 12 | 8.5 | 4 | 0.49 | 2 | 90 |

V_g quartiles (log10 density units):

| Family | Real | Shuffle null | Gaussian null | Mixture null |
|---|---|---|---|---|
| Layer 1 | 0.038, 0.109, 0.380 | 0.026, 0.029, 0.040 (n=21) | 0.007, 0.016, 0.025 (n=94) | 0.040, 0.081, 0.172 (n=261) |
| Layer 5 | 0.220, 0.264, 0.329 | 0.002, 0.002, 0.003 (n=33) | 0.000, 0.003, 0.011 (n=76) | 0.030, 0.096, 0.170 (n=221) |
| Heads | 0.175, 0.316, 0.429 | 0.057, 0.076, 0.119 (n=37) | 0.041, 0.056, 0.080 (n=96) | 0.079, 0.140, 0.228 (n=89) |

Share of discrete pairs (95% cluster bootstrap CI):

| Family | Graph path (primary) | Verdict | Straight path | As separated as mixture null |
|---|---|---|---|---|
| Layer 1 | 0.00 [0.00, 0.00] | degenerate | 0.55 [0.36, 0.74] | 0.54 [0.33, 0.74] |
| Layer 5 | 0.99 [0.97, 1.00] | mostly discrete | 0.94 [0.88, 0.97] | 0.86 [0.74, 0.94] |
| Heads | 0.79 [0.58, 0.95] | mostly discrete | 0.67 [0.37, 0.86] | 0.88 [0.75, 0.97] |

The layer-1 primary result is degenerate. 2 of 21 layer-1 shuffle null pairs are disconnected, so the shuffle q95 is infinity and no layer-1 pair can be discrete. Sensitivity: layer 1 with the shuffle q95 over the 19 finite values gives 0.73 [0.56, 0.88]. The Gaussian null alone gives 0.77 [0.60, 0.91]. 42 layer-1 pairs and 24 layer-5 pairs have no graph path.

Mixture test (fails in all three families):

| Family | Pairs tested | Passing share [95% CI] | Median Spearman | Median share of t in [0, 1] | Median off-line r |
|---|---|---|---|---|---|
| Layer 1 | 48 | 0.15 [0.06, 0.29] | 0.045 | 0.08 | n/a |
| Layer 5 | 79 | 0.14 [0.08, 0.19] | 0.034 | 0.09 | n/a |
| Heads | 26 | 0.46 [0.25, 0.67] | 0.142 | 0.77 | 1.00 |

### continuity_v2

Head split sum error at most 8.6e-07 relative. Attn-only port loss on 32 windows: 5.00 nats (induction_trace: 5.08).

Density match (median KS, threshold 0.2):

| Family | Units | Real pairs | GMM-norm KS d5 | Shell KS d5 | GMM-norm KS degree | Shell KS degree |
|---|---|---|---|---|---|---|
| Layer 1 | 37 | 255 | 0.514 | 0.638 | 0.047 | 0.090 |
| Layer 5 | 30 | 173 | 0.433 | 0.901 | 0.051 | 0.159 |
| Heads | 8 | 85 | 0.187 | 0.236 | 0.024 | 0.038 |

Only GMM-norm on heads is density-matched. The shell null on heads has only 42 finite pairs, under 50.

| Family | Valid nulls | Discrete share (V_g) | Verdict |
|---|---|---|---|
| Layer 1 | none | n/a | no valid null |
| Layer 5 | none | n/a | no valid null |
| Heads | GMM-norm (q95 0.254) | 0.224 [0.071, 0.404], n = 85 | mostly continuous |

Secondary (V_s): heads 0.165 [0.066, 0.284], mostly continuous.

Disconnected pairs (share, 95% CI):

| Family | Real | GMM-norm | Shell |
|---|---|---|---|
| Layer 1 | 0.165 [0.049, 0.314], n = 255 | 0.285 [0.157, 0.434], n = 484 | 0.000, n = 104 |
| Layer 5 | 0.139 [0.053, 0.239], n = 173 | 0.285 [0.161, 0.425], n = 452 | 0.019 [0.000, 0.058], n = 106 |
| Heads | 0.000, n = 85 | 0.000, n = 105 | 0.000, n = 42 |

Descriptive, share of connected real pairs at or above the null median: layer 1 GMM-norm 0.516, shell 0.751. Layer 5 GMM-norm 0.899, shell 0.987. Heads GMM-norm 0.871, shell 0.824.

Cluster reports (one per unit) are in playground/continuity_v2/cluster_report/. Of 284 kept modes, 73 have no confident hit.

## What we learned

- Against shuffle and single-Gaussian nulls, almost any clustering looks discrete. Real data has much more spread in density, so roots sit on high peaks. A deep valley can come from uneven density, not from a gap.
- Against a fair null, attn-only heads are mostly continuous (22% discrete).
- We could not build a density-matched null for 2,000-dimensional GPT-2 hit vectors. The claim "layer 5 mostly discrete" is untested, not refuted.
- Mixed hits are not mixtures. For neurons, membership barely tracks activation size. For heads, mixed outputs sit as far off the A to B line as the full A to B distance.
- A neuron's modes share one output channel. So neuron mode continuity has no causal consequence, and we dropped this line. The causal question about modes moved to heads: [Exp-head-modes-gpt2](Exp-head-modes-gpt2).
