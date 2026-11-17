# Exp-gemma-embedding-dims

## Goal

mixed4e:55 fires through separate worlds ([Exp-mixed4e-55-modes](Exp-mixed4e-55-modes)). Is that a quirk of vision? Hariom proposed a first language-model step: treat the columns of Gemma 3's embedding matrix as units. First we check that the axes are not arbitrary. Then we run single dimensions as neurons.

## Hypothesis

- Gemma 3 embedding dimensions are a privileged basis. No threshold was fixed before the run.
- A single embedding dimension fires through many separate worlds. No control.

## Setup

- Model: `google/gemma-3-270m`. `W_E` has 262,144 rows and 640 columns. 255,893 tokens kept.
- Step 1 (basis): each of the 640 dimensions is a point with 255,893 values. Centred and normalised, so cosine distance is correlation distance. Forest k = 5.
- Step 1 metrics: excess kurtosis per dimension, maximum correlation between dimensions.
- Step 1 control: the same `W_E` times a random orthogonal matrix.
- Step 2 (worlds): hits are tokens past the elbow on one side of zero, both sides run. Hit vector: the centred, normalised embedding row. Cosine distance, forest k = 10.
- Step 2 metric: tree count per dimension side. Control: none.

## Implementation

A dimension has nothing upstream, so the hit vector is the embedding row itself. A rotation keeps every token distance and changes only the axes. So if raw axes differ from rotated axes, the model uses its basis.

- Docs: docs/thesis/gemma_embedding_dims.md.
- Code and notebooks: not in docs/implementation.
- Compute: not recorded.

An earlier report read the forest's sorted points in input order, so its tree contents were wrong. All numbers below come from the corrected run.

## Results

Step 1:

| | Raw | Rotated |
|---|---|---|
| Trees | 28 | 2 |
| Max correlation between dims | 0.74 | 0.43 |
| Median / max excess kurtosis | 0.21 / 2.1 | 0.05 / 0.2 |

302 of 640 dimensions are more heavy-tailed than any rotated dimension. Families are weak: mean within-tree correlation 0.03 to 0.10. Single dimensions mostly encode script and form. Dim 421 separates Vietnamese capitals from CJK nouns. Dim 163 separates byte tokens from Bengali. Dim 239 marks digits. Dim 218 marks code identifiers.

With only 640 points the elbow root cut is fragile. Do not rely on the 28-tree count.

Step 2:

| | Hits | Trees |
|---|---|---|
| dim 421 high | 5,629 | 298 |
| dim 421 low | 16,475 | 614 |
| dim 218 high | 8,822 | 589 |
| dim 218 low | 10,142 | 937 |

Most worlds are a language or a script. Next come word parts (-ize, -ist, Russian adjective endings). A minority are semantic, for example medical professions in dim 421 low.

## What we learned

- Gemma's embedding axes are real units: heavy-tailed, unlike a rotated basis. A random rotation is the right control for any basis claim.
- Single dimensions fire through hundreds of small worlds, mostly language and script.
- Step 2 is not a fair test of the thesis. A dimension has no nonlinearity, no upstream route and no exact decomposition. Superposition fragments its worlds.
- The fair test is an MLP neuron in a real LLM: [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation).
- Basis questions came back for the residual stream: [Exp-hadamard-residual-cut](Exp-hadamard-residual-cut).
