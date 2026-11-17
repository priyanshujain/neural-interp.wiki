# Exp-gemma-embedding-dims

This page merges ledger C5 and C7. Both use Gemma 3 embedding dimensions as stand-in neurons.

## Summary

- What: test whether Gemma 3 embedding dimensions are a privileged basis, then run single dimensions as neurons.
- Verdict: C5 supported against a rotated control. C7 shows many worlds per dimension but does not test the thesis.
- Lesson: a random rotation is the right control for any basis claim.

Status: C5 supported. C7 unverified. Ledger: C5, C7. Round: pre-program. Date: not recorded in the sources.

## What we set out to do

mixed4e:55 fires through separate worlds ([Exp-mixed4e-55-modes](Exp-mixed4e-55-modes)). Is that a quirk of vision? Hariom proposed a first language-model step: treat the columns of Gemma 3's embedding matrix as units. First we must check that the axes are not arbitrary.

## Hypothesis

- C5: Gemma 3 embedding dimensions are a privileged basis. No threshold was fixed before the run.
- C7: a single embedding dimension fires through many separate worlds. No control.

## Experiment design

- Model: `google/gemma-3-270m`. `W_E` has 262,144 rows and 640 columns. 255,893 tokens kept.
- Step 1 (C5): each of the 640 dimensions is a point with 255,893 values. Centred and normalised, so cosine distance is correlation distance. Forest k = 5.
- C5 metrics: excess kurtosis per dimension, maximum correlation between dimensions.
- C5 control: the same `W_E` times a random orthogonal matrix.
- Step 2 (C7): hits are tokens past the elbow on one side of zero, both sides run. Hit vector: the centred, normalised embedding row. Cosine distance, forest k = 10.
- C7 metric: tree count per dimension side. Control: none.

## Implementation

A dimension has nothing upstream, so the hit vector is the embedding row itself. A rotation keeps every token distance and changes only the axes. So if raw axes differ from rotated axes, the model uses its basis.

- Docs: docs/thesis/gemma_embedding_dims.md.
- Code and notebooks: not in docs/implementation. The sources say notes move there on a rerun.
- Compute: not recorded.

## Results

C5, step 1:

| | Raw | Rotated |
|---|---|---|
| Trees | 28 | 2 |
| Max correlation between dims | 0.74 | 0.43 |
| Median / max excess kurtosis | 0.21 / 2.1 | 0.05 / 0.2 |

302 of 640 dimensions are more heavy-tailed than any rotated dimension. Families are weak: mean within-tree correlation 0.03 to 0.10. Single dimensions mostly encode script and form. Dim 421 separates Vietnamese capitals from CJK nouns. Dim 163 separates byte tokens from Bengali. Dim 239 marks digits. Dim 218 marks code identifiers.

C7, step 2:

| | Hits | Trees |
|---|---|---|
| dim 421 high | 5,629 | 298 |
| dim 421 low | 16,475 | 614 |
| dim 218 high | 8,822 | 589 |
| dim 218 low | 10,142 | 937 |

Most worlds are a language or a script. Next come word parts (-ize, -ist, Russian adjective endings). A minority are semantic, for example medical professions in dim 421 low.

## Deviations and bugs

- An earlier dims report read the forest's sorted points in input order, so its tree contents were wrong. All numbers above are from the corrected run.
- With only 640 points the elbow root cut is fragile. Do not rely on the 28-tree count.
- A weighted-Jaccard rerun was not done.

## What we learned

- Gemma's embedding axes are real units: heavy-tailed, unlike a rotated basis. This is our best early example of a proper control.
- Single dimensions fire through hundreds of small worlds, mostly language and script.
- C7 is not a fair test of the thesis. A dimension has no nonlinearity, no upstream route and no exact decomposition. Superposition fragments its worlds.

## Follow-ups

- The fair test is an MLP neuron in a real LLM: [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation).
- Basis questions came back for the residual stream: [Exp-hadamard-residual-cut](Exp-hadamard-residual-cut), and later the privileged_basis and rotation_basis runs (ledger C22, C31).
