# Exp-mixed4e-55-modes

## Summary

- What: split the InceptionV1 neuron mixed4e:55 into modes by its upstream channel contributions.
- Verdict: the split separates cat hits from vehicle hits, but no metric or control was fixed.
- Lesson: a map that looks clean is not a test. A rival reading (one V-shape detector) is still open.

Status: unverified. Ledger: C1. Round: pre-program. Date: before 2026-11-14 (reference run), reproduction later.

## What we set out to do

mixed4e:55 responds to cats and to cars. It is the standard example of a polysemantic neuron. The question: does the neuron fire for the same reason on cats and cars, or through separate routes ("worlds")? This was the first test of the thesis that a (neuron, mode) pair is the unit of meaning. The original analysis came from Hariom's blog and the in-tfm repo.

## Hypothesis

The worlds hypothesis: the neuron fires through several separate worlds. Each world is a different kind of input that reaches the neuron by a different route. If true, hit vectors fall into separate groups, one per route. No metric, control or threshold was fixed before the run.

## Experiment design

- Model: InceptionV1 (GoogLeNet), channel 55 of the pre-ReLU `mixed4e_1x1` conv.
- Data: 2,000 images from a pool of cats, cars and dogs. Every spatial position is a candidate.
- Hits: Kneedle elbow over positive activations. Reference: 14,240 hits. A bucketed run was also made.
- Hit vector: 528-long Hadamard product of upstream activations and weights.
- Distance: sign-split weighted Jaccard.
- Modes: density-peak forest, k = 5, elbow root cuts, then soft membership.
- Metric: none fixed. Control: none. Threshold: none.

## Implementation

`mixed4e_1x1` is a 1x1 conv, so `mixed4d[:, y, x] ⊙ W[55]` is the exact decomposition of the pre-activation minus bias. Distance uses `d = 1 - shared / union`, with `shared = (|x|₁ + |y|₁ - |x - y|₁) / 2`. The density-peak forest sets `rho = -log10(d_k + c)`. Each hit links to its nearest neighbour with higher rho. Roots above the delta cut start trees. Soft membership runs geodesics on the kNN graph to peaks.

The clean-room reproduction uses only `src/neural_interp/` (no in-tfm code). The model is Lucid InceptionV1 through `torch-lucent`.

- Notebook: docs/implementation/mixed4e_55/mixed4e_55.ipynb, also experiments/mixed4e_55/mixed4e_55.ipynb.
- Method notes: docs/implementation/mixed4e_55/in_tfm_neuron_clustering.md, docs/thesis/vision.md.
- Compute: Colab T4. Compute after download takes about 3 minutes.

## Results

Reference run: about 41 modes. The map shows two large worlds joined by a thin bridge. Cat hits and car hits load on different upstream channels, by visual reading of the map and DeepLift cards.

Reproduction on the same 2,000 images:

| | hits | clusters | weighted purity | clusters with >10% cat and >10% vehicle |
|---|---|---|---|---|
| reference | 14,240 | 41 | 0.82 | 0 |
| this repo | 13,527 | 37 | 0.82 | 0 |

- Hit vectors sum to the pre-activation minus bias (max error 0.05 on T4, 4e-4 on CPU). Median cosine to the reference hadamards is 1.0.
- On the reference distance matrix, our forest gives 40 of 41 roots and tree ARI 0.96.
- Soft membership agrees with the reference most-probable cluster for 90% of hits.
- On the 13,341 hits that both runs keep, ARI is 0.61.
- A CPU run gives 35 clusters. About a dozen roots sit just above the delta cut.
- Largest clusters: a vehicle cluster of about 3,500 hits at 0.91 to 0.93 vehicle, and a cat cluster of about 1,400 hits at 0.80 cat.

No pass or fail: the claim had no threshold.

## Deviations and bugs

- Our Kneedle elbow keeps 13,527 hits (cut 209). The reference kept 14,240 (cut 203). The reference rule is not described.
- The soft membership peak scale (0.8 times root rho) was chosen as the best match to the reference. The docs leave it open.
- Device noise moves roots across the delta cut (37 clusters on T4, 35 on CPU).

## What we learned

- The pipeline reproduces from scratch, and cat and vehicle hits never share a cluster.
- The result is only visual. There is no number against a control.
- The pool holds only cats, cars and dogs, so other worlds cannot appear.
- 41 modes for two visible worlds means the forest over-splits. We did not check whether sub-modes differ in meaning.
- Cammarata (Goodfire, 2026) reads the neuron as one V-shape detector. If he is right, cat and car modes share one cause.
- Mode-level ablation was not run on this neuron.

## Follow-ups

- Proposed test: overlap of top upstream channels between cat-mode and car-mode hits, against two random halves of cat hits.
- The worlds idea moved to language models: [Exp-gemma-embedding-dims](Exp-gemma-embedding-dims), then GPT-2 neurons in [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation).
- The per-dimension Hadamard vector was later dropped for LLMs: [Exp-hadamard-residual-cut](Exp-hadamard-residual-cut).
