# Can we find a neuron's important inputs by its largest residual dimensions?

No. A neuron in a transformer reads the residual stream, and the residual stream has no preferred set of axes. We proposed to keep only the residual dimensions that contribute most to a neuron's input. An argument shows that this choice changes under a rotation that leaves the model the same. So we dropped the idea (ledger claim C8) and ran no experiment for it. The data on this page come from a later run, claim C22 ([Exp-rotation-basis](Exp-rotation-basis)), in GPT-2 small. There, the kept dimensions overlap only 0.349 (90% cut) and 0.064 (elbow cut) between the trained basis and a rotated one (mean Jaccard overlap, 1 means identical). A split by upstream writer is identical in every rotation.

## Background

Our method studies one neuron at a time. We call that neuron the reader. Each strong activation of the reader is a hit. For each hit, we split the reader's input into parts and record how much each part contributed. The project keeps a ledger of numbered claims (C8, C22), each with a status. In the vision model InceptionV1 (neuron mixed4e:55, see [Exp-mixed4e-55-modes](Exp-mixed4e-55-modes)), the parts are the upstream channels. The contribution vector is the Hadamard product (elementwise product) of the upstream activations and the reader's weights. Its entries sum exactly to the reader's pre-activation minus the bias.

The first plan for language models used the same product over the residual dimensions. The residual stream is the running sum vector that each attention head and MLP layer adds its output to. For a reader with weight row `w` and normalised residual input `x`, entry `i` of the vector is `w_i * x_i`. Notes of 2026-11-14 from Hariom, a project collaborator, proposed to keep only the large entries.

Two cut rules appear on this page:

- 90% cut: keep the fewest dimensions that carry 90% of the positive mass and 90% of the negative mass. Mass is the sum of the entries of one sign.
- Elbow cut: sort the entries by size and keep them up to the knee point of the curve.

A writer is one component that adds a vector to the residual stream: the embedding, one attention head, one earlier MLP neuron, or a bias term. Jaccard overlap of two sets is the size of their intersection divided by the size of their union.

## Question and prediction

Claim (ledger C8): the large entries of a reader's Hadamard vector over residual dimensions carry the signal, so a 90% or elbow cut over them finds the important inputs.

Test of the claim: a result about a model must not change when we change only the coordinates we describe the model in. If the cut changes under such a change, the cut measures the coordinates, not the model.

## Method

We did not run an experiment for this claim. We checked it with an argument.

1. Take an orthogonal rotation `R` of the residual stream. Rotate every writer's output by `R`, and fold the inverse rotation into every reader's weights. The model then computes the same function. For LayerNorm, `R` must keep the all-ones direction fixed, and the LayerNorm scale and shift fold into the readers.
2. Under this rotation, each per-dimension entry `w_i * x_i` changes. The set of large entries changes with it. So a per-dimension cut depends on an arbitrary basis.
3. A split by writer does not have this problem. With the LayerNorm scale frozen per token, the reader's pre-activation is `b_in + sum over writers of c_w`. Here `c_w = (W_in[r] * gamma) · center(out_w) / sigma`, where `out_w` is the writer's output, `gamma` the LayerNorm scale, `sigma` the frozen LayerNorm norm and `center` subtracts the mean over the model dimension. Each `c_w` is a dot product, so the rotation cancels and `c_w` is the same in every basis.

Goodfire, an interpretability lab, uses the same split by writer on a different model (repo note `docs/thesis/cammarata.md`). It takes the product of a writer's activation and the dot product of its output weights with the reader's input weights.

Exact settings: none, because no run took place for this claim. The settings of the confirming run are in [Exp-rotation-basis](Exp-rotation-basis).

## Results

### The argument rejects the per-dimension cut

The claim fails by construction: a rotation that keeps the model the same changes which dimensions a per-dimension cut keeps. The claim has no numbers of its own. The ledger records its status as dropped.

### A later run confirms the argument in GPT-2 small

The rotation-basis run (ledger C22, [Exp-rotation-basis](Exp-rotation-basis)) tested this argument. It read 7 layer-1 MLP neurons of GPT-2 small (2882, 824, 79, 2730, 1823, 278, 675), 200 top activations each (1,400 total), and 10 random rotations. The C22 run did not test the C8 claim by name. We use its numbers as evidence for the C8 argument. The figure values are copied from its run doc.

![Kept-set overlap per cut and per-dimension elbow KL per basis](images/hadamard_residual_cut_basis.png)

Data come from the C22 run, not from a C8 run. Panel A: per-dimension cuts keep different dimensions after a rotation (0.349 and 0.064), while per-writer cuts keep exactly the same writers (1). Panel B: the same per-dimension elbow cut gives a different damage to the model output in each basis (0.063 to 0.221 nats), although the model is the same.

In panel A, a bar is the mean Jaccard overlap between the kept set in the trained basis and in each of 10 rotated bases. A bar of 1 means the same set. In panel B, KL is the Kullback-Leibler divergence (in nats) of the next-token distribution after the cut against the clean model, with dropped parts set to their dataset mean. The per-dimension elbow KL ranges from 0.063 nats (trained basis) to 0.221 nats over the 11 bases. The per-writer elbow keeps a median of 75 of 3,100 writers in every basis.

## Worked example

Neuron 2730 in GPT-2 layer 1 shows the largest spread in the rotation-basis run. Its per-dimension elbow KL goes from 0.33 to 1.39 nats over the 11 bases. This is the extreme case, not the typical one. Averaged over all 7 neurons, the KL ranges only from 0.063 to 0.221 nats. The run doc lists no other per-neuron ranges, and it has no per-hit values, so a single-prompt example is not available.

## What this means

A per-dimension cut over the residual stream measures the basis, not the model. Every later GPT-2 run splits a reader's input by upstream writer instead, starting with [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation). The Gemma embedding run ([Exp-gemma-embedding-dims](Exp-gemma-embedding-dims)) found 302 of 640 embedding dimensions more heavy-tailed than any rotated dimension. That result is about the embedding table, so it does not make residual dimensions safe to cut. Its ledger claim C7 (one embedding dimension fires through many separate worlds) is unverified, because a dimension has no upstream route.

## Limits

- This page has no run. The rejection rests on an argument, and the empirical check comes from a different experiment.
- The rotation-basis run found that the trained basis gives the lowest per-dimension KL of all 11 bases under mean ablation (0.063 against at least 0.108 nats for the elbow cut). Under zero ablation the elbow cut has its highest KL (0.0321 nats) in the trained basis. So the trained GPT-2 basis is not equal to a random basis. A basis-free method still must not depend on that property.
- The confirming run covers one model, one layer and 7 neurons.
- The 90% per-dimension cut changes KL only from 0.0008 to 0.0033 nats over bases. With zero ablation it gives 0.0005 in all 11 bases. The kept sets differ, but the output damage is small and, in that setting, equal.
- In the trained basis, the per-dimension elbow cut beats a random mask of the same size (KL 0.063 against 0.280 nats). The cut finds some signal, only not a basis-free one.
- The per-writer KL values come from the trained basis only. The 1.4e-13 agreement of the patched pre-activation across rotations backs the claim for the other bases.

## Run details

- Run: none for this claim (C8). Compute: none.
- Data source: the C22 run, run doc dated 2026-11-16, GPT-2 small, one reader layer. Hardware: MPS (Apple GPU) float32 for the activation pass, CPU float64 for cut selection. Chip, memory and wall time: not recorded in the sources.
- Date of the proposal: Hariom's notes, 2026-11-14 (ledger C8). Hardware and wall time: not applicable.
- Ledger id: C8 (status dropped). Confirming run: C22, `docs/thesis/runs/rotation_basis.md`.
- Writer split spec: `docs/implementation/mode_ablation/README.md`.
- Figure script: `playground/hadamard_residual_cut/plot.py` (values copied from the rotation_basis run doc).
