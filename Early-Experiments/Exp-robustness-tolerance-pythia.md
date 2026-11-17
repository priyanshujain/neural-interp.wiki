# Exp-robustness-tolerance-pythia

## Goal

[Exp-sparse-input-importance](Exp-sparse-input-importance) passed in GPT-2 small with a 10% tolerance that we chose. Two risks stay open: the tolerance choice and one model. We repeat the k against damage test at 5% and 20% tolerance, and in Pythia-160m.

## Hypothesis

Low median k goes with high damage beyond scale, under a changed tolerance and in a second model.

## Setup

- Part A, tolerance: GPT-2 small layers 1 and 5. Net-fidelity k at 5% and at 20%. Partial Spearman against first-order damage, with scale and kurtosis covariates.
- Part B, second model: Pythia-160m, layers 1 and 5, 10% tolerance, the same census, damage and covariates.
- Threshold: partial Spearman at most -0.2 with p below 1e-6 in every cell. Supported if all six pass.

## Implementation

Pythia runs attention and MLP in parallel. So a layer-L MLP neuron's writers are embeddings, heads and MLP neurons of layers below L only. The rest of the pipeline is as in [Exp-sparse-neuron-census](Exp-sparse-neuron-census).

- Notebook: docs/implementation/mode_ablation/robustness_c18.ipynb. Copy in experiments/mode_ablation/.
- Compute: not recorded. The mode_ablation spec targets the Mac (MPS).

## Results

| Model | Layer | Tolerance | Partial Spearman | Pass |
|---|---|---|---|---|
| GPT-2 small | 1 | 5% | -0.337 | pass |
| GPT-2 small | 1 | 20% | -0.344 | pass |
| GPT-2 small | 5 | 5% | -0.262 | pass |
| GPT-2 small | 5 | 20% | -0.196 | fail |
| Pythia-160m | 1 | 10% | -0.107 | fail |
| Pythia-160m | 5 | 10% | -0.125 | fail |

- 3 of 6 pass, so the claim is refuted at the set strength.
- The sign is negative with p below 1e-8 in all six cells. This is a post hoc reading.
- Writer sum checks are under 5e-5.

## What we learned

- The effect holds in sign but not in size.
- It is strongest in GPT-2 layer 1, and about half the size in Pythia.
- The fair statement is: consistent in sign and modest.
- Weight confounders are next: [Exp-weight-confounders](Exp-weight-confounders).
