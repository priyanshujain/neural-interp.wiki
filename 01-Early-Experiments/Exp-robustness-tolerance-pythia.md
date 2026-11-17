# Exp-robustness-tolerance-pythia

## Summary

- What: repeat the k against damage test at 5% and 20% tolerance, and in Pythia-160m.
- Verdict: refuted at the pre-set strength, 3 of 6 cells pass. The sign is negative in all six.
- Lesson: the direction replicates, but the size depends on the model, about half in Pythia.

Status: refuted. Ledger: C18. Round: pre-program (GPT-2 writer runs). Date: 2026-11-15.

## What we set out to do

[Exp-sparse-input-importance](Exp-sparse-input-importance) passed in GPT-2 small with a 10% tolerance that we chose. Two open risks: the tolerance choice and one model.

## Hypothesis

As C16 and C17: low median k goes with high damage beyond scale, under a changed tolerance and in a second model.

## Experiment design

- Part A, tolerance: GPT-2 small layers 1 and 5. Net-fidelity k at 5% and at 20%. Partial Spearman against first-order damage, with scale and kurtosis covariates.
- Part B, second model: Pythia-160m, layers 1 and 5, 10% tolerance, the same census, damage and covariates.
- Threshold: partial Spearman at most -0.2 with p below 1e-6 in every cell. Supported if all six pass.

## Implementation

Pythia runs attention and MLP in parallel. So a layer-L MLP neuron's writers are embeddings, heads and MLP neurons of layers below L only. The rest of the pipeline is as in [Exp-sparse-neuron-census](Exp-sparse-neuron-census).

- Notebook: docs/implementation/mode_ablation/robustness_c18.ipynb. Copy in experiments/mode_ablation/.
- Compute: not recorded in the sources. The mode_ablation spec targets the Mac (MPS).

## Results

| Model | Layer | Tolerance | Partial Spearman | Pass |
|---|---|---|---|---|
| GPT-2 small | 1 | 5% | -0.337 | pass |
| GPT-2 small | 1 | 20% | -0.344 | pass |
| GPT-2 small | 5 | 5% | -0.262 | pass |
| GPT-2 small | 5 | 20% | -0.196 | fail |
| Pythia-160m | 1 | 10% | -0.107 | fail |
| Pythia-160m | 5 | 10% | -0.125 | fail |

- 3 of 6 pass. The sign is negative with p below 1e-8 in all six cells.
- Writer sum checks are under 5e-5.

## Deviations and bugs

"Negative in every cell" is a post hoc reading. It must be reported as one.

## What we learned

- The effect holds in sign but not in size.
- It is strongest in GPT-2 layer 1, and about half the size in Pythia.
- The paper states the effect as consistent in sign and modest.

## Follow-ups

- Weight confounders: [Exp-weight-confounders](Exp-weight-confounders).
- A second model came back later for the circuit-tracing program (ledger C38, GPT-2 medium).
