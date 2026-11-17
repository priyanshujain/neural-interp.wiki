# Exp-sparse-input-importance

## Goal

[Exp-sparse-neuron-census](Exp-sparse-neuron-census) found Spearman -0.34 between median k and estimated damage. Scale could explain it: a larger pre-activation widens the 10% tolerance. We test whether the link survives scale controls, and then three stricter conditions.

## Hypothesis

- Scale: "the relation between low median k and high estimated damage is not explained by the size of the neuron's pre-activation."
- Replication: the same under real ablation, in a deeper layer, and with firing sparsity (kurtosis) controlled.

## Setup

- Model: GPT-2 small.
- Scale test: layer 1. Partial Spearman of median k against first-order damage. Covariates: median |sum of d_w| over hits, and activation variance over fit tokens. Threshold: at most -0.2 with p below 1e-6.
- Replication part A: 300 random layer-1 neurons (seed 0). Damage = mean KL over fit tokens under mean ablation, on 200 windows (seed 0). Spearman of median k against real damage. Threshold: at most -0.2 with p below 1e-3.
- Replication part B: all layer-5 neurons. Writers: embeddings, heads of layers 0 to 5, MLP neurons of layers 0 to 4, constant. Partial Spearman as in the scale test. Threshold: at most -0.2, p below 1e-6.
- Replication part C: add excess kurtosis of the pre-activation as a third covariate, layers 1 and 5. Same threshold.
- The replication is supported only if all three parts pass.

## Implementation

Partial Spearman ranks all variables, regresses out the covariates, and correlates the residuals. Real ablation replaces the neuron's activation with its mean and measures KL of the output.

- Notebooks: docs/implementation/mode_ablation/partial_c16.ipynb, docs/implementation/mode_ablation/replication_c17.ipynb. Copies in experiments/mode_ablation/.
- Compute: Mac (MPS).

## Results

Scale test:

| Test | Value | n | Pass |
|---|---|---|---|
| Partial Spearman, layer 1, scale controls | -0.420 (p 6.3e-130) | 3,039 | pass |
| rho of median k with median abs net | 0.047 | 3,039 | |
| rho of median k with variance | 0.028 | 3,039 | |

Replication:

| Part | Statistic | p | n | Pass |
|---|---|---|---|---|
| A, layer 1, real ablation KL | -0.232 | 5.7e-05 | 296 | pass |
| B, layer 5, partial on scale | -0.265 | 1.4e-50 | 3,072 | pass |
| C, layer 1, plus kurtosis | -0.371 | 5.7e-100 | 3,039 | pass |
| C, layer 5, plus kurtosis | -0.275 | 2.7e-54 | 3,072 | pass |

- Part A planned 300 neurons. 296 were measured, for an unrecorded reason.
- First-order damage tracks real KL with Spearman 0.76.
- Layer 5 has 15,435 writers, median k 1,574, and 0.13% of neurons at k at most 50.

Both claims are supported in GPT-2 small.

## What we learned

- Within a layer, neurons with concentrated inputs have more causal effect. Scale and kurtosis do not explain it.
- Part A only just clears its bar (-0.232 against -0.2).
- k is relative to the layer's writer count. Compare neurons only within a layer.
- The sparse kind is very rare in layer 5.
- This is one model only. Tolerance and a second model: [Exp-robustness-tolerance-pythia](Exp-robustness-tolerance-pythia). Weight confounders: [Exp-weight-confounders](Exp-weight-confounders).
