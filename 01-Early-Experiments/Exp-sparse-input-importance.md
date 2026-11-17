# Exp-sparse-input-importance

This page merges ledger C16 and C17. C17 is the stricter replication of C16.

## Summary

- What: test whether neurons with few dominant writers (low median k) have more causal effect, beyond scale.
- Verdict: supported in GPT-2 small layers 1 and 5, with real ablation, a deeper layer and a kurtosis control.
- Lesson: input concentration predicts causal importance within a layer. Part A only just clears its bar.

Status: supported. Ledger: C16, C17. Round: pre-program (GPT-2 writer runs). Date: 2026-11-15.

## What we set out to do

[Exp-sparse-neuron-census](Exp-sparse-neuron-census) found Spearman -0.34 between median k and estimated damage. Scale could explain it: a larger pre-activation widens the 10% tolerance. We tested whether the link survives scale controls, and then three stricter conditions.

## Hypothesis

- C16: "the C15 relation between low median k and high estimated damage is not explained by the size of the neuron's pre-activation."
- C17: the same under real ablation, in a deeper layer, and with firing sparsity (kurtosis) controlled.

## Experiment design

- Model: GPT-2 small.
- C16: layer 1. Partial Spearman of median k against first-order damage. Covariates: median |sum of d_w| over hits, and activation variance over fit tokens. Threshold: at most -0.2 with p below 1e-6.
- C17 part A: 300 random layer-1 neurons (seed 0). Damage = mean KL over fit tokens under mean ablation, on 200 windows (seed 0). Spearman of median k against real damage. Threshold: at most -0.2 with p below 1e-3.
- C17 part B: all layer-5 neurons. Writers: embeddings, heads of layers 0 to 5, MLP neurons of layers 0 to 4, constant. Partial Spearman as C16. Threshold: at most -0.2, p below 1e-6.
- C17 part C: add excess kurtosis of the pre-activation as a third covariate, layers 1 and 5. Same threshold.
- C17 is supported only if all three parts pass.

## Implementation

Partial Spearman ranks all variables, regresses out the covariates, and correlates the residuals. Real ablation replaces the neuron's activation with its mean and measures KL of the output.

- Notebooks: docs/implementation/mode_ablation/partial_c16.ipynb, docs/implementation/mode_ablation/replication_c17.ipynb. Copies in experiments/mode_ablation/.
- Compute: Mac (MPS), per the mode_ablation spec.

## Results

C16:

| Test | Value | n | Pass |
|---|---|---|---|
| Partial Spearman, layer 1, scale controls | -0.420 (p 6.3e-130) | 3,039 | pass |
| rho of median k with median abs net | 0.047 | 3,039 | |
| rho of median k with variance | 0.028 | 3,039 | |

C17:

| Part | Statistic | p | n | Pass |
|---|---|---|---|---|
| A, layer 1, real ablation KL | -0.232 | 5.7e-05 | 296 | pass |
| B, layer 5, partial on scale | -0.265 | 1.4e-50 | 3,072 | pass |
| C, layer 1, plus kurtosis | -0.371 | 5.7e-100 | 3,039 | pass |
| C, layer 5, plus kurtosis | -0.275 | 2.7e-54 | 3,072 | pass |

- First-order damage tracks real KL with Spearman 0.76.
- Layer 5 has 15,435 writers, median k 1,574, and 0.13% of neurons at k at most 50.

## Deviations and bugs

- Part A planned 300 neurons. 296 were measured. The sources do not give the reason.
- No other deviations recorded.

## What we learned

- Within a layer, neurons with concentrated inputs have more causal effect. Scale and kurtosis do not explain it.
- Part A only just clears its bar (-0.232 against -0.2).
- k is relative to the layer's writer count. Compare neurons only within a layer.
- The sparse kind is very rare in layer 5.
- One model only at this point.

## Follow-ups

- Tolerance and second model: [Exp-robustness-tolerance-pythia](Exp-robustness-tolerance-pythia).
- Weight confounders: [Exp-weight-confounders](Exp-weight-confounders).
