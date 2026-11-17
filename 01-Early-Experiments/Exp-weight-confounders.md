# Exp-weight-confounders

## Summary

- What: add weight norms, input bias and writer spread as covariates to the k against damage test.
- Verdict: 2 of 3 cells pass. It fails in GPT-2 layer 5, where damage tracks the input weight norm and bias.
- Lesson: the effect is a GPT-2 layer 1 observation, not a general claim.

Status: refuted as a general claim, supported for GPT-2 layer 1 only. Ledger: C19. Round: pre-program (GPT-2 writer runs). Date: 2026-11-15.

## What we set out to do

A literature check on 2026-11-15 found that Gurnee et al. 2024 report weight norm and input bias as traits of universal neurons. These weight properties could drive both k and damage. We tested whether the link of [Exp-sparse-input-importance](Exp-sparse-input-importance) survives them.

## Hypothesis

"The link between low median k and high damage survives controls for weight properties."

## Experiment design

- Model: GPT-2 small layers 1 and 5, first-order damage. Also the layer 1 real-ablation sample of C17 part A (296 neurons).
- Covariates, added to median |net|, variance and kurtosis: norm of `W_in[r] * gamma`, norm of `W_out[r]`, input bias, and the median over hits of the standard deviation of `d_w` across writers.
- Threshold: partial Spearman at most -0.2 with p below 1e-6 in each full layer. For the 296 sample, at most -0.15 with p below 0.01. Supported if all three pass.

## Implementation

Same partial Spearman as C16 and C17, with seven covariates.

- Notebook: docs/implementation/mode_ablation/confounders_c19.ipynb. Copy in experiments/mode_ablation/.
- Compute: Mac (MPS), per the mode_ablation spec.

## Results

| Cell | Partial Spearman | Threshold | Pass |
|---|---|---|---|
| GPT-2 layer 1, first-order damage | -0.349 | -0.2 | pass |
| GPT-2 layer 1, real-ablation sample (296) | -0.254 | -0.15 | pass |
| GPT-2 layer 5, first-order damage | -0.169 | -0.2 | fail |

- In layer 5, damage tracks the input weight norm (-0.44) and the input bias (0.40).
- Exploratory, Pythia with the same covariates: layer 1 -0.046, layer 5 0.005.

## Deviations and bugs

The Pythia run is exploratory. It was not part of the pre-registered thresholds.

## What we learned

- In layer 5, weight properties explain much of the damage. The k effect drops below the bar.
- In Pythia, the effect almost disappears with these covariates.
- Finding 3 of the paper (input concentration predicts importance) was demoted to a GPT-2 layer 1 observation. The paper rests on findings 1 and 2: modes cannot have separate functions ([Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation)), and writer inputs are dense ([Exp-mode-compactness](Exp-mode-compactness)).

## Follow-ups

- The program moved to circuit tracing at writer level (ledger C20 onward, round 1).
