# Exp-weight-confounders

## Goal

Gurnee et al. 2024 report weight norm and input bias as traits of universal neurons. These weight properties could drive both k and damage. We test whether the link of [Exp-sparse-input-importance](Exp-sparse-input-importance) survives them.

## Hypothesis

"The link between low median k and high damage survives controls for weight properties."

## Setup

- Model: GPT-2 small layers 1 and 5, first-order damage. Also the layer 1 real-ablation sample of 296 neurons from [Exp-sparse-input-importance](Exp-sparse-input-importance).
- Covariates, added to median |net|, variance and kurtosis: norm of `W_in[r] * gamma`, norm of `W_out[r]`, input bias, and the median over hits of the standard deviation of `d_w` across writers.
- Threshold: partial Spearman at most -0.2 with p below 1e-6 in each full layer. For the 296 sample, at most -0.15 with p below 0.01. Supported if all three pass.

## Implementation

Same partial Spearman as in [Exp-sparse-input-importance](Exp-sparse-input-importance), with seven covariates.

- Notebook: docs/implementation/mode_ablation/confounders_c19.ipynb. Copy in experiments/mode_ablation/.
- Compute: Mac (MPS).

## Results

| Cell | Partial Spearman | Threshold | Pass |
|---|---|---|---|
| GPT-2 layer 1, first-order damage | -0.349 | -0.2 | pass |
| GPT-2 layer 1, real-ablation sample (296) | -0.254 | -0.15 | pass |
| GPT-2 layer 5, first-order damage | -0.169 | -0.2 | fail |

- 2 of 3 pass. The claim fails as a general claim and holds for GPT-2 layer 1 only.
- In layer 5, damage tracks the input weight norm (-0.44) and the input bias (0.40).
- Exploratory, outside the thresholds, Pythia with the same covariates: layer 1 -0.046, layer 5 0.005.

## What we learned

- In layer 5, weight properties explain much of the damage. The k effect drops below the bar.
- In Pythia, the effect almost disappears with these covariates.
- Input concentration predicts importance only as a GPT-2 layer 1 observation. The firm findings are two: modes cannot have separate functions ([Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation)), and writer inputs are dense ([Exp-mode-compactness](Exp-mode-compactness)).
