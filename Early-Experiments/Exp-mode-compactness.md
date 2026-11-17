# Exp-mode-compactness

## Goal

[Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation) showed that modes cannot have separate functions. Modes can still explain why a neuron fires. If so, a mode's writer set should explain its hits more compactly than one set for the whole neuron. We test this with a zero baseline, then with a mean baseline.

## Hypothesis

- Zero baseline: "each activation is explained by fewer writers when the writer set is chosen per mode than when it is chosen for the whole neuron."
- Mean baseline: the same on mean-baseline contributions, plus per-hit sparsity of at most 100 writers.

## Setup

- Neurons: the 7 neurons from [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation) (2882, 824, 79, 2730, 1823, 278, 675). GPT-2 small layer 1, same data.
- Modes from fit hits, all trees with at least 10% of hits. Test hits (top 2,000 on test) take the nearest fit hit's mode.
- Writer sets of size k = 10, 30, 100: mode set (top k by mean positive contribution over the mode's fit hits), global set (top k over all fit hits), shuffled set (random fit group of the mode's size, 20 seeds).
- Metric: explained share = sum of contributions over the set divided by the sum of positive contributions, median per test hit. Unexplained = 1 minus explained.
- Threshold at k = 30, per neuron: mode unexplained at most 0.75 times global, and below the shuffled 5th percentile. Supported if at least 5 of 7 pass.
- Mean baseline: hit vector `d_w = c_w - mean_fit(c_w)`. Metric 1: writers for 90% of a test hit's positive `d_w` mass, median. Threshold: at most 100 on at least 5 of 7. Metric 2: compactness as above on `d_w`.
- Mean baseline check: sum of `d_w` equals the hooked pre-activation minus its fit mean, within 1e-3.

## Implementation

Sets come from fit hits and scores from test hits. Controls use the same k. So the test is not circular. The sum of `d_w` is exactly the pre-activation minus its mean.

- Notebooks: docs/implementation/mode_ablation/compactness_c12.ipynb, docs/implementation/mode_ablation/mean_baseline_c13.ipynb. Copies in experiments/mode_ablation/.
- Compute: Mac (MPS).

## Results

| Test | Zero baseline | Mean baseline |
|---|---|---|
| Neurons that pass compactness at k = 30 | 0 of 7 | 0 of 7 |
| Mode against global unexplained ratio | 0.93 to 1.01 | 0.85 to 1.00 |
| Neurons that beat shuffled 5th percentile | 6 of 7, small margins | 7 of 7 |
| Median writers for 90% of positive mass | 483 to 818 of 3,099 | 380 to 600 (threshold 100: fails 7 of 7) |

Both are refuted. Read by eye, the modes of neuron 824 are distinct contexts: section-heading `=`, the first subword of a name after an article title, and opening quotes in quoted lists.

## What we learned

- Zero-baseline contributions are dense in GPT-2. GELU neurons and heads are never zero, so each writer adds a constant offset on every token. InceptionV1 ReLU zeros make the zero baseline sparse there.
- A mean baseline helps a little, but inputs stay dense.
- Modes beat shuffled groups by small margins, so they find real structure. They do not beat the whole-neuron set by a useful margin.
- The positive-mass metric ignores cancellation between positive and negative writers. [Exp-net-fidelity](Exp-net-fidelity) uses a cancellation-aware metric.
- Mode readability with an LLM judge remains the only open test of modes as meaning (docs/thesis/gpt2_writer_runs.md).
