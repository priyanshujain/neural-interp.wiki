# Do the modes of a GPT-2 neuron explain its activations with fewer inputs?

We split the strongest activations of one GPT-2 neuron into groups ("modes"). We asked if each mode needs fewer input sources than the whole neuron. We tested 7 neurons in GPT-2 small layer 1, with two ways to measure input size. On 0 of 7 neurons did a per-mode input set beat the whole-neuron set by the planned margin. The best ratio was 0.85 (pass bar 0.75). One strong activation also needs hundreds of the 3,099 inputs: a median of 380 to 818, by neuron and method. Modes find some real structure, but they do not give a more compact explanation.

## Background

The parent experiment, [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation), tested if modes have separate functions. It failed on 7 of 7 neurons. The real result lay inside or next to the range of a random split of the same activations. Selectivity is the output change (KL divergence) on mode A tokens divided by the change on mode B tokens, after ablating mode A's top writers. For example, neuron 79 had a selectivity of 3.38 against 3.34 for random splits. The reason is simple. A neuron sends only one number per token to later layers. So any group of its activations has the same downstream effect. Modes can still explain why the neuron fires. This page tests that weaker claim.

Terms used on this page:

- **Neuron**: one MLP neuron in layer 1 of GPT-2 small, read before its GELU nonlinearity (a smooth activation that is never exactly zero for finite input). Its value is the "pre-activation".
- **Writer**: one source that adds a vector to the residual stream before the neuron reads it. Layer 1 has 3,099 writers: the token embedding, the position embedding, 24 attention heads (12 in layer 0, 12 in layer 1), the 3,072 layer-0 MLP neurons, and one constant for all biases.
- **Contribution c_w**: the part of the pre-activation that comes from writer w. We freeze the LayerNorm scale per token. Then the pre-activation is exactly the sum of the c_w plus a constant. The code checks this sum: the largest error is 8.1e-6.
- **Hit**: one of the 2,000 tokens with the largest positive pre-activation. Fit hits come from the fit data. Test hits come from held-out test data.
- **Hit vector**: the list of all 3,099 contributions on one hit.
- **Mode**: a cluster of fit hits with similar hit vectors. The clustering uses weighted Jaccard distance (a similarity of two non-negative vectors, with positive and negative parts split) and a density-peak forest (each cluster grows from one dense point). We keep each cluster with at least 10% of hits (200 or more). Each test hit takes the mode of its nearest fit hit.
- **Positive mass**: the sum of the positive contributions on one hit.
- **Unexplained share**: for a set of writers on one hit, 1 minus (sum of their contributions / positive mass). Lower is better.
- **Zero baseline**: contributions c_w as above, measured against zero.
- **Mean baseline**: d_w = c_w minus the mean of c_w over all fit tokens. The sum of d_w is the pre-activation minus its fit mean.

The data is WikiText-103 train text, 1M tokens in windows of 128 tokens. The windows are split 80/20 by document into fit and test data.

## Question and prediction

Hypothesis: each activation is explained by fewer writers when the writer set is chosen per mode than when one set is chosen for the whole neuron.

Pass criteria, fixed before the run (codes in brackets refer to entries in `docs/thesis/ledger.md`, the project's experiment log):

- **Compactness against the whole neuron** (ledger C12). At set size k = 30, the mode set's unexplained share must be at most 0.75 times the whole-neuron set's share. This asks for a clear gain, not a small one.
- **Better than a random split.** The mode set must also beat the 5th percentile of random groups of the same size. This shows that the mode grouping, not group size, gives the gain.
- **Count rule.** The claim passes if at least 5 of 7 neurons pass both.

After the zero-baseline run failed, a second run repeated the test on the mean baseline (ledger C13). It added one criterion:

- **Per-hit sparsity.** On a test hit, the writers that cover 90% of its positive mass, median over hits, must be at most 100 on at least 5 of 7 neurons. If inputs are dense, no small set can explain a mode.

## Method

1. Take the 7 neurons from the parent experiment: 2882, 824, 79, 2730, 1823, 278, 675. The parent ranked layer-1 neurons by estimated ablation damage and screened the first 70. These 7 passed its precondition of a measurable ablation effect.
2. Compute the hit vectors on fit and test hits.
3. Cluster the fit hits into modes and assign each test hit to a mode.
4. Build three writer sets of size k for each mode, from fit hits only:
   - Mode set: the k writers with the largest mean positive contribution over the mode's fit hits.
   - Global set: the same rule over all fit hits. This is the "whole neuron" answer.
   - Shuffled set: the same rule over a random group of fit hits with the mode's size. This control removes the explanation that a smaller group alone gives a tighter set.
5. Score each set on the mode's test hits with the unexplained share. Take the median per hit, pooled over the neuron's modes. Sets come from fit hits and scores come from test hits, so the test is not circular.
6. Count, on each test hit, how many writers cover 90% of its positive mass.
7. Repeat steps 3 to 6 with mean-baseline contributions d_w.

Exact settings:

- Set sizes k = 10, 30 and 100. The pass test uses k = 30.
- Shuffled control: 20 seeds.
- Clustering: 5 neighbours, peak share 0.8, minimum mode share 10% of 2,000 hits.
- Fit and test split: random document order, seed 0. 6,206 fit windows, 1,606 test windows.
- Mean-baseline check: the sum of d_w matches the hooked pre-activation minus its fit mean, within 1e-3. The measured bound is 8.2e-6.

## Results

### Mode sets are not more compact than the whole-neuron set

No neuron passed with either baseline. The mode set beat the global set by at most 7% (zero baseline) or 15% (mean baseline).

![Two dot plots for 7 neurons](images/mode-compactness_ratio_and_cover.png)

*Panel A: every point sits right of the 0.75 pass bar, between 0.85 and 1.01 (1 means no gain). Panel B: every point sits far right of the 100-writer pass bar. Blue is the zero baseline, orange the mean baseline.*

Panel A shows the ratio of mode-set to global-set unexplained share at k = 30. A ratio of 1 means the mode set gives no gain. The ratios per neuron (derived from the notebook medians) are:

| Neuron | Ratio, zero baseline | Ratio, mean baseline | Beats shuffled 5th percentile (zero / mean) |
|---|---|---|---|
| 2882 | 0.973 | 0.988 | yes / yes |
| 824 | 0.943 | 0.866 | yes / yes |
| 79 | 0.932 | 0.852 | yes / yes |
| 2730 | 0.993 | 0.996 | yes / yes |
| 1823 | 0.995 | 0.986 | yes / yes |
| 278 | 1.006 | 0.944 | no / yes |
| 675 | 0.985 | 0.969 | yes / yes |

The ledger states the ranges as 0.93 to 1.01 (zero) and 0.85 to 1.00 (mean). On neuron 278 with the zero baseline, the mode set is slightly worse than the global set. Modes beat random groups on 6 of 7 neurons (zero) and 7 of 7 (mean). The margins are small: for neuron 2730 (mean), the mode set has 0.5202 unexplained against 0.5208 at the shuffled 5th percentile.

### One activation needs hundreds of writers

Panel B shows the median count of writers that cover 90% of one test hit's positive mass. With the zero baseline, the count is 483 to 818 of 3,099 writers. With the mean baseline, it is 380 to 600. All 7 neurons fail the bar of 100.

| Neuron | Median writers, zero baseline | Median writers, mean baseline |
|---|---|---|
| 2882 | 483 | 380 |
| 824 | 682 | 500 |
| 79 | 673 | 505 |
| 2730 | 639 | 439 |
| 1823 | 720 | 490 |
| 278 | 732 | 528 |
| 675 | 818 | 600 |

The mean baseline lowers the count by 103 to 230 writers per neuron (derived), but it stays far above 100.

## Worked example

Neuron 824 holds the single largest mode gain with the zero baseline (its mode 3, of 22 modes over 7 neurons, derived). It has 4 modes. The table gives each mode's unexplained share at k = 30.

| Mode | Fit hits | Test hits | Mode set | Global set | Shuffled 5th percentile |
|---|---|---|---|---|---|
| 0 | 622 | 971 | 0.5839 | 0.6183 | 0.6163 |
| 1 | 260 | 147 | 0.6769 | 0.7008 | 0.6985 |
| 2 | 208 | 145 | 0.5471 | 0.5826 | 0.5826 |
| 3 | 207 | 228 | 0.6956 | 0.8573 | 0.8518 |

Mode 3 gains the most: 0.6956 against 0.8573, a ratio of 0.81 (derived). This is still above the 0.75 bar. The other modes gain 3% to 6%. Pooled over all test hits, the ratio is 0.943. The gain is not typical of all neurons. The worst of the 22 modes is mode 0 of neuron 278, where the mode set is worse: 0.7704 against 0.7640 for the global set.

The mean-baseline modes of 824 still read as different contexts. The notebook prints the first 5 test hits of each mode, with no selection (the hit token is in brackets):

- Mode 0, all 5 hits: a `=` in a section heading, for example `= = Reception and legacy[[ =]]`.
- Mode 1, all 5 hits: the first word or subword of a name or title, 2 of them directly after an article title, for example `= Josce de Dinan = \n[[ Jos]]`.
- Mode 2, 4 of 5 hits: a quote mark in a quoted list, for example `" Heaven , " " Earth , " and[[ "]]`. By our reading, 1 of the 4 opens a quote and 3 close one. The fifth hit is the word ` wrongly` inside a quote. The ledger calls this mode "opening quotes".

So the clusters separate contexts, but the separation does not make the input explanation smaller.

## What this means

Modes do not give a more compact input explanation than the whole neuron, with either baseline. The likely cause is density, which this run measures but does not test against other causes. In InceptionV1 (an image classification network), upstream ReLU units are often exactly zero, so most contributions vanish. In GPT-2, GELU neurons and attention heads are never exactly zero. So each writer adds a constant offset on every token. Subtraction of the mean removes part of that offset, but inputs stay dense.

The positive-mass metric ignores cancellation between positive and negative writers. A few writers can still carry the net value while the rest cancel. [Exp-net-fidelity](Exp-net-fidelity) tests that with a cancellation-aware metric. A readability test of modes with a language model judge is still open (docs/thesis/gpt2_writer_runs.md).

## Limits

- Only 7 neurons, all in layer 1 of one model. The parent stopped its screen after 70 neurons at a 30-minute cap.
- The writer set rule ranks by mean positive contribution. Other set rules can give other results.
- The unexplained share uses positive mass only, so it ignores cancellation.
- The mean-baseline run builds new modes. Mode counts change: for example neuron 824 has 4 modes with the zero baseline and 3 with the mean baseline. So the two runs do not compare the same groups.
- The context reading of neuron 824 is by eye, on 5 hits per mode, with no metric.
- No bootstrap confidence intervals. The shuffled control is the only spread estimate.

## Run details

- Ledger ids: C12 (zero baseline) and C13 (mean baseline), in docs/thesis/ledger.md. No run doc exists in docs/thesis/runs/.
- Run date: 2026-11-15 (ledger). Ledger status: refuted, for both C12 and C13.
- Hardware: Mac with MPS, Apple's GPU backend for PyTorch (the notebook prints `mps`). Chip and memory: not recorded.
- Wall time: each notebook prints elapsed minutes since its start, near its end: 2.8 min (C12) and 2.9 min (C13). Total wall time is not recorded.
- Notebooks: docs/implementation/mode_ablation/compactness_c12.ipynb and docs/implementation/mode_ablation/mean_baseline_c13.ipynb. Copies in experiments/mode_ablation/.
- Cell sources and logs: playground/mode_ablation/cells_c12.py, cells_c13.py, run_c12.log, run_c13.log.
- Figure script: playground/mode-compactness/plot_wiki.py.
