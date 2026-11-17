# Exp-net-fidelity

## Summary

- What: test whether a few writers reproduce a hit's net mean-baseline pre-activation while the rest cancel.
- Verdict: refuted, 1 of 7 neurons pass. Neurons split into a sparse kind and a dense kind.
- Lesson: some neurons have one or two dominant writers. Most do not.

Status: refuted. Ledger: C14. Round: pre-program (GPT-2 writer runs). Date: 2026-11-15.

## What we set out to do

[Exp-mode-compactness](Exp-mode-compactness) found that positive mass needs hundreds of writers. That metric ignores cancellation. Perhaps a few writers carry the net value and the rest cancel out.

## Hypothesis

"On each hit, the top k writers by |d_w| reproduce the net mean-baseline pre-activation, although positive mass is spread over hundreds of writers."

## Experiment design

- Neurons: the 7 C11 neurons, test hits, mean-baseline `d_w` as C13.
- Metric 1: per hit, the smallest k such that the sum of the top k `d_w` by |d_w| is within 10% of the sum of all `d_w`, and stays within 10% for every larger k. Report median and p10 to p90.
- Control: the same metric on random non-hit test tokens.
- Metric 2: writers ranked by the mode's fit-mean |d_w| (a fixed set per mode), against the neuron's global fit-mean ranking. No threshold.
- Threshold: metric 1 median at most 50 on at least 5 of 7 neurons.

## Implementation

Sort a hit's writers by |d_w|. Add them in order and track the running sum. k is the first point after which the running sum stays within 10% of the full sum.

- Notebook: docs/implementation/mode_ablation/net_fidelity_c14.ipynb. Copy in experiments/mode_ablation/.
- Compute: Mac (MPS), per the mode_ablation spec.

## Results

| Neuron | Median k (metric 1) | Pass (at most 50) |
|---|---|---|
| 2882 | 685 | fail |
| 824 | 328 | fail |
| 79 | 291 | fail |
| 2730 | 62 | fail |
| 1823 | 34 | pass |
| 278 | 142 | fail |
| 675 | 170 | fail |

- 1 of 7 pass. The claim needs 5 of 7.
- Hits need fewer writers than random non-hit tokens on every neuron. The control sums are 2 to 10 times smaller, so this comparison is biased.
- Metric 2: the mode ranking needs fewer writers than the global ranking on 5 of 7 neurons. Both need far more than each hit's own ranking.

## Deviations and bugs

No deviations recorded. The non-hit control is biased by its smaller sums, as noted above.

## What we learned

- Neurons come in two kinds. 2730, 1823 and 278 have one or two dominant writers (L0 MLP 2184, L1 head 7). They are close to sparse.
- 2882, 824 and 79 are dense under every metric tried.
- The sparse kind fits a "few causes" story. The dense kind is a limit for any neuron-level input explanation, Goodfire's included.

## Follow-ups

- How common is the sparse kind: [Exp-sparse-neuron-census](Exp-sparse-neuron-census).
- Does the sparse kind matter more: [Exp-sparse-input-importance](Exp-sparse-input-importance).
