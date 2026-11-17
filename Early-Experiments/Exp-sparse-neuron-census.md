# Exp-sparse-neuron-census

## Summary

- What: measure net-fidelity k for all 3,072 GPT-2 layer-1 neurons.
- Verdict: the sparse kind is rare, 5.2% at median k of at most 50. The threshold of 25% failed.
- Lesson: a few-writer trace covers about 5% of layer 1, and low k goes with high damage.

Status: refuted (the "sparse kind is common" threshold failed). Ledger: C15. Round: pre-program (GPT-2 writer runs). Date: 2026-11-15.

## What we set out to do

[Exp-net-fidelity](Exp-net-fidelity) found sparse and dense neurons among 7 hand-picked ones. We wanted the share of each kind over a whole layer. This was a question, not a claim, with one threshold for "common".

## Hypothesis

Question: what share of layer-1 neurons have a net pre-activation carried by few writers? Threshold for "the sparse kind is common": at least 25% of neurons with median k at most 50.

## Experiment design

- Model: GPT-2 small, all 3,072 layer-1 neurons.
- Hits: per neuron, the top 200 positive pre-activations on the fit set.
- Hit vector: mean-baseline `d_w` over 3,099 writers, as C13.
- Metric: C14 metric 1 (net-fidelity k at 10%) per hit, median per neuron.
- Report: distribution of median k, share at k at most 10, 50 and 100, Spearman of median k against estimated damage, top writer type of sparse neurons.

## Implementation

Same writer split and net-fidelity k as [Exp-net-fidelity](Exp-net-fidelity). Damage is the first-order estimate from [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation): mean of `|(mean_act - act) * dL/dact|`.

- Notebook: docs/implementation/mode_ablation/census_c15.ipynb. Copy in experiments/mode_ablation/.
- Compute: Mac (MPS), per the mode_ablation spec.

## Results

| Measure | Value |
|---|---|
| Neurons measured | 3,039 |
| Share with median k at most 50 | 5.2% (157 neurons); threshold 25%: fail |
| Median k p10 / p50 / p90 | 84 / 236 / 492 |
| Spearman of median k against estimated damage | -0.34 |
| Dominant writer of sparse neurons | L1 head: 85, L0 MLP neuron: 55, L0 head: 17 |

## Deviations and bugs

3,039 of 3,072 neurons were measured. The sources do not give the reason for the 33 missing neurons.

## What we learned

- A few-writer trace covers about 5% of layer 1.
- Most sparse layer-1 neurons are dominated by one attention head of the same layer.
- The damage correlation may come from scale. A larger pre-activation widens the 10% tolerance and lowers k. This needed a test before any reading.

## Follow-ups

- Scale control: [Exp-sparse-input-importance](Exp-sparse-input-importance).
