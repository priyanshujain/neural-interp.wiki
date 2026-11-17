# Exp-attn-2l-heads

## Goal

attn-only-2l is a two-layer attention-only transformer with a known induction circuit. We check that modes recover this known structure. If the method finds a previous-token head and readable induction modes, it passes a sanity check before larger models.

## Hypothesis

- L0H7 is a previous-token head driven by position alone.
- Modes of the induction heads predict downstream use. A mode is a unit whose effect we can measure on its own.

Neither part had a threshold before the run. The L0H7 threshold was set after the result.

## Setup

- Model: attn-only-2l.
- Units: attention scores of L0H7, L1H10 and L1H4, as bilinear units.
- L0H7 metric: share of the score margin from position·position terms in the exact bilinear split. Control: none needed, the split is exact.
- Induction-mode metric: loss increase when one mode is ablated, and reader share per mode. Control: none. No random hit set of the same size was ablated.
- Clustering: HDBSCAN, not the density-peak forest.

## Implementation

The score is bilinear in query and key. It splits exactly in the singular basis of `W_Q^T W_K`, and into token and position parts (method.md, step 9). Each hit is a query-key score, described by its terms. Modes come from HDBSCAN on these descriptions.

- Docs: docs/thesis/attention.md, docs/thesis/method.md.
- Code and notebook paths: not recorded for this run.
- Compute: not recorded.

## Results

L0H7:

| Measure | Value |
|---|---|
| Share of margin from position·position | 99% |
| Query positions where position alone makes i-1 the top key | 126 of 126 |
| Singular directions that carry 96% of the margin | about 8 |

Induction heads:

| Head | Mode | Observation |
|---|---|---|
| L1H10 | after a period | copies the wrong token 88 to 94% of the time (with the comma mode) |
| L1H10 | after a comma | as above |
| L1H10 | period mode | reader share 0.05 |
| L1H4 | inside `@-@` | copies '@' correctly every time |
| L1H4 | `@-@` mode ablation | loss rises by a median 5.6 |

Sparse hits outside every mode are real name induction, used a little.

The L0H7 result is clean. The induction-mode result is unverified: it has no control, and the end-to-end trace (L0H7 mode, then L1 key mode, then output) was not done.

## What we learned

- An exact split gives a clean, checkable result for a simple head. It needs no sampling control.
- Mode ablation without a size-matched random control says little. A loss rise of 5.6 might come from any hit set of that size.
- It is open whether "after a period, copy the wrong token" is a meaning or a failure the model compensates for.
- Sparse hits carry real use. This fed [Exp-sparse-hits-density](Exp-sparse-hits-density).
- Later head-mode work used a shuffled-mode control, as in [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation).
