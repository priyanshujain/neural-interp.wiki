# Exp-attn-2l-heads

This page merges ledger C2 and C3. Both come from one study of attention heads in attn-only-2l.

## Summary

- What: decompose attention scores of a previous-token head and two induction heads, and cluster induction-head hits into modes.
- Verdict: C2 (L0H7 is position-only) is supported. C3 (modes predict downstream use) is unverified, with no control.
- Lesson: an exact bilinear split needs no sampling control. A mode ablation needs a random control of the same size.

Status: C2 supported (threshold set after the result). C3 unverified. Ledger: C2, C3. Round: pre-program. Date: not recorded in the sources.

## What we set out to do

attn-only-2l is a two-layer attention-only transformer with a known induction circuit. It is a check that modes recover known structure. If the method finds a previous-token head and readable induction modes, it is a sanity check before larger models.

## Hypothesis

- C2: L0H7 is a previous-token head driven by position alone.
- C3: modes of the induction heads predict downstream use. A mode is a unit whose effect can be measured on its own.

Neither had a threshold before the run. The C2 threshold was set after the result.

## Experiment design

- Model: attn-only-2l.
- Units: attention scores of L0H7, L1H10 and L1H4, as bilinear units.
- C2 metric: share of the score margin from position·position terms in the exact bilinear split. Control: none needed, the split is exact.
- C3 metric: loss increase when one mode is ablated, and reader share per mode. Control: none. No random hit set of the same size was ablated.
- Clustering: HDBSCAN. This was before the switch to the density-peak forest.

## Implementation

The score is bilinear in query and key. It splits exactly in the singular basis of `W_Q^T W_K`, and into token and position parts (method.md, step 9). Each hit is a query-key score, described by its terms. Modes come from HDBSCAN on these descriptions.

- Docs: docs/thesis/attention.md, docs/thesis/method.md.
- Code and notebook paths: not recorded in the sources for this run.
- Compute: not recorded.

## Results

C2, L0H7:

| Measure | Value |
|---|---|
| Share of margin from position·position | 99% |
| Query positions where position alone makes i-1 the top key | 126 of 126 |
| Singular directions that carry 96% of the margin | about 8 |

C3, induction heads:

| Head | Mode | Observation |
|---|---|---|
| L1H10 | after a period | copies the wrong token 88 to 94% of the time (with the comma mode) |
| L1H10 | after a comma | as above |
| L1H10 | period mode | reader share 0.05 |
| L1H4 | inside `@-@` | copies '@' correctly every time |
| L1H4 | `@-@` mode ablation | loss rises by a median 5.6 |

Sparse hits outside every mode are real name induction, used a little.

## Deviations and bugs

- The C2 threshold was fixed after the result.
- C3 used HDBSCAN and was not rerun with the forest.
- The end-to-end trace (L0H7 mode, then L1 key mode, then output) was not done.

## What we learned

- An exact split gives a clean, checkable result for a simple head.
- Mode ablation without a size-matched random control says little. Loss of 5.6 might come from any hit set of that size.
- It is open whether "after a period, copy the wrong token" is a meaning or a failure the model compensates for.
- Sparse hits carry real use, which fed [Exp-sparse-hits-density](Exp-sparse-hits-density).

## Follow-ups

- Decision for C3: rerun with a random control of the same size.
- Later head-mode work in GPT-2 (ledger C27) used a shuffled-mode control, as introduced in [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation).
