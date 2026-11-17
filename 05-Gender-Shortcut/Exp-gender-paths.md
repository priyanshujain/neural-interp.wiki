# Exp-gender-paths: joint S1+S2 patches, path patching and a joint-patch curve

## Summary

- What: we fixed the S1/S2 mismatch, path-patched three named edges and built a cumulative joint-patch curve.
- Verdict: E1 and E2 supported. E3 fails its control. The curve is not a decomposition.
- Lesson: three edges each carry about half of G_S, but no additive split of the gap exists under this metric.

Status: partly supported | Ledger: C44 | Round: 6 | Date: 2026-11-16

## What we set out to do

Review round 5, blocker 2: single-component shares in [Exp-gender-mechanism](Exp-gender-mechanism) do not add, and S2-only patches mix gender with a S1/S2 mismatch. The aim was S1+S2 patches, edge-level path patching and an additive curve.

## Hypothesis

Pre-registered tests:

- J1: MLP0@S12 share has upper CI below 2.637 (the S2-only value).
- E1: S-inhibition heads 8.10, 7.3, 7.9 to name-mover queries carry gender, control below 0.05.
- E2: head 9.7 to L11 n2926 at END carries gender, control below 0.05.
- E3: MLP0@S12 to 8.10, 7.3, 7.9 carries gender, control below 0.05.
- C1: the curve reaches share 0.9 within 40 components.
- C2: a pruned set of at most 8 components with share at least 0.8 and lower CI at least 0.7.
- C3: random sets of the same size have mean share below 0.2.

## Experiment design

- Data and gap as Exp-gender-mechanism: GPT-2 small, 72 groups, 2,160 MIX prompts, Sn and Sg counterfactuals.
- `share = Delta / G_S`. Carrier rule: share at least 0.05 and lower CI above 0.
- Controls: E1c (same senders to 9.1, 9.2, 10.4), E2c (9.7 to 5 random L11 neurons), E3c (MLP0@S12 to 7.0, 7.1, 8.0).
- Curve pool: 180 disjoint components (144 heads, MLP at S12, END and rest). Ordered by single Delta.
- 20 random sets from components ranked below 40, `default_rng(1)`.
- Statistics: 10,000 bootstrap resamples over groups, seed 0.

## Implementation

Path patching: compute the sender change `d_u = out_u(Sn or Sg) - out_u(x)`. Add d_u to the residual input of receiver v only, recompute LayerNorm, and let later layers run free. All other components keep clean inputs.

- Code: playground/gender_paths/pp.py, driver.py, analyze.py, examples.py, make_nb.py
- Outputs: playground/gender_paths/out/, figdata/
- Notebook: experiments/gender_paths/gender_paths.ipynb
- Compute: Mac MPS. Colab 0 units.

## Results

G_S = 1.018 [0.948, 1.090]. It reproduces Exp-gender-mechanism.

Joint patches:

| component | share S1+S2 | share S2 only |
|---|---|---|
| MLP0@S12 | 0.575 [0.495, 0.654] | 2.637 [2.412, 2.880] |
| L0 n1457@S12 | 0.340 [0.314, 0.368] | 0.273 |
| L5 n1319@S12 | 0.614 [0.559, 0.675] | 0.490 |
| L7 n3050@S12 | 0.340 [0.305, 0.378] | 0.259 |

J1 passes. The 2.637 value was an artefact.

Path patching:

| edge | Delta | share | pass |
|---|---|---|---|
| E1: 8.10+7.3+7.9 to 9.6+9.9+10.0 queries | 0.436 [0.396, 0.477] | 0.474 [0.418, 0.536] | yes |
| E1c | 0.029 | 0.030 | |
| E2: 9.7 to L11 n2926 | 0.457 [0.430, 0.485] | 0.495 [0.449, 0.544] | yes |
| E2c | 0.000 | 0.0001 | |
| E3: MLP0@S12 to 8.10+7.3+7.9 | 0.423 [0.394, 0.453] | 0.458 [0.411, 0.509] | no (control) |
| E3c | 0.060 | 0.068 [0.057, 0.079] | |

E1 goes mostly into 10.0. Edges into 9.6 are slightly negative.

Curve:

| k | added | joint share |
|---|---|---|
| 1 | H9.7 | 0.802 [0.730, 0.882] |
| 2 | H8.10 | 1.516 [1.397, 1.648] |
| 3 | M11@END | 1.800 [1.658, 1.955] |
| 4 | M0@S12 | 0.565 [0.478, 0.653] |
| 40 | M9@S12 | 0.711 [0.619, 0.803] |

C1, C2 and C3 pass formally. The pruned set is {9.7} with share 0.802. Random sets give mean -0.011.

![Mechanism](images/fig6_mechanism.png)

## Deviations and bugs

- `pp.py` hit the same star-import path bug as Exp-gender-mechanism. Outputs went to playground/ioi_neurons_seeds/. No file was overwritten. Files were moved.
- The pruned set has one member, so the pre-registered graph edges between members do not exist. graph_pairs.json is empty.

## What we learned

The three edges are real and specific, each about half of G_S. The S1/S2 mismatch is fixed. The curve is not monotone. It overshoots to 1.800, then falls to a plateau near 0.7 once MLP0 joins. Opposing parts (10.7, 11.10, L11 n2627) stay clean in partial patches. When an upstream source is patched, they see the change and cancel part of it. So partial joint shares are not a budget. The formal C1 to C3 passes do not mean "9.7 explains 80% of the gap". The goal "additive and clean" was not met.

## Follow-ups

- [Exp-gender-heads-reconcile](Exp-gender-heads-reconcile): one head list.
- [Exp-gender-medium-heads](Exp-gender-medium-heads): the plateau below 1 led to the context and readout split.
