# Exp-rotation-tail: does a high activation stay high after a rotation

## Experiment details

| field | value |
|---|---|
| plan item | P2 |
| ledger id | C48 |
| run date | 2026-11-18 |
| hardware | Mac, Apple M3 Pro (Mac15,6), 36 GB memory, MPS |
| wall time | 9 min |
| source | docs/thesis/runs/rotation_tail.md |

## Goal

[Exp-rotation-basis](Exp-rotation-basis) showed that a rotation of the MLP hidden basis scatters a neuron's top tokens. Here we ask a softer question. When a neuron fires in its top tail, do many units of a rotated basis also sit in their own top tail? If the trained basis is special, a hit token should have far more tail units in the trained basis than in a rotated one.

## Hypothesis

Pre-registered pass rule, quoted from ledger C48:

> the trained basis has an excess tail rate at least 3 times that of the full rotation, in at least 5 of 6 cells.

Definitions fixed before the run:

- Excess tail rate (ETR): the mean count of units in the tail on hits, divided by the mean count on random tokens.
- A hit is a (token, neuron) pair with the original neuron above its p97. So the mean on hits weights each test token by its number of original hits. The trained count includes the hit neuron itself.
- A cell is one layer (1, 5, 9) and one part (A or B). Part B uses the full rotation, not the fixed-outlier one.
- The rule uses the positive tail (p97). The negative tail (below p3) is a secondary result with the same rule.
- Haar and partial rotations use 3 seeds. The rule uses the seed mean.

Deviation note: the definitions say 102,400 fit and 51,200 test tokens. With position 0 dropped, the run used 101,600 and 50,800. The review found this consistent.

## Setup

- Model: GPT-2 small, layers 1, 5 and 9.
- Data: WikiText-103, 128-token windows, 80/20 split by document with seed 0 (the lowact_rerun split). Per-unit p97 and p3 come from fit tokens. All counts use test tokens.
- Part A: rotate the MLP pre-activation `h` (3,072 units) with a Haar rotation `R`. New units are `R h`.
- Part B: rotate the residual stream at the MLP input (768 dimensions) under the exact symmetry of `rotation_basis`. A second variant holds the top 32 outlier dimensions fixed.
- Partial rotations: `expm(theta A)` with theta 0.1, 0.3, 1 and pi.
- Controls: random tokens (all test tokens), and tokens with no original hit.
- Second metric: participation ratio of the excess above p97 over units, per hit token.

## Implementation

The Part B symmetry holds in float64. The largest logit error is 3.8e-12 and the largest residual error is 3.2e-12.

Code: playground/rotation_tail/run.py, playground/rotation_tail/summarise.py. Arrays: playground/rotation_tail/layer1.npz, layer5.npz, layer9.npz (per-token tail counts and participation ratios for every basis, seed and sign; `c_orig_pos` and `c_orig_neg` are the hit weights). Summaries: layerN.json and summary.json in the same folder.

## Results

Verdict: fail, 0 of 6 cells on both signs.

Positive tail (above p97), the pre-registered sign:

| cell | trained ETR | full rotation ETR | ratio | pass |
|---|---|---|---|---|
| A, layer 1 | 1.355 | 1.311 | 1.03 | no |
| A, layer 5 | 1.151 | 1.098 | 1.05 | no |
| A, layer 9 | 1.219 | 1.185 | 1.03 | no |
| B, layer 1 | 1.444 | 1.369 | 1.05 | no |
| B, layer 5 | 1.064 | 1.058 | 1.01 | no |
| B, layer 9 | 1.089 | 1.089 | 1.00 | no |

Negative tail (below p3), secondary:

| cell | trained ETR | full rotation ETR | ratio | pass |
|---|---|---|---|---|
| A, layer 1 | 1.508 | 1.384 | 1.09 | no |
| A, layer 5 | 1.168 | 1.109 | 1.05 | no |
| A, layer 9 | 1.408 | 1.272 | 1.11 | no |
| B, layer 1 | 1.564 | 1.500 | 1.04 | no |
| B, layer 5 | 1.126 | 1.125 | 1.00 | no |
| B, layer 9 | 1.142 | 1.158 | 0.99 | no |

Partial rotations, Part A, positive tail (theta 0, 0.1, 0.3, 1, pi):

| layer | ETR |
|---|---|
| 1 | 1.355, 1.351, 1.332, 1.299, 1.310 |
| 5 | 1.151, 1.149, 1.144, 1.123, 1.097 |
| 9 | 1.219, 1.218, 1.215, 1.202, 1.185 |

The curve falls a little and is flat from theta 1. In Part B, the rotation with the 32 outlier dimensions held fixed keeps the trained ETR (1.444, 1.061, 1.091).

Participation ratio, Part A, positive tail: trained 40, 50 and 55 units, full rotation 68, 57 and 61 units. The trained basis concentrates the tail mass a little more, but over tens of units.

The no-hit control has almost no data: 20, 0 and 0 tokens in layers 1, 5 and 9.

Review findings (docs/thesis/runs/review_day_one.md):

- All ETR values were recomputed from the npz files and match.
- The metric decides the result. In the trained basis the hit weight per token equals the tail count itself. So trained ETR equals E[c^2] / E[c]^2 = 1 + CV^2 of the per-token tail count. A ratio of 3 needs CV^2 of at least 2, a token-level property. The rotated count does not track the hit neuron. So the test cannot detect a neuron-level privilege.
- The no-hit control was not usable as designed. The only working control is random tokens.
- The definitions note came before the run (09:30 note, 09:31 code, 09:34 first output).

## What we learned

A hit token has 5% to 45% more tail units than a random token, in any basis. A rotation removes only a few percent of this excess. The excess is mostly a token-level effect: some tokens are unusual in many units at once. As defined, ETR cannot separate a neuron-level privilege from this effect, and no basis could reach 3. The hypothesis is refuted as pre-registered. We do not rerun with a changed threshold. A metric that separates neuron-level from token-level tail effects is parked in plan.md. The basis question continues in [Exp-topk-basis](Exp-topk-basis) and [Exp-privileged-basis](Exp-privileged-basis).
