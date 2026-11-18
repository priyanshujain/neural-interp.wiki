# Does a high neuron activation stay special after a rotation of the basis?

We asked whether GPT-2's trained neuron basis puts more extreme activations on a token than a randomly rotated basis does. On 50,800 test tokens in layers 1, 5 and 9, we counted how many units sit in their own top 3% when some trained neuron does. The trained basis gives 1.00 to 1.05 times the rotated value (derived range over 6 cells), against a pass need of 3 times. The test passed in 0 of 6 cells. The metric itself is the reason: it measures how unusual a whole token is, and that is nearly the same in any basis.

## Background

GPT-2 small has 12 layers. Each layer has a multilayer perceptron (MLP) with 3,072 hidden neurons. The residual stream is the 768-dimension vector that each layer reads from and adds to. The MLP pre-activation is the 3,072-value vector before the GELU nonlinearity.

A basis is the set of directions we call "units". The trained basis is the neurons or residual dimensions as the model stores them. A rotation multiplies the vector by an orthogonal matrix, so each new unit is a mix of all old units. A Haar rotation is a uniformly random orthogonal matrix.

An earlier run ([Exp-rotation-basis](Exp-rotation-basis), ledger C22; the ledger is our log of pre-registered claims and results) found that the top tokens of a neuron do not follow any single new unit after a rotation of the MLP hidden basis. The median recall was 15%. A second run ([Exp-privileged-basis](Exp-privileged-basis), ledger C31) found that a few residual "outlier dimensions" carry most of the trained-basis advantage for per-dimension cuts. Outlier dimensions are the residual dimensions with the largest mean absolute value. This run asks a softer question than C22 about the high tail.

Terms used below:

- Fit tokens and test tokens: we split the data by document. Fit tokens (80%) set thresholds. Test tokens (20%) get all counts.
- p97 and p3: for each unit, the 97th and 3rd percentile of its value on fit tokens.
- Tail count of a token: the number of units above their own p97 (positive tail) or below their own p3 (negative tail).
- Hit: a pair (token, trained MLP neuron) where the neuron is above its p97. A token with 97 such neurons gives 97 hits. In the trained basis the count includes the hit neuron itself.
- Excess tail rate (ETR): the mean tail count over hits, divided by the mean tail count over all test tokens. An ETR of 1 means hit tokens are ordinary.
- Participation ratio: for one token, (sum e)^2 / (sum e^2) over units, with e the amount above the unit's p97 (zero below it). It tells over how many units the tail mass spreads.

## Question and prediction

Hypothesis: if the trained basis is special, a hit token has many more tail units in the trained basis than in a rotated basis.

Pass rule (pre-registered in ledger C48, plan item P2, written before the run): the trained ETR is at least 3 times the full-rotation ETR in at least 5 of 6 cells. A cell is one layer (1, 5 or 9) and one part (A or B, below). Part B uses the full rotation here, not the outlier-fixed one. The rule uses the positive tail. The negative tail is a secondary result with the same rule. The rule uses the mean over 3 rotation seeds.

## Method

1. We ran GPT-2 small on WikiText-103 in 128-token windows. We split by document, 80% fit and 20% test, with seed 0. We dropped position 0.
2. For each unit in each basis, we took p97 and p3 from fit tokens. All counts use test tokens.
3. Part A rotates the MLP pre-activation (3,072 units) with a Haar rotation. Each new unit gets its own thresholds.
4. Part B rotates the residual stream at the MLP input (768 dimensions). This rotation is an exact symmetry: we fold the LayerNorm gains into the weights and rotate every weight that reads or writes the residual. The model output does not change. The rotation keeps the all-ones direction fixed, because LayerNorm subtracts the mean along it. Part B counts residual dimensions on the same MLP-neuron hits of that layer.
5. A second Part B rotation holds the top 32 outlier dimensions fixed. It tests whether the outlier dimensions of C31 carry any tail effect.
6. Partial rotations in Part A, exp(theta A) with A a random antisymmetric matrix, move from the trained basis (theta 0) toward a random one. They show whether the effect fades smoothly.
7. Controls. Random tokens (all test tokens) give the baseline, so a hit token is compared with an ordinary token. Tokens with no trained hit were a second planned control. They test whether rotated tails appear without any trained hit.
8. We checked the Part B symmetry in float64 before we counted.

Exact settings:

- Fit tokens: 101,600 (800 windows of 127 positions). Test tokens: 50,800 (400 windows).
- Rotation seeds 1, 2 and 3 for Haar and partial rotations. Theta 0.1, 0.3, 1 and pi.
- Thresholds p97 and p3, per unit, from fit tokens.
- Outlier dimensions: top 32 residual dimensions by mean absolute value on fit tokens.
- Deviation: the pre-registration says 102,400 fit and 51,200 test tokens. The run used 101,600 and 50,800, because position 0 was dropped (the pre-registration also says so). A review found this consistent.

## Results

### No cell passes, and the trained basis is only a few percent above a rotation

![Excess tail rate per cell, and per-token tail counts in two bases](images/rotation_tail_etr.png)

Panel (a): in all 6 cells, the blue (trained) and orange (rotated) bars are close. Both are far below the black pass marks, which sit at 3 times the rotated bar. Panel (b), MLP layer 1 only: a token with many trained neurons above p97 also has many rotated units above p97.

Positive tail (above p97), the pre-registered sign. ETR has no unit: it is a ratio of two mean counts.

| Cell | Trained ETR | Full rotation ETR | Trained / rotation | Pass |
|---|---|---|---|---|
| A (MLP), layer 1 | 1.355 | 1.311 | 1.03 | no |
| A (MLP), layer 5 | 1.151 | 1.098 | 1.05 | no |
| A (MLP), layer 9 | 1.219 | 1.185 | 1.03 | no |
| B (residual), layer 1 | 1.444 | 1.369 | 1.05 | no |
| B (residual), layer 5 | 1.064 | 1.058 | 1.01 | no |
| B (residual), layer 9 | 1.089 | 1.089 | 1.00 | no |

A hit token has 6% to 44% more tail units than an ordinary token in the trained basis (derived from the trained ETR range 1.064 to 1.444). The rotation lowers this by at most 0.075 ETR (derived, Part B layer 1).

Negative tail (below p3), secondary:

| Cell | Trained ETR | Full rotation ETR | Trained / rotation | Pass |
|---|---|---|---|---|
| A (MLP), layer 1 | 1.508 | 1.384 | 1.09 | no |
| A (MLP), layer 5 | 1.168 | 1.109 | 1.05 | no |
| A (MLP), layer 9 | 1.408 | 1.272 | 1.11 | no |
| B (residual), layer 1 | 1.564 | 1.500 | 1.04 | no |
| B (residual), layer 5 | 1.126 | 1.125 | 1.00 | no |
| B (residual), layer 9 | 1.142 | 1.158 | 0.99 | no |

The negative tail gives the same picture. The largest ratio is 1.11.

### The metric measures how unusual a token is, not which neuron fires

A review of the run found an identity. In the trained basis, the hit weight of a token equals its own tail count c. So the trained ETR equals E[c^2] / E[c]^2, which is 1 + CV^2. CV is the coefficient of variation (standard deviation over mean) of the per-token tail count. We recomputed this from the saved counts, and it matches the trained ETR in all three layers (derived). A ratio of 3 needs CV^2 of at least 2. That is a property of tokens, not of neurons.

Panel (b) shows why the rotation changes little. Per-token tail counts in the trained and the rotated Part A basis have a correlation of 0.90, 0.76 and 0.84 in layers 1, 5 and 9 (derived, against the 3-seed mean rotated count). Some tokens are unusual in many units at once, in any basis.

### Partial rotations lower the ETR a little

Part A, positive tail, ETR at each theta (3-seed mean):

| Layer | theta 0 (trained) | 0.1 | 0.3 | 1 | pi |
|---|---|---|---|---|---|
| 1 | 1.355 | 1.351 | 1.332 | 1.299 | 1.310 |
| 5 | 1.151 | 1.149 | 1.144 | 1.123 | 1.097 |
| 9 | 1.219 | 1.218 | 1.215 | 1.202 | 1.185 |

The ETR falls by 0.034 to 0.056 from theta 0 to the lowest value (derived). The curve has no sudden drop that would point to a special basis. At layer 1 it rises again from theta 1 to pi, so it is not monotonic.

### Outlier dimensions do not matter here

With the 32 outlier dimensions held fixed, the Part B ETR is 1.444, 1.061 and 1.091 for layers 1, 5 and 9. The trained values are 1.444, 1.064 and 1.089. The full rotation already removes almost nothing, so this check has little to explain.

### The tail mass spreads over tens of units in both bases

Mean participation ratio on hits, positive tail, Part A: the trained basis gives 40, 50 and 55 units for layers 1, 5 and 9. The full rotation gives 68, 57 and 61 units. The trained basis concentrates the tail mass a little more, but no basis puts it on one unit.

### The no-hit control has almost no data

Almost every test token has at least one of 3,072 neurons above p97. Only 20, 0 and 0 test tokens in layers 1, 5 and 9 had no positive hit. So random tokens are the only working control.

## Worked example

Layer 1, Part A, positive tail, rotation seed 1. We sort the 50,800 test tokens by trained tail count and take the tokens at the 10th, 50th and 90th percentile (no other selection).

| Token (test index) | Trained neurons above p97 | Rotated units above p97 |
|---|---|---|
| 10th percentile (46590) | 14 | 28 |
| 50th percentile (25343) | 97 | 99 |
| 90th percentile (13230) | 160 | 119 |

The median token has about as many tail units in both bases. The 10th-percentile token has more in the rotated basis, and the 90th-percentile token has fewer. So the rotation pulls extreme tokens toward the mean. Over all tokens the trained and rotated counts correlate at 0.90 (derived), so the order is mostly kept. These three tokens agree with that trend, and the layer 5 and 9 correlations are lower.

The ETR follows from these counts. The mean count over all tokens is 91.5 (trained) and 91.9 (rotated). Each token weighs as many hits as its trained count. The hit-weighted mean is 124.1 (trained) and 120.1 (rotated). So the trained ETR is 124.1 / 91.5 = 1.355, and the seed-1 rotated ETR is 120.1 / 91.9 = 1.307 (derived). The 3-seed mean is 1.311.

## What this means

A high activation in the trained basis comes with high activations in a rotated basis too. Hit tokens are unusual tokens, and they are unusual in every basis. As defined, the ETR cannot separate a neuron-level privilege from this token-level effect, and no basis could reach a ratio of 3. The hypothesis is refuted as pre-registered. We did not rerun with a changed threshold.

For the larger question (do neurons form a privileged basis?), this run adds no evidence either way at the neuron level. A per-unit metric is parked in the project plan (plan.md): for the hit neuron, the tail overlap of the best single rotated unit against a random-token baseline. That metric is close to C22. The basis question continues in [Exp-topk-basis](Exp-topk-basis) and [Exp-privileged-basis](Exp-privileged-basis).

## Limits

- The metric is token-level by construction, so the fail says nothing about single neurons.
- The no-hit control was empty, so only one of the two planned controls ran.
- Only three layers of one model, and one dataset.
- Seed spread is not reported, only the 3-seed mean.

## Run details

- Ledger id: C48 (plan item P2). Pre-registration and run: 2026-11-18.
- Hardware: Mac, on MPS (the Apple GPU backend of PyTorch). Chip and memory not recorded in the C48 sources.
- Wall time: 9 minutes.
- Review: a reviewer recomputed every ETR from the npz files and all matched. The definitions note came before the run code.
- Symmetry check (float64): largest logit error 3.8e-12, largest residual error 3.2e-12.
- Code: `playground/rotation_tail/run.py`, `playground/rotation_tail/summarise.py`, figure `playground/rotation_tail/plot_wiki.py`.
- Data: `playground/rotation_tail/layer1.npz`, `layer5.npz`, `layer9.npz` (per-token counts and participation ratios), `layerN.json`, `summary.json`.
- Notebook: none (a local script run).
- Run doc: `docs/thesis/runs/rotation_tail.md`. Review: `docs/thesis/runs/review_day_one.md`.
