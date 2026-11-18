# Does our method recover the known heads of a two-layer attention-only model?

We tested our method on a small model whose mechanism is already known. The model is attn-only-2l, a two-layer transformer with attention layers and no MLP layers. For head 7 of layer 0 (L0H7), an exact split of the attention score puts 99% of the score margin on position terms. So L0H7 is a previous-token head driven by position alone, the expected behaviour. For two layer 1 heads, the run found readable groups of hits with different downstream use. It had no control, so that part is unverified. The checkpoint is inferred, not recorded.

## Background

Olsson et al. (2022) describe two head types in small attention-only models. A previous-token head attends from each position to the position just before it. An induction head looks for an earlier copy of the current token and predicts the token that followed that copy. This circuit is known. So a small attention-only model is a sanity check. A method that cannot recover it should not be trusted on larger models.

The run uses these terms.

- **Head name.** LxHy is head y in layer x. L0H7 is head 7 of layer 0.
- **Attention score.** The score of a query position for a key position is `q^T W_Q^T W_K k`. Here q and k are the residual inputs at the two positions. `W_Q` and `W_K` are the query and key weights of the head. The score is bilinear: it is linear in q and linear in k. The singular basis comes from the singular value decomposition (SVD) of `W_Q^T W_K`.
- **Exact bilinear split.** We write `W_Q^T W_K` in its singular basis. Each singular direction then gives one exact term of the score. We also split q and k into a token embedding part and a position embedding part. A "position x position" term uses the position part of both query and key. The terms sum exactly to the score, so the split has no sampling error.
- **Score margin.** The sources use "share of the score margin" but do not record its exact definition.
- **Hit.** One query-key score of a head, described by its split terms.
- **Mode.** A group of hits that the clustering puts together. The project hopes that each mode has one readable meaning and an effect we can measure on its own.
- **Clustering.** This run used HDBSCAN, a density-based clustering method. Hits in no cluster are "sparse hits". Later project runs use a different clustering method (a density-peak forest). This run was not repeated with it.
- **Mode ablation.** We remove one mode and measure the rise in loss. The sources do not record the exact ablation method or the loss data.
- **Reader share.** The sources report a "reader share" per mode but do not record its exact definition.

## Question and prediction

The run tested two claims. Neither had a pass threshold before the run.

- **L0H7 is a previous-token head driven by position alone** (ledger C2, the project's list of claims with status). Metric: the share of the score margin from position x position terms. If position alone explains the score, token content plays no part.
- **Modes of the induction heads predict downstream use** (ledger C3). Metrics: the loss rise when one mode is ablated, and the reader share per mode. If modes differ in use, a mode is a better unit for circuit work than the whole head.

The ledger records that the L0H7 threshold was set after the result.

## Method

1. Take the attention scores of L0H7, L1H10 and L1H4 as bilinear units.
2. Split each score exactly in the singular basis of `W_Q^T W_K`, and into token and position parts.
3. For L0H7, add up the position x position share of the margin. Count the query positions where position alone makes the previous position (i-1) the top key.
4. For L1H10 and L1H4, cluster the hits with HDBSCAN. Read each mode from the current token and from the token the head copies.
5. Ablate single modes and measure the loss rise. Record the reader share per mode.

Controls: the L0H7 split is exact, so it needs no sampling control. The mode ablations had no control. The run did not ablate a random hit set of the same size. So a loss rise could come from any hit set of that size.

Exact settings: not recorded. The sources give no checkpoint name, dataset, sample size, seed or HDBSCAN parameters.

## Results

### L0H7 is a position-only previous-token head

Position x position terms carry 99% of the L0H7 score margin.

![Share of the L0H7 score margin by term type](images/attn_2l_heads_l0h7_margin.png)

The bar shows that almost all of the margin comes from position x position terms. The 1% remainder is derived (100% minus 99%).

| Measure | Value |
|---|---|
| Share of margin from position x position terms | 99% |
| Query positions where position alone makes i-1 the top key | 126 of 126 |
| Singular directions that carry 96% of the margin | about 8 |

Position embeddings alone pick the previous position at every query position tested. About 8 singular directions carry 96% of the margin. The sources do not record what the 126 query positions are.

### Induction head modes differ in use, but the result is unverified

The layer 1 heads have readable modes, and the modes differ in downstream use. No control backs this result.

| Head | Mode | What the run reports |
|---|---|---|
| L1H10 | after a period and after a comma | together, copies the wrong token 88 to 94% of the time |
| L1H10 | after a period | reader share 0.05 |
| L1H4 | inside `@-@` | copies '@' correctly every time |
| L1H4 | inside `@-@` | ablation raises loss by a median 5.6 (unit not recorded) |

Ablating the L1H4 `@-@` mode raises loss, but the unit and the comparison scale are not recorded. The L1H10 period mode has a reader share of 0.05, which the sources call barely used. The "88 to 94%" range covers the two L1H10 modes together. The sources do not define "wrong token" or split the range per mode.

### Sparse hits carry real use

The sparse hits of the induction heads are real name induction (the head copies a name that appeared earlier). The model uses them a little, not zero. So sparse hits are not noise. The sources give no number for this. The ledger marks the claim that sparse hits can be dropped as refuted (C4). The thesis open-problems note says 50 to 95% of hits were HDBSCAN noise, as a general figure, not per head here.

## Worked example

Not possible from the sources. No per-hit, per-prompt or per-mode data from this run exists in the repo.

## What this means

The exact split gives a clean, checkable result for a simple head. It needs no sampling control. Mode ablation without a size-matched random control says little. The sparse-hit finding led to [Exp-sparse-hits-density](Exp-sparse-hits-density). Later head-mode work added a shuffled-mode control, as in [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation). A later trace of the induction circuit is in [Exp-induction-trace](Exp-induction-trace).

## Limits

- The L0H7 threshold was set after the result.
- The mode ablations had no size-matched random control.
- The end-to-end trace (L0H7 mode, then L1 key mode, then output) was not done.
- It is open whether "after a period, copy the wrong token" is a meaning or a failure that the model compensates for.
- The checkpoint is not recorded. The project used two different models under the name attn-only-2l: `NeelNanda/Attn_Only_2L512W_C4_Code` (8 heads per layer) and `callummcdougall/attn_only_2L_half` (12 heads per layer). A head L1H10 exists only in a model with at least 11 heads, so the 12-head model is likely (inferred from head count, not confirmed). The head results of the two models cannot be pooled.
- The run used HDBSCAN and was not repeated with the density-peak forest.

## Run details

- Run date: not recorded.
- Hardware: not recorded.
- Wall time: not recorded.
- Ledger ids: C2, C3 (and C4 for sparse hits) in `docs/thesis/ledger.md`.
- Code and notebook: not recorded. No run doc exists in `docs/thesis/runs/`.
- Sources: `docs/thesis/attention.md`, `docs/thesis/method.md` (step 9), `docs/thesis/open_problems.md`, `docs/thesis/runs/review_round1.md` (two checkpoints).
- Figure script: `playground/attn_2l_heads/plot_margin.py`.
