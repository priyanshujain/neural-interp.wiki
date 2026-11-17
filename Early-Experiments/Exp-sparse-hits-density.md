# Exp-sparse-hits-density

This page merges ledger C4 and C6. Both ask whether density in a cluster tells us what a hit means.

## Summary

- What: test whether sparse hits outside modes are noise, and whether density inside a cluster tracks meaning.
- Verdict: both refuted. Density tracks geometry and token frequency, not meaning. Sparse hits are real.
- Lesson: every claim must cover all hits or say what the rest are.

Status: refuted (C4), refuted pending a corrected rerun (C6). Ledger: C4, C6. Round: pre-program. Date: not recorded in the sources.

## What we set out to do

HDBSCAN left 50 to 95% of hits as noise. If those sparse hits carry no meaning, we can drop them. If density in a cluster tracks meaning, dense cores would be the meaningful part. Gemma 3 token rows gave a cheap place to test this.

## Hypothesis

- C4: sparse hits outside every mode are noise and can be dropped.
- C6, as written: "Inside a density cluster, points near the dense core carry continuous meaning, while points at the sparse edge are discrete and carry little meaning."

C6 has two parts that can fail apart: geometry (is the core smoother) and meaning (do core tokens mean more). No numeric threshold was fixed.

## Experiment design

- C4 evidence: use of sparse hits on the attn-only-2l induction heads ([Exp-attn-2l-heads](Exp-attn-2l-heads)), and Gemma density results.
- Model for C6: `google/gemma-3-270m`, embedding matrix `W_E`, 255,893 kept tokens of 262,144.
- Run A: every kept token row, centred, L2-normalised, cosine distance, forest k = 10.
- Run B: 14,240 occurrences from ten random 5,000-token windows of WikiText-103. Repeats merge to 3,752 distinct tokens.
- Position: within-tree density percentile, 0 sparsest to 1 densest.
- Geometry metrics: share of neighbours in own tree, mutual kNN, local intrinsic dimension, hubness, path gap.
- Meaning metrics: whole-word share, WordNet coverage, byte token, WikiText frequency, undertrained flag.
- Control: Gaussian null with the real covariance, through the same pipeline.

## Implementation

Local intrinsic dimension uses the Levina-Bickel estimator `1 / mean_j log(d_k / d_j)` over neighbours 1 to 20. Path gap interpolates along the great circle between two tokens of one tree in 16 steps. It measures the distance from each step to the nearest real token. Undertrained tokens follow Land and Bartolo 2024: remove the first principal component, then flag tokens close to the mean unused-token embedding.

- Docs: docs/thesis/density_and_meaning.md, docs/thesis/open_problems.md.
- Code and notebooks: not in docs/implementation. The sources say notes move there on a rerun.
- Compute: not recorded.

## Results

Run A:

| | Real | Gaussian null |
|---|---|---|
| Trees | 1,007 | 2 |
| Median local intrinsic dim | 26.7 | 127.8 |
| Mean mutual kNN | 0.405 | 0.029 |
| Hubness skew | 76 | 35 |

Geometry holds. From edge to core, local intrinsic dimension falls from 71 to 18. Share of neighbours in the same tree rises from 0.46 to 0.89.

Meaning fails. Whole-word share is flat at about 0.44 across density. WordNet coverage falls slightly toward the core. Undertrained tokens sit at median density. Density against frequency: Spearman -0.05.

Run B: 206 trees. Common tokens become peaks by repetition (`the`, `and`, `to`). Some semantic trees appear: speech verbs, making verbs, digits, punctuation.

C4: sparse hits on the induction heads are real name induction. On the heads, density tracks token frequency.

Pass or fail: C4 fails. C6 meaning part fails, geometry part holds.

## Deviations and bugs

- The Run A report read the forest's internally sorted points in input order. Tree contents and within-tree meaning curves are wrong.
- Tree counts, the null comparison and global curves are not affected.
- The corrected rerun was stopped before it finished. The C6 meaning result must be rechecked before citation.
- Rodriguez and Laio's halo covered 99% of tokens, so we used the within-tree percentile instead.

## What we learned

- Density predicts geometry, not meaning. Where density moves with anything, it is repetition.
- Sparse hits are used, so we cannot drop them as noise.
- Every claim must cover all hits or say what the rest are. The forest assigns every hit to a mode for this reason.

## Follow-ups

- Proposed: density within a single token, and density matched on token frequency.
- Low-activation signal was later tested directly in the lowact runs (ledger C23, C29, C33, C37, C42).
- Gemma dimension work: [Exp-gemma-embedding-dims](Exp-gemma-embedding-dims).
