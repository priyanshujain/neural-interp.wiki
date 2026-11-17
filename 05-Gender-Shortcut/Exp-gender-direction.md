# Exp-gender-direction: gender or name similarity?

## Summary

- What: we tested if the MIX minus SAME gap is about gender or only about name distance, with regression, matched bins and steering.
- Verdict: supported. R1, B1, S1, S2 and S3 pass.
- Lesson: LD depends on how far S and IO differ along a gender axis, not on a gender label alone.

Status: supported | Ledger: C43 | Round: 6 | Date: 2026-11-16

## What we set out to do

Review round 5, blocker 1: cross-gender name pairs are less similar in embedding space. A reviewer can say the model separates dissimilar names better, and gender is only the main axis of dissimilarity.

## Hypothesis

Pre-registered: the gap is about gender, not only name distance, if R1, B1, S1 and S2 pass. S3 links the steering to L11 n2926.

- R1: with cosine controls, the MIX coefficient has lower CI above 0 and is at least half of the raw coefficient.
- B1: for both cosines, the matched-bin gap has lower CI above 0 and is at least half of the raw gap.
- S1: on SAME, "away" steering raises LD above the p95 of 20 random directions.
- S2: on MIX, "toward" steering lowers LD below the p5 of random directions.
- S3: L11 n2926 moves as predicted in both cases.

The signed effect `(away - toward) / 2` was added post hoc.

## Experiment design

- Model: GPT-2 small. N100 names.
- Part R: 2,160 saved prompts (SAME and MIX, 72 groups). OLS `LD ~ MIX + z(cos_emb) + z(cos_res0)` with group fixed effects. cos_emb is the W_E cosine of IO and S. cos_res0 is the block 0 output cosine at IO and S1.
- Part B: 10 equal-count similarity bins, gap weighted by `min(n_SAME, n_MIX)`.
- Part S: names split in a fit half and a test half. Direction `d` = mean block 1 input at female-S positions minus male-S positions, on fit names. Add `-g * d` (away) or `+g * d` (toward) at S1 and S2, with g = +1 for female IO. alpha 0.5, 1, 2.
- Control: 20 random Gaussian directions of the same norm.
- Statistics: 10,000 cluster bootstrap resamples over 72 groups, seed 0.

## Implementation

- Code: playground/gender_direction/gd.py, partrb.py, parts.py, signed.py, analyze_rb.py, analyze_s.py, examples.py, make_nb.py
- Figure data: playground/gender_direction/figdata/
- Notebook: experiments/gender_direction/gender_direction.ipynb (loads the saved steering output)
- Compute: Mac MPS. The steering run took 51 min. No Colab.

## Results

Part R:

- cos_emb SAME 0.439, MIX 0.364. cos_res0 SAME 0.748, MIX 0.711.
- Raw MIX coefficient 1.255 [1.132, 1.378]. Full model MIX 1.136 [0.952, 1.326], so 0.905 of raw. R1 passes.
- Within one set, LD has almost no link to similarity (correlations -0.075 to 0.004).

Part B:

| similarity | usable bins | matched gap | fraction of raw |
|---|---|---|---|
| cos_emb | 9 | 1.114 [0.932, 1.298] | 0.887 |
| cos_res0 | 9 | 1.193 [1.036, 1.351] | 0.951 |
| cos_emb centred | 6 | 1.109 [0.896, 1.331] | 0.883 |

Every bin has a positive gap. B1 passes.

Part S, LD change at alpha 1 (norm of d 20.74):

| set | steer | gender d | random p5, p95 |
|---|---|---|---|
| SAME | away | +0.787 [0.736, 0.839] | -0.145, 0.037 |
| SAME | toward | +0.665 [0.561, 0.771] | -0.138, 0.017 |
| MIX | away | +1.112 [1.029, 1.194] | -0.269, 0.057 |
| MIX | toward | -0.702 [-0.792, -0.614] | -0.203, 0.057 |

S1 and S2 pass. L11 n2926: SAME away -0.391 [-0.443, -0.339], MIX toward +0.212 [0.166, 0.257]. S3 passes.

Signed effect at alpha 1: SAME +0.061 [-0.009, 0.131], MIX +0.907 [0.858, 0.956].

![Similarity and steering](images/fig4_similarity_steering.png)

![Example prompts](images/fig3_examples.png)

## Deviations and bugs

- Side models in Part R used the first 2,000 bootstrap resamples, for time.
- The centred check centres only cos_emb.
- The top cos_emb bin had fewer than 10 MIX prompts, so 9 of 10 bins are usable.
- The fit generator was not fixed in the pre-registration. It is `[0, group, 0, 11]`.
- Problem found after the results: on SAME, "toward" also raises LD (+0.665). The effect on SAME does not depend on sign.
- The n2926 response on MIX is not monotonic in alpha.

## What we learned

Name similarity does not explain the gap: 89% to 95% remains with similarity controlled. A held-out gender direction moves LD and L11 n2926, and random directions do not. On SAME, any push of S along the gender axis separates S from IO and raises LD. So the causal variable is "S and IO differ along the gender axis", not "S has a different gender label". Review round 6 read the symmetry as support for this wording.

## Follow-ups

- [Exp-gender-paths](Exp-gender-paths): the path the signal takes.
- [Exp-gender-medium-heads](Exp-gender-medium-heads): context and readout split.
