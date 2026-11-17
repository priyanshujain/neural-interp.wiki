# Exp: induction_trace

## Summary

- What: a local stream-writer walk traces the induction circuit in `attn-only-2l`, then tests head modes on L1H6.
- Verdict: refuted as pre-registered. The walk finds L1H6 and ranks L0H3 first, but composition precision is 0.25.
- Lesson: a 90%-per-sign local cut adds false writers and gives an unfaithful kept model.

Status: refuted | Ledger: C20 (head modes part feeds C27) | Round: 1 | Date: 2026-11-15

## What we set out to do

We wanted to know if the stream-writer walk recovers a known circuit without supervision. The induction circuit in a 2-layer attention-only model is the simplest known ground truth. We also wanted to test if one attention head has several modes with separate causes, as a check on whether heads escape the MLP limit.

## Hypothesis

Pre-registered (2026-11-15, before any run):

- A1 recovery: the walk keeps the induction head (recall 1.0, precision at least 0.5) and its previous-token partner on the key edge (composition recall at least 0.8, precision at least 0.5).
- A2 faithfulness: the kept-writer model has lower KL and higher top-1 agreement than 200 matched random masks (below p5 KL, above p95 top-1) on repeated random tokens (RR) and natural text (NT).
- B1 selectivity: ablation of mode A writers hurts mode A hits more than mode B hits (sel above the shuffled p95 and above 1.5).
- B2 output-channel distinctness: the two modes change the head output in different directions (cosine below the shuffled p5).

The positive-sign-only walk and the "trivial" reference model were post hoc.

## Experiment design

- Model: TransformerLens `attn-only-2l` (HF `NeelNanda/Attn_Only_2L512W_C4_Code`), plain-torch port.
- Data: RR is BOS plus 50 random tokens, repeated once. Fit seed 0, test seed 1, 200 sequences each. Score positions: the second half. NT is WikiText-103 validation, BOS plus 127 tokens, 300 fit and 300 test windows, split by document.
- Writers into layer 1: token embedding, position embedding, 8 L0 heads, one bias constant. Writers into logits add the 8 L1 heads.
- Ground truth: previous-token score at least 0.3 (L0), induction score at least 0.3 (L1), from attention on RR test.
- Baseline: mean ablation (fit mean of each writer). Zero ablation is secondary.
- Control: 200 random masks, same kept count per edge, seed 0. Head modes: 20 shuffled-mode seeds.
- Bootstrap: 1,000 resamples over sequences, seed 0.

## Implementation

All splits use the frozen LayerNorm scale of the clean run, so each split is exact.

- Logit edge: `d_w(i) = center(out_w(i) - mean_w)/sigma_f(i) . (gamma_f * W_U[:, t_i])`.
- Key edge of an L1 head: `r_w(i) = sum_j A_ij s_w(i,j) - mean_{j<=i} s_w(i,j)`, with `s_w(i,j) = q_i . dk_w(j)/sqrt(64)`.
- Query edge: `r_w(i) = dq_w(i) . (sum_j A_ij k_j - mean_{j<=i} k_j)/sqrt(64)`.
- Value edge: direct logit effect of `sum_j A_ij dv_w(j) W_O[h]` through the frozen final LN.

Keep rule: at each edge, keep the fewest writers that carry 90% of the positive mass, and separately 90% of the negative mass. The walk starts at the logit edge, then visits q, k and v of each kept L1 head. Dropped writers are mean-ablated on that edge only. LN is live in the kept model.

Head modes: hits are the top 2,000 fit positions of L1H6 by direct logit effect, pooled over RR and NT. The hit vector has 20 entries (10 key edges, 10 query edges). Clustering uses `collapse_copies`, `weighted_jaccard`, `DensityPeakForest(n_neighbors=5)` and `SoftMembership(peak_share=0.8)`.

Code: experiments/induction_trace/induction_trace.ipynb, playground/induction_trace/trace.py, cells.py, build.py, run_nb.py, results.json.

Compute: Mac (MPS), about 2 hours, longest cell 36 minutes. No Colab.

## Results

Ground truth: one previous-token head (L0H3, score 0.512) and one induction head (L1H6, score 0.674). L0H0 has a partial previous-token score of 0.19.

A1 recovery on RR: FAIL.

| Metric | Value | Bar |
|---|---|---|
| L1 head recall | 1.0 | 1.0 |
| L1 head precision | 1.0 | 0.5 |
| Composition recall | 1.0 | 0.8 |
| Composition precision | 0.25 (1 of 4) | 0.5 |

The logit edge kept tok, pos, L0H1, L0H7 and L1H6. L1H6 has a mean logit attribution of 11.12 nats, the next L1 head 0.648. On the L1H6 key edge, L0H3 is first (3.47), then L0H0 (1.91). The kept key set is tok, pos, L0H0, L0H3, L0H5, L0H7. L0H7 enters through the negative-sign rule with an attribution of -0.005.

NT recovery (no threshold): the logit edge keeps all 8 L1 heads. Head precision 0.125, composition precision 0.045 (1 of 22), recall 1.0.

A2 faithfulness: PASS against random masks.

| Set, ablation | Kept KL [95% CI] | Random KL p5, median | Kept top-1 [95% CI] | Random top-1 median, p95 |
|---|---|---|---|---|
| RR, mean | 0.799 [0.776, 0.824] | 3.41, 3.70 | 0.465 [0.454, 0.477] | 0.144, 0.161 |
| RR, zero | 1.559 [1.516, 1.605] | 4.23, 5.61 | 0.477 [0.465, 0.489] | 0.110, 0.149 |
| NT, mean | 0.827 [0.813, 0.842] | 2.03, 3.19 | 0.479 [0.473, 0.485] | 0.114, 0.240 |
| NT, zero | 1.099 [1.081, 1.119] | 2.21, 3.59 | 0.418 [0.412, 0.424] | 0.079, 0.203 |

Exploratory: the trivial model (drop only the 7 non-induction L1 heads at the logit edge) gives RR KL 0.324, top-1 0.722, and NT KL 1.221, top-1 0.401. The positive-sign-only walk gives composition precision 0.5 but RR KL 1.455.

Head modes of L1H6: 1,927 of 2,000 hits come from RR. Mode A has 855 hits, mode B 630.

| Test | Value | Shuffled bar | Result |
|---|---|---|---|
| B1 sel(A) | 1.081 | p95 1.025, and 1.5 | fail |
| B1 sel(B) | 0.927 | p95 1.030, and 1.5 | fail |
| B2 cosine | 0.9685 | p5 0.9767 | pass, judged artefact |

No figure exists for this run.

## Deviations and bugs

- `transformer_lens` is not in the venv. We ported the model to plain torch. All-writers-kept check: KL -1.8e-09, top-1 1.0. RR loss 14.97 nats (first half), 3.36 (second half). The alias mapping was not verified.
- The first full run died at the random-mask stage. Swap was almost full (about 27 of 28 GB). We added `torch.mps.empty_cache()` and reran from the start with the same seeds. No metric was seen from the dead run.
- Post hoc: the positive-sign walk and the trivial reference model.

## What we learned

The walk sees the induction circuit by rank, but the rule fails it. The negative-sign rule keeps the largest negative writer even when it is near zero. On natural text the local cut keeps every L1 head. The kept model beats weak random masks but agrees with the full model on only 47% of RR top tokens. A writer with a small target-logit effect can still move the rest of the distribution. L1H6 shows one mechanism on its hits. The clustering split hits by strength, not by cause. B2 passed only because S_A and S_B differ by one writer (key pos).

## Follow-ups

- [Exp-ioi-trace](Exp-ioi-trace): the same local walk on GPT-2 IOI.
- [Exp-global-walk-induction](Exp-global-walk-induction): round 2 replaced the local cut with a global cut.
- Head modes moved to the head_modes_gpt2 runs (C27).
