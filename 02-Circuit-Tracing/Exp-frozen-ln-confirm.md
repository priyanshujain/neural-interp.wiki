# Exp: frozen_ln_confirm

## Summary

- What: a held-out, 3-seed, 3-task test of AtP with the LayerNorm scale frozen (AtP-LN) against AtP.
- Verdict: refuted. At 5% AtP-LN wins on greater-than only, ties on IOI and loses on SVA.
- Lesson: the round-2 IOI gain was in-sample and one seed. Frozen LN helps only at small budgets.

Status: refuted | Ledger: C32 | Round: 3 | Date: 2026-11-16

## What we set out to do

In round 2 ([Exp-global-walk-ioi](Exp-global-walk-ioi)), GW-LN gave F 0.984 at 5% against 0.870 for AtP on IOI. That was in-sample and one seed. We wanted a clean test on held-out prompts, new seeds and more tasks. A literature check first showed that AtP-LN is the LN part of RelP (arXiv 2508.21258) and GIM (arXiv 2505.17630). So it is not a new method. The open question was whether this one part alone beats AtP.

## Hypothesis

Pre-registered: at a 5% node budget, AtP-LN gives a kept set with smaller |1 - F| on held-out prompts than AtP, on IOI, greater-than and subject-verb agreement (SVA). Pass if the CI lower bound of `D = err(AtP) - err(AtP-LN)` is above 0 on all three tasks.

The per-budget pattern (small budgets help) is a post hoc reading.

## Experiment design

- Model: GPT-2 small, port from playground/global_walk_ioi/gw.py.
- Data seeds 1, 2, 3. Each seed has a fit split (masks) and a test split (F).
- IOI: 16 groups, 20 fit and 20 test prompts per group, 40 ABC prompts for the mean. Metric LD.
- Greater-than: "The {noun} lasted from the year {XX}{YY} to the year {XX}", 200 fit, 200 test. Counterfactual YY = 01. Metric: probability difference PD.
- SVA: "The {N1} near the {N2}", next token " is" or " are". 200 fit, 200 test. Counterfactual swaps N1 number. Metric LD.
- Node level: top 1, 2, 5, 10% by |score|. Head level: top 7, 14, 29 heads.
- Methods: AtP, AtP-LN, EAP-IG, EAP-IG-LN, RelP, Random (10 seeds).
- Primary metric: `err = |1 - F|` on the test split, 5% budget. Overshoot counts as error.
- Bootstrap: 10,000 resamples over test prompts, stratified by seed and group, seed 0.

## Implementation

Each node has a gate: output `m + g (out - m)`. Score = `d metric / d gate` at g = 1, mean over fit prompts.

- AtP: full gradient.
- AtP-LN: LN sigma detached in all LNs including ln_f, attention live.
- EAP-IG: mean over 8 midpoints `alpha = (k + 0.5) / 8`. EAP-IG-LN adds detached sigma.
- RelP: detached sigma plus GELU identity rule `act = pre * stopgrad(gelu(pre) / pre)`.

Code: playground/frozen_ln_confirm/fl.py, data.py, run.py, analyze.py, make_nb.py. Outputs: playground/frozen_ln_confirm/out/*.pt, figdata/summary.json, run.log. Notebook: experiments/frozen_ln_confirm/frozen_ln_confirm.ipynb.

Compute: Mac, about 55 minutes, GPU shared. No Colab.

## Results

Test prompts: IOI 960, greater-than 600, SVA 600.

Primary test, 5% node budget:

| Task | err AtP | err AtP-LN | D [95% CI] | Pass |
|---|---|---|---|---|
| IOI | 0.123 | 0.128 | -0.005 [-0.032, 0.019] | no |
| greater-than | 0.066 | 0.018 | +0.047 [+0.039, +0.054] | yes |
| SVA | 0.037 | 0.457 | -0.420 [-0.464, -0.354] | no |

Verdict: FAIL. On IOI, AtP F at 5% is 1.000, 0.991, 0.971 per seed. AtP-LN overshoots: 1.123, 1.066, 1.043. On SVA, AtP-LN collapses on seed 2 (F = -0.156).

err at node budgets (mean over seeds):

| Task | Method | 1% | 2% | 5% | 10% |
|---|---|---|---|---|---|
| IOI | AtP | 0.710 | 0.334 | 0.123 | 0.064 |
| IOI | AtP-LN | 0.560 | 0.242 | 0.128 | 0.074 |
| IOI | EAP-IG | 0.464 | 0.257 | 0.186 | 0.106 |
| IOI | RelP | 0.481 | 0.214 | 0.169 | 0.097 |
| GT | AtP | 0.279 | 0.176 | 0.066 | 0.020 |
| GT | AtP-LN | 0.337 | 0.052 | 0.018 | 0.021 |
| GT | EAP-IG | 0.191 | 0.104 | 0.034 | 0.011 |
| GT | RelP | 0.196 | 0.097 | 0.023 | 0.023 |
| SVA | AtP | 0.360 | 0.592 | 0.037 | 0.031 |
| SVA | AtP-LN | 0.308 | 0.439 | 0.457 | 0.057 |
| SVA | EAP-IG | 0.343 | 0.270 | 0.205 | 0.112 |
| SVA | RelP | 0.431 | 0.271 | 0.154 | 0.127 |

Random err lies between 0.819 and 1.499. EAP-IG-LN values are in the source writeup.

Paired D at 2%: IOI +0.091 [0.063, 0.115], greater-than +0.123 [0.111, 0.137], SVA +0.153 [0.047, 0.242]. At 10% all three CIs include 0 or sit below it.

Head level, k = 29: AtP-LN is worse than AtP on all three tasks (D -0.032, -0.049, -0.099). Wang head recall at k = 26, seeds 1/2/3: AtP 18/19/19, AtP-LN 21/19/18, RelP 19/20/18. All p < 2e-8.

No figure exists for this run.

## Deviations and bugs

- The first launch crashed: `torch.load` refused a saved SVA unit with numpy arrays (weights_only default). The resume rule changed to skip existing files. No result was read before the change.
- Edge-level scores (review round 2 item 1) were not run.
- Random appears at node level only.

## What we learned

Frozen LN helps at 1% to 2%, where AtP underestimates nodes whose effect passes through LN. At 5% the gain holds on greater-than only. The round-2 IOI gain did not replicate, because round 2 was in-sample, one seed, and did not penalise overshoot. SVA has 6 positions, so a 5% budget keeps few nodes per position and one node can flip the sign. The ranking flips across budgets, so a single-budget claim is fragile. The paper must not claim frozen-LN AtP as a general fix.

## Follow-ups

- [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds): GW-LN against AtP on 3 IOI seeds (the I1 test).
- [Exp-global-walk-ioi](Exp-global-walk-ioi): the round-2 source of the claim.
