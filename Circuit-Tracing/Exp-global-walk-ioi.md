# Exp: global_walk_ioi

## Summary

- What: a global walk (GW) on the exact writer split against AtP, EAP-IG, a local cut and greedy pruning on GPT-2 IOI.
- Verdict: refuted as pre-registered. Head recall matches AtP (18 of 26), but F at 5% is 0.499 against 0.870.
- Lesson: the global cut finds heads. Frozen attention loses faithfulness. Frozen LN alone (GW-LN) does well.

Status: refuted | Ledger: C25 | Round: 2 | Date: 2026-11-16

## What we set out to do

The round-1 local walk kept 84% of GPT-2 ([Exp-ioi-trace](Exp-ioi-trace)). Review round 1 asked for a global importance term. We wanted to know if a global walk matches AtP. We also wanted to separate two factors: the cut rule and the read direction.

## Hypothesis

Pre-registered: a global walk on the exact writer split finds the IOI circuit as well as AtP at a matched node budget. The global cut rule, not the read direction, explains the gap to the round-1 walk.

- Q1 faithfulness: mean F_mean of GW at 5% at least AtP minus 0.05.
- Q2 recall: 95% CI upper bound of recall(GW) minus recall(AtP) at k = 26 is at least 0.

GW-LN was in the design as a read-direction factor. The ledger notes that its strong result was not the pre-registered claim.

## Experiment design

- Model: GPT-2 small, round-1 plain-torch port.
- Data: round-1 prompts unchanged: 16 groups, 15 clean prompts each (240), 40 ABC prompts per group (640), seed 0.
- Nodes: per position, embedding, 144 heads, 36,864 neurons. Budgets 1%, 2%, 5%, 10%.
- Methods: GW, GW-LN, AtP, LOC, EAP-IG (8 steps), Greedy, Random (20 seeds per group per budget).
- Metrics: F_mean (rest at ABC mean, attention live), F_zero (secondary), head recall at k = 10, 26, 50 with role positions (END, S2, S1+1).
- Bootstrap: 10,000 resamples over groups (F), 2,000 (recall difference), seed 0.

## Implementation

- GW: score = `mean over prompts of center(out_w) . dLD/dresid`, LN scale and attention frozen. This equals the sum over readers of edge times reader gradient. Neurons pass back through the local GELU slope, heads through the value path only.
- GW-LN: LN frozen, attention live.
- AtP: same formula, full gradient. So GW, GW-LN, AtP differ only in read direction.
- LOC: same read as GW. For each reader and sign, a writer's key is the share of mass before it. Keep writers with the smallest minimum key over readers. GW against LOC differs only in cut rule.
- EAP-IG: gate `m + g (out - m)`, score = mean of `dLD/dg` over 8 midpoints `alpha = (k + 0.5) / 8`.
- Greedy: 16 geometric steps from 100% to 1%, recompute AtP at each mask, drop the lowest.

Code: playground/global_walk_ioi/gw.py, run.py, analyze.py, graph.py. Notebook: experiments/global_walk_ioi/global_walk_ioi.ipynb. Data: playground/global_walk_ioi/out/, figdata/faithfulness.npz, recall_writer.json, circuit_graph_g0.json.

Compute: Mac.

## Results

Checks: the GW identity holds to 3e-8. Our AtP equals round-1 AtP to 1.4e-6.

F_mean, mean [95% CI]:

| Method | 1% | 2% | 5% | 10% |
|---|---|---|---|---|
| GW | 0.061 [-0.28, 0.36] | 0.144 [-0.13, 0.41] | 0.499 [0.31, 0.68] | 0.779 [0.69, 0.86] |
| GW-LN | 0.509 [0.37, 0.64] | 0.842 [0.71, 0.99] | 0.984 [0.92, 1.05] | 0.971 [0.94, 1.00] |
| AtP | 0.315 [0.15, 0.48] | 0.627 [0.53, 0.73] | 0.870 [0.81, 0.92] | 0.924 [0.91, 0.94] |
| EAP-IG | 0.607 [0.33, 0.84] | 1.013 [0.87, 1.15] | 1.120 [1.08, 1.16] | 1.019 [0.99, 1.05] |
| LOC | -0.105 [-0.45, 0.17] | 0.218 [-0.12, 0.53] | 0.721 [0.53, 0.90] | 0.921 [0.84, 0.99] |
| Greedy | 0.340 [0.16, 0.47] | 0.456 [0.30, 0.57] | 0.722 [0.67, 0.77] | 0.863 [0.84, 0.89] |
| Random | -0.065 | -0.120 | -0.149 | -0.081 |

F_zero ranges from -0.40 to 0.45 for all methods, so it does not rank them.

Head recall (of 26 Wang heads):

| Method | k = 10 | k = 26 | k = 50 |
|---|---|---|---|
| GW | 9 | 18 (p 4.0e-11) | 26 |
| GW-LN | 9 | 19 (p 1.2e-12) | 24 |
| AtP | 10 | 18 (p 4.0e-11) | 24 |
| EAP-IG | 10 | 19 | 24 |
| LOC | 3 | 7 (p 0.15) | 11 |
| Greedy | 3 | 10 (p 5.4e-3) | 18 |

Recall difference to AtP at k = 26: GW 0.000 [-0.077, 0.077], LOC -0.423 [-0.500, -0.346], Greedy -0.308 [-0.423, -0.231].

- Q1: fail (0.499 against a bar of 0.820).
- Q2: pass (upper bound +0.077).

Writer read at 5%: 97% to 98% of kept nodes are neurons. The top END neuron is L11 n2926 (+1.86). The top S2 neurons are L5 n1319 (+0.89), L6 n330 (+0.70), L7 n3050 (+0.45), L6 n635 (-0.41).

No figure exists for this run.

## Deviations and bugs

- A laptop crash killed the first attempt before any result. The resumed run used the same code and pre-registration.
- Greedy gives masks, so recall uses the number of steps a node survived, with last |AtP| as a tie break. This rule was fixed before recall was seen.
- LOC writers with no positive share in any reader get the last rank (8% of head entries, 16% of neurons on group 0).

## What we learned

The global cut is the right rule for head discovery: 18 against 7 for the local cut. It does not explain the faithfulness gap. Frozen attention costs most of it, because the score sees only the value path. It misses Q/K writers such as the S-inhibition heads. Freezing LN alone does not hurt. GW-LN beats AtP at every budget in this in-sample, one-seed run. EAP-IG overshoots 1.

## Follow-ups

- [Exp-frozen-ln-confirm](Exp-frozen-ln-confirm): held-out test of frozen-LN AtP on three tasks.
- [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds): causal test of the top neurons and a 3-seed rerun.
- [Exp-global-walk-induction](Exp-global-walk-induction): the global walk on induction circuits.
