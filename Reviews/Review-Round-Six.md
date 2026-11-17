# Review Round 6

## Summary

What: a harsh review of gender_direction, gender_paths, gender_heads_reconcile, mib_ioi_gender and gender_medium_heads.
Verdict: every round-5 blocker is closed or turned into a scope limit; the paper can be written.
Lesson: about 43% of the gap is a readout effect, so the head-circuit story covers only part of the gap.

Status: supported (with scope limits) | Ledger IDs: C43 to C47, final table C20 onward | Round: 6 | Date: 2026-11-16 (file date)

## What we set out to do

Round 6 closed the round-5 blockers: gender against name similarity, the S1/S2 mismatch, non-additive shares, conflicting head lists and the missing GPT-2 medium mechanism. It also tested the public MIB IOI benchmark.

## Hypothesis

No own hypothesis. Run claims: the gap comes from gender, not similarity (C43); path-patched gender edges (C44); one gender-head rule (C45); the shortcut in MIB IOI (C46); GPT-2 medium mechanism (C47).

## Experiment design

Source: docs/thesis/runs/review_round6.md. Recomputed from saved arrays with 10,000 bootstrap resamples, seed 0: rb_prompts.npz (2,160 prompts), gender_paths arrays.npz (72 groups), head_test.npz (24 groups), eap_200.npz, acdc_0.01.npz, mib test.npz, gender_medium_heads arrays.

## Implementation

Read-only review. No number disagreed with its writeup. Compute: none.

## Results

| run | key numbers | reviewer verdict |
|---|---|---|
| gender_direction | LD SAME 3.307, MIX 4.562, gap 1.255. Cosine controls keep 0.887 to 0.951 of the gap. Within-set correlations -0.072, 0.004, -0.021, -0.075. Steering on MIX: toward -0.702, away +1.112. Random directions at most 0.037 (SAME p95) against 0.787. | closes blocker 1 |
| gender_paths | MLP0 share falls from 2.637 to 0.575. E1 0.436, share 0.474 [0.415, 0.536]. E2 0.457, share 0.495 [0.448, 0.543]. E3 0.423, share 0.458 [0.410, 0.509], control 0.068 [0.057, 0.079] above 0.05. Curve overshoots to 1.800 at k3, falls to 0.565 at k4. | E1, E2 ready; E3 failed control; drop the curve |
| gender_heads_reconcile | G_S 1.088 [0.991, 1.188]. L9H7 share 0.719; L8H10 0.648. 10 heads: L4H3, L5H9, L6H0, L7H3, L7H9, L8H6, L8H10, L9H5, L9H7, L10H6. EAP shift 0.0136 [0.0068, 0.0205], fails at k 50 (-0.0011). ACDC 0.0325 [0.0233, 0.0437]. | closes blocker 3; C40 weakens |
| mib_ioi_gender | SAME 718, MIX 159, AMB 123 items. LD SAME 3.253, MIX 3.757. Test gap 0.505 [0.230, 0.789]; name-fixed 0.258 [0.192, 0.325]. Mean moves 0.021 to 0.032. AMB LD 3.748 (not in writeup). | present, diluted |
| gender_medium_heads | Small G_S 1.245 [1.167, 1.324]. Medium 0.633 [0.521, 0.747]. Small: context 0.708 (share 0.574), readout 0.537. Medium context -0.014 [-0.082, 0.054]. H5 fails in small too (0.767 against 0.75). | mechanism is GPT-2 small only |

Main criticisms:

- The SAME steering symmetry supports a "difference along the gender axis" variable, not a gender label read alone. Use that wording.
- Steering rests on one fit/test split and one layer. Alpha 2 goes off-distribution. n2926 is not monotonic in alpha.
- The cumulative joint-patch curve is not a decomposition. Never write "9.7 explains 80%".
- C40 is now the weakest claim: about 2.7 of 200 edges, absent at k 50, control not matched for head centrality.
- Do not claim MIB circuit scores are biased. The MIX minus SAME sign on the counterfactual metric flips between splits. The female/female deficit (1.541 against 3.260) rests on n 3.
- The readout split is post hoc, but the paper must lead with it. Round-5 text implied the whole gap goes through the head circuit.

## Deviations and bugs

- The "166 against 132 names" MIB count error belongs to review_round5, not to mib_ioi_gender.
- H5 in gender_medium_heads used a rule that was too strict. It carries no claim.

## What we learned

Name similarity does not explain the gap. The head path carries about 57% of G_S under the x-token convention; the rest is a readout bias toward IO-gender names. GPT-2 medium has no context path. The reviewer listed writing constraints: lead the mechanism with the split, use the reconciled C40 numbers, name the list next to each G_S (1.018 for 30 names, 1.245 for 100 names), and write "we found no prior report", not "first".

## Follow-ups

The reviewer said: do not start more experiments before a full draft exists. Optional items: a centrality-matched head control for C40, a second fit/test split for the gender direction, the AMB result in MIB, and the medium ABBA against BABA gap. The draft that followed is described in [Paper-Drafts](Paper-Drafts).

Previous: [Review-Round-Five](Review-Round-Five).
