# Exp-gender-heads-reconcile: one rule for "gender head"

## Summary

- What: we set one rule for gender heads and reran the edge analysis of Exp-gender-edges with the new list.
- Verdict: supported, weaker for EAP. R1 and R2 pass. EAP fails at k 50.
- Lesson: with central IOI heads in the list, the edge shift is a small change on a large base.

Status: supported | Ledger: C45 | Round: 6 | Date: 2026-11-16

## What we set out to do

Review round 5, item 4. [Exp-gender-edges](Exp-gender-edges) selected 7 heads by relative mean-ablation e. [Exp-gender-mechanism](Exp-gender-mechanism) ranked 9.7, 8.10, 7.3, 7.9 top by patching. 8.10 and 7.9 were missing from the edge list. The paper needs one list.

## Hypothesis

Pre-registered rule: a head is a gender head if both hold.

- A: S-swap patch share at least 0.05 and lower CI above 0.
- B: absolute mean-ablation drop MIX minus SAME at least 0.05 logits and lower CI above 0.

The edge result "still holds" if both pass:

- R1: EAP k 200, STD minus SAME gender fraction lower CI above 0 and above the random p95.
- R2: ACDC tau 0.01, the same test.

## Experiment design

- Model: GPT-2 small. Seed-4 data of Exp-gender-edges, 24 groups, 30 prompts per group and set. These prompts built no circuit.
- Test A: S-swap patch of each head z at all positions, as Exp-gender-mechanism. Generator `default_rng([4, group, 77])`.
- Test B: saved seed-4 head ablations, absolute drops. This removes the scale effect of a lower SAME LD.
- Edge reanalysis: unchanged EAP (72 groups) and ACDC (16 groups) circuits. 1,000 layer-matched random head sets.
- Statistics: 10,000 bootstrap resamples, seed 0.

## Implementation

- Code: playground/gender_heads_reconcile/ghr_patch.py, ghr_analyze.py, ghr_examples.py, make_nb.py
- Outputs: playground/gender_heads_reconcile/out/, figdata/
- Notebook: experiments/gender_heads_reconcile/gender_heads_reconcile.ipynb
- Compute: Mac MPS. Colab 0 units.

## Results

G_S on seed 4 = 1.088 [0.990, 1.187]. It matches seeds 1 to 3 (1.018).

Ten heads pass A and B: L4H3, L5H9, L6H0, L7H3, L7H9, L8H6, L8H10, L9H5, L9H7, L10H6.

| head | share (A) | MIX minus SAME drop (B) |
|---|---|---|
| L9H7 | 0.719 [0.623, 0.821] | 0.276 [0.229, 0.327] |
| L8H10 | 0.648 [0.572, 0.731] | 0.220 [0.171, 0.271] |
| L7H3 | 0.390 [0.349, 0.433] | 0.267 [0.238, 0.300] |
| L7H9 | 0.324 [0.275, 0.376] | 0.222 [0.176, 0.269] |
| L6H0 | 0.231 [0.202, 0.260] | 0.159 [0.142, 0.177] |
| L8H6 | 0.228 [0.175, 0.287] | 0.133 [0.093, 0.174] |
| L4H3 | 0.144 [0.119, 0.170] | 0.118 [0.093, 0.142] |
| L9H5 | 0.115 [0.094, 0.141] | 0.053 [0.043, 0.063] |
| L10H6 | 0.067 [0.054, 0.080] | 0.077 [0.029, 0.122] |
| L5H9 | 0.063 [0.038, 0.087] | 0.158 [0.110, 0.207] |

Old edge heads that now fail: L3H6 (share 0.039), L5H10 (B 0.010, CI includes 0), L11H1 (share -0.018).

| test | STD | SAME | STD minus SAME | random p95 | pass |
|---|---|---|---|---|---|
| R1 EAP k 200 | 0.3128 | 0.2992 | 0.0136 [0.0069, 0.0203] | 0.0053 | yes |
| R2 ACDC tau 0.01 | 0.3040 | 0.2715 | 0.0325 [0.0232, 0.0436] | 0.0080 | yes |

EAP at k 50: -0.0011 [-0.0108, 0.0089], fails.

## Deviations and bugs

None in method. The notebook loads per-group checkpoints of the detached run.

## What we learned

One rule gives one list of 10 heads. The top of the list is stable (9.7, 8.10, 7.3, 7.9, 6.0) and the tail is soft. The edge result holds, but it is weaker for EAP: about 2.7 of 200 edges, and absent at k 50. ACDC is now the stronger method, but it uses 16 groups, one seed and one tau. The random control is not matched for head centrality. Review round 6 called the edge claim the weakest claim in the paper. The L9H7 to L11 n2926 edge frequency does not depend on the head list and stays the primary edge result.

## Follow-ups

- [Exp-gender-edges](Exp-gender-edges): the original numbers this run replaces in C40.
- [Exp-gender-medium-heads](Exp-gender-medium-heads): head-level test in GPT-2 medium.
