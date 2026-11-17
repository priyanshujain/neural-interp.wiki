# Review Round 4

## Summary

What: a harsh review of ioi_gender, lowact_baselines and second_model.
Verdict: ioi_gender is the best result of the program; the lowact claim holds per neuron but not as a layer sum; the GPT-2 medium neuron replication failed.
Lesson: the gender gap is real in behaviour, but two neurons explain little of it, so the paper needs a mechanism.

Status: supported (gender gap, per-neuron low share) | Ledger IDs: C36, C37, C38 | Round: 4 | Date: 2026-11-16 (file date)

## What we set out to do

Round 4 tested the gender confound from round 3 under pre-registration. It also checked if the low-activation share depends on the ablation type, and if results repeat in GPT-2 medium.

## Hypothesis

No own hypothesis. Run claims: the IOI dataset has a gender shortcut that node methods absorb (C36); the low share is robust to ablation type (C37); results replicate in a second model (C38).

## Experiment design

Source: docs/thesis/runs/review_round4.md. The reviewer recomputed headline numbers from ioi_gender/figdata/parta_arrays.npz and partb_arrays.npz, lowact_baselines/figdata/lowact_baselines.npz and second_model/figdata/lowact_medium.npz. No forward passes.

## Implementation

Read-only review with recomputation and two post hoc checks on the weighted low share. Compute: none. colab_spend.md last balance 189.31, 11.25 units above the 178.06 floor; two round-4 lines are shared estimates.

## Results

| run | key numbers | reviewer verdict |
|---|---|---|
| ioi_gender | Clean LD 3.814 [3.632, 3.994] MIX, 2.802 [2.649, 2.958] SAME. L11 n2926 e 0.045 (STD), 0.000 [-0.004, 0.004] (SAME), 0.078 [0.066, 0.091] (MIX); SAME minus MIX negative in 69 of 72 groups. Gender shares GW-LN, AtP, EAP-IG: STD 0.115, 0.103, 0.041; SAME 0.024, 0.018, 0.007; MIX 0.163, 0.149, 0.063. 6-set 0.227 [0.205, 0.249] on SAME. | ready, scoped to GPT-2 small, node methods, 30 names |
| lowact_baselines | Claim holds in 12 of 12 cells. Mean s_L 0.207 to 0.309. Seed 1 moves no mean by more than 0.004. | ready, per-neuron wording |
| second_model | Part 1: 0.308 [0.243, 0.376] (L2), 0.418 [0.361, 0.471] (L10). Part 2: B1 5 of 10. Positive set +0.194 [0.151, 0.239], negative set -0.236 [-0.307, -0.168]. 8 of 10 candidates at S2. AtP overpredicts by 1 to 30 times on failures. | Part 1 ready; Part 2 failed |

Post hoc checks by the reviewer:

- KL-weighted low share at p90: L1 0.019 (mean), 0.025 (zero), 0.083 (resample); L5 0.110, 0.493, 0.170.
- One neuron dominates. GPT-2 small L1: the largest neuron holds 0.456 of summed v(all); without it the share is 0.038. GPT-2 medium L2: 0.678; without it 0.071.

Main criticisms:

- Head-level circuit does not change between STD and SAME (recall within 2 heads, MLP mass within 0.007). The shortcut is in neuron-level circuits only. State this first.
- Two named neurons explain little of the 1.012 logit gap. Exploratory list: L7 n3050, L11 n2627, L0 n1457, L9 n255. Heads that read gender were not tested.
- Only gradient node methods. No ACDC, no edge method.
- Report absolute LD drops next to e.
- Zero ablation cannot carry low-activation claims because of the GELU offset.
- Seed 1 in lowact_baselines reuses the same 1M tokens. It is a split seed, not a data seed.
- second_model selected candidates on SAME prompts, so "0 of 10 are gender neurons" says nothing about GPT-2 medium. The behavioural gap there is 3.81 against 3.24.
- Prior work is closer for lowact: Oikarinen and Weng 2024, Paulo et al. 2024, 2411.10019, Goodfire 2026.

## Deviations and bugs

- second_model.md had duplicated sections (lines 61 to 136 repeat). The pre-registration text must not change.
- Colab spend ledger is approximate.

## What we learned

The gender finding is behavioural first and attributional second. The low-activation claim is true per neuron and false as a layer sum in early layers. Changing model and selection rule together made the second_model failure uninterpretable.

## Follow-ups

Ranked round-5 list and outcome:

1. gender_mechanism: causal test of candidates and all heads, path patching of a gender-swapped S. Ran.
2. gender_second_model: ioi_gender design in GPT-2 medium plus Pythia behaviour. Ran as gender_names_models.
3. gender_edges: EAP edges and reduced ACDC. Ran.
4. gender_names: a second list of at least 80 names. Ran inside gender_names_models (100 names).
5. lowact_weighted: pre-registered weighted share with CIs. Ran.
6. Optional: 15 missing random neurons. Not run.
7. Drop head_modes_gpt2 from the paper unless decided otherwise.

Previous: [Review-Round-Three](Review-Round-Three). Next: [Review-Round-Five](Review-Round-Five).
