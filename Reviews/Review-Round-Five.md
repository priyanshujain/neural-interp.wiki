# Review Round 5

## Summary

What: a harsh review of gender_mechanism, gender_edges, gender_names_models, lowact_weighted and head_modes_gpt2.
Verdict: the shortcut runs through the head circuit, not only two neurons; numerical shares are not a decomposition; head modes and the weighted low share failed.
Lesson: the largest open threat was that "gender" might be "name dissimilarity", so the next round had to test it.

Status: partly supported | Ledger IDs: C27, C39, C40, C41, C42 | Round: 5 | Date: 2026-11-16 (file date)

## What we set out to do

Round 5 tried to locate the gender gap, test it with edge methods, and test it with new names and other models. It also finished head_modes_gpt2 and pre-registered the weighted low share.

## Hypothesis

No own hypothesis. Run claims: a mechanism for the gap in GPT-2 small (C39); edge methods absorb the shortcut (C40); the gap holds with new names and models (C41); the layer-weighted low share is below a bound (C42); head modes are selective (C27).

## Experiment design

Source: docs/thesis/runs/review_round5.md. Recomputed from gender_mechanism figdata/arrays.npz, gender_edges eap_200.npz and acdc_0.01.npz, gender_names_models partn_arrays.npz and partp_arrays.npz, lowact_weighted weighted.npz. Three web searches and two page reads.

## Implementation

Read-only review. The reviewer found no number that disagreed with its writeup. Compute: none.

## Results

| run | key numbers | reviewer verdict |
|---|---|---|
| gender_mechanism | G_S 1.018 [0.948, 1.090], G_I 0.997. Name movers attend more to IO on MIX: 9.9 +0.072, 9.6 +0.053, 10.0 +0.057, sum 0.182 [0.173, 0.192]. Direct path -0.039 logits. Sum of single-head shares 2.63; L11 n2926 alone 1.075. S-inhibition class Delta 1.684. | direction ready, shares not ready |
| gender_edges | EAP STD minus SAME 0.0224 [0.0171, 0.0278], positive in 79% of 72 groups. ACDC 0.0170 [0.0047, 0.0286]. EAP abs(1-F) 0.954. Edge L9H7 > L11 n2926 > logits in 81% STD, 7% SAME, 86% MIX. | ready with faithfulness caveat first |
| gender_names_models | 100 names: gap 1.255 [1.130, 1.382]. L11 n2926 absolute drop 0.002 on SAME, 0.261 on MIX. GPT-2 medium 0.608 [0.516, 0.701], Pythia-410M 0.486 [0.398, 0.575], Pythia-1.4B 0.230 [0.144, 0.312]. M2 failed. | behaviour ready |
| lowact_weighted | L1 mean 0.0189, resample 0.0826; L5 mean 0.110. Top neuron share 0.456. All three pre-registered claims failed on CIs. | descriptive only |
| head_modes_gpt2 | 0 of 26 escape at 1,000 hits. Escapes at 200 and 2,000 hits are BOS against induction splits. | clear negative, drop |

Main criticisms of gender_mechanism:

1. Shares are not a decomposition. Use joint patches or path patching. Report ranks and absolute Delta, not "explains".
2. S2-only patches are confounded by an S1/S2 mismatch. MLP0@S2 (2.637), L5 n1319, L7 n3050 and L0 n1457 are not usable as gender shares.
3. Gender against name distance. A cross-gender name is also further in embedding space. The name control removes identity, not distance. This was the largest threat to the word "gender".
4. Head lists conflict. gender_edges: L3H6, L4H3, L5H10, L6H0, L7H3, L9H7, L11H1. gender_mechanism top: 9.7, 8.10, 7.3, 7.9.
5. With x labels, the S embedding effect is 0.701, not 1.018. Use one label convention.

Other points: "it shrinks with scale" rests on 4 models in 2 families; the 100 names were picked by the agent; ACDC is one seed, one tau, 16 groups.

Prior work second pass: arXiv 2605.22719 uses 29 first names and does not mention gender. MIB (2504.13151) builds IOI from first names with no gender control. "Mechanistic Investigation of Shortcuts in Text Classification" (CoNLL 2025) is the nearest framing.

## Deviations and bugs

- The reviewer checked if second_model.md duplication was fixed; it listed this as minor.
- The lowact literature section rested on abstracts. The "under 2%" Oikarinen and Weng figure was not verified.

## What we learned

The shortcut sits inside the Wang head circuit: S-inhibition heads and 9.7 carry gender to L11 n2926 and MLP11. Single-component shares overshoot and cannot be read as fractions. Head modes are closed as a negative after four rounds.

## Follow-ups

Ranked round-6 list and outcome:

1. gender_direction: cosine regression and a female-minus-male steering test. Ran.
2. gender_paths: joint S1 and S2 patches, path patching, cumulative curve. Ran.
3. gender_heads_reconcile: one rule for "gender head". Ran.
4. mib_ioi_gender: split MIB IOI by name gender. Ran.
5. gender_medium_heads: head and MLP patch in GPT-2 medium. Ran.
6. Optional: public name list, ACDC tau sweep. Not run.

Previous: [Review-Round-Four](Review-Round-Four). Next: [Review-Round-Six](Review-Round-Six).
