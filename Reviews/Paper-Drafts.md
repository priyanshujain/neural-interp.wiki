# Paper Drafts

## Summary

What: two paper drafts. Draft 1 is about neuron modes and dense inputs. Draft 2 is about a gender shortcut in IOI.
Verdict: the story moved from "modes do not decompose computation" to "a dataset shortcut that circuit methods absorb".
Lesson: the paper followed the evidence that survived six reviews, not the original premise.

Status: supported (Draft 2 is the current story) | Ledger IDs: C1 to C47 | Rounds: before round 1 (Draft 1), after round 6 (Draft 2) | Date: Draft 1 dated 15 November 2026; both files 2026-11-16 (file date)

## What we set out to do

The project started from mode clustering of neurons (PURE, SPICE style). The goal was to split a polysemantic neuron into modes by the causes of each firing, with an exact writer split.

## Hypothesis

Draft 1 (docs/draft/paper_v1_modes.md, "One Signal, Many Causes") made three claims:

1. A neuron has no separate output channel per mode.
2. Neuron inputs in language models are dense, unlike image models.
3. In early GPT-2 layers, neurons with concentrated inputs matter more.

Draft 2 (docs/draft/paper.md, "The other gender: a name shortcut in GPT-2 small on the IOI task"; the file header says "Draft 3") claims that GPT-2 small uses name gender on IOI, and that circuit methods credit this shortcut.

## Experiment design

Draft 1: GPT-2 small and Pythia-160m, about 1 million words of WikiText-103, 80/20 document split. Net-fidelity `k` over the top 200 firings. Damage by mean ablation and a first-order estimate (Spearman 0.76 on 296 neurons). Partial Spearman with a pass mark of -0.2.

Draft 2: GPT-2 small IOI prompts, a 30-name and a 100-name list, SAME and MIX sets, 72 groups, paired name swaps, path patching, AtP, GW-LN, EAP-IG, EAP and ACDC, MIB IOI, and three more models.

## Implementation

Draft 1 rests on the exact writer split: `pre-activation = constant + sum over writers w of c_w`, with LN scale held fixed and a mean baseline `d_w = c_w - average(c_w)`. Draft 2 keeps the split only as the origin story (section 3) and uses standard patching and attribution for its main claims. Figures for Draft 2 are in docs/draft/figures/ and come from docs/draft/figures/make_figures.py.

## Results

Draft 1 key numbers:

| claim | number |
|---|---|
| mode ablation against random groups | 7 of 7 neurons look like random groups; neuron 79 ratio 3.38 against 3.34 |
| writers to cover 90% of upward push, GPT-2 L1 | 483 to 818 of 3,099; 380 to 600 after mean removal |
| median k, typical neuron | GPT-2 L1 236, L5 1,574; Pythia L1 382, L5 1,834 |
| neurons with k of 50 or less | GPT-2 L1 5.2%, L5 0.13%; Pythia 1.9%, 0.03% |
| partial Spearman, GPT-2 L1 | -0.35 (estimate), -0.25 (real removal) |
| partial Spearman, GPT-2 L5 | -0.17, missed |
| partial Spearman, Pythia L1, L5 | -0.05, 0.00 |

Draft 2 key numbers:

| claim | number |
|---|---|
| clean LD, 30 names | MIX 3.814 against SAME 2.802 |
| gap, 100 names | 1.255 |
| paired S swap G_S, 30 names | 1.018 [0.948, 1.090] |
| context and readout split, GPT-2 small (post hoc) | about 57% context, 43% readout |
| other models | GPT-2 medium 0.61, Pythia-410M 0.49, Pythia-1.4B 0.23 |
| MIB IOI | 16% of test items mix genders; gap present, mean moves little |
| origin lead | 6 GW-LN neurons remove 0.288 [0.252, 0.326] of LD |

![Behaviour figure from Draft 2](images/behaviour.png)

## Deviations and bugs

Draft 1 claims that later work broke or changed:

- "Unlike in image models, where a few inputs dominate": inception_k (round 2) found median k 122 in mixed4e. Only mixed4e:55 was sparse. Draft 1 itself listed "did not measure k on an image model" as a limitation.
- Section 4.2 mode test used heavily overlapping writer sets (495 of 596 on one neuron). Draft 2 keeps it in Appendix D.2 and notes the source is ledger entry C11.
- The concentrated-input finding (C16 to C19) does not appear in Draft 2.
- Draft 1 cites SPICE; review round 2 could not find it at the time.

## What we learned

Why the story changed, round by round:

1. Round 1 confirmed the one-channel argument but found the writer walk fails on IOI. The reviewer called the project a careful negative-results paper.
2. Round 2 showed GW is AtP with frozen parts, and inception_k falsified the image against language contrast of Draft 1.
3. Round 3 killed the frozen-LN headline. The IOI neuron L11 n2926 turned out to act only on mixed-gender prompts. This post hoc look became the new lead.
4. Rounds 4 to 6 tested the gender shortcut under pre-registration, located a path in GPT-2 small, ruled out name similarity and found the shortcut in MIB.

Draft 2 moves every non-gender result to Appendix D: low activations, neuron modes, head modes, frozen LN, the coordinate system and the writer walk. It adds recommendations for IOI-style datasets and a ledger summary C1 to C47. It follows the round-6 writing constraints: name the list beside each gap value, lead the mechanism with the context and readout split, and write "we found no prior report".

## Follow-ups

Draft 2 lists limitations it does not test: no circuit rerun on SAME data alone, no MIB circuit rescoring, one steering split, mechanism for GPT-2 small only, a non-exhaustive literature search. Review history: [Review-Round-One](Review-Round-One), [Review-Round-Two](Review-Round-Two), [Review-Round-Three](Review-Round-Three), [Review-Round-Four](Review-Round-Four), [Review-Round-Five](Review-Round-Five), [Review-Round-Six](Review-Round-Six).
