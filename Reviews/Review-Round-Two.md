# Review Round 2

## Summary

What: a harsh review of seven round-2 runs: global walks, head modes, low activations, continuity, privileged basis and InceptionV1 k.
Verdict: the writer walk is AtP with frozen parts; the frozen-LN advantage is post hoc; two runs gave nothing usable.
Lesson: an in-sample, one-seed post hoc win is not a claim until a held-out pre-registered test confirms it.

Status: partly supported | Ledger IDs: C25 to C31 | Round: 2 | Date: 2026-11-16 (file date)

## What we set out to do

Round 2 ran the round-1 follow-ups. The review checked whether the global walk adds anything to circuit tracing. It also checked if head modes give a positive mode result. The reviewer loaded saved arrays (faithfulness.npz, summary.json, head_9_9.json, inception_summary.json) to confirm they match the docs. The reviewer ran web searches on circuit discovery, head decomposition and PURE. No forward passes ran.

## Hypothesis

No own hypothesis. It judged each run against its pre-registration.

## Experiment design

Source: docs/thesis/runs/review_round2.md. Inputs: review_round1 and seven round-2 run docs.

## Implementation

Read-only review with saved-array checks and a web search. Compute: none.

## Results

| run | state | pre-registered verdict |
|---|---|---|
| global_walk_ioi | done | not supported (Q1 fail, Q2 pass) |
| global_walk_induction | done | 3 of 8 tests pass |
| privileged_basis | done | main claim pass, Q2 fail |
| inception_k | done | H1 fail, H2 pass, H3 fail |
| continuity_v2 | done | heads mostly continuous; L1 and L5 no valid null |
| head_modes_gpt2 | dead | 1 of 13 heads; nbclient AssertionError |
| lowact_rerun | blocked | not run, about 10 to 22 h of compute needed |

Main criticisms:

- GW is attribution patching with parts of the graph frozen. GW-LN is AtP with LN frozen. The exact writer split adds an identity check (3e-8), not a new score.
- The one positive signal is post hoc. Frozen LN beat AtP: IOI F_mean at 5% 0.984 [0.92, 1.05] against 0.870 [0.81, 0.92]; induction KL at N = 20 0.472 against 0.566; GPT-2 G3 KL 3.54 against 9.77. No run pre-registered it.
- IOI masks are chosen and scored on the same 240 prompts. One seed and one data draw everywhere.
- Per-reader mean ablation makes induction KL non-monotonic in N (0.472 at N = 20, 0.508 at 41, 0.665 at 60).
- EAP-IG F_mean 1.120 [1.08, 1.16] overshoots. On |1 - F|, GW-LN (0.016) beats EAP-IG (0.120); this reversal was not pre-registered.
- global_walk_ioi factor (a): with the same read direction, the global cut finds 18 of 26 Wang heads at k = 26 and the local cut finds 7 (p 0.15). This confirms known practice.
- global_walk_induction A3 fail: "keep L1H6 only" (KL 0.324) beats every 41-edge global set (GW-grad 0.509, AtP-edge 0.747). On natural text no global method keeps L1H6 at N up to 41.
- head_modes_gpt2: only head 9.9 ran. DPF keeps 1 mode at 2,000 hits and 4 at 200 hits. The k-means split follows dataset (Cramer V 0.876). S = 1.20 [1.17, 1.23], below 1.5.
- continuity_v2: heads 22% discrete [0.071, 0.404], n = 85 pairs from 8 units. The density gate refused L1 and L5 verdicts. 73 of 284 kept modes have no example.
- privileged_basis: the strongest clean result. Full rotation raises cut KL about 3.1 to 3.8 times. Fixing outlier dims removes 59% to 78% of the log effect; random dims 2% to 4%. Absolute KLs are tiny (6.7e-5 to 1.05e-4).
- inception_k: random mixed4e channels have median k 122 [63.5, 208.5]; 28% at k up to 50. Only mixed4e:55 is sparse (k 14.5). As a share of writers, InceptionV1 (0.17 to 0.22) is denser than GPT-2 (0.08 to 0.12). This falsifies a paper.md claim.

Publishable now: inception_k, privileged_basis after the D3 fix, global against local cut on IOI, A3 and natural-text failures. Not publishable: any head-mode, low-activation or discreteness claim, GW as a method, frozen LN as a confirmed claim.

## Deviations and bugs

- head_modes_gpt2: the background run crashed. Its summary said "running on the Mac", which was false.
- privileged_basis D3: the rotated-model check printed 21.67 because attention output weights were not rotated in the check code.
- All seven docs logged crash recovery as a deviation. No threshold moved after results.
- No paper named SPICE matched the paper.md citation at review time.

## What we learned

The walk is not a new method. Its value can only be in what the freeze reveals. Ratio faithfulness rewards overshoot. Matched-budget comparisons on non-monotonic curves can flip. Background runs that die silently cost a whole round.

## Follow-ups

Ranked round-3 list and outcome:

1. Frozen-LN attribution, pre-registered, held-out, three tasks. Ran as frozen_ln_confirm.
2. Finish head_modes_gpt2 and pre-register a within-dataset version. Died again in round 3.
3. lowact_rerun with a Shapley split on all 100 neurons. Ran.
4. Fix privileged_basis D3 and raise the outlier cap. Ran.
5. Ablate L11 n2926, L5 n1319, L6 n330; rank induction heads by summed |edge|. Ran as ioi_neurons_seeds.
6. Three data seeds for IOI and induction. Ran inside ioi_neurons_seeds.
7. Drop continuity work.

Previous: [Review-Round-One](Review-Round-One). Next: [Review-Round-Three](Review-Round-Three).
