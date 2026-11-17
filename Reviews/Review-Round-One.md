# Review Round 1

## Summary

What: a harsh external review of the five round-1 runs against paper.md and ledger claims C1 to C19.
Verdict: the writer walk does not trace circuits, modes are not shown to be discrete, and head modes have no positive result.
Lesson: a local per-reader 90% cut rule is the single design flaw behind two failures.

Status: refuted (for the walk and mode claims) | Ledger IDs: C1 to C19, C20, C21, C22, C23, C24 | Round: 1 | Date: 2026-11-16 (file date)

## What we set out to do

The review read the run docs and pre-registrations of induction_trace, ioi_trace, rotation_basis, sampling_lowact and continuity_modes. It asked which claims the evidence supports. It also asked what the strongest paper story is. The reviewer did not rerun cells. No number in the review is independently reproduced. Prior-work citations came from memory and were not checked by web search.

## Hypothesis

The review did not test a hypothesis. It checked these run claims: the stream-writer walk traces induction and IOI circuits; per-writer cuts are basis-free; low activations carry signal; neuron and head modes are discrete.

## Experiment design

Source: docs/thesis/runs/review_round1.md. Inputs: five run writeups, their pre-registrations, docs/draft paper text and the ledger. Method: read-only critique. No forward passes.

## Implementation

A reviewer agent read each writeup and compared it with its pre-registration. It listed cross-cutting problems, per-run problems, the supported claims and a ranked follow-up list. Compute: none.

## Results

Cross-cutting problems:

| problem | detail |
|---|---|
| two attn-only-2l models | induction_trace used `NeelNanda/Attn_Only_2L512W_C4_Code` (8 heads, LN). continuity_modes used `callummcdougall/attn_only_2L_half` (12 heads, no LN). Results cannot be pooled. |
| unverified port | Every circuit result rests on a plain-torch port. GPT-2 matches HF logits to 1.7e-4. The attn-only model has no external reference. |
| 90% keep rule | No absolute floor, so a tiny negative mass forces a writer in (L0H7 at -0.005). Local per reader, so the union fills the model (IOI, 84% of nodes). |
| weak control | Random matched-count masks drop the critical node L1H6 most of the time. |

Per-run verdicts:

| run | main criticism | reviewer verdict |
|---|---|---|
| induction_trace | Ground-truth threshold 0.3 calls L0H0 (score 0.19) a false positive; at 0.15 precision is 0.5. A trivial circuit (drop 7 non-induction L1 heads) beats the walk: RR top-1 0.722 and KL 0.324 against 0.465 and 0.799. NT walk keeps all 8 L1 heads. B2 is uninformative. | walk fails; A1 is not a clean method failure |
| ioi_trace | Walk keeps 144 of 144 heads and 82 to 84% of nodes. It beats random masks in 0 of 16 groups. AtP recovery (top 26 recall 0.731) is prior work. Zero ablation was not run. | refutation solid |
| rotation_basis | P1 and P2 are mathematical facts (agreement 1.4e-13 is a unit test). The identity basis gives the lowest per-dimension KL of 11 bases; this was not pre-registered. n is 7 neurons, one layer. | methods check only |
| sampling_lowact | Median mean-ablation KL per neuron is 4.6e-5 nats, near the noise floor. Low plus high shares sum to 1.07 to 1.11. IG on loss is scored by KL. | ambiguous |
| continuity_modes | Shuffle and single Gaussian nulls are too weak. Mixture null gives 54% / 86% / 88% at or above the null median. 42 of 255 L1 pairs and 24 of 173 L5 pairs are disconnected in the kNN graph. Layer 1 result is a degenerate rule (infinite q95). | not discrete; layer 1 undecided |

Supported with adequate controls: a neuron's modes cannot have separate downstream functions (act * W_out argument plus C11); mean-baseline writer splits of GPT-2 neurons are dense (C12 to C15); per-writer cuts are basis-free; local per-reader cuts do not compose into a circuit.

Not supported: head modes escape the one-channel limit; modes are discrete; the writer walk traces circuits.

## Deviations and bugs

- induction_trace took 2 hours although the rule was "stay local unless a cell exceeds 45 minutes". Each cell met the rule.
- ioi_trace: the pre-registered secondary zero ablation was not run.
- sampling_lowact: the notebook had a recovery cell without %%time and a double layer-1 pass.

## What we learned

The walk failed because of the cut rule, not because of the data. Per-reader thresholds union into the whole model. Random-mask controls were too easy to pass. Several "passes" were artefacts or theorems. The reviewer judged the project a careful negative-results paper for a workshop or TMLR. A main-track paper would need one constructive result: a global walk that matches AtP and adds per-hit mode structure.

## Follow-ups

The ranked round-2 list, and what ran:

1. Global walk compared with AtP and EAP-IG on IOI and induction. Ran as global_walk_ioi and global_walk_induction.
2. Fix the per-sign rule with an absolute floor and KL edge scores. Folded into the global walk runs.
3. Head modes on GPT-2 heads with several mechanisms. Ran as head_modes_gpt2.
4. TransformerLens cross-check (needs PJ approval).
5. Privileged-basis test with only the non-outlier subspace rotated. Ran as privileged_basis.
6. Continuity with density-matched nulls. Ran as continuity_v2.
7. sampling_lowact rerun on top-damage neurons with a noise floor and 32k tokens. Planned as lowact_rerun.
8. Measure k on InceptionV1 mixed4e. Ran as inception_k.

Next: [Review-Round-Two](Review-Round-Two). Story arc: [Paper-Drafts](Paper-Drafts).
