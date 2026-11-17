# Program timeline

The program ran in rounds. Each round had pre-registrations, runs by several agents, and a review. The review set the next round. Dates come from the ledger.

## Round 0: modes and GPT-2 writer runs (C1 to C19, up to 2026-11-15)

The start was the TARA idea: cluster per-hit Hadamard vectors into modes, and trace circuits through the modes. We tested it on InceptionV1 `mixed4e:55`, attention heads in attn-only-2l, and Gemma 3 embedding dimensions (C1 to C7). Hariom's notes of 2026-11-14 showed that a per-dimension cut over the residual stream depends on the basis (C8). So we moved to a per-writer split. The Goodfire posts gave us causal metrics: KL against random and bottom controls. On GPT-2 small, mode ablation failed (C10, C11), and modes were not compact (C12 to C14). Analysis showed why: a neuron writes `act * W_out`, so its modes cannot have separate functions. The side finding that sparse-input neurons cause more damage (C15 to C19) held only for GPT-2 layer 1. Pages: [Exp-mixed4e-55-modes](Exp-mixed4e-55-modes) to [Exp-weight-confounders](Exp-weight-confounders), see [Claims-Ledger](Claims-Ledger).

## Round 1: writer walk for circuits (C20 to C24, 2026-11-15 and 2026-11-16)

The question: can a walk over the exact writer split trace circuits without supervision? Five agents ran a local walk on induction and IOI, a rotation check, a sampling and low-activation test, and a continuity test of modes. The local 90% rule filled the model, and the nulls were too weak. The rotation check passed, and low activations carried signal. Pages: [Exp-induction-trace](Exp-induction-trace), [Exp-ioi-trace](Exp-ioi-trace), [Exp-rotation-basis](Exp-rotation-basis), [Exp-sampling-lowact](Exp-sampling-lowact), [Exp-continuity-modes](Exp-continuity-modes). Review: [Review-Round-One](Review-Round-One).

## Round 2: global walk, head modes and basis (C25 to C31, 2026-11-16)

The review asked for a global importance score, fair nulls, and tests of the basis and image sparsity claims. A laptop crash killed the first attempt before any results; the pre-registrations were kept. The global walk matched AtP on heads but lost on F. Freezing only LN (GW-LN) won, but post hoc. Head modes crashed after 1 of 13 heads. InceptionV1 sparsity came from exact zeros. The low-activation rerun was blocked by compute. Pages: [Exp-global-walk-ioi](Exp-global-walk-ioi), [Exp-global-walk-induction](Exp-global-walk-induction), [Exp-head-modes-gpt2](Exp-head-modes-gpt2), [Exp-inception-k](Exp-inception-k), [Exp-lowact-rerun](Exp-lowact-rerun), [Exp-continuity-modes](Exp-continuity-modes), [Exp-privileged-basis](Exp-privileged-basis). Review: [Review-Round-Two](Review-Round-Two).

## Round 3: confirmations (C32 to C35, 2026-11-16)

Round 3 tested GW-LN on held-out prompts, and it failed at a 5% budget. The low-activation rerun ran on a Colab L4 (2.90 units) and passed. The outlier-dimension check was fixed. IOI neurons from the writer split were causal, and round-2 comparisons held over 3 seeds. A post hoc split showed that L11 n2926 acts through a gender cue. Head modes crashed again. Pages: [Exp-frozen-ln-confirm](Exp-frozen-ln-confirm), [Exp-lowact-rerun](Exp-lowact-rerun), [Exp-privileged-basis](Exp-privileged-basis), [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds), [Exp-head-modes-gpt2](Exp-head-modes-gpt2). Review: [Review-Round-Three](Review-Round-Three).

## Round 4: the gender shortcut (C36 to C38, 2026-11-16 and 2026-11-17)

The gender cue became a pre-registered claim. GPT-2 small scores IOI higher on mixed-gender pairs, and node-level circuits absorb the shortcut. The low-activation claim held for 3 ablation types, and replicated in GPT-2 medium. The IOI neuron claim failed in GPT-2 medium. Pages: [Exp-ioi-gender](Exp-ioi-gender), [Exp-lowact-baselines](Exp-lowact-baselines), [Exp-second-model-lowact](Exp-second-model-lowact), [Exp-second-model-ioi-neurons](Exp-second-model-ioi-neurons). Review: [Review-Round-Four](Review-Round-Four).

## Round 5: mechanism and scope (C39 to C42, C27 final, 2026-11-17)

Round 5 traced the gap with patching, tested edge-level methods, new names and other models. The effect-weighted low-activation share failed, and head modes were dropped as a positive claim. The review named name similarity as the main threat. Pages: [Exp-gender-mechanism](Exp-gender-mechanism), [Exp-gender-edges](Exp-gender-edges), [Exp-gender-names-models](Exp-gender-names-models), [Exp-lowact-weighted](Exp-lowact-weighted), [Exp-head-modes-gpt2](Exp-head-modes-gpt2). Review: [Review-Round-Five](Review-Round-Five).

## Round 6: closing the blockers (C43 to C47, 2026-11-17)

Round 6 showed the gap comes from gender, not name similarity. Path patching split the gap into context and readout parts. One rule fixed the gender-head list. The MIB benchmark has the shortcut, diluted in its mean. GPT-2 medium has no context path. The reviewer said the paper can now be written. Colab balance after the round was 186.73 units. Pages: [Exp-gender-direction](Exp-gender-direction), [Exp-gender-paths](Exp-gender-paths), [Exp-gender-heads-reconcile](Exp-gender-heads-reconcile), [Exp-mib-ioi-gender](Exp-mib-ioi-gender), [Exp-gender-medium-heads](Exp-gender-medium-heads). Review: [Review-Round-Six](Review-Round-Six). Story: [Paper-Drafts](Paper-Drafts).
