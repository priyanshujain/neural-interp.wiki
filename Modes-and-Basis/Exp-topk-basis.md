# Exp-topk-basis: top-k sparsity in the trained and a rotated basis

## Experiment details

| field | value |
|---|---|
| plan item | P3 |
| ledger id | C49 |
| run date | 2026-11-18 |
| hardware | Mac, Apple M3 Pro (Mac15,6), 36 GB memory, MPS |
| wall time | 11 min (676 s run, checks at 09:46, done 09:56) |
| source | docs/thesis/runs/topk_basis.md |

## Goal

Top-k methods keep only the k most active units per token and drop the rest. We ask if this works because of the neuron basis. If the trained basis is privileged, it should keep the model output with fewer units than a rotated basis.

## Hypothesis

Pre-registered pass rule, quoted from ledger C49:

> the trained basis has at most half the KL of the rotated basis at k 8%.

Definitions fixed before the run:

- Exact symmetry: `a' = R a` after GELU and `W_out' = W_out R^T`. Each layer gets its own Haar rotation, 3 rotation seeds. A float64 check comes first; an error above 1e-9 stops the run.
- The rotated mean is `R` times the trained mean, so both bases ablate to the same point.
- k is 61, 154 and 246 units (2%, 5%, 8% of 3,072). Units are ranked by |a minus mean|.
- The ablation runs in all 12 layers at once, so later layers see the ablated stream.
- KL is KL(clean || ablated) per token, averaged over all tokens. The rule uses the mean KL over the three seeds.

## Setup

- Model: GPT-2 small, all 12 MLP layers.
- Data: WikiText-103, 128-token windows, 80/20 split by document with seed 0 (as `rotation_tail`). Unit means from 800 fit windows. KL and loss from 400 held-out windows (51,200 tokens).
- Conditions: top k, random k and bottom k, in both bases.
- Reference: clean loss 4.08. All units mean-ablated: KL 4.73, loss 8.73.

## Implementation

The float64 symmetry check passes. Logit error against HF 2.1e-12, activation error 1.6e-14, orthogonality error 2.7e-15.

Code: playground/topk_basis/run.py. Outputs: playground/topk_basis/summary.json, checks.json, means.npy, meanall.npz, and one npz of per-token KL and loss per condition (for example rot_s1_top_k246.npz).

## Results

Verdict: fail. At k 8% the trained KL is 0.61 of the rotated KL. The rule needs at most 0.5.

Mean KL. Rotated values are the mean of three seeds.

| k | trained top | rotated top | ratio | trained random | rotated random | trained bottom | rotated bottom |
|---|---|---|---|---|---|---|---|
| 61 (2%) | 2.84 | 4.15 | 0.68 | 4.66 | 4.76 | 4.73 | 4.73 |
| 154 (5%) | 2.43 | 3.69 | 0.66 | 4.51 | 4.46 | 4.73 | 4.73 |
| 246 (8%) | 2.00 | 3.28 | 0.61 | 4.38 | 4.30 | 4.72 | 4.74 |

Loss with the top 246 units: 6.16 in the trained basis, 7.22 to 7.38 in the rotated bases. Rotated KL at k 8% spans 3.19 to 3.38 over seeds. The trained basis is better at every k. Top k beats random k and bottom k in both bases.

Review findings (docs/thesis/runs/review_day_one.md):

- All KL values were recomputed from the per-token npz files and match. Against the most favourable seed, the k 8% ratio is 0.625, so no single seed passes.
- Damaged model caveat. The all-layers ablation breaks the model in both bases. Trained top k at 8% still gives KL 2.0 and loss 6.16 against a clean 4.08. At k 8% the trained basis recovers only 58% of the KL gap to full ablation, and the rotated basis 31%. Errors compound over 12 layers. So "the trained basis helps by about 40%" describes a broken model, not the regime in which Goodfire-style top-k works. A per-layer ablation could move the ratio either way. The all-layers choice was fixed before the run, so the verdict stands.
- Random k and bottom k sit near full ablation in both bases. They show that the top-k selection matters, but say nothing about the basis.
- The reviewer prefers a per-layer variant over more models as a follow-up.
- The definitions note came before the run (09:43 note, 09:45 code, 09:46 checks).

## What we learned

The paper cannot say that top-k sparsity needs the neuron basis. The trained basis gives about 40% less KL, a consistent effect over seeds, but below the pre-registered factor of 2. This matches the small trained-basis edge in [Exp-rotation-basis](Exp-rotation-basis) and [Exp-privileged-basis](Exp-privileged-basis), and the near-null tail result in [Exp-rotation-tail](Exp-rotation-tail). We do not run the GPT-2 medium and Pythia follow-up.
