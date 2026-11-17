# Exp: global_walk_induction

## Summary

- What: global and fixed local walks on induction circuits in `attn-only-2l` and GPT-2 small, against attribution patching.
- Verdict: partly supported, 3 of 8 tests pass. GW beats AtP on faithfulness but misses the recovery bars.
- Lesson: a hand-built trivial circuit beats every global edge set of equal size in the 2-layer model.

Status: partly supported | Ledger: C26 | Round: 2 | Date: 2026-11-16

## What we set out to do

Review round 1 items 1 and 2 asked for a global cut rule and a fix for the negative-sign rule. Round 1 ([Exp-induction-trace](Exp-induction-trace)) failed on composition precision. We tested a new cut rule against AtP at matched budgets, and we added GPT-2 small for a larger circuit.

## Hypothesis

Pre-registered, attn-only-2l:

- A1: GW-grad at N = 10 has head recall 1.0, head precision at least 0.5, composition recall 1.0, composition precision at least 0.5, at thresholds 0.15 and 0.3.
- A2: GW-grad KL at most 1.1 times AtP-edge KL at two of N = 10, 20, 40.
- A3: GW-grad at N = 41 beats the trivial model (paired CI upper bound below 0).
- A4: the fixed local walks LF and LKL each meet the A1 bars.

Pre-registered, GPT-2 small:

- G1: head recall at k = 20 at least 0.8, and at least AtP-node minus 0.1.
- G2: composition precision at R at least 0.5, and at least the AtP product.
- G3: GW node KL at k = 20 at most 1.1 times AtP-node KL.

## Experiment design

- Data: RR, BOS plus 50 tokens repeated once. Fit seed 0, test seed 1, 200 sequences each. GPT-2 tokens drawn from ids 1000 to 49999.
- Metric: mean log-probability of the true next token, mean ablation. Faithfulness by test KL.
- attn-only-2l: 258 candidate edges (18 logit edges, 8 heads x 3 inputs x 10 writers). Dropped edges are mean-ablated on that reader only, LN live.
- GPT-2: writers are embeddings, heads below, and one writer per MLP layer below. Readers are logits and q, k, v of 144 heads.
- Ground truth: attention scores, thresholds 0.3 (primary) and 0.15.
- Controls: trivial 41-edge model (attn-only), random 20-head sets (GPT-2, 100 draws, seed 0).
- Bootstrap: 1,000 resamples over test sequences, seed 0.

## Implementation

Edge scores: r1 (the round-1 split), grad (frozen-LN gradient read: the writer's mean-baseline change, divided by the LN scale, through W_Q, W_K or W_V, dotted with the metric gradient), and kl (exact KL when one edge is mean-ablated).

Cut rules:

- GW-r1: `|r1(w,R)| / sum_w' |r1(w',R)|` times `|r1(h, logits)|`, global top N.
- GW-grad: global top N by |grad|.
- GW-kl: GW-r1 with kl scores.
- LF: the round-1 90% per sign rule, negative side kept only if its mass is at least 5% of the positive mass.
- LKL: the 90% rule on kl scores.
- AtP-edge: |mean gradient of the metric with respect to a per-edge mask|, live LN.
- AtP-node (GPT-2): `|(z - mean z) . dmetric/dz|` per head, summed over positions.

Code: playground/global_walk_induction/attn.py, gpt2.py, attn_boot.py, build.py, cells_attn.py, cells_gpt2.py, run_nb.py, figdata/. Notebooks: experiments/global_walk_induction/attn_only.ipynb, gpt2_small.ipynb.

Compute: Mac on a shared GPU. The GPT-2 random control took 26 minutes.

## Results

| Test | Result |
|---|---|
| A1 GW-grad recovery, N = 10 | fail (composition precision 0.333 at 0.3) |
| A2 GW-grad KL vs AtP-edge | pass (3 of 3 budgets) |
| A3 GW-grad vs trivial | fail (worse by 0.185 nats) |
| A4 LF recovery | pass |
| A4 LKL recovery | fail (adds L1H7) |
| G1 GW head recall, k = 20 | fail (0.593, AtP 0.370) |
| G2 GW composition precision at R | fail (0.393, AtP product 0.104) |
| G3 GW node KL vs AtP-node | pass (3.54 vs 9.77) |

attn-only-2l, test KL in nats:

| N | GW-grad | AtP-edge |
|---|---|---|
| 10 | 1.397 [1.365, 1.429] | 1.702 [1.663, 1.740] |
| 20 | 0.472 [0.458, 0.487] | 0.566 [0.553, 0.580] |
| 40 | 0.503 [0.486, 0.518] | 0.747 [0.730, 0.763] |

- A1: GW-grad predicts (L0H0, L1H6), (L0H1, L1H6), (L0H3, L1H6). L0H1 enters through a large negative key gradient (-1.85). Precision 0.667 at 0.15 and 0.333 at 0.3. AtP-edge, GW-r1 and GW-kl at N = 10 pass A1.
- A3: trivial KL 0.324 [0.312, 0.335], GW-grad at 41 is 0.509 [0.492, 0.524], difference +0.185 [0.177, 0.192]. AtP-edge 0.747, GW-r1 0.799, GW-kl 0.691.
- A4: LF keeps 9 edges, all on L1H6, KL 1.455 [1.426, 1.488]. LKL keeps 25 edges with L1H7, KL 0.744 [0.722, 0.768].

KL curves are non-monotonic in N. Example GW-grad: 3.934 (N = 5), 0.472 (20), 0.665 (60), 0.453 (100). On natural text no global method at N = 10 to 41 keeps L1H6. The trivial model has KL 1.221 [1.200, 1.240] there.

GPT-2 small (threshold 0.3: 15 induction, 12 previous-token heads, R = 173):

- G1: GW finds 13 of 15 induction heads and 3 of 12 previous-token heads. AtP-node finds 9 and 1. At k = 40, GW recall is 0.778, AtP 0.704.
- G2: composition AUC 0.932 (GW) against 0.823 (AtP product). The top GW key edge is (L4H11, L5H1).
- G3: KL 3.54 [3.43, 3.65] for GW, 9.77 [9.69, 9.86] for AtP-node, random median 13.06. At k = 40: GW 0.489, AtP 1.294.

No figure exists for this run.

## Deviations and bugs

- A laptop crash killed the first attempt before any result. The run restarted from the same code and pre-registration.
- The GPT-2 random control ran at k = 20 only, not 10 and 40.
- No modes were computed, so no cluster report exists.

## What we learned

The global gradient walk is more faithful than AtP at every matched budget in both models. It still misses the absolute recovery bars. In the 2-layer model, keeping a whole writer is better than a sparse edge set: per-reader mean ablation punishes sparse edges. More edges can raise KL. In GPT-2 the walk finds induction heads well and previous-token heads poorly. The floor on the negative side (LF) fixes the round-1 false compositions.

## Follow-ups

- [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds): reruns A2, A3, A1 and G1 to G3 on 3 new seed pairs, and tests a summed-edge head ranking.
- [Exp-global-walk-ioi](Exp-global-walk-ioi): the same global idea on IOI.
