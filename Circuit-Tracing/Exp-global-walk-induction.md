# Does a global cut find the induction circuit better than attribution patching?

We ask if a global ranking of edges recovers the known induction circuit in two models, and compare it with attribution patching (AtP) at the same number of kept parts. The global gradient walk (GW-grad) had lower KL from the full model than AtP at every pre-registered budget in both models. For example, in GPT-2 small with 20 kept heads, KL was 3.54 nats for GW against 9.77 for AtP. But the walk missed the absolute recovery bars, and 3 of 8 pre-registered tests passed. In the 2-layer model, a hand-built circuit with only the induction head was more faithful than any global edge set of equal size.

## Background

An induction head is an attention head that completes repeated text. At a token A that appeared earlier as "A B", it attends to that earlier B and predicts B. It needs a previous-token head in an earlier layer. A previous-token head attends from each position to the position before it. The induction head reads the previous-token head output through its key input. This link is a key composition: the pair (previous-token head, induction head).

The earlier experiment [Exp-induction-trace](Exp-induction-trace) traced this circuit with a local walk. A writer is any part that adds a vector to the residual stream (the running sum of all layer outputs): the token embedding, an attention head or an MLP layer. A reader is the input of a later part: the final logits, or the query (q), key (k) or value (v) input of a head. An edge is one (writer, reader) pair. The local walk kept, for each reader, the writers that make up 90% of the positive and 90% of the negative contribution. It kept the induction head L1H6 (layer 1, head 6), but its composition precision was 0.25 against a bar of 0.5. The negative-sign rule kept writers with contributions near zero. On natural text it kept all 8 layer-1 heads. A related IOI (indirect object identification) run showed that local cuts fill the model, so importance must be ranked globally.

Terms used on this page:

- Task: repeated random tokens (RR). Each sequence is a BOS (beginning of sequence) token, then 50 random tokens, then the same 50 tokens again. Only the second half is scored, where an induction head can predict every token.
- Metric: mean log-probability of the true next token over the scored positions.
- Mean ablation: replace a part's output with its mean output over the fit set (the 200 sequences that give scores, see Exact settings).
- Kept model: every edge outside the kept set is mean-ablated on that reader only. The other readers still see the real writer output.
- Faithfulness: the mean KL (Kullback-Leibler) divergence of the kept model's next-token distribution from the full model's distribution, in nats, on test sequences. Lower is more faithful.
- AtP: a first-order estimate of the effect of an ablation, from the gradient of the metric. It needs one forward and one backward pass.
- Frozen LayerNorm (LN): LayerNorm divides by a scale that depends on the input. Frozen LN fixes that scale to its value in the clean run, so each reader input splits exactly into a sum over writers.
- Ground truth: heads with an induction score or previous-token score (mean attention to the expected position) above a threshold. Thresholds are 0.3 (primary) and 0.15.
- Recall: the share of true heads or compositions that a method predicts. Precision: the share of predictions that are true.

## Question and prediction

Hypothesis: a global cut ranks the true induction circuit above other edges, and is at least as faithful as AtP at a matched budget.

attn-only-2l (a 2-layer, attention-only model with 8 heads per layer), with N kept edges:

- Recovery (A1): GW-grad at N = 10 has head recall 1.0, head precision at least 0.5, composition recall 1.0 and composition precision at least 0.5, at both thresholds. This tests if the top edges are the circuit and nothing else.
- Faithfulness against AtP (A2): GW-grad KL is at most 1.1 times AtP-edge KL at two or more of N = 10, 20 and 40. This tests if the global walk keeps parts that matter at least as well as the standard method.
- Faithfulness against a hand-built circuit (A3): GW-grad at N = 41 has lower KL than the trivial model (a hand-built circuit, defined in Method), with the upper bound of the paired 95% confidence interval (CI) below 0. This tests if the search finds a better small circuit than the obvious one.
- Fixed local walks (A4): two repaired local rules (LF and LKL, defined below) each meet the A1 bars. This tests if a small fix to the old rule is enough.

GPT-2 small (12 layers, 12 heads per layer, 144 heads), with k kept heads:

- Head recovery (G1): at k = 20, recall of induction plus previous-token heads is at least 0.8, and at least AtP-node recall minus 0.1. AtP-node scores whole heads and AtP-edge scores single edges (both defined in Method).
- Composition recovery (G2): precision at R is at least 0.5 and at least the AtP baseline. R is the number of true compositions. Precision at R is the share of true compositions among the top R ranked pairs.
- Node faithfulness (G3): with 20 heads kept, GW KL is at most 1.1 times AtP-node KL.

## Method

1. We scored every edge in three ways. The r1 score is the split score of the earlier run. The grad score is the frozen-LN gradient read: the writer's change from its mean, divided by the frozen LN scale, multiplied by the LN weight, projected through the reader head's query, key or value weights, then multiplied by the gradient of the metric at that input. Its unit is nats of the metric. The kl score is the exact KL when only that one edge is mean-ablated.
2. We applied six cut rules:
   - GW-grad: keep the global top N edges by absolute grad score.
   - GW-r1: for a head input, the writer's share of that reader's total absolute r1, times the head's absolute r1 at the logits. Keep the global top N. This changes only the cut rule compared with the earlier run.
   - GW-kl: as GW-r1, with kl scores.
   - LF (local, floor): the old 90% per-sign rule, but keep the negative side only if its mass is at least 5% of the positive mass. This targets the near-zero negative writers of the earlier run.
   - LKL (local, KL): the 90% rule on kl scores. They are all non-negative, so no sign split.
   - AtP-edge: the absolute mean gradient of the metric with respect to a mask on each edge, with live LN. Keep the global top N.
3. In attn-only-2l, the candidates were 258 edges: 18 logit edges, plus 8 layer-1 heads times 3 inputs times 10 writers. A predicted induction head is a layer-1 head with a kept logit edge. A predicted composition is a (layer-0 head, layer-1 head) pair with a kept key edge and a kept logit edge for the layer-1 head.
4. The trivial model keeps L1H6 with its 30 input edges, plus the 11 logit edges of L1H6 and the 10 writers (41 edges, derived: 30 + 11). It drops the other 7 layer-1 heads. It is the obvious circuit, and it shows if the search beats a hand guess.
5. In GPT-2 small, writers into layer l were the embedding, every head below l and one writer per MLP layer below l. Readers were the logits and the q, k and v of all 144 heads. GW ranks a head by its first appearance in the sorted edge list, as writer or reader. AtP-node scores each head directly: the absolute dot product of its output change from the mean with the metric gradient, summed over positions. For compositions, GW ranks key edges between heads by absolute grad score. The AtP baseline ranks a pair by the product of the two AtP-node scores.
6. For G3 we kept 20 heads and mean-ablated the other 124 heads. MLPs and embeddings stayed. A random 20-head set is the control: it shows how much KL any 20 heads give.
7. We also reported natural text (WikiText-103, on the earlier run's split) for attn-only-2l, with no threshold.

Exact settings:

- Data: 200 RR sequences for fit (seed 0) and 200 for test (seed 1). GPT-2 tokens drawn uniformly from ids 1000 to 49999.
- Bootstrap: 1,000 resamples over test sequences, seed 0, 95% percentile intervals.
- GPT-2 random control: 100 draws, seed 0, at k = 20 only.
- GPT-2 ground truth: induction score is the mean attention from position i to i - 49. Previous-token score is the mean attention from i to i - 1, over positions 2 to 100.

## Results

| Test | Result |
|---|---|
| Recovery, GW-grad at N = 10 (A1) | fail: composition precision 0.333 at threshold 0.3 |
| Faithfulness against AtP-edge (A2) | pass: 3 of 3 budgets |
| Faithfulness against trivial model (A3) | fail: GW-grad worse by 0.185 nats |
| LF recovery (A4) | pass |
| LKL recovery (A4) | fail: adds L1H7 |
| GPT-2 head recall at k = 20 (G1) | fail: 0.593, above AtP 0.370 |
| GPT-2 composition precision at R (G2) | fail: 0.393, above AtP 0.104 |
| GPT-2 node KL at k = 20 (G3) | pass: 3.54 against 9.77 nats |

### In attn-only-2l, GW-grad is more faithful than AtP-edge at every pre-registered budget

| Kept edges | GW-grad KL (nats) | AtP-edge KL (nats) |
|---|---|---|
| 10 | 1.397 [1.365, 1.429], 95% bootstrap CI | 1.702 [1.663, 1.740] |
| 20 | 0.472 [0.458, 0.487] | 0.566 [0.553, 0.580] |
| 40 | 0.503 [0.486, 0.518] | 0.747 [0.730, 0.763] |

GW-grad has the lower KL at all three budgets, so A2 passes. KL does not fall from 20 to 40 edges for either method.

![KL against kept edges for three cut rules](images/global_walk_induction_kl_curve.png)

The curves go up and down as edges are added, and the trivial circuit (star) is below all three at 41 edges. More kept edges can raise KL. The sources give no cause for this. The curves differ in rank: AtP-edge has lower KL than GW-grad at 15 and 100 edges. At 258 edges every curve is 0 (not shown).

### No global edge set of 41 edges beats the trivial circuit

The trivial model has KL 0.324 [0.312, 0.335] nats. GW-grad at 41 edges has 0.509 [0.492, 0.524]. The paired difference is +0.185 [0.177, 0.192], so A3 fails. The other methods at 41 edges are also worse: AtP-edge 0.747, GW-r1 0.799, GW-kl 0.691.

### The floor fixes the local walk, the KL rule does not

LF keeps 9 edges, all on L1H6: its logit edge and its inputs. Its compositions are (L0H0, L1H6) and (L0H3, L1H6), with precision 1.0 at threshold 0.15 and 0.5 at 0.3 (derived from the pre-registered truth sets). So LF passes. Its KL is 1.455 [1.426, 1.488]. GW-grad at 9 edges picks the same set. AtP-edge at 9 edges has KL 1.702. LKL keeps 25 edges and adds L1H7 as a head, so its head precision is 0.5 and it fails. LKL KL is 0.744 [0.722, 0.768], against 0.525 for GW-grad and 0.522 for AtP-edge at 25 edges.

### On natural text, no global method keeps the induction head

At N = 10 to 41, no global method keeps the L1H6 logit edge. At 41 edges the KL is 2.204 (GW-grad), 2.027 (AtP-edge), 1.808 (GW-r1) and 1.498 (GW-kl) nats. The trivial model has 1.221 [1.200, 1.240]. LF keeps 135 of 258 edges and LKL keeps 127, so the local walks fill most of the model again on natural text.

### In GPT-2, GW finds induction heads but few previous-token heads

At threshold 0.3 the ground truth has 15 induction heads: L5H0, L5H1, L5H5, L6H9, L7H2, L7H10, L8H1, L9H6, L9H9, L10H0, L10H1, L10H6, L10H7, L11H9, L11H10. It has 12 previous-token heads: L2H2, L2H3, L2H5, L2H9, L3H2, L3H3, L3H6, L3H7, L3H8, L4H11, L5H6, L6H8. That gives 27 target heads and R = 173 true compositions.

| Method, k = 20 | Induction heads found (of 15) | Previous-token heads found (of 12) | Recall | Precision |
|---|---|---|---|---|
| GW | 13 | 3 | 0.593 | 0.80 |
| AtP-node | 9 | 1 | 0.370 | 0.50 |

GW recall is above AtP recall but below the 0.8 bar, so G1 fails. At k = 40, GW recall is 0.778 (all 15 induction heads, half the previous-token heads) and AtP-node recall is 0.704.

### In GPT-2, GW ranks compositions better than AtP but below the bar

GW precision at R = 173 is 0.393, against 0.104 for the AtP product, so G2 fails on the 0.5 bar. At threshold 0.15 the values are 0.403 and 0.150. Over all head-to-head key edges, the rank AUC (area under the ROC curve: the chance that a random true pair ranks above a random false pair) is 0.932 for GW and 0.823 for AtP. The top GW key edge is (L4H11, L5H1). L4H11 is the strongest previous-token head and appears 5 times in the top 15 GW pairs.

### In GPT-2, 20 GW heads are far more faithful than 20 AtP heads

| Kept heads | GW KL (nats) | AtP-node KL (nats) |
|---|---|---|
| 10 | 10.31 | 13.67 |
| 20 | 3.54 [3.43, 3.65] | 9.77 [9.69, 9.86] |
| 40 | 0.489 [0.444, 0.538] | 1.294 [1.237, 1.358] |

GW has lower KL at every k, and G3 passes. A random 20-head set has median KL 13.06 nats (5th percentile 11.36, 100 draws), so both methods beat random heads.

## Worked example

Take GW-grad at N = 10 in attn-only-2l, on repeated random tokens. The ground truth at threshold 0.3 is previous-token head L0H3 and induction head L1H6. At 0.15 it adds L0H0. The top logit edge is L1H6 under every score: grad 6.76, AtP-edge 3.26 and kl 3.27 nats. So L1H6 is the only predicted induction head, and head recall and precision are both 1.0.

On the L1H6 key input, the top 10 edges include L0H0, L0H1 and L0H3. That gives three predicted compositions: (L0H0, L1H6), (L0H1, L1H6), (L0H3, L1H6). L0H1 enters with a key-edge grad of -1.85, opposite in sign to L0H0 and L0H3. At threshold 0.3 only L0H3 is true, so precision is 1 of 3 (0.333). At 0.15 it is 2 of 3 (0.667). The global rule ranks by absolute size, so a large negative writer counts as part of the circuit. AtP-edge, GW-r1 and GW-kl at N = 10 pass all A1 conditions.

## What this means

A global cut fixes the main failure of the local walk: it does not fill the model on repeated tokens. It also has lower KL than AtP at the pre-registered budgets, though not at every edge count (AtP-edge is lower at 15 and 100 edges, and on natural text at 41 edges). But edge-level circuits under per-reader mean ablation are a poor fit. A whole-writer keep (the trivial model) beats every sparse edge set, and on natural text no method keeps the induction head. In GPT-2 the gradient read finds induction heads well and previous-token heads poorly. The status of this claim is partly supported (3 of 8 tests). [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds) reruns these induction tests on 3 new seed pairs. [Exp-global-walk-ioi](Exp-global-walk-ioi) applies the global cut to IOI.

## Limits

- A1, A3, G1 and G2 fail. The run supports "better than AtP", not "recovers the circuit".
- GW-grad changes the cut rule and the score at the same time. Only GW-r1 isolates the cut rule.
- KL curves are not monotonic in N, so a result at one budget can flip at the next.
- On natural text, the method that keeps the induction head was not found.
- One fit and test seed pair only. The seed rerun is a separate experiment.
- The GPT-2 random control ran at k = 20 only, not at 10 and 40.
- A laptop crash killed the first attempt before any result was saved. The run restarted with the same code and pre-registration.

## Run details

- Date: pre-registration written and run on 2026-11-16 (ledger, round 2). The sources do not record total wall time.
- Hardware: the run doc records a shared GPU only, with no chip or memory. The GPT-2 random control took 26 minutes.
- Ledger id: C26, status partly supported (3 of 8 tests).
- Models: NeelNanda/Attn_Only_2L512W_C4_Code (plain-torch port) and GPT-2 small (HF transformers).
- Code: playground/global_walk_induction/ (attn.py, gpt2.py, attn_boot.py, build.py, cells_attn.py, cells_gpt2.py, run_nb.py). Figure data: playground/global_walk_induction/figdata/. Figure script: playground/global_walk_induction/plot_kl_curve.py.
- Notebooks: experiments/global_walk_induction/attn_only.ipynb and gpt2_small.ipynb.
- Run doc: docs/thesis/runs/global_walk_induction.md. Parent: [Exp-induction-trace](Exp-induction-trace).
