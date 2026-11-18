# Does a global importance score find the IOI circuit in GPT-2 as well as attribution patching?

We scored every part of GPT-2 small by its total effect on the IOI answer, with attention frozen. We call this score the global walk (GW). It finds the known IOI heads as well as attribution patching (AtP): 18 of 26 heads for both. But at a 5% budget the parts it keeps recover only 0.50 of the answer signal, against 0.87 for AtP. Freezing attention accounts for most of this gap, not the global cut. A variant that freezes only layer norm (LN) keeps 0.98 of the signal at 5%. The pre-registered claim did not cover this variant. All masks were chosen and scored on the same prompts.

## Background

The task is indirect object identification (IOI). A prompt names two people, then repeats one of them. The model must predict the other name. One prompt from this run:

> Then, Jane and Mike went to the store. Mike gave a ring to

The correct next token is " Jane", the indirect object (IO). " Mike" is the subject (S). The logit difference (LD) is the logit of IO minus the logit of S at the last position. Wang et al. (2022) found a circuit of 26 attention heads in GPT-2 small for this task. We call these the Wang heads. Name movers copy the IO name to the output. Negative name movers push against it. Their classes, as layer.head:

- Name mover: 9.6, 9.9, 10.0.
- Backup name mover: 10.10, 10.6, 10.2, 10.1, 11.2, 9.7, 9.0, 11.9.
- Negative name mover: 10.7, 11.10.
- S-inhibition: 7.3, 7.9, 8.6, 8.10.
- Induction: 5.5, 5.8, 5.9, 6.9.
- Duplicate token: 0.1, 0.10, 3.0.
- Previous token: 2.2, 4.11.

A writer is any unit that adds a vector to the residual stream at one token position. GPT-2 small has three writer types: the embedding, 144 attention heads and 36,864 MLP neurons (12 layers of 3,072). So each position has 37,009 writers. A writer's output is centered: we subtract its mean on ABC prompts. An ABC prompt uses three different names, so it carries no IOI answer. A reader is any later unit that takes the residual stream as input: a head, a neuron or the LD. The edge from a writer to a reader is the writer's centered output dotted with the reader's read direction. ABC example: "Then, Tom and Alice went to the office. John gave a kiss to".

Faithfulness (F) measures how much of the answer a kept set of writers carries. We keep the chosen writers live and set all other writers to their ABC mean. F is the LD of this pruned model divided by the LD of the full model. F = 1 means the kept set gives the full answer signal. F above 1 means the kept set gives a larger LD than the full model.

Attribution patching (AtP) is a standard first-order score. For each writer, it takes the centered output times the gradient of LD with respect to that output. The full gradient includes every path through attention and layer norm.

The parent experiment, [Exp-ioi-trace](Exp-ioi-trace), tested a local walk. That walk started at LD and, for each reader, kept the writers that carried 90% of that reader's input. It kept 83.8% of all writer nodes and all 144 heads. It did no better than random masks of the same size (0 of 16 groups above random). AtP kept 5% of nodes for F = 0.87. The conclusion was that importance must be global: a writer must be scored by its effect on LD, not by its share of one reader's input.

## Question and prediction

Claim: a global walk on the writer split finds the IOI circuit as well as AtP at the same node budget. The cut rule (global against local), not the read direction, explains the gap to the local walk.

Two pass criteria, both at a 5% budget:

- Faithfulness match (Q1): mean F of GW is at least mean F of AtP minus 0.05 (0.870 minus 0.05 = 0.820, derived). This tests whether GW keeps a set that carries the answer.
- Head match (Q2): the upper bound of the 95% bootstrap confidence interval (CI) of recall(GW) minus recall(AtP), at 26 heads, is at least 0. Recall is the number of Wang heads found. This tests that GW is not worse at finding the Wang heads.

The claim is supported only if both pass.

## Method

1. We reused the prompts of [Exp-ioi-trace](Exp-ioi-trace) unchanged. There are 8 templates, each in two name orders (ABBA and BABA, the order in which the two names and the repeat appear), so 16 groups.
2. We gave each writer at each position one score per group, with six methods. Each score method keeps the top writers by absolute score.
   - GW: centered output times the gradient of LD, with layer norm scale and attention patterns frozen at their clean values. This equals the sum over all readers of the edge into that reader times the reader's gradient. A neuron passes gradient back through its local GELU slope. A head passes gradient back through its value path only.
   - GW-LN: LN frozen, attention live (query and key paths included).
   - AtP: no part frozen.
   GW, GW-LN and AtP use the same formula. They differ only in the read direction, so they isolate that factor.
   - LOC (local cut): the same frozen read direction as GW, with the local cut rule of the parent run. For each reader and each sign, we sort writers by edge size. A writer's key is the share of that sign's mass before it. The writer's final key is the minimum over all readers, and we keep the smallest keys. GW against LOC isolates the cut rule.
   - EAP-IG (edge attribution patching with integrated gradients, node form): each writer output becomes m + g (out - m), with m the ABC mean. All gates g move from 0 to 1 together. The score is the mean gradient over 8 points. At the last point it equals AtP.
   - Greedy: start with all writers live. In 16 steps from 100% to 1%, recompute AtP under the current mask and drop the lowest writers.
3. Random masks copy the GW count per layer, writer type and position. They show the F that an unselected set of the same shape gets.
4. We measured F at budgets 1%, 2%, 5% and 10% of all writer nodes.
5. We measured head recall. We used each head at three role positions: END (last token), S2 (second mention of S) and S1+1 (token after the first S). We ranked these entries by score and took entries until 26 distinct heads appeared. A Wang head counts only at its role position: END for the movers and S-inhibition, S2 for induction and duplicate token, S1+1 for previous token. A hypergeometric test over 144 heads gives the p value.
6. Zero ablation (F_zero) sets the other writers to zero, not to the ABC mean. We report it as a secondary metric.
7. We checked the GW identity numerically and compared our AtP with the AtP of the parent run.

Exact settings:

- Model: GPT-2 small, plain PyTorch port of the Hugging Face weights. Its logits match Hugging Face within 1.7e-4.
- Prompts: 15 clean prompts per group (240 total), 40 ABC prompts per group (640 total), prompt seed 0. Each prompt starts with `<|endoftext|>`.
- Random masks: 20 seeds per group per budget, torch seed 1000 times group plus budget index.
- F CIs: bootstrap over the 16 groups, 10,000 resamples, seed 0.
- Recall difference CIs: bootstrap over groups, 2,000 resamples, seed 0, rankings recomputed per resample.
- Greedy recall key: number of pruning steps a writer survived, ties broken by its last absolute AtP score. We fixed this rule before we saw recall.
- LOC: writers with no positive share in any reader get the last rank. On group 0 this held for 8% of head entries and 16% of neurons.

## Results

### Checks pass

The GW score equals the sum of edge times reader gradient to 3e-8 on group 0. Our AtP equals the parent run's AtP to 1.4e-6. So the scores are the ones the method defines.

### GW fails the faithfulness match, but passes the head match

![Left: faithfulness against node budget for seven methods (dashed line: F = 1). Right: Wang heads among the top 26 heads per method (dashed line: all 26).](images/global_walk_ioi_faithfulness_recall.png)

The left panel shows GW below AtP at every budget, and GW-LN and EAP-IG above AtP. The right panel shows GW, GW-LN, AtP and EAP-IG near 18 of 26 heads, and LOC and Greedy far below.

Faithfulness F, mean over 16 groups, [low, high] 95% bootstrap CI:

| Method | 1% budget | 2% budget | 5% budget | 10% budget |
|---|---|---|---|---|
| GW | 0.061 [-0.28, 0.36] | 0.144 [-0.13, 0.41] | 0.499 [0.31, 0.68] | 0.779 [0.69, 0.86] |
| GW-LN | 0.509 [0.37, 0.64] | 0.842 [0.71, 0.99] | 0.984 [0.92, 1.05] | 0.971 [0.94, 1.00] |
| AtP | 0.315 [0.15, 0.48] | 0.627 [0.53, 0.73] | 0.870 [0.81, 0.92] | 0.924 [0.91, 0.94] |
| EAP-IG | 0.607 [0.33, 0.84] | 1.013 [0.87, 1.15] | 1.120 [1.08, 1.16] | 1.019 [0.99, 1.05] |
| LOC | -0.105 [-0.45, 0.17] | 0.218 [-0.12, 0.53] | 0.721 [0.53, 0.90] | 0.921 [0.84, 0.99] |
| Greedy | 0.340 [0.16, 0.47] | 0.456 [0.30, 0.57] | 0.722 [0.67, 0.77] | 0.863 [0.84, 0.89] |
| Random (20 seeds) | -0.065 | -0.120 | -0.149 | -0.081 |

At 5%, GW gets 0.499 against 0.870 for AtP, below the pass bar of 0.820. Q1 fails. All selected sets beat random masks at 5% and 10%. EAP-IG has the highest F at every budget and goes above 1 from 2% up. F above 1 means the kept set overshoots the full model, and a ratio rewards overshoot. At 5%, the distance from 1 is 0.016 for GW-LN and 0.120 for EAP-IG (derived from the mean F values). A round 2 review raised this point. The distance measure was not pre-registered.

F_zero lies between -0.40 and 0.45 for every method at every budget. Zero ablation of 90% or more of the writers breaks the model, so F_zero does not rank the methods.

Wang heads found among the top k heads (of 26), hypergeometric p over 144 heads:

| Method | k = 10 | k = 26 | k = 50 |
|---|---|---|---|
| GW | 9 (p 4.9e-7) | 18 (p 4.0e-11) | 26 (p 4.1e-15) |
| GW-LN | 9 | 19 (p 1.2e-12) | 24 |
| AtP | 10 | 18 (p 4.0e-11) | 24 |
| EAP-IG | 10 | 19 | 24 |
| LOC | 3 | 7 (p 0.15) | 11 |
| Greedy | 3 | 10 (p 5.4e-3) | 18 |

Recall difference to AtP at k = 26, as share of the 26 Wang heads, 95% bootstrap CI: GW 0.000 [-0.077, 0.077], GW-LN +0.038 [-0.038, 0.115], EAP-IG +0.038 [-0.077, 0.077], LOC -0.423 [-0.500, -0.346], Greedy -0.308 [-0.423, -0.231]. The GW upper bound is +0.077, so Q2 passes. GW is not worse than AtP at finding heads. The claim as a whole is not supported.

### The global cut finds heads, but does not explain the faithfulness gap

GW and LOC use the same read direction and differ only in the cut rule. The global cut finds 18 of 26 Wang heads at k = 26. The local cut finds 7, which is not significant (p 0.15). But at 5% LOC has higher F than GW (0.721 against 0.499). The two 5% CIs overlap ([0.53, 0.90] and [0.31, 0.68]), and LOC is higher in 13 of 16 groups (derived). So the global cut is the better rule for head discovery. It does not explain why GW keeps less of the answer than AtP.

### Freezing attention accounts for most of the faithfulness loss

GW, GW-LN and AtP differ only in the read direction. At 5%, GW gets 0.499, GW-LN 0.984 and AtP 0.870. Freezing attention costs most of the faithfulness. Freezing only LN does not hurt: GW-LN has a higher mean F than AtP at every budget (higher in 13 of 16 groups at 5%, derived). The CIs overlap or touch at every budget. Going from GW to GW-LN changes which edges count (value path only, then all paths), not only the read direction. A round 2 review made this point. The explanation below is our reading and this run did not test it. A frozen-attention score sees only the value path. It cannot see writers that act through queries and keys. Wang et al. report that the S-inhibition heads steer the name movers through their queries. Head recall is about equal for the three variants (18, 19 and 18 of 26). So the loss is probably in neurons and in query or key writers below the head cut.

### Most kept writers are neurons

At 5%, MLP neurons are 97% to 98% of kept writers for every score method. Heads are 2.5%. Under GW, 21% of kept neurons sit at END, 9% at S2, 1% at S1+1 and 69% at other positions. Summed over groups, the absolute GW score of heads at END is 169.6 and of neurons at END is 72.9. So neurons carry 30% of the END score (derived: 72.9 / (169.6 + 72.9)). At S2, neurons dominate: 55.8 against 5.7 for heads.

Top neurons by GW score summed over groups (layer, neuron index):

| Position | Neuron | Summed GW score (LD units) |
|---|---|---|
| END | L11 n2926 | +1.86 |
| END | L11 n2627 | -0.57 |
| S2 | L5 n1319 | +0.89 |
| S2 | L6 n330 | +0.70 |
| S2 | L7 n3050 | +0.45 |
| S2 | L6 n635 | -0.41 |

A set of layer 9 neurons follows at END: n255, n1404, n30, n256, n276, n1632. A head-level AtP analysis does not show any of these units. Their causal role is not tested here.

## Worked example

Group 0 uses the prompt "Then, Jane and Mike went to the store. Mike gave a ring to". We took the top 40 GW writers of this group and all value-path edges among them (605 edges). Group 0 is not typical for GW: its F at 5% is 0.849 (derived from the saved data), against a mean of 0.499. GW scores below 0 in groups 1 and 9.

1. At END, name mover 9.9 writes +2.41 to LD. Name mover 9.6 writes +1.65.
2. Negative name movers 10.7 and 11.10 write -2.22 and -1.11. They push against the answer.
3. Head 0.1 (a duplicate token head in Wang et al.) at the " Jane" position feeds 9.9 at END with an edge of +0.17. It feeds 10.7 at END with -0.17.
4. The embedding of " Jane" feeds 0.1 at that position with +0.36.

So the graph shows a weak route from the IO name embedding, through a layer 0 head, into the values of the name movers. The edge into 9.9 (+0.17) is 7% of the 9.9 write to LD (+2.41, derived). Most of the score sits in direct writes to LD. Only one of the 40 nodes is a neuron (L6 n330 at S2). Three S-inhibition heads (7.9, 8.6, 8.10) appear at END with small direct writes to LD. Their edges into the name mover queries are absent, because GW has no query or key edges.

## What this means

In this run the global cut finds circuit heads where the local cut fails, and it matches AtP. Frozen attention removes query and key routes from the score, and GW keeps a less faithful set. The round 2 review notes that GW is AtP with frozen parts, not a new kind of score. We did not measure that. The unplanned result is GW-LN: freezing only layer norm beat full AtP at every budget here. This result comes from one prompt seed. The code chooses and scores masks on the same prompts, and the review notes that no held-out split exists, so absolute F values are in-sample. [Exp-frozen-ln-confirm](Exp-frozen-ln-confirm) tests frozen-layer-norm AtP on held-out prompts and three tasks. [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds) tests the top neurons causally and reruns on 3 seeds. [Exp-global-walk-induction](Exp-global-walk-induction) tests the same walk on induction circuits.

## Limits

- One model, one task, 16 groups, one prompt seed.
- The pre-registered claim fails (Q1). GW-LN was a factor in the design, but its strong result was not predicted.
- GW has no query or key edges by design, so its graph misses the S-inhibition route.
- The neuron list is descriptive. No neuron was ablated in this run.
- Worked example uses one group, and group 0 scores higher for GW than the mean.
- The explanation for the GW to GW-LN gap (query and key paths) is untested.
- Mean F above 1 for EAP-IG is overshoot, not a better circuit.
- F_zero does not separate the methods.
- A laptop crash killed the first attempt after the pre-registration and the scoring code existed, before any result. The resumed run used the same code and pre-registration.

## Run details

- Date: pre-registration written 2026-11-16; ledger round 2 run on 2026-11-16.
- Hardware: Mac (the code uses MPS when present, else CPU). Chip and memory are not recorded.
- Wall time: not recorded in total. The run log records 126 s to 322 s per group for groups 1 to 15.
- Ledger id: C25.
- Code: `playground/global_walk_ioi/gw.py`, `run.py`, `analyze.py`, `graph.py`. Figure script: `playground/global_walk_ioi/plot_wiki.py`.
- Data: `playground/global_walk_ioi/out/g*.pt`, `out/summary.json`, `figdata/faithfulness.npz`, `figdata/recall_writer.json`, `figdata/circuit_graph_g0.json`.
- Notebook: `experiments/global_walk_ioi/global_walk_ioi.ipynb`.
- Run doc: `docs/thesis/runs/global_walk_ioi.md`.
