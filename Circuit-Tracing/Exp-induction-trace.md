# Can a local attribution walk find the induction circuit without labels?

We tested a label-free circuit search on the simplest known circuit: induction in a 2-layer attention-only model. The search (the "writer walk", defined below) found the one induction head, L1H6 (layer 1, head 6), and ranked its known partner L0H3 (layer 0, head 3) first on its key input. The pre-registered test still failed: the walk also kept three wrong partners, so composition precision was 0.25 against a bar of 0.5. On natural text the walk kept all 8 layer-1 heads. The kept circuit beat 200 random circuits of equal size, but it matched the full model's top token on only 47% of positions. A second test found no evidence that L1H6 has two separate mechanisms.

## Background

Earlier work in this project clusters single units (neurons, heads) into "modes": groups of inputs where the unit fires for a different reason. Before we trust that idea on heads, we need a circuit search method that recovers a known circuit. This run is the first test of such a method (ledger claim C20).

An **induction head** copies a pattern. If the text contains "A B ... A", the head at the second "A" attends to the token after the first "A" and predicts "B". It needs a **previous-token head** in the layer before. That head writes "my previous token was A" into the position of "B". The induction head then finds "B" through its key input. This key-side link between the two heads is a **composition**.

The model is `attn-only-2l` from TransformerLens (Hugging Face `NeelNanda/Attn_Only_2L512W_C4_Code`). It has two layers of 8 attention heads each, width 512, LayerNorm (LN), and no MLP layers. We name heads by layer and index: L0H3 is layer 0, head 3.

Terms used on this page:

- **Writer**: one component that adds a vector to the residual stream (the running sum that each layer reads). Into layer 1 there are 11 writers: the token embedding (tok), the position embedding (pos), the 8 L0 heads, and one constant for the biases. The attributions in the results cover only the 10 non-constant writers (derived from the shapes in `results.json`). The logits also read the 8 L1 heads.
- **Edge**: one input of one reader. Each L1 head has three edges: query, key and value. The logits have one edge.
- **Fit and test sets**: we fit the walk and the mean baselines on the fit set. We score the kept circuit on a separate test set.
- **Attribution**: how much one writer moves one edge, against a baseline where the writer output is replaced by its mean over the fit data. For the logit edge, this is the change in the logit of the true next token, in nats. LN scale is frozen at its clean value, so the writer attributions add up exactly.
- **Writer walk**: start at the logit edge and keep the important writers. Then visit the query, key and value edges of every kept L1 head and keep the important writers there.
- **90% per-sign rule**: at each edge, keep the fewest writers that carry 90% of the positive attribution mass. Separately, keep the fewest that carry 90% of the negative mass.
- **Kept circuit**: the full model where each dropped writer is replaced by its fit mean on that edge only (mean ablation). LN is live in the kept circuit.
- **KL**: Kullback-Leibler divergence from the full model's next-token distribution to the kept circuit's, in nats. Lower is more faithful.
- **Top-1 agreement**: the share of positions where the kept circuit and the full model predict the same top token.

Two datasets:

- **Repeated random tokens (RR)**: a beginning-of-sequence token (BOS), then 50 random tokens, then the same 50 again (101 tokens). The model can only predict the second half by induction. We score the second half.
- **Natural text (NT)**: windows of BOS plus 127 tokens from WikiText-103 validation. We score all positions after BOS.

## Question and prediction

Hypothesis: the writer walk, with no labels, keeps the induction head and its previous-token partner, and the kept circuit is faithful. A second hypothesis: L1H6 has at least two modes with separate causes.

Ground truth comes from attention patterns on RR test. An L0 head is a previous-token head if its mean attention to the previous position is at least 0.3. An L1 head is an induction head if its mean attention in the second half to the token after the earlier copy is at least 0.3.

Pass criteria:

- **Recovery** (A1): on RR, the heads kept at the logit edge must include every induction head (recall 1.0), and at least half must be induction heads (precision at least 0.5). The L0 heads kept on their key edges must include at least 80% of true compositions, and at least half must be true. This tests if the walk finds the circuit and only the circuit.
- **Faithfulness** (A2): on RR and NT, the kept circuit must have lower KL than the 5th percentile of 200 random circuits, and higher top-1 agreement than their 95th percentile. This tests if the kept writers do the work, not only any writers of the same count.
- **Mode selectivity** (B1): ablation of mode A's writers must hurt mode A inputs more than mode B inputs, by a ratio above 1.5 and above the 95th percentile of shuffled modes. The same must hold for mode B. This tests if the two modes have separate causes.
- **Output distinctness** (B2): the two mode ablations must change the head output in different directions (cosine below the 5th percentile of shuffled modes). This tests if the modes use separate output channels.

NT recovery is reported with no pass bar.

## Method

1. Port the model to plain PyTorch from its raw weights, because TransformerLens is not in the repo environment. Check the port (see Limits).
2. Compute ground truth from RR test attention patterns.
3. Run the writer walk on the RR fit set, then separately on the NT fit set.
4. Score recovery against ground truth.
5. Build the kept circuit and measure KL and top-1 agreement on the test sets. Repeat with zero ablation (writer output set to zero) as a secondary condition.
6. Build 200 random circuits. Each keeps the same number of writers per edge and the same number of L1 heads as the walk, drawn at random among the candidates. This control removes the explanation "any circuit of this size works".
7. Head modes: take the top 2,000 fit positions of L1H6 by its direct effect on the true-token logit, pooled over RR and NT. Describe each position by 20 numbers: the attribution of each of the 10 writers (tok, pos, 8 L0 heads) on the key edge and on the query edge. Cluster these vectors with a density-peak method over weighted Jaccard similarity (a set-overlap score that weights each entry). Take the two largest clusters as modes A and B.
8. For each mode, find the writer entries that carry 90% of its positive mass. Mean-ablate them on L1H6 only and measure KL on each mode's positions. Compare with 20 random splits of the same positions into groups of the same sizes. This control removes the explanation "any split gives this ratio".

Exploratory, not pre-registered: a walk with the positive-sign rule only, and a trivial reference circuit that drops only the 7 non-induction L1 heads at the logit edge.

Exact settings:

- RR: fit seed 0, test seed 1, 200 sequences each, 49 scored positions per test sequence.
- NT: 300 fit and 300 test windows, split 50/50 by document with seed 0, 126 scored positions per test window.
- Random circuits: 200, seed 0. Shuffled modes: seeds 0 to 19.
- Clustering: `collapse_copies`, `weighted_jaccard`, `DensityPeakForest(n_neighbors=5)`, `SoftMembership(peak_share=0.8)`, clusters with at least 10% of positions.
- Bootstrap: 1,000 resamples over sequences, 95% percentile intervals, seed 0.

## Results

### Ground truth has one previous-token head and one induction head

At the 0.3 threshold, L0H3 is the only previous-token head (score 0.512) and L1H6 is the only induction head (score 0.674). The one true composition is L0H3 into the key of L1H6. L0H0 has a partial previous-token score of 0.19. All other L0 heads score at most 0.077, and all other L1 heads at most 0.035.

### On RR the walk finds the induction head but keeps wrong partners

At the logit edge the walk kept tok, pos, L0H1, L0H7 and L1H6. L1H6 has a mean logit attribution of 11.12 nats. The next L1 head, L1H7, has 0.648, and all other writers are below 0.04 in absolute value. So the walk kept exactly the induction head: head recall 1.0, head precision 1.0.

![Left: key-edge attribution of each writer into L1H6, with kept writers in blue. Right: KL of the walk circuit, the trivial circuit (all writers except the 7 non-induction L1 heads at the logit edge) and 200 random circuits on RR test.](images/induction_trace_walk.png)

*Left: L0H3 has the largest attribution on the L1H6 key, but the rule also keeps L0H0 and two near-zero negative writers (L0H5, L0H7). Right: the walk circuit beats every random circuit, but the trivial circuit is more faithful.*

On the L1H6 key edge, L0H3 ranks first (3.47), then L0H0 (1.91), tok (0.74) and pos (0.50). The kept key set is tok, pos, L0H0, L0H3, L0H5 and L0H7. That gives 4 predicted compositions with 1 true, so composition precision is 0.25 and recall is 1.0. Recovery fails against the 0.5 precision bar. Two false partners, L0H5 (-0.001) and L0H7 (-0.005), enter through the negative-sign rule: the negative mass is tiny (derived: -0.0057 in total), but the rule still keeps 90% of it. L0H7 carries only 80% (derived), so the rule adds L0H5 to reach 90%. The rule keeps the fewest writers that reach 90%, not only the largest one. The third, L0H0, is the partial previous-token head.

| Recovery metric (RR) | Value | Pass bar |
|---|---|---|
| L1 head recall | 1.0 | 1.0 |
| L1 head precision | 1.0 | at least 0.5 |
| Composition recall | 1.0 | at least 0.8 |
| Composition precision | 0.25 (1 of 4) | at least 0.5 |

Only composition precision misses its bar. With the positive-sign rule only (exploratory), the key edge keeps L0H0 and L0H3, and composition precision rises to 0.5.

### On natural text the walk keeps every layer-1 head

On NT the logit edge kept tok, L0H7 and all 8 L1 heads. L1H6 has the largest L1 attribution (0.844 nats), but all L1 heads lie between 0.28 and 0.84. Head precision is 0.125 (1 of 8) and composition precision is 0.045 (1 of 22). Recall stays 1.0. L0H3 is kept on the key edge of all 8 L1 heads. On NT the walk does not isolate the induction circuit.

### The kept circuit beats random circuits but is not faithful

Faithfulness passes as written: the kept circuit beats all 200 random circuits in all four conditions.

| Data, ablation | Kept KL, nats [95% bootstrap CI] | Random KL, nats (5th pct, median) | Kept top-1 agreement [95% bootstrap CI] | Random top-1 agreement (median, 95th pct) |
|---|---|---|---|---|
| RR, mean | 0.799 [0.776, 0.824] | 3.41, 3.70 | 0.465 [0.454, 0.477] | 0.144, 0.161 |
| RR, zero | 1.559 [1.516, 1.605] | 4.23, 5.61 | 0.477 [0.465, 0.489] | 0.110, 0.149 |
| NT, mean | 0.827 [0.813, 0.842] | 2.03, 3.19 | 0.479 [0.473, 0.485] | 0.114, 0.240 |
| NT, zero | 1.099 [1.081, 1.119] | 2.21, 3.59 | 0.418 [0.412, 0.424] | 0.079, 0.203 |

The lowest random KLs are 3.05, 3.58, 1.55 and 1.83 nats (rows in table order), all above the kept KL. The control is weak: a random circuit often drops L1H6 or tok at the logit edge, and then it fails. In absolute terms the kept circuit matches the full model's top token on only 47% of RR positions.

The trivial reference circuit does better on RR: KL 0.324 nats and top-1 agreement 0.722. On NT it gives KL 1.221 and top-1 0.401. The walk also drops 6 of the 8 L0 heads at the logit edge, and some writers at the query, key and value edges. We did not test which cuts cause the extra loss. The walk scores writers only by their effect on the true-token logit. A writer with a small effect there can still move the rest of the distribution, and KL measures that. The positive-sign-only walk is worse: RR KL 1.455 and top-1 0.408.

### L1H6 shows one mechanism, split by strength

Of the 2,000 L1H6 positions, 1,927 come from RR and 73 from NT. The clusters hold 42.8%, 31.5%, 10.5% and 9.9% of positions, then small groups. Mode A has 855 positions (850 RR) and mode B has 630 (626 RR). The two mode means have the same shape and differ mainly in scale. L0H3 on the key is 4.61 in A and 3.42 in B. Tok on the query is 5.80 in A and 3.93 in B.

Mode A's writer set is tok, L0H0 and L0H3 on both key and query. Mode B's set is the same plus pos on the key. Each ablation destroys induction on all positions: KL on its own positions is 6.51 nats (A) and 6.15 nats (B).

| Test | Value | Bar | Result |
|---|---|---|---|
| Selectivity of mode A (B1) | 1.081 | above 1.025 (shuffled 95th pct) and above 1.5 | fail |
| Selectivity of mode B (B1) | 0.927 | above 1.030 (shuffled 95th pct) and above 1.5 | fail |
| Output cosine (B2) | 0.9685 | below 0.9767 (shuffled 5th pct) | pass, judged an artefact |

Selectivity is the KL on the ablated mode's positions divided by the KL on the other mode's positions. Both values are near 1, so neither ablation hurts its own mode more. The cosine test passes only because the two writer sets differ by one entry (pos on the key). In all 20 shuffled splits, the two sets are the same 7 entries, and the shuffled cosines range from 0.9734 to 0.9856. A cosine of 0.97 means both ablations move the head output in almost the same direction.

## Worked example

Follow L1H6 through the RR walk. The values are means over all RR fit score positions, not one prompt.

1. Logit edge: L1H6 adds 11.12 nats to the true-token logit on average. No other L1 head exceeds 0.648. The walk keeps L1H6.
2. Key edge: L0H3 adds 3.47, the largest key attribution. This is the previous-token head. L0H0 adds 1.91.
3. Query edge: tok carries 3.77 of a positive mass of 5.57. The kept query set is tok, L0H0, L0H3, L0H4 and L0H7.
4. Value edge: tok dominates with 10.63. The kept value set is tok, pos, L0H3 and L0H7.

This matches the textbook circuit: the key finds "the token after A" through L0H3, the query is the current token, and the value copies the token itself. The rule then fails it on the key edge, through L0H0, L0H5 and L0H7. This case agrees with the mean result. On NT the same walk goes the other way: it keeps all 8 L1 heads, and L0H3 on all 8 key edges.

## What this means

The walk sees the induction circuit by rank, but the local 90% per-sign cut does not cut it out cleanly. The negative-sign rule keeps near-zero writers. On natural text, local cuts keep every L1 head. A cut by true-token logit effect also gives an unfaithful circuit: the trivial circuit (all writers kept except the 7 non-induction L1 heads) is more faithful on RR.

For the modes question, L1H6 has one mechanism on these positions (key from L0H3, query and value from tok). The clustering split positions by strength, not by cause. This run does not show that heads escape the limits we found for MLP neurons. It shows that this head, on these positions, has no second mode to separate.

The decision was to replace local cuts with a global importance ranking. [Exp-global-walk-induction](Exp-global-walk-induction) tests that on this model and GPT-2. [Exp-ioi-trace](Exp-ioi-trace) runs the same local walk on the GPT-2 indirect object identification (IOI) task.

## Limits

- Ground truth has one induction head and one previous-token head at the 0.3 threshold, so recall is a single yes or no.
- Ground truth comes from attention patterns, and the walk is fitted on the same RR distribution.
- We did not compare our port with TransformerLens outputs, because the package is missing. We also did not verify that `attn-only-2l` maps to `NeelNanda/Attn_Only_2L512W_C4_Code`.
- Port checks: with all writers kept, the masked model matches the clean model (KL -1.8e-09 nats, top-1 agreement 1.0). RR test loss is 14.97 nats on the first half and 3.36 on the second half, so the port does induction. NT test loss is 5.08 nats.
- 96% (derived: 1,927 of 2,000) of L1H6 positions come from RR, so the modes test is close to a test on one synthetic distribution. A hit set balanced by dataset may give different modes.
- The random-circuit control is weak, so the faithfulness pass says little.

## Run details

- Date: pre-registration written 2026-11-15. The ledger records round 1 (C20 to C24) as run on 2026-11-15 and 2026-11-16. The run doc does not give a separate date for this run.
- Hardware: Mac, MPS backend. The sources do not record the chip or memory. Other notebook kernels shared the GPU.
- Wall time: about 2 hours for the full notebook. The longest cell took 36 minutes.
- The first full run died at the random-circuit stage with swap almost full (about 27 GB of 28 GB). We added a cache release after each faithfulness pass and reran from the start with the same seeds. No metric came from the dead run.
- Ledger id: C20, status refuted as pre-registered.
- Notebook: `experiments/induction_trace/induction_trace.ipynb`.
- Code: `playground/induction_trace/trace.py`, `cells.py`, `build.py`, `run_nb.py`, results in `results.json`, figure script `plot_wiki.py`.
- Run doc: `docs/thesis/runs/induction_trace.md`.
