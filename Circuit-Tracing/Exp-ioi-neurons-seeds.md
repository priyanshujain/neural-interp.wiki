# Are the top IOI neurons from a gradient search causal, and do the earlier method results survive new seeds?

We took the 10 GPT-2 small MLP neurons with the largest scores in an earlier circuit search on the IOI task. We removed each one on 720 new prompts and measured the drop in the model's preference for the correct name. All 10 neurons moved that preference in the predicted direction, and every one beat 100 random neurons from the same layer. Together, the 6 neurons with positive scores removed 0.288 of the preference, [0.252, 0.326] 95% bootstrap CI, against at most 0.012 for random sets. A split by name gender, added after the run, showed that L11 n2926 acts only when the two names differ in gender, and L5 n1319 mostly so. L6 n330 and L5 n794 act in every gender cell. We also reran the earlier method comparisons on 3 new data seeds: 9 of 11 earlier conclusions hold and 2 do not.

## Background

Notation: L6 n330 is neuron 330 in the MLP of layer 6. L9H6 is head 6 in layer 9.

IOI (indirect object identification) is a prompt task. Example from this run: "Then, Alice and Sid went to the hospital. Sid gave a ring to". The model must predict " Alice". Alice is the indirect object (IO). Sid is the subject (S). S1 is the first copy of the subject name and S2 is the second copy. S1+1 is the token after S1. END is the last token.

The logit difference (LD) is the IO logit minus the S logit at END. A larger LD means a stronger preference for the correct name.

A group is one template in one name order, with its own prompts. There are 8 templates and 2 name orders. ABBA means the IO comes first ("Alice and Sid ... Sid"), BABA means the subject comes first. So one prompt seed gives 16 groups. Each group has 15 fit prompts, 15 test prompts and 40 ABC prompts. An ABC prompt uses a third name at S2 ("Then, Amy and Ryan went to the garden. Kate gave a snack to"), so it has no IOI answer. The ABC prompts give the reference mean of each unit.

Mean ablation replaces the output of one unit with its mean on the ABC prompts of the same group, at the same position. A writer is any unit that adds to the residual stream: the embedding, one attention head, or one MLP neuron at one position.

The earlier experiment [Exp-global-walk-ioi](Exp-global-walk-ioi) (round 2, prompt seed 0) scored every writer with a gradient method. That method, GW-LN, is a first-order estimate of how much LD changes when the writer is mean-ablated, with the LayerNorm scale frozen. Its top writer neurons were mostly at S2 in layers 5 and 6, plus one neuron at END in layer 11. That round did not test whether those neurons are really causal. It also used one seed, so its method comparisons could depend on that seed.

## Question and prediction

This run has two parts.

Part A claim: the positive-score neurons are causally needed for IOI. Mean ablation of each one, and of all positive ones together, lowers LD more than matched random neurons. The effect is e = (LD clean minus LD ablated) / LD clean, the share of LD that the ablation removes. A neuron with a negative score should give e below 0.

- Single-neuron test (A1): for each candidate, sign(score) times e is at least 0.02 and above the 99th percentile of |e| over 100 random neurons from the same layer and position. This tests whether the neuron matters more than a typical neuron at the same place.
- Set test (A2): the 6 positive neurons together give e of at least 0.10, a CI lower bound above 0, and e above the 95th percentile of 100 matched random sets. This tests whether the group of top neurons carries a large part of the task.

Part B claim: each round-2 method conclusion holds in all 3 new seeds, by a rule fixed before the run. The rules are listed with the results. There are 12 rules: 11 test round-2 conclusions and 1 (K2) tests a new concern, so the count is 9 of 11 conclusions.

## Method

Part A. We picked the candidates before this run, from the round-2 seed-0 scores. They are the top 10 (layer, neuron, position) entries by |GW-LN score summed over the 16 round-2 groups|, at positions END, S2 and S1+1. We built new prompts with seeds 1, 2 and 3, so the test data is held out from the selection. For each candidate, we replaced its GELU output at its position with the ABC mean and kept everything else live, attention and LayerNorm included. We computed e per group on the 15 test prompts and took the mean over 48 groups.

The random neurons remove one false explanation: that removing any neuron at that layer and position lowers LD this much. The matched random sets do the same for the 6-neuron set. They have the same mix of layers and positions as the tested set. We also ablated each neuron at all positions, to check that the effect sits at the chosen position.

For each neuron we also read what it does. We took its top activating tokens over 200,000 WikiText-103 validation tokens. We also listed the output tokens that the neuron raises and lowers through the unembedding. After we read the outputs of L11 n2926, we added a split of the effects by the gender of IO and S. This split was not planned before the run. It uses a fixed list: 13 of the 30 names are female (Mary, Amy, Kate, Lisa, Anna, Sarah, Laura, Jane, Rose, Emma, Alice, Lucy, Grace) and the other 17 are male.

Part B. We reran the round-2 methods on the new seeds. Each method gives a score per writer and keeps the top writers up to a budget (1%, 2%, 5% or 10% of all writers per group). All other writers are mean-ablated. The methods are:

- GW (global walk): the gradient score with LayerNorm scale and attention patterns frozen.
- GW-LN: the same, but with attention patterns live.
- AtP (attribution patching): the full gradient, with LayerNorm scale and attention patterns both live.
- EAP-IG (edge attribution patching with integrated gradients): AtP averaged over 8 points between the mean and the clean input, so it is less local.
- LOC (local cut): the GW score with a per-reader cut rule in place of one global ranking.
- Random: the same number of writers per layer, type and position as GW, chosen at random.

The faithfulness F is LD with only the kept writers live, divided by clean LD. F of 1 means the kept writers reproduce the full LD. We fit scores on the fit prompts and measured F on the test prompts of the same group.

Head recall counts how many of the 26 Wang heads a method finds in its top 26 heads. A head counts only at its role position. The Wang heads come from the IOI circuit of Wang et al. 2022:

- Name mover heads (END): L9H6, L9H9, L10H0.
- Backup name mover heads (END): L10H10, L10H6, L10H2, L10H1, L11H2, L9H7, L9H0, L11H9.
- Negative name mover heads (END): L10H7, L11H10.
- S-inhibition heads (END): L7H3, L7H9, L8H6, L8H10.
- Induction heads (S2): L5H5, L5H8, L5H9, L6H9.
- Duplicate token heads (S2): L0H1, L0H10, L3H0.
- Previous token heads (S1+1): L2H2, L4H11.

We also reran the induction comparisons of [Exp-global-walk-induction](Exp-global-walk-induction). Induction is the copy behaviour on repeated text: the model predicts the token that followed the earlier copy of the current token. The data is repeated random tokens (RR): BOS, then 50 random tokens, then the same 50 tokens again. The metric is the log-probability of the true next token in the second half. Faithfulness is KL divergence (in nats) from the full model to the pruned model, so lower is better.

There are two models. The first is attn-only-2l, a 2-layer attention-only model. There, an edge is a (writer, reader) pair, where a reader is the logits or the query, key or value input of a head. GW-grad keeps the top N edges by |gradient score|. AtP-edge keeps the top N edges by the gradient of the metric with respect to an edge mask. The recovery test (A1 in the induction run) asks whether the top 10 edges find the true induction heads and their key compositions with the layer-0 heads. The trivial model keeps 41 edges: the 30 query, key and value input edges of L1H6 (the true induction head), the logit edge of L1H6, and the 10 logit edges that do not come from layer-1 heads. The ground truth at threshold 0.3 is L0H3 (previous-token head) and L1H6 (induction head). A key edge is an edge into the key input of a head.

The second model is GPT-2 small. Its ground truth is heads with an induction score of at least 0.3 (15 induction heads) or a previous-token score of at least 0.3 (11 previous-token heads), in every seed pair. GW-first ranks heads by the order in which they first appear in the sorted edge list. GW-sum, new in this run, ranks each head by the sum of |gradient| over every edge where it is writer or reader. GW-sum writer-only sums only the edges where the head is writer. KL at k heads keeps the top k heads live and mean-ablates all others. AtP-node ranks heads by a direct attribution score. Composition AUC is the area under the ROC curve for separating true (previous-token head, induction head) key edges from other head-to-head key edges. AtP-product is the baseline that multiplies the AtP-node scores of the two heads.

Exact settings:

- Models: GPT-2 small. attn-only-2l is NeelNanda/Attn_Only_2L512W_C4_Code.
- IOI prompts: seeds 1, 2, 3 with `numpy.random.default_rng(seed)`. 16 groups per seed, 48 groups in total. Per group 15 fit, 15 test and 40 ABC prompts, drawn in that order. 720 test prompts in total.
- Induction data: 200 sequences per split. Seed pairs (fit, test): (2, 3), (4, 5), (6, 7). Round 2 used (0, 1).
- Single-neuron controls: 100 random neurons per candidate, same layer and position, torch seed 0, candidates excluded. Set controls: 100 matched random sets, seed 1.
- Part B random baselines: 5 draws per group per budget for IOI (round 2 used 20), 30 draws of 20 heads per seed pair for GPT-2 induction (round 2 used 100).
- EAP-IG: 8 steps. Head recall at k = 26.
- Bootstrap: 10,000 resamples over groups for IOI, 1,000 over test sequences for induction, seed 0, 95% percentile intervals.

## Results

### All 10 neurons pass the single-neuron test

Each of the 10 candidates changes LD in the predicted direction, and each is far outside its random control.

![Per-group effect of each neuron against random neurons, and the gender split](images/ioi_neurons_seeds_ablation.png)

Left: each coloured dot is one of 48 groups, each grey dot is one random neuron at the same layer and position. The colour clouds sit on the predicted side of 0 for most groups (a few groups cross 0, counted below), and the grey clouds sit near 0. Right: the mean drop in LD (in logits, not a share) for four neurons, split by the gender of IO and S. The bars show that L11 n2926 acts only when the genders differ, while L6 n330 and L5 n794 act in all four cells.

Mean clean LD on the test prompts is 3.22 logits. The AtP prediction is the round-2 score divided by 16 groups and by 3.22. It is a check of how well the first-order score predicts the real effect.

| Neuron | Position | Round-2 GW-LN score (summed over 16 groups) | e, share of LD removed [95% CI] | Random control, p99 of abs(e) | AtP prediction of e | Single-neuron test |
|---|---|---|---|---|---|---|
| L6 n330 | S2 | +4.96 | +0.083 [0.078, 0.088] | 0.0075 | +0.096 | pass |
| L5 n1864 | S2 | -4.19 | -0.062 [-0.081, -0.044] | 0.0034 | -0.081 | pass |
| L6 n635 | S2 | -3.59 | -0.065 [-0.076, -0.056] | 0.0107 | -0.070 | pass |
| L5 n64 | S2 | +2.92 | +0.051 [0.040, 0.062] | 0.0029 | +0.057 | pass |
| L5 n1319 | S2 | +2.59 | +0.055 [0.045, 0.067] | 0.0055 | +0.050 | pass |
| L5 n3033 | S2 | -2.42 | -0.036 [-0.048, -0.025] | 0.0041 | -0.047 | pass |
| L5 n477 | S2 | -2.34 | -0.037 [-0.045, -0.029] | 0.0098 | -0.045 | pass |
| L5 n794 | S2 | +2.30 | +0.062 [0.053, 0.073] | 0.0027 | +0.045 | pass |
| L6 n437 | S2 | +1.96 | +0.022 [0.019, 0.025] | 0.0145 | +0.038 | pass |
| L11 n2926 | END | +1.86 | +0.048 [0.037, 0.063] | 0.0011 | +0.036 | pass |

Every CI excludes 0 on the predicted side, and the AtP prediction has the right sign for all 10. The smallest margin is L6 n437: e 0.022 against a largest single random neuron of 0.034 at L6. The per-seed means agree to within 0.02 (L6 n330: 0.087, 0.081, 0.081 for seeds 1, 2, 3). The mean hides some spread. L5 n1864 has the wrong sign in 9 of 48 groups, L5 n3033 in 5 and L11 n2926 in 4 (derived from the per-group arrays). The other 7 neurons have none.

### The 6 positive neurons together remove 29% of LD

| Neuron set | e, share of LD removed [95% CI] | 100 matched random sets: 5th and 95th percentile of e |
|---|---|---|
| 6 positive-score neurons | +0.288 [0.252, 0.326] | -0.007, +0.002 |
| 4 negative-score neurons | -0.218 [-0.272, -0.167] | -0.002, +0.008 |
| All 10 | +0.106 [0.089, 0.124] | -0.006, +0.008 |
| 6 positive, ablated at all positions | +0.305 [0.263, 0.350] | not run |
| All 10, ablated at all positions | +0.125 [0.107, 0.146] | not run |

The set test passes. The largest random 6-neuron set removes 0.012 of LD. The negative neurons work against the answer, so removing them raises LD. Ablation at all positions changes single-neuron effects by at most 0.014 (L5 n1319, 0.055 to 0.070), so the effect sits at the chosen position.

### L11 n2926 acts through gender, L5 n1319 mostly so, two others do not

This split was added after the run and is not a planned test. The right panel of the figure shows it. L11 n2926 lowers LD by 0.260 logits when IO is male and S female (196 prompts) and by 0.272 when IO is female and S male (174 prompts). When both names share a gender it has no effect: +0.001 (223 prompts, both male) and -0.003 (127 prompts, both female). L5 n1319 has its largest effect, 0.455, when IO is female and S male, and -0.024 when both are female. It still has 0.114 when both names are male, so gender explains it only in part. L6 n330 (0.21 to 0.34) and L5 n794 (0.17 to 0.21) have an effect in all four gender cells.

The neuron reads agree with this split:

- L11 n2926 raises " man", " guys", " men", " guy", " dudes" and lowers "wife", " woman", "Mrs", " Ms", " girlfriend" through the unembedding. On IOI prompts its mean activation is -0.07 at the names and 1.02 at END.
- L5 n1319 fires on female names in WikiText (Josephine, Julia, Marcia, Rebecca, top activation 4.42). It raises " herself", " Louise", " Anne", " Marie", " Kate".
- L6 n330, L5 n1864 and L6 n635 fire on the second copy of a rare name token, for example "Tik[al]" (5.28) and "Lom[ax]" (5.01). L6 n330 has mean activation 2.31 at S2 and -0.14 at S1 and IO. We read these as duplicate-token neurons, from top activations only. L6 n330 raises " himself" and " again".
- L5 n64, L5 n3033, L5 n477, L5 n794 and L6 n437 show no clear token pattern in their top contexts. L6 n437 is dense: its mean activation on WikiText is 1.28.

### IOI method comparison: 4 of 5 conclusions hold

Faithfulness F on test prompts, mean over 48 groups. The 5% column has its CI.

| Method | F at 1% budget | F at 2% | F at 5% [95% CI] | F at 10% | abs(1 - F) at 5% |
|---|---|---|---|---|---|
| GW | 0.144 | 0.206 | 0.544 [0.42, 0.66] | 0.783 | 0.465 |
| GW-LN | 0.423 | 0.779 | 1.081 [1.05, 1.12] | 1.054 | 0.117 [0.093, 0.142] |
| AtP | 0.276 | 0.623 | 0.980 [0.86, 1.06] | 0.986 | 0.167 [0.100, 0.272] |
| EAP-IG | 0.587 | 0.998 | 1.143 [1.09, 1.19] | 1.060 | 0.177 [0.139, 0.218] |
| LOC | -0.119 | 0.159 | 0.628 [0.48, 0.77] | 0.912 | 0.482 |
| Random (5 draws) | -0.055 | -0.077 | -0.093 | -0.038 | 1.093 |

At 5%, GW-LN and EAP-IG reproduce a bit more than the full LD, AtP close to all of it, and GW and LOC about half to two thirds. Random writers reproduce none of it.

| Round-2 conclusion | Rule for "holds" | Result | Evidence |
|---|---|---|---|
| GW-LN is at least as faithful as AtP (I1) | GW-LN F at least AtP F in each seed, pooled paired CI above 0 | holds | GW-LN minus AtP +0.101 [0.031, 0.210] |
| GW is much less faithful than AtP (I2) | GW F below AtP F minus 0.05 in each seed | holds | 0.31 to 0.54 below in each seed (derived from per-seed F) |
| EAP-IG overshoots, GW-LN is closer to 1 (I3) | EAP-IG F above 1 in each seed, paired CI of abs(1 - F) excludes 0 | holds | GW-LN minus EAP-IG -0.060 [-0.094, -0.026] |
| Global cut beats local cut on recall (I4) | GW minus LOC recall at least 0.25 in each seed | holds | 9 to 11 heads more, LOC finds 7 of 26 in each seed |
| GW, GW-LN, AtP, EAP-IG have equal recall (I5) | each pair within 2 heads in each seed | does not hold | seed 1: GW 16, GW-LN 20 |

Head recall per seed (1, 2, 3), out of 26 Wang heads: GW 16, 17, 18. GW-LN 20, 19, 19. AtP 17, 18, 19. EAP-IG 18, 18, 20. LOC 7, 7, 7. So equal recall across read directions depends on the seed. Held-out AtP (0.980) is higher than the round-2 in-sample AtP (0.870), so the GW-LN lead is smaller than in round 2.

### Induction comparison: the attn-only-2l results mostly hold

| Seed pair | GW-grad KL at N = 10, 20, 40 edges | AtP-edge KL at N = 10, 20, 40 | GW-grad at 41 edges minus trivial model, KL [CI] | GW-grad recovery at 10 edges | AtP-edge recovery at 10 edges |
|---|---|---|---|---|---|
| (2, 3) | 1.435, 0.475, 0.518 | 1.005, 0.526, 0.759 | +0.173 [0.167, 0.180] | fail | fail |
| (4, 5) | 1.400, 0.477, 0.509 | 1.686, 0.587, 0.765 | +0.182 [0.175, 0.190] | fail | pass |
| (6, 7) | 1.460, 0.489, 0.475 | 1.726, 0.608, 0.781 | +0.176 [0.170, 0.183] | fail | pass |

- GW-grad is within 1.1 times the AtP-edge KL at 2 or more budgets in all pairs (J1): holds. It wins at N = 20 and 40, and AtP-edge wins at N = 10 in pair (2, 3).
- The trivial 41-edge model beats GW-grad at 41 edges (J2): holds. Trivial KL is 0.332 to 0.338, GW-grad KL 0.507 to 0.515.
- GW-grad fails recovery and AtP-edge passes (J3): does not hold. GW-grad fails in all pairs, always through the L0H1 key edge. AtP-edge also fails in pair (2, 3), through L0H4. So AtP-edge recovery depends on the seed.

### Induction comparison: GPT-2 head rankings hold, summed ranking does not help

Recall is the share of the 26 true heads (15 induction, 11 previous-token) in the top 20.

| Seed pair | Recall at 20 heads: GW-first, GW-sum, AtP-node | Previous-token heads found: GW-first, GW-sum, GW-sum writer-only | KL at 20 heads: GW-first, GW-sum, AtP-node | Composition AUC: GW, AtP-product |
|---|---|---|---|---|
| (2, 3) | 0.615, 0.577, 0.346 | 3, 1, 5 | 3.54, 7.68, 11.37 | 0.934, 0.792 |
| (4, 5) | 0.615, 0.615, 0.346 | 3, 2, 5 | 3.00, 5.07, 11.52 | 0.933, 0.798 |
| (6, 7) | 0.615, 0.654, 0.385 | 3, 3, 4 | 3.46, 4.27, 12.42 | 0.933, 0.812 |

- GW-first recall is at least AtP-node recall plus 0.1 (K1): holds, by 0.23 to 0.27.
- GW-sum finds more previous-token heads than GW-first (K2): does not hold. GW-sum finds 6 over 3 pairs, GW-first finds 9. Only the writer-only sum finds more (14 of 33), and it loses induction heads (8 to 9 of 15).
- GW-first KL is at most 1.1 times AtP-node KL (K3): holds, 3.00 to 3.54 against 11.37 to 12.42. Random 20-head sets have median KL 12.98 to 13.15.
- GW composition AUC is above AtP-product (K4): holds.

K2 tested a new concern: that ranking heads by first appearance creates the GW advantage. The result says it does not. A rerank of the round-2 seed-0 edges agrees: GW-sum finds 16 of 27 heads at k = 20, GW-first 16, AtP 10.

## Worked example

Take L11 n2926, the neuron at END. Its mean effect is e = 0.048, [0.037, 0.063]. Weighting the four gender cells by prompt count gives a mean drop of 0.136 logits (derived), against a mean clean LD of 3.22 logits. The 48 group values range from -0.009 to 0.241, and 4 groups have the wrong sign (derived). So the mean does not describe a typical prompt well.

The gender split explains the spread. The prompt "Then, Alice and Sid went to the hospital. Sid gave a ring to" is in the test data (seed 1, group 0). IO is female and S is male. In that cell, the neuron lowers LD by 0.272 logits on average over 174 prompts. Its output raises male words such as " man" and lowers female words such as " woman". So it can push the logits apart when the two names differ in gender. In the 350 prompts (derived: 223 plus 127) where both names share a gender, its effect is +0.001 and -0.003 logits. The per-prompt values are not saved, so we cannot show this example prompt alone.

Compare L6 n330 at S2. It lowers LD by 0.21 to 0.34 logits in all four gender cells, and its 48 group values all lie between 0.052 and 0.119 (derived). This neuron acts the same way whatever the genders are.

## What this means

The writer-level search points to neurons that are causal on held-out prompts, at many times the random level. But the IOI prompts mix name genders at random. So a part of the top neuron effects is a gender shortcut, not the name-tracking mechanism that IOI is meant to test. L6 n330 and L5 n794 act in all four gender cells, so gender does not explain them. [Exp-ioi-gender](Exp-ioi-gender) tests the gender reading directly.

For the method comparison, most round-2 conclusions survive new seeds and held-out prompts. Two claims are seed dependent: equal head recall across read directions, and AtP-edge recovery of the 2-layer circuit. First-appearance ranking is not the cause of the GW head-recall advantage in GPT-2.

## Limits

- One model and one task family for Part A. The neuron candidates come from seed-0 GW-LN scores only.
- The ablation is single-position mean ablation with an ABC mean. Other baselines can give other effects.
- The gender split was added after the run, from a look at one neuron's outputs. It is a reading, not a tested claim.
- The held-out IOI prompts use the same 8 templates. So the test covers new prompt draws, not new templates.
- Random baselines in Part B use fewer draws than round 2 (5 against 20 for IOI, 30 against 100 for GPT-2 induction).
- The greedy pruning method and the natural-text induction data from round 2 were not rerun.
- L6 n437 passes its test by a small margin: one random L6 neuron exceeds its effect.
- The literature check found no paper that names L11 n2926, L5 n1319 or L6 n330. One paper that catalogues L11 neurons was checked by abstract only.

## Run details

- Date: 2026-11-16 (ledger, round 3 header). The run doc pre-registration is dated the same day. Wall time is not recorded.
- Hardware: Mac (run doc, "Compute: Mac"). No Colab session was used. Chip and memory are not recorded.
- Deviations: the first attn-only-2l launch hung for about 25 minutes on a Hugging Face Hub request. We killed it and restarted it offline before any result. Code and pre-registration did not change. The AtP prediction column uses the pooled clean LD of the new prompts (3.22), not the seed-0 value. No modes or cluster report exist for this run. The gender split was added post hoc.
- Ledger ids: C34 (Part A), C35 (Part B).
- Code: `playground/ioi_neurons_seeds/` (`parta.py`, `analyze_a.py`, `read.py`, `gender.py`, `runb_ioi.py`, `analyze_b.py`, `runb_attn.py`, `runb_gpt2.py`, `analyze_ind.py`, `rerank_r2.py`). It reuses `playground/global_walk_ioi/gw.py` and `playground/global_walk_induction/attn.py`, `gpt2.py`. Figure data: `playground/ioi_neurons_seeds/figdata/`. Figure script: `playground/ioi_neurons_seeds/plot_wiki.py`.
- Notebook: `experiments/ioi_neurons_seeds/ioi_neurons_seeds.ipynb`.
- Run doc: `docs/thesis/runs/ioi_neurons_seeds.md`.
- Parent experiments: [Exp-global-walk-ioi](Exp-global-walk-ioi), [Exp-global-walk-induction](Exp-global-walk-induction). Child experiment: [Exp-ioi-gender](Exp-ioi-gender).
