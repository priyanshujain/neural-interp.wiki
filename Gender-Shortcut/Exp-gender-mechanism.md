# Where does GPT-2 small carry the gender of the names in IOI?

GPT-2 small is more confident on indirect object prompts when the two names differ in gender. We asked which parts of the model carry this gender signal. We swapped the gender of one name, copied single components between the two swapped runs, and measured the change in the answer margin. The gender gap is 1.018 logits. Two neurons do not hold it: the signal starts at the repeated name tokens, passes through the S-inhibition heads and head 9.7, and reaches neuron L11 n2926 and MLP layer 11 at the last token. The known IOI head circuit therefore uses gender, which corrects the earlier claim that only neurons absorb the shortcut.

## Background

The indirect object identification (IOI) task gives prompts like "Then, Martin and Mary went to the market. Mary gave a ball to". The correct next token is the indirect object (IO), here " Martin". The other name, " Mary", is the subject (S). S appears twice: S1 in the first clause and S2 in the second clause. END is the last token position, where the model predicts the answer.

The metric is the logit difference (LD): the logit of the IO token minus the logit of the S token at END, in logits. A higher LD means the model prefers the correct name more strongly.

Wang et al. (2022) described the IOI circuit in GPT-2 small as classes of attention heads. Name mover heads (9.6, 9.9, 10.0) attend from END to the IO name and copy it to the output. S-inhibition heads (7.3, 7.9, 8.6, 8.10) tell the name movers to ignore S. Backup name movers (9.0, 9.7, 10.1, 10.2, 10.6, 10.10, 11.2, 11.9) take over when name movers fail. Negative name movers (10.7, 11.10) push against the answer. Head "9.7" means layer 9, head 7.

Our earlier experiment [Exp-ioi-gender](Exp-ioi-gender) split the IOI prompts by name gender. A SAME prompt has IO and S of the same gender. A MIX prompt has IO and S of different genders. Clean LD was 3.814 logits on MIX and 2.802 logits on SAME, a gap of 1.012 [0.915, 1.114] logits (95% bootstrap CI). That run found two neurons whose effect depends on gender, L11 n2926 at END and L5 n1319 at S2 ("neuron 2926 of the MLP in layer 11"). The attribution methods it tested gave these two neurons 4% to 11% of LD on standard prompts. It also said the head circuit does not change with gender. This run asks where the rest of the gap lives.

## Question and prediction

Hypothesis: the gender gap is spread over many components, and the IOI head circuit takes part in it.

A component "carries gender signal" if its patch share (defined in Method) is at least 0.05 and the lower CI bound is above 0. The pre-registered criteria were:

- Neurons are not enough (P1): the 6 candidate gender neurons together explain less than half of the gap (upper CI bound below 0.5). If this passes, the neuron story from Exp-ioi-gender is incomplete.
- Name movers carry gender (P2): the name mover class carries gender signal by the rule above. This tests whether the head circuit uses gender.
- Name movers read gender in attention (P3): the summed END attention of 9.6, 9.9 and 10.0 to S2 is lower when the names differ in gender. The mean difference must be at most -0.01 and the upper CI bound below 0. This tests one route by which gender could make the task easier.
- Direct path (P4): the name embeddings carry gender signal straight to the logits through the head value and output weights, by the rule above. This tests whether gender needs any computation at all.

## Method

We used GPT-2 small and the prompts of Exp-ioi-gender: 3 seeds, 24 groups per seed (12 templates, each in ABBA and BABA name order), so 72 groups. Each group has 30 MIX prompts, 2,160 MIX prompts in total. The name list has 30 single-token names (13 female, 17 male).

For each MIX prompt x (IO a, S b) we built 4 counterfactual prompts by replacing token ids:

- S gender swap (Sg): S1 and S2 become a new name of the gender of a. The prompt becomes SAME.
- S name control (Sn): S1 and S2 become a new name of the gender of b. The prompt stays MIX.
- IO gender swap (Ig) and IO name control (In): the same two swaps for the IO name.

The name control exists because any new name changes LD a little. Sn and Sg both change the name identity, and only Sg also changes the gender. So a difference between Sn and Sg comes from gender, not from a new name.

The paired gap is G_S = mean LD(Sn) minus mean LD(Sg), each with its own name tokens. G_I is the same gap for the IO swap.

Activation patching runs the model on x but replaces the output of one component with its value from another prompt. For each component c we ran x twice: once with c copied from Sn, once with c copied from Sg. The patch effect Delta_c is the LD difference between these two runs, in logits. Both runs measure LD with the names a and b of x. The share is Delta_c divided by G_S, computed per group and then averaged.

We patched these components: 6 candidate neurons, each of the 144 heads, each MLP layer (at all positions, at END only, at S2 only), each head class jointly, all heads, all MLP layers, and the S name embedding. The direct path sends the embedding difference through each head's value and output weights to the END logits, with attention patterns and LayerNorm scales of x held fixed.

Patching asks "does this component transmit the gender change". Mean ablation asks a second question: "how much LD does the model lose without this component". We replaced each neuron and each head with its mean on control prompts that use three unrelated names (the ABC means of Exp-ioi-gender, random-gender names). We measured the LD drop on MIX and on SAME test prompts (72 groups, 15 prompts each). The gap share of a unit is (drop on MIX minus drop on SAME) divided by (LD on MIX minus LD on SAME).

We also read the attention of each Wang head from END to S2 and to IO, in the Sn run and the Sg run, paired over prompts. Last, we built a descriptive graph of strongest components, chosen by a rule after the run. The edge from c to d is the mediated effect: Delta_c minus Delta_c with d held at its value on x.

Exact settings:

- Counterfactual names: `numpy.random.default_rng([seed, group, 77])`, one draw per prompt in the order Sg, Sn, Ig, In.
- Candidate neurons: L11 n2926 END, L5 n1319 S2, L7 n3050 S2, L11 n2627 END, L0 n1457 S2, L9 n255 END.
- Statistics: mean over 72 groups, 10,000 bootstrap resamples over groups, seed 0.

## Results

### The gap reproduces in the paired design

The paired gender gap is G_S = 1.018 [0.948, 1.090] logits (median 1.016). LD(Sn) is 3.740 [3.557, 3.922] logits and LD(Sg) is 2.722 [2.571, 2.872] logits. The IO swap gives G_I = 0.997 [0.927, 1.067] logits. The unpaired gap of Exp-ioi-gender reproduces at 1.012 logits. So the gender change alone moves LD by about 1 logit, with name identity held constant.

### Many components carry gender, and the neurons are not enough

![Patch share of the gender gap for selected components](images/gender_mechanism_shares.png)

The S-inhibition class has the largest share. Three bars, including that class, sit above the full gap. Each bar is the share of G_S that one patch moves, with its 95% bootstrap CI. The dashed line marks a share of 1, the full gap. Gray bars include a patch at S2 only, which overstates the effect (see Limits).

| component | patch effect (logits) | share of G_S |
|---|---|---|
| S name embedding | 0.701 [0.621, 0.781] | 0.739 [0.646, 0.833] |
| all 12 MLP layers | 0.892 [0.815, 0.967] | 0.956 [0.851, 1.065] |
| neuron L11 n2926 at END | 0.979 [0.935, 1.021] | 1.075 [0.974, 1.181] |
| neuron L5 n1319 at S2 (S2 only) | 0.457 [0.438, 0.477] | 0.490 [0.453, 0.531] |
| neuron L11 n2627 at END | -0.304 [-0.323, -0.285] | -0.337 [-0.376, -0.301] |
| 6 neurons together | 1.349 [1.292, 1.406] | 1.471 [1.340, 1.609] |
| MLP0 at S2 (S2 only) | 2.446 [2.329, 2.564] | 2.637 [2.412, 2.880] |
| MLP0, all positions | 0.578 [0.501, 0.654] | 0.593 [0.515, 0.671] |
| MLP11 at END | 0.577 [0.546, 0.607] | 0.633 [0.571, 0.698] |
| head 9.7 | 0.746 [0.700, 0.795] | 0.802 [0.730, 0.882] |
| head 8.10 | 0.643 [0.608, 0.677] | 0.691 [0.631, 0.756] |
| head 7.3 | 0.405 [0.386, 0.425] | 0.428 [0.397, 0.460] |
| head 7.9 | 0.319 [0.296, 0.343] | 0.338 [0.307, 0.371] |
| S-inhibition heads | 1.684 [1.591, 1.777] | 1.801 [1.652, 1.961] |
| backup name movers | 0.656 [0.614, 0.698] | 0.703 [0.640, 0.771] |
| name movers | 0.172 [0.153, 0.192] | 0.185 [0.161, 0.210] |
| negative name movers | -0.299 [-0.331, -0.263] | -0.320 [-0.367, -0.271] |
| direct path | -0.039 [-0.042, -0.037] | -0.042 [-0.046, -0.038] |

The shares do not add up. The single-head shares sum to 2.633 and the single MLP-layer shares sum to 2.480. One patch keeps the rest of the run on x, so opposing parts (negative name movers, L11 n2627) do not react. A share near 1 therefore means "this component alone moves LD as much as the full gender change". It does not mean the component holds the whole gap. 50 components pass the carrier rule. The direct path through head output weights is slightly negative, so this route does not carry the gap.

The IO swap has different carriers. The IO embedding moves 0.833 [0.742, 0.925] logits. L11 n2926 moves -0.504 [-0.551, -0.461] logits and L5 n1319 moves 0.016 logits. So these gender neurons read the gender of S, not of IO.

### Mean ablation agrees on the main units

Without the 6 neurons, the model loses about half of the gap by median, and more by mean.

| unit | LD drop on MIX (logits) | LD drop on SAME (logits) | gap share, mean [CI], median |
|---|---|---|---|
| L11 n2926 END | 0.270 [0.234, 0.305] | -0.002 [-0.011, 0.009] | 0.379 [0.283, 0.501], 0.256 |
| L5 n1319 S2 | 0.261 [0.247, 0.276] | 0.047 [0.025, 0.069] | 0.266 [0.220, 0.328], 0.236 |
| L7 n3050 S2 | 0.108 [0.099, 0.117] | -0.006 [-0.010, -0.003] | 0.151 [0.116, 0.206], 0.119 |
| L0 n1457 S2 | 0.083 [0.074, 0.093] | -0.007 [-0.018, 0.005] | 0.122 [0.095, 0.163], 0.092 |
| L9 n255 END | 0.081 [0.076, 0.086] | 0.005 [0.003, 0.007] | 0.099 [0.079, 0.127], 0.082 |
| L11 n2627 END | -0.093 [-0.106, -0.081] | 0.000 [-0.003, 0.003] | -0.128 [-0.164, -0.098], -0.081 |
| 6 together | 0.516 [0.476, 0.556] | 0.047 [0.011, 0.084] | 0.612 [0.495, 0.779], 0.462 |

L11 n2926 matters only on MIX prompts: it drops LD by 0.270 logits on MIX and by -0.002 on SAME. Among heads, the largest gap shares are 10.7 (-0.835), 11.10 (-0.623), 7.3 (0.340), 9.7 (0.338), 8.10 (0.301), 9.6 (-0.253) and 7.9 (0.252). The same units lead in patching, and the negative name movers again oppose the gap.

### Name movers read gender as more attention to IO

When the names differ in gender, name movers look more at IO, not much less at S. The summed END attention of 9.6, 9.9 and 10.0 to S2 changes by -0.015 [-0.019, -0.012] (median -0.010) in Sn against Sg. Their attention to IO changes by +0.182 [0.173, 0.192]. Per head, attention to IO is 0.746 against 0.674 (9.9), 0.641 against 0.587 (9.6) and 0.405 against 0.348 (10.0), MIX against SAME. Their own output patch is small (share 0.185). This suggests the attention change comes from upstream components, but we did not test that.

### The signal flows from the S tokens to the last layer

The largest mediated edges, in logits, are:

- S embedding to L11 n2926: 0.996 [0.951, 1.039].
- MLP0 at S2 to L11 n2926 0.724, to MLP11 at END 0.574, to L5 n1319 0.524, to 8.10 0.519, to 9.7 0.501, to 7.3 0.471.
- S embedding to 8.10 0.532, to 7.3 0.414, to 7.9 0.229.
- Head 9.7 to L11 n2926 0.562 and to MLP11 at END 0.428.
- To the logits with other graph nodes frozen: 8.10 0.764, 7.3 0.621, 7.9 0.414, 9.7 0.318, MLP11 at END -0.409.

The edges are not additive either. Read them as the route of the signal, not as parts of a budget.

### Criteria

| criterion | result | verdict |
|---|---|---|
| Neurons are not enough (P1) | patch share 1.471 [1.340, 1.609], mean-ablation share 0.612 [0.495, 0.779] | fail |
| Name movers carry gender (P2) | share 0.185 [0.161, 0.210] | pass |
| Name movers read gender in attention (P3) | difference -0.015, CI upper bound -0.012 | pass, small effect |
| Direct path (P4) | share -0.042 [-0.046, -0.038] | fail |

P1 fails in the direction the hypothesis did not expect: the 6 neurons transmit more than the full gap when patched. Under mean ablation they explain about half (median 0.462). P4 fails because the direct path is near zero.

## Worked example

Take seed 1, group 0. The prompt x is "Then, Martin and Mary went to the market. Mary gave a ball to". IO is " Martin" and S is " Mary". The model gives LD 4.115 logits.

1. Name control Sn replaces Mary with Sarah (also female, so still MIX). LD rises to 5.627 logits.
2. Gender swap Sg replaces Mary with Sid (male, same gender as Martin, so SAME). LD falls to 3.546 logits.
3. The top 5 next tokens on x are Martin (-77.56), the (-79.42), them (-80.39), her (-80.50), a (-80.92). On Sg, " his" appears in the top 5 (-71.49). A gendered pronoun competes with the names.
4. Patch L11 n2926 on x, with the 2 names of x. Copied from Sn, LD is 4.314. Copied from Sg, LD is 3.807. This one neuron moves LD by 0.507 logits.
5. Patch head 8.10 the same way: LD 4.082 from Sn against 3.370 from Sg, a change of 0.712 logits.
6. Patch head 9.7: LD 4.235 against 3.798, a change of 0.437 logits.

On this prompt Sn minus Sg is 2.081 logits (derived: 5.627 minus 3.546). The three patches move 0.507, 0.712 and 0.437 logits, which is 24%, 34% and 21% of it (derived). Each component passes on part of the gender change, none passes all of it.

## What this means

The gender shortcut is not a side channel held by two neurons. In the descriptive graph, it enters at the S name tokens (MLP0 and the embedding). It passes through the S-inhibition heads 8.10, 7.3 and 7.9 and head 9.7. It reaches L11 n2926 and MLP11 at END. This corrects [Exp-ioi-gender](Exp-ioi-gender): the Wang head set is the same, but heads inside it carry gender. For the larger project, in GPT-2 small, a circuit found on standard IOI prompts mixes the IOI algorithm with a gender cue. This holds at head level and at neuron level.

Next experiments:

- [Exp-gender-paths](Exp-gender-paths) patches S1 and S2 together, uses path patching, and measures a joint-patch curve.
- [Exp-gender-heads-reconcile](Exp-gender-heads-reconcile) sets one rule for which heads count as gender heads.
- [Exp-gender-medium-heads](Exp-gender-medium-heads) runs the same design in GPT-2 medium.

## Limits

- Single-component shares exceed 1 and do not add. They rank components but do not split the 1.018 logits into parts.
- A patch at S2 only gives S2 the other gender while S1 keeps the old one. In the Sg run S1 and S2 then disagree, which breaks the repeated-name signal. So S2-only values (MLP0 at S2 with share 2.637, the three S2 neurons) mix gender with this mismatch. Treat them as upper bounds. MLP0 at all positions gives 0.593. We found this problem after the run.
- The S embedding patch moves 0.701 logits, less than G_S. LD uses the S token of x, and that token is absent from both counterfactuals.
- P3 passes, but the drop in attention to S2 is only 0.015.
- One model, one list of 30 names, 12 templates. The graph nodes were picked after the run by the pre-registered rule, and the graph is descriptive.
- A path bug wrote the first 8 groups and 41 mean-ablation files to another folder. We moved them; the code that made them did not change.

## Run details

- Date: 2026-11-16 (run doc). The ledger round header says 2026-11-17. Ledger: C39, status partly supported.
- Hardware: Mac (MPS, Apple GPU backend), 0 Colab compute units. The sources do not give the chip or memory.
- Wall time: not recorded in the sources. The log files span about 15:11 to 17:55 on 2026-11-16, an estimate of 2 h 44 min that includes idle time.
- Code: `playground/gender_mechanism/` (gm.py, ma.py, gm_graph.py, analyze.py, analyze_ma.py, analyze_graph.py, examples.py, make_nb.py). Figure script: `playground/gender_mechanism/plot_wiki_shares.py`.
- Outputs: `playground/gender_mechanism/out/`, `outm/`, `outg/`, `figdata/`.
- Notebook: `experiments/gender_mechanism/gender_mechanism.ipynb`.
- Run doc: `docs/thesis/runs/gender_mechanism.md`.
