# Which attention heads carry gender, under one rule?

Two earlier experiments named different "gender heads" in GPT-2 small, so the project had two lists. We set one rule: a head must pass a patch test and an ablation test. Ten heads pass. With this list, circuits from two circuit-finding methods still hold more gender edges on mixed-name prompts than on same-gender prompts. The shift is small: 0.0136 of a 200-edge circuit for one method (about 2.7 edges) and 0.0325 for the other.

## Background

The task is IOI (indirect object identification). GPT-2 small reads a sentence like "Then, Steve and Kate went to the hospital. Kate gave a ring to" and must predict the name that is not repeated ("Steve"). The repeated name is the subject (S). The other name is the indirect object (IO). The metric is the logit difference (LD): the logit of the IO name minus the logit of the S name, in logits.

Earlier work found a shortcut. When IO and S have different genders, the model can pick "the name of the other gender". We use three prompt sets. STD draws names at random, as in the standard IOI data. SAME gives IO and S the same gender. MIX gives IO and S different genders. On this run's data, clean LD is 2.720 logits on SAME and 3.691 logits on MIX ([Exp-gender-edges](Exp-gender-edges)).

A "gender head" is an attention head that carries part of this MIX against SAME gap. [Exp-gender-edges](Exp-gender-edges) chose 7 heads by a relative ablation score (the ablation drop divided by clean LD, defined below): L3H6, L4H3, L5H10, L6H0, L7H3, L9H7, L11H1 (LxHy means layer x, head y; the short form 9.7 means L9H7). [Exp-gender-mechanism](Exp-gender-mechanism) ranked heads 9.7, 8.10, 7.3 and 7.9 top by activation patching. Activation patching copies one component's output from another prompt into the run and measures the change in LD. Heads 8.10 and 7.9 are not in the first list. A paper needs one list.

Some terms that appear later:

- Mean ablation: we replace a head's output with its mean over ABC prompts (prompts with three different random names). The drop is clean LD minus ablated LD, in logits.
- EAP (edge attribution patching) and ACDC (automatic circuit discovery) are two published methods that find a circuit as a set of edges between model components.
- A gender edge is a circuit edge with one end at a gender component. The gender components are the gender heads plus two neurons (L5 n1319 and L11 n2926) from earlier work.
- Gender fraction: gender edges divided by all edges in the circuit.

## Question and prediction

Hypothesis: one rule gives a single list of gender heads, and the edge result of [Exp-gender-edges](Exp-gender-edges) still holds with that list.

A head is a gender head if both tests pass:

- Patch test (A): the head's patch share is at least 0.05, and its 95% CI (confidence interval) lower bound is above 0. This tests whether the head moves LD when only the gender of S changes.
- Ablation test (B): the ablation drop on MIX minus the drop on SAME is at least 0.05 logits, with CI lower bound above 0. This tests whether the model needs the head more on MIX prompts.

The rule is one-sided. Heads that push against the gap are reported, but are not gender heads.

The edge result holds if both edge tests pass:

- EAP test (R1): for EAP circuits of 200 edges, the paired STD minus SAME gender fraction has CI lower bound above 0. Its mean must also be above the 95th percentile of random head sets.
- ACDC test (R2): the same test for ACDC circuits at threshold tau 0.01.

## Method

Patch test. For each MIX prompt we build two new prompts. In Sn, S becomes a new name of the same gender as S. In Sg, S becomes a name of the gender of IO. Both change S at both positions where it occurs. The gender gap G_S is mean LD on Sn minus mean LD on Sg, each scored with its own S name. For each head, Delta is LD of the original prompt with the head's output from Sn, minus LD with it from Sg. LD always uses the IO and S tokens of the original prompt. The share is Delta divided by G_S. Both counterfactuals use a new name, so name identity cancels and only the gender change remains.

Ablation test. We reuse the saved mean ablations of [Exp-gender-edges](Exp-gender-edges) on the same data. We use absolute drops in logits, not drops relative to clean LD. SAME has a lower clean LD, so a relative score inflates the SAME drop size. The absolute drop removes this scale effect.

Edge reanalysis. We keep the EAP and ACDC circuits of [Exp-gender-edges](Exp-gender-edges) unchanged and recount gender edges with the new list. The control draws 1,000 random head sets from non-gender heads, matched by layer. A real effect must beat the 95th percentile of these sets. The patch data (seed 4) built no circuit, so the head list is independent of the circuits.

Exact settings:

- Model: GPT-2 small.
- Head test data: seed 4, 24 groups (12 templates, two name orders), 30 MIX prompts per group (720 prompts), each with Sn and Sg.
- New names: generator `default_rng([4, group, 77])`, as [Exp-gender-mechanism](Exp-gender-mechanism). Patches cover all positions.
- EAP: 72 groups per set (seeds 1 to 3), circuit size k (edges kept) of 50, 100, 200, 500 and 1000. ACDC: pruning threshold tau 0.01, 16 groups for STD and SAME, 3 for MIX.
- Statistics: 10,000 bootstrap resamples over groups, seed 0, percentile CI.

## Results

### The gender gap on this data matches earlier seeds

G_S is 1.088 logits [0.990, 1.187], 95% bootstrap CI. LD on Sn is 3.820 logits and LD on Sg is 2.732 logits. [Exp-gender-mechanism](Exp-gender-mechanism) found 1.018 logits on seeds 1 to 3.

### Ten heads pass both tests

The new list is L4H3, L5H9, L6H0, L7H3, L7H9, L8H6, L8H10, L9H5, L9H7, L10H6.

![Each head as a point: patch share against ablation drop difference](images/gender_heads_reconcile_rule.png)

*Blue heads pass both dashed thresholds. Orange heads were on the old ablation list and now fail one test. Grey points are the other heads. Seven heads, all with negative share or drop, lie outside the axes.*

Each point is one of 144 heads, with 95% CI bars for named heads. A head joins the list only in the upper right box.

| head | patch share (A) | ablation drop, MIX minus SAME (B, logits) | on old ablation list | on old patching list |
|---|---|---|---|---|
| L9H7 | 0.719 [0.623, 0.821] | 0.276 [0.229, 0.327] | yes | yes |
| L8H10 | 0.648 [0.572, 0.731] | 0.220 [0.171, 0.271] | no | yes |
| L7H3 | 0.390 [0.349, 0.433] | 0.267 [0.238, 0.300] | yes | yes |
| L7H9 | 0.324 [0.275, 0.376] | 0.222 [0.176, 0.269] | no | yes |
| L6H0 | 0.231 [0.202, 0.260] | 0.159 [0.142, 0.177] | yes | no |
| L8H6 | 0.228 [0.175, 0.287] | 0.133 [0.093, 0.174] | no | no |
| L4H3 | 0.144 [0.119, 0.170] | 0.118 [0.093, 0.142] | yes | no |
| L9H5 | 0.115 [0.094, 0.141] | 0.053 [0.043, 0.063] | no | no |
| L10H6 | 0.067 [0.054, 0.080] | 0.077 [0.029, 0.122] | no | no |
| L5H9 | 0.063 [0.038, 0.087] | 0.158 [0.110, 0.207] | no | no |

The list holds all 4 patching heads and 4 of the 7 old ablation heads. Patch shares do not add up to 1. Each patch keeps the rest of the MIX run clean, so one head can move LD by a large part of the full gap.

Three old heads fail. L3H6 has share 0.039 [0.028, 0.049], below 0.05. L5H10 has a drop difference of 0.010 logits [-0.012, 0.032], so its CI includes 0. Its old pass came from the relative score only. L11H1 has share -0.018 [-0.040, 0.004].

Near misses pass A only: L3H0 (share 0.229, B 0.021 [-0.014, 0.056]) and L10H9 (share 0.105, B 0.038 logits). Heads that oppose the gap include L8H3 (share -0.357), L9H4 (-0.279) and L11H10 (-0.160).

Wang et al. (2022) gave IOI heads roles. S-inhibition heads tell the name movers to skip the S name. Name movers copy the IO name to the output. Backup name movers do the same job as a spare. Induction heads attend to the token after an earlier copy of the current token. In these roles the list has 4 S-inhibition heads (7.3, 7.9, 8.6, 8.10), 2 backup name movers (9.7, 10.6) and 1 induction head (5.9). Three heads (4.3, 6.0, 9.5) have no Wang role.

### The edge result holds, but it is weaker for EAP

| test | gender fraction, STD | gender fraction, SAME | STD minus SAME (paired) | random head sets, 95th percentile | pass |
|---|---|---|---|---|---|
| EAP, 200 edges (R1) | 0.3128 | 0.2992 | 0.0136 [0.0069, 0.0203] | 0.0053 | yes |
| ACDC, tau 0.01 (R2) | 0.3040 | 0.2715 | 0.0325 [0.0232, 0.0436] | 0.0080 | yes |

Both tests pass: STD circuits hold more gender edges than SAME circuits, above random head sets. The EAP shift is about 2.7 of 200 edges. The ACDC shift is about 12 of about 360 edges.

At other EAP sizes the STD minus SAME shift is:

| EAP circuit size (edges) | STD minus SAME | random 95th percentile |
|---|---|---|
| 50 | -0.0011 [-0.0108, 0.0089] | 0.0089 |
| 100 | 0.0107 [0.0028, 0.0189] | 0.0070 |
| 500 | 0.0189 [0.0133, 0.0242] | 0.0034 |
| 1000 | 0.0170 [0.0124, 0.0215] | 0.0028 |

The shift is absent at 50 edges and present from 100 edges up.

The new list changes the base level. With the old 7 heads, the gender fraction was about 0.10. With the new 10 heads it is about 0.31, because the new heads are central IOI heads with many edges. The EAP shift falls from 0.0224 to 0.0136. The ACDC shift rises from 0.0170 to 0.0325.

## Worked example

Take the prompt "Then, Steve and Kate went to the hospital. Kate gave a ring to". IO is Steve, S is Kate, so this is a MIX prompt. Clean LD is 5.536 logits.

1. Sn replaces Kate with Jane (same gender as S). LD on Sn is 4.336 logits.
2. Sg replaces Kate with James (gender of IO). LD on Sg is 2.553 logits. Only the gender changed, and LD fell by 1.783 logits.
3. We copy L8H10's output from Sn into the original run: LD 5.224 logits. From Sg: LD 4.334 logits. Delta is 0.890 logits.
4. For L9H7 the two runs give 5.265 and 4.918 logits, so Delta is 0.347 logits.
5. For L3H6 the two runs give 5.535 and 5.481 logits, so Delta is 0.054 logits.

On this prompt, L8H10 carries the gender change and L3H6 almost does not. This matches the rule: L8H10 is on the new list and L3H6 is off it.

## What this means

The project now has one named set of gender heads in GPT-2 small. The top of the list (9.7, 8.10, 7.3, 7.9, 6.0) is stable, and the tail is soft. The list holds core IOI heads. The largest shares belong to 9.7 (a backup name mover) and the S-inhibition heads 8.10, 7.3 and 7.9. The claim that circuit methods include more gender edges on STD than on SAME survives, as a small shift on a large base. These numbers replace the edge numbers of [Exp-gender-edges](Exp-gender-edges).

The edge from L9H7 to neuron L11 n2926 does not depend on the head list. In [Exp-gender-edges](Exp-gender-edges) it is in 0.444 of STD EAP circuits, 0.000 of SAME and 0.944 of MIX. [Exp-gender-medium-heads](Exp-gender-medium-heads) runs the head-level test in GPT-2 medium.

## Limits

- We chose the thresholds (0.05 share, 0.05 logits). L3H0 and L10H9 miss test B narrowly, and L3H6 misses test A narrowly.
- The head test uses one seed (4), 24 groups, one model and a list of 30 names.
- The random control matches heads by layer, not by how many edges a head has. Central heads get many edges, so this control is weak. The edge result is the weakest gender result in the project.
- EAP circuits are not faithful: abs(1 minus F) is 0.95 at 200 edges, where F is circuit LD divided by clean LD ([Exp-gender-edges](Exp-gender-edges)).
- ACDC uses 16 groups, one seed and one tau.

## Run details

- Date: 2026-11-16. Ledger: C45.
- Hardware: Mac, MPS backend. Colab 0 units. The patch log records 24 per-group times. They sum to 1,213 s (derived, patch step only, not total wall time).
- Code: `playground/gender_heads_reconcile/` (`ghr_patch.py`, `ghr_analyze.py`, `ghr_examples.py`, `make_nb.py`, figure script `plot_wiki_rule.py`).
- Outputs: `playground/gender_heads_reconcile/out/`, `figdata/`.
- Notebook: `experiments/gender_heads_reconcile/gender_heads_reconcile.ipynb`. It loads the per-group checkpoints of the detached run.
- Run doc: `docs/thesis/runs/gender_heads_reconcile.md`.
