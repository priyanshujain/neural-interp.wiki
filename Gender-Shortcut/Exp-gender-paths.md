# Which connections in GPT-2 small carry the gender signal, and do the parts add up?

GPT-2 small finds the indirect object more easily when the two names in a prompt differ in gender. An earlier run located parts of this gender effect, but its per-part numbers did not add up, and one value (2.637 of the gap) was an artefact. This run measures the parts again in three ways: patches at both subject positions, path patches of three named connections, and a cumulative patch of up to 40 parts. Each of the three connections carries about half of the gender gap (shares 0.46 to 0.50), and two of them have clean controls. The cumulative patch does not add up: it rises to 1.80 times the gap, then falls to a plateau near 0.7, so the gap has no additive split under this metric.

## Background

The task is indirect object identification (IOI). A prompt names two people, repeats one of them, and the model must complete with the other name. Example: "Then, Sarah and Peter were working at the hospital. Sarah decided to give a necklace to". The correct answer is the indirect object (IO), "Peter". The repeated name is the subject (S), "Sarah". S1 is the first position of the subject name, S2 is its second position, and END is the last token.

The metric is the logit difference (LD): the logit of the IO name minus the logit of the S name, at END. A MIX prompt has an IO and an S of different gender. A SAME prompt has an IO and an S of the same gender. The parent run [Exp-ioi-gender](Exp-ioi-gender) found LD 3.814 logits on MIX prompts and 2.802 on SAME prompts.

[Exp-gender-mechanism](Exp-gender-mechanism) turned this into a paired gap. For each MIX prompt x it builds two counterfactual prompts by replacement of the subject name at S1 and S2:

- Gender change (Sg): the new subject name has the gender of the IO. The prompt becomes SAME.
- Name control (Sn): the new subject name has the gender of the old subject. The prompt stays MIX.

The gender gap G_S is mean LD on Sn prompts minus mean LD on Sg prompts. Both prompts change the name identity, so only the gender change differs between them.

Activation patching runs the model on x but copies one part's activation from another prompt. The patch effect Delta of a part is LD of x with the part copied from Sn, minus LD of x with the part copied from Sg. LD always uses the IO and S tokens of x. The share of a part is Delta divided by G_S. A share of 1 means the part alone reproduces the whole gap.

Parts have short names. "9.7" is attention head 7 in layer 9. "MLP0" or "M0" is the multilayer perceptron (MLP) of layer 0. "L11 n2926" is neuron 2926 of the layer 11 MLP. "@S12" means a patch at S1 and S2 together. "@END" means a patch at the END position only, and "@rest" means all other positions. Head roles come from Wang et al. (2022). S-inhibition heads move subject information to END. Name-mover heads copy the answer name to the output. This page uses three S-inhibition heads (8.10, 7.3, 7.9) and three name movers (9.6, 9.9, 10.0). Wang et al. also list 8.6 as an S-inhibition head, and the sources do not say why it is left out. In the curve table, "H" means a head and "M" means an MLP layer.

The parent run left two problems. Single-part shares did not add up. Its MLP0 patch at S2 only gave share 2.637, because a patch at S2 alone makes S1 and S2 disagree (a mismatch that is not a gender effect).

## Question and prediction

Hypothesis: the gender gap flows through three named connections, and a small set of parts reproduces it when patched together.

- Mismatch fixed (J1): MLP0@S12 has an upper bound of its 95% confidence interval (CI) below 2.637. This shows that the old value came from the S1/S2 mismatch.
- Subject to name movers (E1): the S-inhibition heads, sent into the queries of the name-mover heads, carry gender. Its control has mean absolute share below 0.05.
- Head to neuron (E2): head 9.7, sent into L11 n2926 at END, carries gender. Its control has mean absolute share below 0.05.
- First MLP to S-inhibition (E3): MLP0@S12, sent into the S-inhibition heads, carries gender. Its control has mean absolute share below 0.05.
- Curve reaches the gap (C1): a cumulative patch reaches share 0.9 within 40 parts.
- Small set (C2): a pruned set of at most 8 parts has share at least 0.8, with a CI lower bound at least 0.7.
- Random sets fail (C3): random sets of the same size have mean share below 0.2.

A part "carries gender" when its share is at least 0.05 and the lower bound of its CI is above 0. The controls send the same change into parts outside the named circuit. A control near 0 shows that the effect needs the named receiver and is not a general leak of the change.

## Method

Data and gap are as in Exp-gender-mechanism, unchanged. GPT-2 small, prompts from Exp-ioi-gender with seeds 1, 2 and 3. Each seed has 24 groups, so 72 groups and 2,160 prompts. A group is a set of 30 MIX prompts that share one template and one name order. There are 12 templates, and each template gives two groups: ABBA (the IO name comes first) and BABA (the subject name comes first). Each prompt in a group draws its own two names, place and object. In 14 of the 30 prompts the IO is female, in 16 the IO is male. The 30 prompts are the 15 fit and 15 test prompts of Exp-ioi-gender, joined.

Step 1, joint patches. We patch MLP0, three subject-position neurons (L0 n1457, L5 n1319, L7 n3050) and every MLP layer at S1 and S2 together. This removes the S1/S2 mismatch.

Step 2, path patching. Path patching measures one connection from a sender part u to a receiver part v. We compute the change of u's output between the counterfactual and x. We run x clean and add this change only to the input of v. LayerNorm is recomputed on the changed input, and all later parts run free. Every other part keeps its clean input. So the effect passes only by the direct residual route from u to v. Receiver inputs are the queries for E1, the neuron input at END for E2, and queries, keys and values for E3.

- E1: 8.10, 7.3, 7.9 together into the queries of 9.6, 9.9, 10.0 together. Control (E1c): the same senders into heads 9.1, 9.2, 10.4.
- E2: head 9.7 into L11 n2926 at END. Control (E2c): 9.7 into 5 random L11 neurons at END.
- E3: MLP0@S12 into 8.10, 7.3, 7.9. Control (E3c): MLP0@S12 into heads 7.0, 7.1, 8.0.

The control heads are not in the Wang et al. lists. A sanity edge with no changed input (E0) must give 0.

Step 3, cumulative curve. The pool has 180 parts that do not overlap and together cover the model: 144 heads, plus each MLP layer split into @S12, @END and @rest. We sort the pool by single-patch Delta, largest first. Then we patch the top k parts together for k = 1 to 40. We prune the first prefix with share at least 0.8: we drop members one at a time while the share stays at least 0.8. Random sets of the same size, drawn from pool ranks below 40, test whether any part of that size does the same.

Exact settings:

- Share: per group, then mean over 72 groups. Medians reported too.
- CI: 10,000 bootstrap resamples over groups, seed 0, percentile 95%.
- Counterfactual names: generator `numpy.random.default_rng([seed, group, 77])`, as in Exp-gender-mechanism.
- E2c neurons: `default_rng(0)`, 2926 and 2627 excluded.
- Random sets: 20 sets, `default_rng(1)`.
- Head single-patch Deltas for the sort come from Exp-gender-mechanism. MLP pieces come from this run.

## Results

The gap reproduces the parent run: G_S = 1.018 logits, [0.948, 1.090], 95% bootstrap CI, median 1.016.

### Patches at both subject positions fix the mismatch

MLP0 carries 0.575 of the gap with both subject positions patched, not 2.637.

| part | Delta, both positions (logits) | share, both positions | share, S2 only |
|---|---|---|---|
| MLP0@S12 | 0.562 [0.483, 0.640] | 0.575 [0.495, 0.654] | 2.637 [2.412, 2.880] |
| MLP0 at S1 only | 0.707 | 0.783 [0.694, 0.877] | not run |
| L0 n1457@S12 | 0.318 [0.305, 0.332] | 0.340 [0.314, 0.368] | 0.273 |
| L5 n1319@S12 | 0.565 [0.537, 0.592] | 0.614 [0.559, 0.675] | 0.490 |
| L7 n3050@S12 | 0.310 [0.291, 0.329] | 0.340 [0.305, 0.378] | 0.259 |
| subject name embedding, both positions | 0.701 [0.621, 0.781] | 0.739 [0.646, 0.833] | not run |

The new MLP0 value 0.575 is close to the parent's all-position MLP0 value (0.593). The three neurons grow with both positions patched, so they are real gender carriers. MLP layers 0, 1, 3, 5, 6, 7 pass the carrier rule @S12, layers 9 and 11 pass @END, and M7@rest passes. J1 passes.

### Three connections each carry about half of the gap

![Left: joint share against number of parts patched. Right: three named edges against their controls.](images/gender_paths_curve_edges.png)

*Left panel: the joint share of the top k parts, with its 95% CI band. It overshoots the whole gap (dashed line at 1) at k = 2 and 3, drops when M0@S12 joins at k = 4, and stays near 0.7 to k = 40. Right panel: each named edge (blue) carries about half of the gap, and each control edge (gray) is near 0. Only the E3 control is above the 0.05 limit.*

| edge | Delta (logits) | share | median share |
|---|---|---|---|
| E1: 8.10+7.3+7.9 into queries of 9.6+9.9+10.0 | 0.436 [0.396, 0.477] | 0.474 [0.418, 0.536] | 0.411 |
| E1c: same senders into 9.1+9.2+10.4 | 0.029 | 0.030 [0.026, 0.034] | 0.030 |
| E2: 9.7 into L11 n2926 at END | 0.457 [0.430, 0.485] | 0.495 [0.449, 0.544] | 0.457 |
| E2c: 9.7 into 5 random L11 neurons | 0.000 | 0.0001 (mean absolute) | not reported |
| E3: MLP0@S12 into 8.10+7.3+7.9 | 0.423 [0.394, 0.453] | 0.458 [0.411, 0.509] | 0.421 |
| E3c: MLP0@S12 into 7.0+7.1+8.0 | 0.060 [0.052, 0.067] | 0.068 [0.057, 0.079] | 0.055 |
| E0: no input changed | 0.000 | 0.000 | not reported |

E1 and E2 pass. E3 fails by the pre-registered rule: the edge carries gender, but its control share 0.068 is above 0.05. MLP0 output at the subject also reaches heads in layers 7 and 8 outside the Wang lists. E3 is still 6.7 times its control (derived: 0.458 / 0.068).

Within E1, the edges into 10.0 carry most of the effect: 0.153 from 8.10, 0.098 from 7.3, 0.084 from 7.9. Edges into 9.9 are 0.030 to 0.058. Edges into 9.6 are slightly negative, -0.008 to -0.023. The 9 single pairs sum to 0.338, less than the joint 0.474. Within E3, single receivers give 8.10 0.189, 7.9 0.146, 7.3 0.096 (sum 0.431, joint 0.458).

### The cumulative patch does not add up

The joint share overshoots to 1.80, then drops to about 0.57 when MLP0 joins, and stays below 0.72 up to k = 40.

| k | part added | single Delta (logits) | joint share | joint Delta (logits) |
|---|---|---|---|---|
| 1 | H9.7 | 0.746 | 0.802 [0.730, 0.882] | 0.746 |
| 2 | H8.10 | 0.643 | 1.516 [1.397, 1.648] | 1.414 |
| 3 | M11@END | 0.577 | 1.800 [1.658, 1.955] | 1.666 |
| 4 | M0@S12 | 0.562 | 0.565 [0.478, 0.653] | 0.560 |
| 5 | M5@S12 | 0.411 | 0.569 | 0.563 |
| 6 | H7.3 | 0.405 | 0.634 | 0.626 |
| 7 | H7.9 | 0.319 | 0.688 | 0.675 |
| 10 | H6.0 | 0.242 | 0.668 | 0.657 |
| 20 | M6@S12 | 0.080 | 0.695 | 0.679 |
| 30 | H10.0 | 0.049 | 0.655 | 0.629 |
| 40 | M9@S12 | 0.025 | 0.711 [0.619, 0.803] | 0.676 |

The left panel of the figure shows the full curve with its CI band. Read the dashed line as the whole gap.

C1, C2 and C3 pass on paper, but the passes are empty. Share 0.9 is reached at k = 2. The first prefix with share 0.8 is k = 1, so pruning had nothing to remove. The pruned set is head 9.7 alone, share 0.802 [0.730, 0.882], which is its single-patch value. The 20 random single parts from ranks 41 to 180 give mean share -0.011, median -0.001, range -0.097 to 0.019.

The overshoot likely has this cause, which this run does not test directly. Some parts oppose the gender signal: the negative name-mover heads 10.7 and 11.10 and neuron L11 n2627 (found in Exp-gender-mechanism). In a partial patch they keep clean inputs and do not push back. When an upstream source such as MLP0 at the subject is also patched, they receive the gender change and cancel part of it. So a partial joint share is not a fraction of a fixed budget. The plateau near 0.7 is close to the subject embedding total of 0.739.

## Worked example

Take the group whose first prompt is "Then, Sarah and Peter were working at the hospital. Sarah decided to give a necklace to". IO is Peter (male), S is Sarah (female), so the prompt is MIX.

1. Sn replaces both "Sarah" tokens with "Lucy", another female name. The prompt stays MIX.
2. Sg replaces both "Sarah" tokens with "Paul", a male name. The prompt becomes SAME.
3. The group gap G_S is 0.582 logits. The model is more sure of Peter with the subject Lucy than with Paul.
4. E1 path patch: the S-inhibition change into the name-mover queries gives Delta 0.547 logits. Its control E1c gives 0.026.
5. E2 path patch: the 9.7 change into L11 n2926 gives 0.474 logits.
6. E3 path patch: the MLP0 change into the S-inhibition heads gives 0.200 logits. Its control E3c gives 0.081.

All values are group means over the 30 prompts of this group. In this group, E1 is 0.94 of G_S (derived: 0.547 / 0.582). E3 is only 2.5 times its control (derived: 0.200 / 0.081), against 6.7 times for the run mean. Other groups differ: in the group "Then, Martin and Mary went to the market. Mary gave a ball to" (Sn Sarah, Sg Sid), G_S is 1.309 and E1, E2, E3 are 0.314, 0.358, 0.309.

## What this means

A write-up can state three path-patched connections with their shares: MLP0 at the subject into S-inhibition (0.46, control not clean), S-inhibition into name-mover queries (0.47, mostly into 10.0), and 9.7 into L11 n2926 (0.50). The old S2-only MLP0 value of 2.637 was an artefact. The goal "additive and clean" fails under this metric. It must not say "9.7 explains 80% of the gap".

Next: [Exp-gender-heads-reconcile](Exp-gender-heads-reconcile) fixes one gender-head list. [Exp-gender-medium-heads](Exp-gender-medium-heads) studies the plateau below 1.

## Limits

- G_S uses the tokens of each counterfactual, but patches measure LD with the tokens of x. This is one reason the plateau (0.71) and the embedding total (0.739) stay below 1.
- Path patching counts only the direct residual route from sender to receiver. Routes through intermediate MLPs are not counted.
- The sort order and the pruned set use the same 72 groups. They describe this data and are not held-out predictions.
- E3 fails its control.
- The planned graph edges between members of the pruned set do not exist, because the set has one member.
- One model, 30 names, 12 templates.

## Run details

- Date: 2026-11-16.
- Hardware: Mac, using the Metal Performance Shaders (MPS) backend. Colab 0 compute units. The sources do not record the chip, memory or wall time.
- Ledger id: C44 (supported for E1 and E2).
- Code: `playground/gender_paths/` (`pp.py`, `driver.py`, `analyze.py`, `examples.py`, `make_nb.py`). Figure script: `playground/gender_paths/plot_wiki.py`.
- Data: checkpoints in `playground/gender_paths/out/`, figure data in `playground/gender_paths/figdata/`.
- Notebook: `experiments/gender_paths/gender_paths.ipynb`.
- Run doc: `docs/thesis/runs/gender_paths.md`.
- Deviation: a path bug first wrote outputs to `playground/ioi_neurons_seeds/`. They were moved, and the code that computed them did not change.
