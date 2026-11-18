# Do edge-level circuit methods also pick up the gender shortcut?

GPT-2 small can solve some name tasks with a gender cue instead of the intended algorithm. An earlier run showed this with node-level methods only. Here we ran two edge-level circuit methods on prompts with random genders (STD) and with equal genders (SAME). In both methods, STD circuits hold more gender edges than SAME circuits: about 2 percentage points more (EAP 0.0224 [0.0171, 0.0278], 95% bootstrap confidence interval, CI; ACDC 0.0170 [0.0047, 0.0286]). The main path is head L9H7 (layer 9, head 7) to neuron L11 n2926 (layer 11, neuron 2926) to the logits. The last edge, neuron to logits, is in 81% of EAP circuits on STD and 7% on SAME. The first edge, L9H7 to the neuron, is in 44% on STD and 0% on SAME. So the shortcut enters edge-level circuits too, not only node scores.

## Background

The task is IOI (indirect object identification). The model reads a prompt such as "Then, Kate and Bob went to the house. Bob gave a bone to" and must predict the other name, here "Kate". The name that repeats is S (subject), the correct answer is IO (indirect object). The metric is the logit difference (LD): logit of IO minus logit of S, in logits.

In the standard IOI data the two names have random genders, so about half of the prompts mix genders. In those prompts "pick the name of the other gender" gives the answer without the IOI algorithm. [Exp-ioi-gender](Exp-ioi-gender) built three prompt sets:

- STD: names drawn at random, as in the standard data.
- SAME: IO and S have the same gender.
- MIX: IO and S have different genders.

That run found two gender neurons, L5 n1319 and L11 n2926 (layer 5 neuron 1319, layer 11 neuron 2926). Clean LD is 3.347 logits on STD, 2.802 on SAME and 3.814 on MIX. L11 n2926 removes 0.000 of LD on SAME and 0.078 (a fraction of clean LD) on MIX. Three node-level gradient methods (GW-LN, AtP and EAP-IG, which score each node by gradients of LD) give the two neurons 0.115, 0.103 and 0.041 of STD LD, and 79 to 84% less on SAME. A review then noted that all three methods score nodes with gradients from one family. This run tests two methods that score edges instead.

Terms used on this page:

- Node: one component that writes to the residual stream (the running sum of component outputs). Here: the embedding, each of the 144 attention heads, each of the 12 MLP layers, and 4 single neurons.
- Edge: a connection from an upstream node u to a later node v. It carries the output of u into the input of v. The logits are also a node.
- Edge removal: replace the output of u in the input of v with the mean output of u over ABC prompts. ABC prompts use three random names, so they carry no IOI answer. This is mean ablation per edge.
- Circuit: the set of edges a method keeps. All other edges are removed.
- EAP (edge attribution patching, Syed et al. 2023): a linear estimate of how much LD changes when one edge is removed, from one forward and one backward pass. The circuit is the k edges with the largest absolute estimate.
- ACDC (automatic circuit discovery, Conmy et al. 2023): it removes edges one at a time from the output back to the input. It keeps an edge removed if LD moves less than a threshold tau.
- Gender heads: heads whose removal hurts MIX prompts more than SAME prompts (rule in Method).
- Gender edge: an edge with one end at a gender neuron or a gender head.
- Gender fraction: gender edges in the circuit divided by circuit size.
- Group: one batch of prompts from one template set. Each group has 15 fit prompts, which the methods use to find the circuit, and 15 test prompts, which only measure it.
- Wang heads: the 26 attention heads that Wang et al. 2022 list as the IOI circuit in GPT-2 small: L9H6, L9H9, L10H0, L10H10, L10H6, L10H2, L10H1, L11H2, L9H7, L9H0, L11H9, L10H7, L11H10, L7H3, L7H9, L8H6, L8H10, L5H5, L5H8, L5H9, L6H9, L0H1, L0H10, L3H0, L2H2, L4H11.
- Faithfulness F: mean LD with only the circuit kept, divided by clean LD, on held-out prompts. We report abs(1 - F): 0 is a perfect circuit, 1 means the circuit keeps no LD.

## Question and prediction

Hypothesis: edge-level circuits found on STD prompts contain more gender-carrying components than circuits found on SAME prompts. If the shortcut is real, the methods include it only where gender helps.

Pass criteria:

- EAP shift (E1): at k = 200 edges, the paired STD minus SAME gender fraction has a 95% CI lower bound above 0. This tests the hypothesis with the first method.
- ACDC shift (E2): at tau = 0.01, the same test. ACDC removes edges by real ablation, so it does not depend on a linear estimate.
- Neuron shift (E3): for each method, the STD minus SAME fraction of edges at the two gender neurons has a CI lower bound above 0. It must also be at least half of the STD value. This is the stronger form: most neuron edges must leave the circuit on SAME.
- Random head control: E1 and E2 count only if the shift is above the 95th percentile of the same shift for 1,000 random head sets. The sets match the gender heads layer by layer. This removes the explanation that any head set shifts by chance.

## Method

1. Build an edge graph of GPT-2 small. The input of each node is the sum of biases, the ABC means of all upstream nodes, and the kept edges as (output minus ABC mean). The 4 single neurons are split out of their MLP layer: the two gender neurons and two control neurons (L5 n2047, L11 n1000). We fixed the control neurons before any score. They test whether any split neuron enters circuits.
2. Check the graph. With all edges kept, LD is 3.75463 against 3.75464 from the plain forward pass on one group. With all edges removed it equals full mean ablation (-0.18980 against -0.18980).
3. Fix the gender heads on new data (seed 4), before any circuit. For each head, mean-ablate it and compute e = (clean LD minus ablated LD) / clean LD. A head is a gender head if the mean MIX minus SAME e is at least 0.02 and its CI lower bound is above 0.
4. Run EAP on every group of STD, SAME and MIX at k = 50, 100, 200, 500 and 1000 edges.
5. Run ACDC at tau = 0.01 on STD and SAME. ACDC uses the distance d = abs(LD of circuit minus clean LD) / abs(clean LD).
6. Count gender edges in each circuit and compare STD with SAME, paired by group.
7. Measure faithfulness on test prompts that the methods did not see.

Exact settings:

- Model: GPT-2 small. Prompts from the ioi_gender generator, 30 names, 12 templates in two name orders (ABBA and BABA).
- EAP: seeds 1 to 3, 24 groups per seed, 72 groups per set. Each group has 15 fit and 15 test prompts and 40 ABC prompts.
- ACDC: seed 1, groups 0 to 15 (templates T0 to T7), STD and SAME. MIX: 3 groups only (20, 22, 23).
- Graph: 161 upstream nodes, 161 downstream nodes, 12,243 edges. A head has one joint input for query, key and value.
- Gender heads: seed 4, 24 groups, SAME and MIX, 30 prompts per group.
- Statistics: 10,000 bootstrap resamples over groups, seed 0, percentile 95% CI. Random head sets: 1,000, seed 0.

## Results

### Seven heads carry gender

Seven heads pass the gender head rule: L3H6, L4H3, L5H10, L6H0, L7H3, L9H7 and L11H1 (layer 3 head 6, and so on).

| head | e on SAME (fraction of LD) | e on MIX | MIX minus SAME e | MIX minus SAME drop (logits) |
|---|---|---|---|---|
| L9H7 | 0.066 | 0.123 | 0.057 [0.045, 0.070] | 0.276 [0.229, 0.327] |
| L7H3 | 0.129 | 0.168 | 0.039 [0.022, 0.052] | 0.267 [0.238, 0.300] |
| L4H3 | -0.024 | 0.014 | 0.038 [0.030, 0.047] | 0.118 [0.093, 0.142] |
| L6H0 | 0.049 | 0.080 | 0.031 [0.023, 0.039] | 0.159 [0.142, 0.177] |
| L11H1 | -0.023 | 0.000 | 0.024 [0.013, 0.035] | 0.061 [0.019, 0.105] |
| L3H6 | -0.007 | 0.015 | 0.022 [0.019, 0.025] | 0.074 [0.064, 0.084] |
| L5H10 | -0.069 | -0.047 | 0.022 [0.012, 0.033] | 0.010 [-0.012, 0.032] |

L9H7 has the largest gap. L5H10 passes on the relative e only: its gap in logits has a CI that includes 0. Clean LD on this data is 2.720 logits on SAME and 3.691 on MIX.

### All pre-registered tests pass

| test | STD | SAME | STD minus SAME | random sets, 95th percentile | pass |
|---|---|---|---|---|---|
| EAP shift (E1), k = 200, gender fraction | 0.1015 | 0.0792 | 0.0224 [0.0171, 0.0278] | 0.0035 | yes |
| ACDC shift (E2), tau = 0.01, gender fraction | 0.1017 | 0.0846 | 0.0170 [0.0047, 0.0286] | 0.0072 | yes |
| Neuron shift (E3), EAP | 0.0076 | 0.0019 | 0.0058 [0.0045, 0.0071], 76% of STD | not used | yes |
| Neuron shift (E3), ACDC | 0.0093 | 0.0024 | 0.0069 [0.0047, 0.0093], 74% of STD | not used | yes |

Fractions are shares of circuit edges. For both methods the shift is above the random head sets (6 times at EAP, 2.4 times at ACDC, derived). About three quarters of the gender neuron edges leave the circuit on SAME. The control neurons are in no circuit of either method in any set. In counts, a 200-edge EAP circuit has 20.3 gender edges on STD, 15.8 on SAME and 24.7 on MIX.

![EAP shift by circuit size and the main gender path](images/gender_edges_shift_and_path.png)

Left: the EAP shift is above 0 at every circuit size, and its point estimate is above the random control at every size. At k = 50 the CI lower bound (0.0053) is below the control (0.0070). Right: the path L9H7 to L11 n2926 to logits is in most STD and MIX circuits and almost absent on SAME. A dot above its grey bar is a shift that random heads do not produce. MIX minus SAME at k = 200 is 0.0444 [0.0378, 0.0509], so the order MIX, then STD, then SAME holds at every k.

### The main path is L9H7 to L11 n2926 to logits

| edge | EAP, STD | EAP, SAME | EAP, MIX | ACDC, STD | ACDC, SAME | ACDC, MIX (3 groups) |
|---|---|---|---|---|---|---|
| L11 n2926 to logits | 0.806 | 0.069 | 0.861 | 0.938 | 0.500 | 0.667 |
| L9H7 to L11 n2926 | 0.444 | 0.000 | 0.944 | 0.750 | 0.125 | 0.667 |
| L10H9 to L11 n2926 | 0.139 | 0.000 | 0.583 | 0.438 | 0.000 | 0.667 |
| MLP0 to L5 n1319 | 0.125 | 0.306 | 0.569 | not reported | not reported | not reported |

Values are the share of circuits that contain the edge (EAP at k = 200). The gender head L9H7 writes into L11 n2926, and the neuron writes to the logits. Both methods include this path on STD and mostly drop it on SAME.

### EAP circuits are not faithful, ACDC circuits are

| method, set | abs(1 - F) | edges |
|---|---|---|
| EAP 200, STD | 0.954 [0.907, 1.004] | 200 |
| EAP 200, SAME | 0.969 [0.921, 1.017] | 200 |
| EAP 200, MIX | 0.991 [0.945, 1.038] | 200 |
| ACDC 0.01, STD | 0.147 [0.094, 0.211] | 367.9 |
| ACDC 0.01, SAME | 0.128 [0.090, 0.170] | 355.6 |

A 200-edge EAP circuit keeps almost none of the LD when all other edges are mean-ablated. Even at 1,000 edges EAP abs(1 - F) is 0.457 on STD and 0.486 on SAME. So the EAP result is about which edges rank high, not about a working circuit. ACDC circuits of about 360 edges keep 88% to 95% of LD (F 0.878 on STD, 0.952 on SAME), and they show the same shift. Faithfulness does not differ between STD and SAME for either method.

## Worked example

Take seed 1, group 0, STD set, test prompt "Then, Kate and Bob went to the house. Bob gave a bone to". IO is Kate (female), S is Bob (male), so this STD prompt mixes genders.

1. Clean LD is 3.022 logits: the model prefers Kate.
2. With only the 200 EAP edges of this group kept, LD falls to 1.929. The EAP circuit loses about a third of the LD here.
3. With only the ACDC circuit kept, LD is 4.581. The ACDC circuit for this group has 242 edges.
4. That ACDC circuit has one gender neuron edge: L11 n2926 to logits. So on this STD group, ACDC keeps the gender neuron path to the output.

The ACDC circuit gives a higher LD than the full model here. The circuit comes from the whole group, not from this one prompt.

## What this means

The gender shortcut does not depend on node-level gradient methods alone. Two edge methods, one of them faithful, put more gender edges into circuits when the data lets gender help. EAP is still a gradient method, so only ACDC is independent of that family, and it ran on 16 groups of one seed. The shift is small: about 2 percentage points of a circuit whose gender share is about 10%. The Wang heads (26, listed in Background) do not change: 90% to 95% of them are nodes of the circuits in all sets.

The gender head list here came from relative e, which a lower SAME LD inflates, and it conflicted with [Exp-gender-mechanism](Exp-gender-mechanism). [Exp-gender-heads-reconcile](Exp-gender-heads-reconcile) sets one head rule. With those heads the EAP shift falls to 0.0136 and the ACDC shift rises to 0.0325, both still above the random control at k = 200 for EAP (the EAP shift fails at k = 50). [Exp-gender-paths](Exp-gender-paths) tests the L9H7 to L11 n2926 edge directly with path patching.

## Limits

- ACDC ran on 16 groups of one seed and one threshold. The tau sweep (0.003, 0.03) did not run, so the dependence on tau is unknown. MIX ACDC has 3 groups and is descriptive only.
- The 24 to 16 group cut for ACDC was not in the pre-registered cut order, which named whole sets.
- This ACDC joins query, key and value into one head input, does not split positions, and uses an LD distance, not KL divergence.
- Relative e grows when clean LD is lower, so part of the head shift can be a scale effect. The neuron part of the result is cleaner than the head part.
- The control neurons never enter any circuit, so they are a weak control. The random head sets are the real control.
- EAP top-k circuits are not faithful at any tested size.
- One model and one list of 30 names.

## Run details

- Date: 2026-11-16 (review round 5 of the circuit-tracing program, ledger entry C40).
- Hardware: Mac only, Colab 0 units. EAP and the head test ran on MPS (Apple GPU). ACDC ran on the CPU in 3 to 5 workers. The run doc does not record the Mac chip or the total wall time.
- ACDC took 1,200 s to 2,400 s per unit, because other jobs loaded the CPU (load average 15 to 17).
- Code: `playground/gender_edges/` (`edges.py`, `runs.py`, `ge_analyze.py`, `ge_examples.py`, `make_nb.py`). Figure script: `playground/gender_edges/plot_wiki.py`.
- Outputs: `playground/gender_edges/out/`, `playground/gender_edges/figdata/`.
- Notebook: `experiments/gender_edges/gender_edges.ipynb`.
- Run doc: `docs/thesis/runs/gender_edges.md`.
