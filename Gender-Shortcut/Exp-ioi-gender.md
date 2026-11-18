# Does GPT-2 small use name gender as a shortcut on the standard IOI task?

GPT-2 small gets part of its answer on the indirect object task from name gender, not from the intended algorithm. We built three prompt sets: random names (the standard practice), same-gender name pairs and mixed-gender name pairs. The answer margin is the logit difference between the correct and the repeated name. On same-gender prompts the margin is 1.0 logit smaller than on mixed-gender prompts (2.802 against 3.814 logits; the gap 1.012 is derived). One neuron, L11 n2926, has an effect of 0.000 on same-gender prompts. It removes 7.8% of the margin on mixed-gender prompts. Three circuit-discovery methods give 4% to 11% of the standard margin to two gender neurons. This share falls by 79% to 84% on same-gender prompts. So standard IOI data puts a gender cue into neuron-level circuits.

## Background

Indirect object identification (IOI) is a standard circuit task. A prompt names two people, repeats one of them, and the model must predict the other name. Example: "Then, Sid and Laura went to the hospital. Laura gave a drink to". The correct answer is the indirect object (IO), " Sid". The repeated name is the subject (S), " Laura". The metric is the logit difference (LD): the logit of IO minus the logit of S at the last token. A higher LD means the model prefers the correct name more strongly.

We name token positions by role. S1 is the first mention of S, S2 is the second mention, and END is the last token. ABBA and BABA are the two name orders ("A and B ... B" or "B and A ... B").

Wang et al. 2022 found the IOI circuit in GPT-2 small as a set of 26 attention heads ("Wang heads"). Their prompts draw names at random, with no gender control. So about half of the prompts pair a female and a male name. In those prompts, "pick the name of the other gender" gives the answer without the IOI algorithm.

An earlier run on 3 prompt seeds ([Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds)) tested 10 candidate MLP neurons (6 with positive scores) by removing them and measuring the change in LD. After that run, a review saw that L11 n2926 (layer 11, neuron 2926, at END) acts only when IO and S differ in gender. This run tests that observation with controlled prompts. "L5 n1319 S2" means layer 5, neuron 1319, at position S2.

Terms for the neuron test:

- Mean ablation: we replace the neuron output at its position with its mean over reference prompts. The reference prompts are "ABC prompts": prompts with three different random names, so they carry no answer.
- Effect e: the share of LD that the ablation removes, e = (LD clean minus LD ablated) / LD clean. An e of 0.078 means the ablation removes 7.8% of LD.
- Single-neuron test (A1 in the run doc): e is at least 0.02, and e is above the 99th percentile of |e| over 100 random neurons of the same layer at the same position.
- Set test (A2): the 6 neurons with positive scores, ablated together, have e at least 0.10, a CI above 0, and e above the 95th percentile of 100 random sets with the same layers and positions.

Terms for the circuit test:

- A circuit-discovery method gives each unit (head or neuron at a position) a score, and keeps the top units.
- AtP (attribution patching) scores a unit by its output change from the reference mean, times the gradient of LD.
- EAP-IG (integrated gradients form) averages this gradient over 8 points between the reference mean and the clean output.
- GW-LN is our variant of AtP: it uses the same formula, but holds the LayerNorm scale fixed.
- Faithfulness F: the LD with only the kept units live (all others at the reference mean), divided by the clean LD. F near 1 means the circuit keeps the full behaviour.
- Head recall: how many of the 26 Wang heads appear among the first 26 heads that a method ranks, each at its expected position.
- Gender share: the summed signed score of L11 n2926 at END and L5 n1319 at S2, divided by the clean LD. It is the share of LD that a method gives to these two gender neurons.

## Question and prediction

Hypothesis: the standard IOI dataset lets GPT-2 small use a gender shortcut, and circuit-discovery methods then report this shortcut as part of the IOI circuit. We wrote the criteria before the run.

- Gender neuron test (G1): L11 n2926 fails the single-neuron test on same-gender prompts and passes it on mixed-gender prompts. If the neuron reads gender, it has nothing to read when both names share a gender.
- Set test (G2): the 6-neuron positive set has a paired difference, e(same) minus e(mixed), with the upper CI bound below 0. This shows whether the gender effect reaches beyond one neuron.
- Method test (G3): for at least 2 of 3 methods, the gender share on standard prompts has a lower CI bound above 0. Also, standard minus same-gender has a lower bound above 0. It must be at least half of the standard share. This tests whether methods put the shortcut into the circuit.

Verdict rule: the hypothesis is supported if G1 and G3 pass.

## Method

1. We built three prompt sets from the same 30 names (13 female, 17 male) of the parent run. STD draws names at random, as in the standard dataset. SAME gives IO and S the same gender, balanced between female/female and male/male. MIX gives them different genders, balanced between female IO and male IO. The balance removes a "female names are easier" explanation.
2. We used 12 templates. Templates T0 to T7 come from earlier runs. Templates T8 to T11 are new and never took part in neuron selection. These held-out templates remove the explanation that the neurons fit only the old templates.
3. A group is one template in one name order (ABBA or BABA). Each seed has 24 groups, and we used 3 seeds, so each set has 72 groups. Each group has 40 shared ABC prompts, plus 15 fit and 15 test prompts per set. All sets share the same ABC prompts, so the reference mean is the same in every set.
4. Neuron test: we mean-ablated each of the 10 parent neurons at its position, on each set. Random neurons of the same layer give the noise floor for each neuron.
5. Circuit test: we ran GW-LN, AtP and EAP-IG on the fit prompts of each set. We measured F on the test prompts at budgets of 1, 2, 5 and 10% of all units, head recall and the gender share.

Exact settings:

- Model: GPT-2 small. Hardware: Mac (MPS).
- Seeds 1, 2, 3. Prompt generator `numpy.random.default_rng([seed, group, set])`, ABC prompts with set index 9.
- 1,080 test prompts per set (3 seeds, 24 groups, 15 prompts).
- Random single-neuron controls: 100 per candidate, torch seed 0. Random 6-sets: 100, seed 1.
- EAP-IG: 8 steps.
- Bootstrap: 10,000 resamples over the 72 groups, seed 0.
- Dropped for cost: ablation of the negative-score neurons as a set, and ablation at all positions.
- Change from the plan: the ablated forward pass starts at the first ablated layer from cached clean activations. On one test group it matched the parent code with a max difference of 0.0.

## Results

### The model is less sure on same-gender prompts

Clean test LD is 3.347 logits [3.173, 3.520], 95% bootstrap CI, on STD. It is 2.802 [2.649, 2.958] on SAME and 3.814 [3.632, 3.994] on MIX. MIX is 1.012 logits above SAME, and STD sits between them (derived: STD minus SAME is 0.545 logits). So about 0.5 logits of the standard LD come with mixed-gender pairs.

### Two neurons act only (or mostly) when genders differ

![Neuron effects and method gender shares per prompt set](images/ioi_gender_effects.png)

*Left: the two gender neurons lose most or all of their effect on SAME, and two other IOI neurons from the same set (L6 n330, L5 n794) do not. Right: all three methods give far less LD to the gender neurons on SAME.*

| Neuron and position | e on STD | e on SAME | e on MIX | SAME minus MIX (paired) |
|---|---|---|---|---|
| L11 n2926 END | 0.045 [0.036, 0.053] | 0.000 [-0.004, 0.004] | 0.078 [0.066, 0.091] | -0.078 [-0.091, -0.065] |
| L5 n1319 S2 | 0.057 [0.049, 0.065] | 0.018 [0.010, 0.027] | 0.071 [0.066, 0.076] | -0.053 [-0.059, -0.046] |
| L6 n330 S2 | 0.081 [0.075, 0.087] | 0.089 [0.081, 0.096] | 0.077 [0.072, 0.082] | +0.012 [0.008, 0.016] |
| L5 n794 S2 | 0.060 [0.052, 0.067] | 0.067 [0.059, 0.076] | 0.054 [0.048, 0.060] | +0.013 [0.010, 0.017] |
| 6 positive neurons together | 0.277 [0.251, 0.304] | 0.227 [0.205, 0.249] | 0.304 [0.279, 0.330] | -0.077 [-0.091, -0.064] |

Values are e (share of LD removed), mean over 72 groups. For every neuron and set, the 99th percentile of |e| over random neurons is at most 0.018. The 95th percentile of the random 6-sets is 0.002 to 0.003.

- The gender neuron test (G1) passes. L11 n2926 has e 0.000 on SAME and 0.078 on MIX. The held-out templates alone give the same result: SAME 0.007 [-0.001, 0.016], MIX 0.067 [0.048, 0.085].
- The set test (G2) passes. The 6-set loses 0.077 of LD share on SAME against MIX (seen templates -0.090 [-0.106, -0.075], held-out -0.051 [-0.071, -0.031]).
- L5 n1319 also fails the single-neuron test on SAME (0.018, below 0.02). Its CI stays above 0, so it is not a pure gender cue.
- The 6-set still passes the set test on SAME (0.227). L6 n330, L5 n794 and L5 n64 act the same or more on SAME.
- L6 n437 fails the single-neuron test on MIX and on the STD held-out templates by a small margin (0.017 to 0.019 against a noise floor of 0.014 to 0.017).

### Circuit methods put the gender cue into the circuit

| Set and method | F at 5% budget | Wang heads recovered (of 26) | Gender share of LD |
|---|---|---|---|
| STD, GW-LN | 1.050 [1.011, 1.091] | 20 | 0.115 [0.100, 0.130] |
| STD, AtP | 0.968 [0.899, 1.027] | 20 | 0.103 [0.089, 0.118] |
| STD, EAP-IG | 1.152 [1.110, 1.196] | 19 | 0.041 [0.036, 0.047] |
| SAME, GW-LN | 0.984 [0.953, 1.015] | 21 | 0.024 [0.015, 0.034] |
| SAME, AtP | 0.896 [0.854, 0.935] | 19 | 0.018 [0.009, 0.027] |
| SAME, EAP-IG | 1.066 [1.015, 1.113] | 18 | 0.007 [0.004, 0.010] |
| MIX, GW-LN | 1.085 [1.057, 1.114] | 19 | 0.163 [0.146, 0.181] |
| MIX, AtP | 1.017 [0.973, 1.058] | 18 | 0.149 [0.132, 0.166] |
| MIX, EAP-IG | 1.177 [1.136, 1.217] | 19 | 0.063 [0.056, 0.070] |

The gender share rises from SAME to STD to MIX for every method, and head recall stays within 2 heads for each method. The paired drop from STD to SAME is 0.091 [0.081, 0.101] for GW-LN, 0.085 [0.076, 0.095] for AtP and 0.035 [0.031, 0.039] for EAP-IG. These drops are 79%, 83% and 84% of the STD share.

- The method test (G3) passes for all 3 methods.
- The shortcut changes which neurons a method ranks first. On STD, AtP ranks L5 n1319 5th and L11 n2926 6th among all neuron-position pairs. On MIX, AtP and EAP-IG rank L11 n2926 1st. On SAME, neither neuron is in the top 15 of any method.
- The share of score mass on MLP neurons changes by at most 0.007 between sets.
- F at 5% is lower on SAME. STD minus SAME is 0.066 [0.019, 0.114] for GW-LN, 0.073 [0.006, 0.137] for AtP and 0.087 [0.047, 0.129] for EAP-IG.
- Exploratory: the largest AtP score differences between MIX and SAME are L11 n2926 END (+0.084), L5 n1319 S2 (+0.047), L7 n3050 S2 (+0.030), L11 n2627 END (-0.029), L0 n1457 S2 (+0.023) and L9 n255 END (+0.021). GW-LN and EAP-IG give the same 6. We did not test these by ablation.

## Worked example

Take the MIX test prompt from seed 1, group 0: "Then, Sid and Laura went to the hospital. Laura gave a drink to". IO is " Sid" (male) and S is " Laura" (female). The clean LD is 3.574 logits. We ablate L11 n2926 at END, and LD falls to 3.090. The neuron gave 0.484 logits (derived: 3.574 minus 3.090), which is 13.5% of LD (derived: 0.484 divided by 3.574).

Now take the SAME prompt from the same group: "Then, John and Bob went to the hospital. Bob gave a ball to". Both names are male. The clean LD is 3.324, and with the ablation it is 3.320. The neuron gives 0.004 logits (derived), about nothing.

Single prompts vary. In the MIX prompt "Then, David and Emma went to the garden. Emma gave a bone to", the ablation raises LD from 4.661 to 4.787. The group means in the table above average over this noise.

## What this means

On standard IOI data, part of the GPT-2 small answer margin comes from name gender, not from the IOI algorithm. Two named circuit neurons show this cue, but a later run found that more than these two neurons hold the gap. Neuron-level circuit methods report these neurons as IOI circuit units. At the head level, the Wang head set did not change between sets. A later run ([Exp-gender-mechanism](Exp-gender-mechanism)) showed that heads inside that set still carry gender, so "only neurons" is not correct.

For the project, every IOI neuron result must now control name gender. Next runs: [Exp-gender-mechanism](Exp-gender-mechanism) locates the gap in the model. [Exp-gender-edges](Exp-gender-edges) tests edge-level methods. [Exp-gender-names-models](Exp-gender-names-models) adds new names and other models. [Exp-mib-ioi-gender](Exp-mib-ioi-gender) checks the MIB benchmark data.

## Limits

- One model (GPT-2 small) and one list of 30 names, with 13 female names.
- The gender share counts only the 2 named neurons. So it is a lower bound on the share that methods give to gender units.
- The ABC reference prompts use random-gender names in all sets.
- All three methods score nodes. We did not run edge-level methods or ACDC.
- The held-out template split applies only to the neuron test. The circuit test pools all groups.
- e is relative to clean LD, and clean LD is lower on SAME. So absolute drops in logits differ more than the shares.
- A web search found no earlier report of a gender shortcut in IOI data. This search is not a full literature review.

## Run details

- Date: 2026-11-16.
- Hardware: Mac (MPS), 0 Colab compute units. The sources do not record the chip, memory or wall time.
- Ledger id: C36 in `docs/thesis/ledger.md`.
- Code: `playground/ioi_gender/` (`gcommon.py`, `runa.py`, `runb.py`, `analyze_a.py`, `analyze_b.py`, `examples.py`, `check.py`, `verify.py`, `make_nb.py`). Method code: `playground/global_walk_ioi/gw.py`.
- Outputs: `playground/ioi_gender/outa/`, `outb/`, `figdata/`. Figure script: `playground/ioi_gender/plot_wiki.py`.
- Notebook: `experiments/ioi_gender/ioi_gender.ipynb`.
- Run doc: `docs/thesis/runs/ioi_gender.md`. Parent: [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds).
