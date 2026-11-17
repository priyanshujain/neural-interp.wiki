# Exp-ioi-gender: a name-gender shortcut in the IOI dataset

## Summary

- What: we tested if GPT-2 small uses name gender as a shortcut on standard IOI prompts, and if circuit methods absorb it.
- Verdict: supported. G1, G2 and G3 pass, also on 4 held-out templates.
- Lesson: standard IOI data mixes name genders, and neuron-level circuits report the gender cue as IOI.

Status: supported | Ledger: C36 | Round: 4 | Date: 2026-11-16

## What we set out to do

Round 3 (ioi_neurons_seeds, C34) found post hoc that L11 n2926 acts only when IO and S differ in gender. The standard IOI prompts draw names at random, so about half of the prompts mix genders. In those prompts "the name of the other gender" gives the answer without the IOI algorithm. Review round 3, item 1, asked for a direct test.

## Hypothesis

Pre-registered claim: "The standard IOI dataset lets GPT-2 small use a gender shortcut, and circuit-discovery methods then report this shortcut as part of the IOI circuit."

The gender reading of L11 n2926 and L5 n1319 came post hoc from round 3. This run is the pre-registered test of it. The exploratory list of further gender neurons (Part B) is post hoc.

## Experiment design

- Model: GPT-2 small.
- Names: 30 names (13 female, 17 male) from ioi_neurons_seeds.
- Templates: 8 seen templates (T0 to T7) and 4 new held-out templates (T8 to T11).
- Groups: 24 per seed (12 templates, ABBA and BABA). Seeds 1, 2, 3, so 72 groups per set.
- Sets: STD (random names), SAME (IO and S share a gender), MIX (IO and S differ). SAME and MIX are exactly balanced over gender pairs.
- Per group: 40 shared ABC prompts for the per-position means, 15 fit and 15 test prompts per set.
- Part A: the 10 ioi_neurons_seeds candidates, mean ablation, metric `e = (LD_clean - LD_ablated) / LD_clean`.
- Part A controls: 100 random same-layer neurons per candidate (torch seed 0). 100 matched random sets for the 6 positive candidates (seed 1).
- Part B: GW-LN, AtP and EAP-IG (8 steps), scored on 15 fit prompts, F on 15 test prompts. Budgets 1, 2, 5, 10%.
- Gender share: signed score of L11 n2926 at END plus L5 n1319 at S2, divided by clean fit LD.
- Statistics: 10,000 bootstrap resamples over groups, seed 0.

Pass thresholds:

- G1: L11 n2926 fails A1 in SAME and passes A1 in MIX. A1 means e at least 0.02 and above the p99 of |e| of its random neurons.
- G2: the 6-neuron positive set has paired e(SAME) minus e(MIX) with upper CI bound below 0.
- G3: for at least 2 of 3 methods, the STD gender share has a lower CI bound above 0, and STD minus SAME has a lower bound above 0 and is at least half of the STD share.
- Verdict rule: supported if G1 and G3 pass.

## Implementation

Part A mean-ablates one neuron at its role position to the ABC mean of the group. The forward pass starts at the first ablated layer from cached clean residuals. Part B reuses the method code of global_walk_ioi. The literature check before the run found no report of a gender shortcut in IOI data.

- Code: playground/ioi_gender/gcommon.py, runa.py, runb.py, analyze_a.py, analyze_b.py, examples.py, check.py, verify.py, make_nb.py
- Method code: playground/global_walk_ioi/gw.py
- Outputs: playground/ioi_gender/outa/, outb/, figdata/
- Notebook: experiments/ioi_gender/ioi_gender.ipynb
- Compute: Mac (MPS). Colab 0 units.

## Results

1,080 test prompts per set. Values are mean [95% CI].

Clean test LD: STD 3.347 [3.173, 3.520], SAME 2.802 [2.649, 2.958], MIX 3.814 [3.632, 3.994]. So about 0.5 logits of the standard LD come with mixed-gender pairs.

![Behaviour gap](images/fig2_behaviour.png)

Part A, neuron ablation (72 groups per set):

| neuron | STD e | SAME e | MIX e | SAME minus MIX |
|---|---|---|---|---|
| L11 n2926 END | 0.045 [0.036, 0.053] | 0.000 [-0.004, 0.004] | 0.078 [0.066, 0.091] | -0.078 [-0.091, -0.065] |
| L5 n1319 S2 | 0.057 [0.049, 0.065] | 0.018 [0.010, 0.027] | 0.071 [0.066, 0.076] | -0.053 [-0.059, -0.046] |
| L6 n330 S2 | 0.081 [0.075, 0.087] | 0.089 [0.081, 0.096] | 0.077 [0.072, 0.082] | +0.012 [0.008, 0.016] |
| L5 n794 S2 | 0.060 [0.052, 0.067] | 0.067 [0.059, 0.076] | 0.054 [0.048, 0.060] | +0.013 [0.010, 0.017] |
| positive 6-set | 0.277 [0.251, 0.304] | 0.227 [0.205, 0.249] | 0.304 [0.279, 0.330] | -0.077 [-0.091, -0.064] |

- G1: pass. It also holds on held-out templates alone (SAME 0.007 [-0.001, 0.016], MIX 0.067 [0.048, 0.085]).
- G2: pass.
- L5 n1319 also fails A1 in SAME (0.018). It keeps a small effect, so it is not a pure gender cue.

Part B, circuit discovery:

| set, method | F at 5% | Wang recall k 26 | gender share of LD |
|---|---|---|---|
| STD GW-LN | 1.050 [1.011, 1.091] | 20 | 0.115 [0.100, 0.130] |
| STD AtP | 0.968 [0.899, 1.027] | 20 | 0.103 [0.089, 0.118] |
| STD EAP-IG | 1.152 [1.110, 1.196] | 19 | 0.041 [0.036, 0.047] |
| SAME GW-LN | 0.984 [0.953, 1.015] | 21 | 0.024 [0.015, 0.034] |
| SAME AtP | 0.896 [0.854, 0.935] | 19 | 0.018 [0.009, 0.027] |
| SAME EAP-IG | 1.066 [1.015, 1.113] | 18 | 0.007 [0.004, 0.010] |
| MIX GW-LN | 1.085 [1.057, 1.114] | 19 | 0.163 [0.146, 0.181] |
| MIX AtP | 1.017 [0.973, 1.058] | 18 | 0.149 [0.132, 0.166] |
| MIX EAP-IG | 1.177 [1.136, 1.217] | 19 | 0.063 [0.056, 0.070] |

Paired STD minus SAME: GW-LN 0.091 [0.081, 0.101], AtP 0.085 [0.076, 0.095], EAP-IG 0.035 [0.031, 0.039]. These are 79%, 83% and 84% of the STD share.

- G3: pass for all 3 methods.
- In STD, AtP ranks L5 n1319 5th and L11 n2926 6th. In MIX, AtP and EAP-IG rank L11 n2926 1st. In SAME, neither is in the top 15 of any method.
- Head recall and MLP score mass do not change between sets.

![Circuit methods](images/fig7_circuit_methods.png)

## Deviations and bugs

- Part A uses a forward pass from the first ablated layer. It matched the old `ablated_ld` with max difference 0.0.
- Medians were added next to means. No test changed.
- Negative-set and all-position ablations were dropped for cost.

## What we learned

The shortcut is real in GPT-2 small. Same-gender prompts lose about 1 logit of LD against mixed prompts. L11 n2926 has no effect on SAME prompts. Three node methods give 4% to 11% of standard LD to two gender neurons, and this falls by 79% to 84% on SAME. We first concluded that the head circuit does not change, since Wang head recall stayed the same. [Exp-gender-mechanism](Exp-gender-mechanism) later corrected this: the head set is the same, but heads in it carry gender.

Weaknesses: one model, one list of 30 names. The gender share counts only 2 pre-named neurons, so it is a lower bound. No edge methods and no ACDC.

## Follow-ups

- [Exp-gender-mechanism](Exp-gender-mechanism): where the gap lives.
- [Exp-gender-edges](Exp-gender-edges): edge-level methods.
- [Exp-gender-names-models](Exp-gender-names-models): new names and other models.
- [Exp-mib-ioi-gender](Exp-mib-ioi-gender): the shortcut in the MIB benchmark.
