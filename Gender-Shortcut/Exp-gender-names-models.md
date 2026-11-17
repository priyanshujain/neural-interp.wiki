# Exp-gender-names-models: new names and other models

## Goal

[Exp-ioi-gender](Exp-ioi-gender) used one list of 30 names and one model. So the gap could come from a few names or from GPT-2 small only. We test the gap with 100 new names in GPT-2 small, and in GPT-2 medium, Pythia-410M and Pythia-1.4B.

## Hypothesis

- Names: with 100 new gender-labelled names, GPT-2 small still has higher LD on MIX than SAME, and L11 n2926 still acts only on MIX.
- Models: the MIX minus SAME gap exists in GPT-2 medium, Pythia-410M and Pythia-1.4B. In GPT-2 medium, AtP on STD picks at least one gender neuron.

## Setup

- N100 names: 50 female, 50 male common US names, one token in GPT-2 and Pythia, no overlap with the 30 names. Unisex names and common words excluded. Virginia is also a US state and was kept.
- Design as ioi_gender: 12 templates, 72 groups per set, 15 test prompts per group. Generator `default_rng([seed, group, set, 7])`.
- Part N (GPT-2 small, N100): clean LD per set, mean ablation of L11 n2926 and L5 n1319, 100 random neurons each.
- Part M (GPT-2 medium, 30 names): AtP selection on STD, seed 0, top 10 nodes at END, S2, S1+1. Test on seeds 1 to 3. Controls on seed 1 only. e is multiplied by the sign of the AtP score, as in ioi_gender.
- Part P (Pythia): behaviour only, both name lists.
- Thresholds: N1 and M1 and P1, MIX minus SAME lower CI above 0. N2, the G1 rule for L11 n2926. M2, at least 1 candidate passes A1 in MIX, e(SAME) minus e(MIX) upper CI below 0, and e(SAME) at most half of e(MIX).

## Implementation

The script asserts the one-token rule for both tokenizers before any run. Ablation and metric are as in Exp-ioi-gender.

- Code: playground/gender_names_models/names.py, partn.py, partm.py, partp.py, analyze_n.py, analyze_m.py, analyze_p.py, make_nb.py
- Outputs: playground/gender_names_models/outn/, outm/, outp/, figdata/
- Notebook: experiments/gender_names_models/gender_names_models.ipynb
- Compute: Mac MPS, plus 0.56 Colab units (L4, about 20 min) for GPT-2 medium seed 1, groups g2 to g23 (CUDA, fp32).

## Results

![Behaviour gap across names and models](images/behaviour.png)

Part N, GPT-2 small, N100:

- Clean LD: STD 3.906, SAME 3.307, MIX 4.562. MIX minus SAME 1.255 [1.130, 1.382]. N1 passes.
- The gap holds on seen templates (1.261), held-out templates (1.245), each seed, and without 4 ambiguous names (1.239).
- L11 n2926: SAME e -0.000 [-0.004, 0.003], MIX e 0.061 [0.053, 0.069]. N2 passes.
- L5 n1319 passes A1 in SAME (0.026), so it is not a pure gender unit.

Part M and P, behaviour:

| model, names | SAME | MIX | MIX minus SAME | test |
|---|---|---|---|---|
| GPT-2 medium, 30 | 3.439 | 4.047 | 0.608 [0.516, 0.701] | M1 pass |
| GPT-2 medium, N100 | 3.915 | 4.463 | 0.549 [0.416, 0.683] | reported |
| Pythia-410M, 30 | 3.746 | 4.232 | 0.486 [0.398, 0.575] | P1 pass |
| Pythia-410M, N100 | 4.006 | 4.484 | 0.478 [0.374, 0.582] | reported |
| Pythia-1.4B, 30 | 4.023 | 4.253 | 0.230 [0.144, 0.312] | P1 pass |
| Pythia-1.4B, N100 | 4.303 | 4.578 | 0.275 [0.152, 0.398] | reported |

Part M, neurons: none of the 10 STD-selected candidates is a gender neuron. The 4 strong ones (L10 n1028, L10 n882, L13 n3806, L13 n1238) act slightly more on SAME than MIX. The 6 positive candidates remove 0.198 of STD LD. M2 fails.

## What we learned

The gap is not a quirk of 30 names or of GPT-2, but it shrinks in larger models. It is larger with 100 names (1.255). Every model shows the gap, and Pythia has separate training data, so it is not a GPT-2 artefact. In GPT-2 medium, the top 10 AtP neurons carry no gender. So "circuit methods report the shortcut as a top neuron" holds in GPT-2 small only. Female/female prompts are the weakest pair type (2.892). Virginia has the lowest LD (1.144).

Next: [Exp-gender-medium-heads](Exp-gender-medium-heads) locates the GPT-2 medium gap. [Exp-gender-direction](Exp-gender-direction) tests gender against name similarity on N100 names. [Exp-second-model-ioi-neurons](Exp-second-model-ioi-neurons) is the earlier gender-controlled GPT-2 medium neuron run.
