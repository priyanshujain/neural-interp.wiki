# Does the gender shortcut survive new names and other models?

GPT-2 small solves part of the IOI task with a name-gender shortcut. An earlier test used only 30 names and one model. We repeated the test with 100 new names in GPT-2 small. We also tested both name lists in GPT-2 medium, Pythia-410M and Pythia-1.4B. With the new names, GPT-2 small is 1.255 logits more confident when the two names differ in gender. One GPT-2 small neuron (layer 11, neuron 2926) again acts only on those mixed-gender prompts. All four models show the gap. It is smaller in the larger model of each family (Pythia-1.4B 0.23 logits, Pythia-410M 0.49). Each family has only two sizes. In GPT-2 medium, the 10 neurons that a standard circuit method ranks highest carry no gender effect.

## Background

The IOI (indirect object identification) task uses sentences such as "Then, Heather and Albert went to the park. Albert gave a kiss to". The correct answer is the indirect object (IO), here " Heather". The wrong answer is the subject (S), the name that appears twice, here " Albert".

The metric is the logit difference (LD). LD is the IO logit minus the S logit at the last token. A higher LD means the model prefers the correct name more strongly. "Clean LD" is the LD of the unmodified model.

We use three prompt sets. They differ only in how the two names are drawn:

- STD (standard): both names are random, as in the usual IOI dataset. About half of these prompts mix genders.
- SAME: IO and S have the same gender (female pairs and male pairs, balanced within one prompt per group).
- MIX: IO and S have different genders. Female IO with male S and male IO with female S are balanced within one prompt per group.

On MIX prompts the model can find the answer with a shortcut: "pick the name of the other gender". On SAME prompts this shortcut gives no help. So the gap "MIX minus SAME" in clean LD measures how much the model gains from gender.

The parent experiment, [Exp-ioi-gender](Exp-ioi-gender), found this gap in GPT-2 small with a list of 30 names (13 female, 17 male). Clean LD was 3.814 logits on MIX against 2.802 on SAME, a gap of 1.012 logits. It also found that one GPT-2 small neuron has no effect on SAME prompts. This neuron is L11 n2926 (layer 11, neuron 2926, at the last token). It has a clear effect on MIX prompts. Another neuron, L5 n1319 (layer 5, neuron 1319, at the second S token), kept a small effect on SAME. A reviewer can say that the gap comes from a few names, or from GPT-2 small only. This run tests both doubts.

We measure a neuron's effect by mean ablation. Mean ablation replaces the neuron's activation with its mean value on reference prompts. The reference prompts (called ABC prompts) contain three random names, so they carry no IOI structure. The effect e is the share of clean LD that ablation removes: e = (clean LD minus ablated LD) / clean LD. For example, e = 0.06 means ablation removes 6% of the LD.

AtP (attribution patching) is a fast, gradient-based estimate of each neuron's effect on LD. Circuit-discovery methods use it to rank components. We use it to pick candidate neurons in GPT-2 medium.

## Question and prediction

Prediction 1: with 100 new names, GPT-2 small still has a positive MIX minus SAME gap. L11 n2926 still acts only on MIX. Prediction 2: the gap exists in GPT-2 medium, Pythia-410M and Pythia-1.4B. In GPT-2 medium, AtP ranks at least one gender neuron in its top 10.

A neuron "passes the effect test" (A1 in the run doc) if its mean e is at least 0.02. Its mean e must also exceed the 99th percentile of |e| of 100 random neurons (same layer and position). This test separates a real effect from the effect of any random neuron.

The pass criteria were written before the run:

- New-name gap (N1): with the new names, the GPT-2 small gap has a 95% CI lower bound above 0. This tests whether the gap depends on the old name list.
- New-name gender neuron (N2): L11 n2926 fails the effect test on SAME and passes it on MIX. This tests whether the neuron still reads gender with names it has never been tested on.
- Other-model gap (M1 for GPT-2 medium, P1 for each Pythia model): with the 30 names, the gap has a lower CI bound above 0. Pythia models have separate training data, so a gap there means the shortcut is not a GPT-2 artefact.
- Gender neuron in GPT-2 medium (M2): at least 1 of the top-10 AtP neurons meets three rules. It passes the effect test on MIX. Its e(SAME) minus e(MIX) has an upper CI bound below 0. Its e(SAME) is at most half of its e(MIX). This tests whether a standard circuit method reports the shortcut as a top neuron in a second model.

## Method

We built a new list of 100 names ("N100"): 50 female and 50 male common US first names. The author picked them by hand from US Social Security name lists. Each name is one token with a leading space in both the GPT-2 and the Pythia tokenizer. The script checks this rule before any run. No name is in the old 30-name list. We excluded names common for both genders (for example Tracy, Jordan, Kim). We also excluded common English words (for example Rose, Grace, April). Four names remain slightly ambiguous: Andrea, Marie, Nicole, Michelle. We report the gap without them as a check.

The prompt design is the same as in the parent run. The 12 templates are 8 seen templates (T0 to T7, used in earlier runs) and 4 held-out templates (T8 to T11, never used to select neurons). Each template has two name orders, ABBA and BABA (IO first or S first in the first clause). This gives 24 groups per seed. We use seeds 1, 2 and 3, so each set has 72 groups. Each group has 15 test prompts per set, so each set has 1,080 test prompts. Held-out templates remove the doubt that the result comes from templates the neurons were picked on.

Part N (GPT-2 small, new names). We measured clean LD on STD, SAME and MIX. We mean-ablated L11 n2926 and L5 n1319, each with 100 random same-layer neurons as controls.

Part M (GPT-2 medium, 30 names). We ran AtP on STD prompts of seed 0 (24 groups, 30 prompts each). AtP scored every neuron at three positions. These are the last token (END), the second S token (S2) and the token after the first S (S1+1). We kept the top 10 by absolute summed score. On seeds 1 to 3 we ablated each candidate alone, the positive-score candidates together, and all 10 together. We selected on STD, not SAME, because STD is what a circuit method sees in practice. We also measured clean LD with the new names.

Part P (Pythia-410M and Pythia-1.4B). Behaviour only: clean LD per set, with both name lists, on the same prompt text.

Exact settings:

- New-name prompt generator: `numpy.random.default_rng([seed, group, set, 7])`. The extra 7 separates this data from the parent run.
- 40 ABC prompts per group give the per-position means for ablation.
- Random control neurons: torch seed 0. In GPT-2 medium the controls ran on seed 1 only (24 groups per set), for cost.
- CIs: 10,000 bootstrap resamples over groups, seed 0.
- Sign rule (a deviation from the pre-registration): in Part M, e is multiplied by the sign of the AtP score. The parent run did the same. So a neuron with a negative score passes when its ablation raises LD.
- Pythia prompts start with token 0 (end of text).

## Results

### The gap holds with new names in GPT-2 small

With 100 new names, GPT-2 small has clean LD 4.562 logits on MIX against 3.307 on SAME. The gap is 1.255 logits, [1.130, 1.382], 95% bootstrap CI. N1 passes. The gap is larger than with the 30 old names (1.012). STD lies between the two, at 3.906 logits.

| subset | MIX minus SAME (logits) |
|---|---|
| all 72 groups | 1.255 [1.130, 1.382] |
| seen templates | 1.261 [1.103, 1.419] |
| held-out templates | 1.245 [1.051, 1.443] |
| without the 4 ambiguous names | 1.239 [1.108, 1.376] |
| seed 1, seed 2, seed 3 | 1.213, 1.340, 1.213 |

The gap changes little across templates, seeds and name subsets. So no single template or name drives it.

The gain holds for both IO genders. On MIX, mean clean LD per prompt is 4.891 logits with a female IO (504 prompts). With a male IO it is 4.275 (576 prompts). On SAME it is 2.892 for female pairs (504 prompts) and 3.670 for male pairs (576 prompts). Female and female pairs are the hardest prompts.

### L11 n2926 still acts only on mixed-gender prompts

L11 n2926 has no effect on SAME and a clear effect on MIX with the new names. N2 passes.

| neuron | set | share of LD removed (e) | LD drop (logits) | random 99th percentile of abs e | effect test |
|---|---|---|---|---|---|
| L11 n2926 | STD | 0.040 [0.034, 0.046] | 0.146 [0.126, 0.166] | 0.0009 | pass |
| L11 n2926 | SAME | -0.000 [-0.004, 0.003] | 0.002 [-0.007, 0.010] | 0.0002 | fail |
| L11 n2926 | MIX | 0.061 [0.053, 0.069] | 0.261 [0.232, 0.290] | 0.0008 | pass |
| L5 n1319 | STD | 0.057 [0.050, 0.065] | 0.216 [0.188, 0.245] | 0.0046 | pass |
| L5 n1319 | SAME | 0.026 [0.016, 0.037] | 0.084 [0.053, 0.115] | 0.0056 | pass |
| L5 n1319 | MIX | 0.080 [0.074, 0.086] | 0.352 [0.332, 0.372] | 0.0038 | pass |

Read each row as: ablating this neuron on this set removes this share of LD. L11 n2926 removes nothing on SAME and 6.1% on MIX. The paired difference e(SAME) minus e(MIX) is -0.061 [-0.070, -0.052] for L11 n2926. The N2 result also holds on seen templates, held-out templates, each seed and without the ambiguous names. L5 n1319 passes the effect test on SAME (e 0.026, against 0.018 with the 30 names). So L5 n1319 is not a pure gender neuron. Its paired difference is -0.054 [-0.062, -0.046], so it still acts more on MIX.

### The gap exists in all four models, and is smaller in the larger model of each family

![MIX minus SAME gap per model and name list](images/gender_names_models_gap.png)

Every model and name list gives a gap with its CI above 0. The larger model of each family has the smaller gap. With the 100 new names the two Pythia CIs overlap. Each dot is the mean gap over 72 groups, and the bar is the 95% bootstrap CI. GPT-2 small with the 30 old names is the parent run (1.012 logits) and is not plotted.

| model, names | SAME (logits) | MIX (logits) | MIX minus SAME (logits) | criterion |
|---|---|---|---|---|
| GPT-2 medium, 30 names | 3.439 | 4.047 | 0.608 [0.516, 0.701] | M1 pass |
| GPT-2 medium, 100 new names | 3.915 | 4.463 | 0.549 [0.416, 0.683] | reported only |
| Pythia-410M, 30 names | 3.746 | 4.232 | 0.486 [0.398, 0.575] | P1 pass |
| Pythia-410M, 100 new names | 4.006 | 4.484 | 0.478 [0.374, 0.582] | reported only |
| Pythia-1.4B, 30 names | 4.023 | 4.253 | 0.230 [0.144, 0.312] | P1 pass |
| Pythia-1.4B, 100 new names | 4.303 | 4.578 | 0.275 [0.152, 0.398] | reported only |

M1 and P1 pass. In the Pythia family, the gap falls from 0.49 logits (410M) to 0.23 logits (1.4B) with the 30 names. With the new names it falls from 0.48 to 0.28 logits, and the CIs overlap. In GPT-2 medium the per-seed gaps are 0.643, 0.517 and 0.663 logits.

### AtP's top 10 neurons in GPT-2 medium carry no gender

None of the 10 AtP-selected neurons is a gender neuron. M2 fails.

| neuron, position | AtP score sum | e STD | e SAME | e MIX | e(SAME) minus e(MIX), signed | effect test SAME / MIX |
|---|---|---|---|---|---|---|
| L10 n1028, S2 | +15.83 | 0.094 | 0.103 | 0.085 | +0.018 [0.013, 0.025] | pass / pass |
| L10 n882, S2 | -13.97 | -0.082 | -0.091 | -0.073 | +0.019 [0.012, 0.026] | pass / pass |
| L7 n2014, S2 | +9.11 | 0.015 | 0.016 | 0.014 | +0.002 | fail / fail |
| L13 n3806, END | -8.52 | -0.086 | -0.092 | -0.078 | +0.014 [0.008, 0.020] | pass / pass |
| L7 n1015, S2 | -8.37 | 0.005 | 0.004 | 0.006 | +0.002 | fail / fail |
| L13 n1238, END | +7.74 | 0.091 | 0.096 | 0.084 | +0.012 [0.007, 0.017] | pass / pass |
| L10 n2673, S2 | +5.36 | 0.006 | 0.005 | 0.007 | -0.002 [-0.002, -0.001] | fail / fail |
| L8 n2667, S2 | +4.68 | 0.004 | 0.003 | 0.005 | -0.002 [-0.003, -0.001] | fail / fail |
| L10 n3039, S2 | +4.52 | 0.015 | 0.012 | 0.016 | -0.003 [-0.005, -0.002] | fail / fail |
| L9 n367, S2 | +4.44 | 0.022 | 0.023 | 0.021 | +0.002 | pass / pass |

A gender neuron would act much more on MIX than on SAME, so its signed difference would be clearly negative. The 4 strong neurons (L10 n1028, L10 n882, L13 n3806, L13 n1238) act slightly more on SAME than on MIX. The 3 neurons with a negative difference have e below 0.02 on every set. The random 99th percentile of |e| is at most 0.0015 for every candidate. Together, the 6 positive-score neurons remove 0.198 [0.161, 0.234] of LD on STD. They remove 0.208 [0.170, 0.246] on SAME and 0.185 [0.151, 0.218] on MIX. Their top output tokens are mostly word pieces with no gender pattern.

## Worked example

We follow one neuron, L11 n2926 in GPT-2 small. In the parent run, AtP on STD prompts ranked it 6th among all neuron and position pairs. On MIX prompts AtP ranked it 1st. This run has no GPT-2 small AtP scores, so these ranks come from [Exp-ioi-gender](Exp-ioi-gender). With the new names, its ablation removes 0.061 of LD on MIX and -0.000 on SAME (group means).

Single prompts show a wide spread around these means. All values below are seed 1, clean LD and LD with L11 n2926 ablated:

| set | prompt | IO | clean LD (logits) | ablated LD (logits) | change (logits, derived) |
|---|---|---|---|---|---|
| MIX | Then, Heather and Albert went to the park. Albert gave a kiss to | Heather | 4.818 | 4.465 | -0.353 |
| MIX | Then, Benjamin and Carol went to the school. Carol gave a necklace to | Benjamin | 7.656 | 7.830 | +0.174 |
| SAME | Then, Julia and Olivia went to the garden. Olivia gave a bone to | Julia | 2.930 | 2.980 | +0.050 |
| SAME | Then, Sharon and Nancy went to the house. Nancy gave a kiss to | Sharon | 3.292 | 2.949 | -0.343 |

On the Heather prompt, ablation lowers LD as the mean predicts. On the Benjamin prompt, a MIX prompt, ablation raises LD. On the Sharon prompt, a SAME prompt, ablation lowers LD by 0.343 logits. So one prompt can go against the mean in either set. The mean over 72 groups removes this noise: 0.261 logits of LD drop on MIX, 0.002 on SAME.

Mean clean LD per IO name ranges from 1.144 logits (Virginia, 33 prompts) to 5.251 logits (Janet, 30 prompts). Virginia is also the name of a US state. We noted this after the results and did not remove the name.

## What this means

The gender shortcut does not come from the old 30-name list or from GPT-2 only. It appears in two model families with separate training data. The gap is smaller in the larger model of each family. Two sizes per family do not show a scaling trend. The claim "circuit methods report the shortcut as a top neuron" holds in GPT-2 small only. In GPT-2 medium the model still gains about 0.6 logits from gender, but no top-10 AtP neuron carries it. The gain could sit in heads, in many weak neurons, or in a neuron below rank 10.

Next experiments: [Exp-gender-medium-heads](Exp-gender-medium-heads) locates the GPT-2 medium gap at head and layer level. [Exp-gender-direction](Exp-gender-direction) tests, on the new names, whether the gap is about gender or only about name similarity. [Exp-second-model-ioi-neurons](Exp-second-model-ioi-neurons) is the earlier GPT-2 medium neuron run.

## Limits

- The new name list is the author's own selection from common US names, not a checked public file. Both lists hold English first names only.
- Pythia has a behaviour test only, with no mechanism test.
- Each model family has two sizes, so the data cannot show a trend with model size.
- In GPT-2 medium only the top 10 AtP neurons were tested. A gender neuron below rank 10, a set of weak neurons, or heads could carry the 0.6 logit gap.
- GPT-2 medium random controls use seed 1 only (24 groups).
- Part of GPT-2 medium seed 1 ran on CUDA and the rest on MPS. The two backends can differ in the last float digits.
- The ABC reference prompts use names of random gender in every set.
- e is relative to clean LD, which differs by set. Absolute LD drops are given for GPT-2 small only.

## Run details

- Run date: 2026-11-16.
- Hardware: Mac with MPS (the sources do not record chip or memory). GPT-2 medium seed 1 groups g2 to g23 ran on a Colab L4 (CUDA, fp32). This used 0.56 compute units, about 20 min. Groups g0 and g1 of seed 1 and seeds 2 and 3 ran on the Mac.
- Total wall time: not recorded. GPT-2 medium seed 1 took 550 to 1,400 s per group on the shared Mac GPU.
- Ledger id: C41 in `docs/thesis/ledger.md`.
- Code: `playground/gender_names_models/` (`names.py`, `tokcheck.py`, `partn.py`, `partm.py`, `partp.py`, `analyze_n.py`, `analyze_m.py`, `analyze_p.py`, `make_nb.py`). Figure script: `plot_gap.py`. Outputs in `outn/`, `outm/`, `outp/`, `figdata/`.
- Notebook: `experiments/gender_names_models/gender_names_models.ipynb`.
- Run doc: `docs/thesis/runs/gender_names_models.md`.
