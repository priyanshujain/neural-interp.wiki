# Does GPT-2 small use name gender, or only name similarity?

GPT-2 small is more confident on name prompts when the two names have different genders. Names of different genders are also less similar in the model's embedding space. We tested whether similarity alone explains the confidence gap. With similarity controlled, 89% to 95% of the 1.255 logit gap remains. A gender direction, fitted on one set of names and tested on other names, moves the gap as predicted, and 20 random directions of equal size do not. So the model uses a gender difference between the names, not generic name distance.

## Background

The task is indirect object identification (IOI). The model reads a prompt with two names and must complete it with the name that is not repeated. Example: "Then, Diana and Claire went to the house. Claire gave a snack to". The correct answer is the indirect object (IO), here "Diana". The repeated name is the subject (S), here "Claire".

The metric is the logit difference (LD): the logit of the IO name minus the logit of the S name at the last token. A higher LD means the model prefers the correct name more strongly. We name four token positions: IO (first mention of the IO name), S1 (first mention of S), S2 (second mention of S) and END (the last token).

Our earlier run [Exp-ioi-gender](Exp-ioi-gender) split prompts into two sets. SAME prompts have IO and S of the same gender. MIX prompts have IO and S of different genders. MIX prompts get a higher LD. One MLP neuron, L11 n2926 (neuron 2926 in the MLP of layer 11), acts mainly on MIX prompts. [Exp-gender-names-models](Exp-gender-names-models) repeated this with a list of 100 names (50 female, 50 male), which we call N100.

On the 2,160 N100 prompts of this run, MIX LD is 1.255 logits above SAME LD. A possible objection is a different explanation. Names of different genders are further apart in embedding space. The model could simply separate dissimilar names better, with gender only the main source of dissimilarity.

## Question and prediction

Hypothesis: the MIX minus SAME gap comes from gender, not only from name similarity. The hypothesis holds if four checks pass.

- Regression control (R1): with similarity in the regression, the MIX effect stays above 0 and keeps at least half its size. If similarity caused the gap, the MIX effect would shrink toward 0.
- Matched bins (B1): among prompts of equal similarity, MIX still beats SAME by at least half the raw gap. This removes similarity by matching, without a linear model.
- Push away on SAME (S1): a push of S away from the IO gender raises LD more than 95% of random pushes. This shows that a gender difference causes a higher LD.
- Push toward on MIX (S2): a push of S toward the IO gender lowers LD more than 95% of random pushes. This shows that removal of the gender difference lowers LD.

A fifth check links the result to the known neuron. Neuron check (S3): the L11 n2926 activation moves toward its MIX value under the SAME push, and toward its SAME value under the MIX push.

## Method

We measured two similarity values per prompt, between the IO name and the S name. Embedding cosine is the cosine of the two token embeddings. Layer 0 cosine is the cosine of the residual stream after block 0, at IO and at S1. Block 0 output is the input of block 1. The residual stream is the running sum of all layer outputs at a token position.

Regression (part R). We fit ordinary least squares on per-prompt LD. The raw model has one term: MIX (1 for MIX, 0 for SAME). The full model adds both cosines as z-scores (minus the mean, divided by the standard deviation). Both models have one fixed effect per prompt group, so each template keeps its own baseline. A group is one seed, one template and one name order.

Matched bins (part B). We pooled SAME and MIX and cut each similarity into 10 bins of equal count. Only bins with at least 10 SAME and 10 MIX prompts count. In each, we took mean LD of MIX minus mean LD of SAME. The matched gap is the average of these bin gaps, weighted by the smaller of the two counts.

Steering (part S). We split the names in half per gender. On the fit half we built a gender direction: the mean block 1 input at female S tokens minus the mean at male S tokens. On new prompts with test-half names only, we added this direction at S1 and S2. "Away" pushes S away from the IO gender, "toward" pushes S toward it. The held-out names remove the explanation that the direction memorises single names. The 20 random directions of the same length remove the explanation that any large push changes LD.

Exact settings:

- Model GPT-2 small. N100 names, 50 female and 50 male.
- Parts R and B: 2,160 saved prompts (1,080 SAME, 1,080 MIX), 72 groups of 15, seeds 1 to 3, 12 templates, two name orders. No new LD forward pass.
- Part S: name split with numpy seed 0, 25 female and 25 male names per half. Direction fitted on 24 groups of 30 standard prompts. Test: 72 groups, 15 SAME and 15 MIX prompts each.
- Push size: the direction times 0.5, 1 or 2. Main size 1, where the direction has length 20.74.
- Random control: 20 Gaussian directions, torch seed 0, scaled to length 20.74.
- Confidence intervals: 10,000 cluster bootstrap resamples over the 72 groups, seed 0. Side regressions use the first 2,000 resamples.
- Prompt generators: test `[seed, group, set index, 11]`, fit `[0, group, 0, 11]`.

## Results

### Similarity explains almost none of the gap

The MIX effect keeps 0.905 of its size when both cosines enter the regression. Names are less similar in MIX: embedding cosine 0.439 (SAME) against 0.364 (MIX), layer 0 cosine 0.748 against 0.711.

| model | MIX effect on LD (logits) |
|---|---|
| raw, MIX only | 1.255 [1.132, 1.378], 95% bootstrap CI |
| full, MIX plus both cosines | 1.136 [0.952, 1.326] |
| full, embeddings centred on the 100-name mean | 1.103 [0.919, 1.294] |
| MIX plus embedding cosine only | 1.146 |
| MIX plus layer 0 cosine only | 1.116 |

The table shows that the MIX effect barely changes under each control. In the full model, one standard deviation of embedding cosine adds +0.054 logits [-0.075, 0.186]. One standard deviation of layer 0 cosine adds -0.181 logits [-0.298, -0.068]. Inside one set, LD has almost no correlation with similarity (from -0.075 to 0.004). R1 passes.

### MIX beats SAME at every similarity level

The matched gap keeps 0.887 to 0.951 of the raw gap, and every bin has a positive gap.

![Bins and steering](images/gender_direction_bins_steering.png)

*Panel A: in every bin of equal embedding cosine, MIX LD is above SAME LD. Panel B: the gender push moves LD far outside the spread of 20 random pushes.*

| similarity | usable bins (of 10) | matched gap (logits) | share of raw gap |
|---|---|---|---|
| embedding cosine | 9 | 1.114 [0.932, 1.298] | 0.887 |
| layer 0 cosine | 9 | 1.193 [1.036, 1.351] | 0.951 |
| embedding cosine, centred | 6 | 1.109 [0.896, 1.331] | 0.883 |

The top embedding bin has fewer than 10 MIX prompts, so we drop it. The bin gaps go from 0.77 to 1.92 logits. B1 passes.

### A gender push moves LD, a random push does not

On test names, clean LD is 3.257 logits (SAME) against 4.450 (MIX). Change of LD at push size 1:

| set | push | gender direction (logits) | random, 5th and 95th percentile (logits) |
|---|---|---|---|
| SAME | away | +0.787 [0.736, 0.839] | -0.145, 0.037 |
| SAME | toward | +0.665 [0.561, 0.771] | -0.138, 0.017 |
| MIX | away | +1.112 [1.029, 1.194] | -0.269, 0.057 |
| MIX | toward | -0.702 [-0.792, -0.614] | -0.203, 0.057 |

Each gender value is far outside the random range. S1 passes (+0.787 above 0.037). S2 passes (-0.702 below -0.203). A direction fitted on the embeddings gives similar values: SAME away +0.849, MIX toward -0.545 logits.

### The push moves L11 n2926 the predicted way

Clean L11 n2926 activation at END is 1.380 (SAME) against 1.116 (MIX). The SAME away push changes it by -0.391 [-0.443, -0.339], toward the MIX value. The MIX toward push changes it by +0.212 [0.166, 0.257], toward the SAME value. S3 passes.

### On SAME, the sign of the push does not matter

On SAME prompts, the toward push also raises LD (+0.665). We added a signed effect after the results: (away minus toward) / 2.

| set | size 0.5 | size 1 | size 2 |
|---|---|---|---|
| SAME | -0.117 [-0.174, -0.061] | +0.061 [-0.009, 0.131] | +0.413 [0.346, 0.482] |
| MIX | +0.711 [0.674, 0.749] | +0.907 [0.858, 0.956] | +0.783 [0.716, 0.851] |

On MIX the effect has a clear sign at every size. On SAME at size 1, it is close to 0. In SAME prompts, S and IO sit close on the gender axis. Any push of S along that axis separates them and raises LD.

## Worked example

Prompt (SAME, both names female): "Then, Diana and Claire went to the house. Claire gave a snack to". IO is Diana, S is Claire.

1. Clean LD is 2.923 logits. L11 n2926 at END is 3.264.
2. We push Claire away from the female side at S1 and S2, with the gender direction.
3. LD rises to 4.735 logits. L11 n2926 falls to 0.519, below the MIX average of 1.116.
4. A random direction of equal length gives LD 2.695 logits, below clean.

On this prompt, the push makes Claire differ more from Diana along the gender axis, and LD rises.

## What this means

Name similarity does not explain the gender gap. A difference between S and IO along a gender axis causes part of the LD, and L11 n2926 responds to it. The best wording is "S and IO differ along the gender axis", not "S has another gender label". Next, [Exp-gender-paths](Exp-gender-paths) traces the path of the signal, and [Exp-gender-medium-heads](Exp-gender-medium-heads) splits context and readout.

## Limits

- One model (GPT-2 small), one name list (N100), one name split (seed 0).
- Steering only at the block 1 input, at S1 and S2.
- On SAME, the effect does not depend on the sign of the push at size 1. The signed effect is a post hoc analysis.
- The effect is not linear in push size. On MIX, the toward push gives -0.826 logits at size 0.5 and +0.172 [-0.017, 0.363] at size 2. L11 n2926 on MIX moves -0.211 at size 0.5 and +0.212 at size 1.
- On SAME, the away push at size 0.5 gives only +0.045 logits [-0.013, 0.105].

## Run details

- Run date 2026-11-16. Hardware: Mac, MPS backend, no Colab. The steering script took 51 min.
- Ledger id C43 in docs/thesis/ledger.md.
- Code: playground/gender_direction/ (gd.py, partrb.py, parts.py, signed.py, analyze_rb.py, analyze_s.py, examples.py, make_nb.py, plot_wiki.py). Data: playground/gender_direction/figdata/.
- Notebook: experiments/gender_direction/gender_direction.ipynb. It loads the saved steering output.
- Run doc: docs/thesis/runs/gender_direction.md.
