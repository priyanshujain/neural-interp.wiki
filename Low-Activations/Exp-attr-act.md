# Are the tokens that matter most for a neuron the tokens where it fires most?

For each of 110 GPT-2 small MLP neurons, we scored every token by how much the neuron changes the model output at that token. We then asked if the highest-scoring tokens are the tokens with the highest activation. They mostly are not. On IOI prompts, a median of 0.212 of the top 3% tokens by effect are also in the top 3% by activation, against 0.5 required. On WikiText the share is 0.630, but the rank correlation with the signed activation is -0.118, so the pre-registered rule fails in both datasets. The effect tracks the distance of the activation from its mean better than the height of the activation, but this reading is partly built into the score (see Limits).

## Background

Two earlier runs found that much of a neuron's effect sits away from its highest activations ([Exp-lowact-rerun](Exp-lowact-rerun), [Exp-lowact-baselines](Exp-lowact-baselines)). In the rerun, the 90% of token positions nearest the neuron's mean held 0.269 [0.206, 0.333] of the effect in layer 1. In layer 5 they held 0.207 [0.166, 0.253] (95% bootstrap CI). There, the effect is the KL divergence of the output after mean ablation. This run asks the direct per-token question.

Terms used on this page:

- Activation `a`: the neuron value after the GELU nonlinearity, at the input of the MLP output projection. GELU outputs can be slightly negative.
- Baseline `b`: the neuron's mean activation over a separate set of tokens.
- Mean ablation: we replace the neuron's activation with `b` and measure the change of the output metric.
- Attribution: a per-token estimate of the mean-ablation effect. Every method here has the form `(a_t - b) * g_t`, where `g_t` is a gradient of the metric at token `t`. Only the absolute value enters the scores.
- AtP (attribution patching): `g_t` is the plain gradient of the metric. It is a first-order estimate of the ablation effect.
- IG (integrated gradients): `g_t` is the mean gradient over 16 points on the straight path from `b` to `a`.
- Frozen-LN gradient: as AtP, but the variance term of every LayerNorm is held fixed in the backward pass.
- Spearman: the Spearman rank correlation over all tokens of one neuron.
- p97: the 97th percentile of a neuron's activation over the tokens of one dataset.
- Overlap: of the 3% of tokens with the largest |attribution|, the share whose activation is above p97. If attribution and activation pick the same tokens, the overlap is 1. If they are unrelated, it is about 0.03.

Datasets and metrics:

- IOI (indirect object identification): prompts where the model must output the name that is not repeated. One full prompt: "Then, Alice and Sid went to the hospital. Sid gave a ring to", correct answer " Alice", repeated name " Sid". The metric is the logit difference: the logit of the correct name minus the logit of the repeated name, at the last token.
- WikiText: windows of 128 tokens from WikiText-103. The metric is the KL divergence from the clean next-token distribution to the distribution after the change, summed over the window.

## Question and prediction

Hypothesis: for a neuron, the tokens with high attribution are the tokens with high activation. The pre-registered rule has three parts. We wrote it in the project ledger as entry C51, before the run:

- Rank agreement: the median Spearman of |attribution| against activation is at least 0.5. This tests if attribution rises with activation over all tokens.
- Top-token overlap: the median overlap is at least 0.5. This tests if the most important tokens are the highest activations.
- Method gate: only methods whose |attribution| agrees with real per-token mean ablation at Spearman of at least 0.7 count. This stops a bad estimator from producing a low correlation by noise.

The rule lists two Spearmans, against `a` and against `|a - b|`, but says only "the median Spearman". The run review reads it as `a`, for three reasons. The paper sentence says "where it fires most". The overlap in the same rule uses p97 of `a`. The analysis code encoded `a` at 09:35, before the run started at 09:49 (source: the run review, docs/thesis/runs/review_day_one.md).

## Method

1. Pick 110 neurons in three groups (members below). The IOI group tests neurons known to matter for IOI. The top-damage group tests neurons with a large WikiText effect. The random group tests if the result holds for ordinary neurons.
2. Run each neuron on both datasets. For each token, store `a` and the three attributions.
3. For WikiText, AtP and frozen-LN take the gradient at the run with the neuron mean-ablated at every token. The gradient of KL is zero at the clean run, so the clean-run gradient carries no signal.
4. Ground truth: for 2,000 tokens per dataset, mean-ablate the neuron at that token alone and measure the metric change. The method gate compares each attribution with these values.
5. Compute the Spearmans and the overlap per neuron, then take medians over the 110 neurons.
6. Shuffle control: compute the overlap again after a random permutation of |attribution| over tokens. This gives the overlap that chance alone produces.

Neuron groups (layer L, neuron n):

- IOI circuit neurons (10), the C34 set of [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds): L5 n64, 477, 794, 1319, 1864, 3033; L6 n330, 437, 635; L11 n2926.
- Top-damage neurons (50), the 25 neurons per layer with the largest WikiText mean-ablation damage from the C33 set of [Exp-lowact-rerun](Exp-lowact-rerun). L1: 342, 220, 3018, 962, 125, 73, 1675, 2519, 1288, 1303, 2882, 2324, 824, 879, 79, 3071, 1523, 2730, 2971, 590, 432, 2696, 632, 57, 1524. L5: 464, 506, 1888, 1878, 2070, 303, 2087, 33, 345, 1121, 2920, 2362, 1790, 2720, 1145, 1531, 432, 2073, 312, 1096, 866, 1907, 1057, 2807, 2715.
- Random neurons (50), 25 per layer, with the other two groups excluded. L1: 2482, 2788, 8, 1559, 1541, 232, 49, 2864, 850, 1984, 940, 127, 1716, 1666, 536, 2058, 2968, 1941, 821, 1210, 2231, 1936, 2590, 1856, 2500. L5: 2677, 1300, 1873, 1192, 2904, 2211, 954, 2590, 1171, 1406, 2153, 416, 2994, 2094, 1491, 2454, 3043, 1987, 2106, 1161, 2568, 1610, 2327, 1154, 1770.

Exact settings:

- Model: GPT-2 small (HF `gpt2`, sdpa attention, float32).
- IOI: the 720 held-out test prompts of [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds), all positions except the first token. They come from 3 seeds, 16 groups and 15 prompts per group. Baseline `b`: mean over all positions of 1,920 prompts that use three different names (ABC prompts).
- WikiText: the 256 evaluation windows of 128 tokens (32,768 tokens) from run C33 ([Exp-lowact-rerun](Exp-lowact-rerun)). Baseline `b`: the C33 mean over its first 400 separate WikiText windows.
- IG: 16 midpoint steps, all tokens of a sequence moved together.
- Ground-truth tokens: 2,000 per dataset, `torch` seed 1, the same tokens for every neuron.
- Random neurons and shuffles: numpy `default_rng(0)`.
- Reuse: the 50 top-damage WikiText IG arrays come from the C33 run. A CPU check on L1 n125 (2 windows) reproduced them with correlation 0.99997.

## Results

### All three methods pass the method gate

Median agreement with real ablation (Spearman over the 2,000 ground-truth tokens):

| Dataset | AtP | IG | Frozen-LN |
|---|---|---|---|
| IOI | 0.999 | 0.999 | 0.841 |
| WikiText | 0.770 | 0.770 | 0.758 |

All six values are at least 0.7, so all three methods count. On WikiText the margin is small.

### The rule fails in both datasets

Medians over 110 neurons. IG quartiles in square brackets. The shuffle control is in round brackets.

| Measure | AtP | IG | Frozen-LN | Real ablation |
|---|---|---|---|---|
| IOI Spearman against `a` | -0.005 | -0.006 [-0.113, 0.118] | -0.006 | 0.007 |
| IOI Spearman against `\|a - b\|` | 0.553 | 0.553 [0.497, 0.630] | 0.559 | 0.552 |
| IOI overlap (shuffle) | 0.206 (0.028) | 0.212 [0.092, 0.400] (0.028) | 0.202 (0.031) | 0.217 |
| WikiText Spearman against `a` | -0.118 | -0.118 [-0.235, -0.018] | -0.115 | -0.160 |
| WikiText Spearman against `\|a - b\|` | 0.707 | 0.707 [0.649, 0.756] | 0.706 | 0.769 |
| WikiText overlap (shuffle) | 0.627 (0.030) | 0.630 [0.469, 0.713] (0.030) | 0.616 (0.031) | 0.650 |

The "real ablation" column uses the ground-truth effects on the 2,000 tokens only. All values are unitless (rank correlations and shares). On IOI, both the Spearman against `a` and the overlap fail. On WikiText, the overlap passes but the Spearman against `a` is negative, so the rule fails as written. The rule would pass on WikiText only if "Spearman" meant `|a - b|` (0.707). That reading is post hoc. Real ablation shows the same pattern as the three estimators.

### Top-effect tokens are high activations more often than chance, but on IOI most are not

![Overlap per neuron](images/attr_act_overlap.png)

Each blue dot is one neuron's IG overlap, each grey dot its shuffle control, and the black bar is the group median. On IOI, most neurons sit below the 0.5 line in all three groups. On WikiText, most sit above it. In both datasets, the real overlap is far above the shuffle (about 0.03). The overlap is 7.6 times the shuffle on IOI and 21 times on WikiText (derived: 0.212 / 0.028 and 0.630 / 0.030).

Median IG overlap by group:

| Group | IOI overlap | WikiText overlap |
|---|---|---|
| IOI circuit neurons (10) | 0.469 | 0.722 |
| Top-damage neurons (50) | 0.162 | 0.597 |
| Random neurons (50) | 0.212 | 0.655 |

No group reaches 0.5 on IOI. On IOI, 15 of 110 neurons (14%) have an overlap of at least 0.5. On WikiText, 78 of 110 (71%) do (counts derived from summary.json). No neuron reaches a Spearman of 0.5 against `a` in either dataset (run review).

### Why the Spearman against `a` is near zero

GELU puts most tokens slightly below zero. A token with a large negative deviation from `b` then ranks low in `a` but high in `|a - b|`. Large effects come from both directions, so the rank against signed `a` cancels.

## Worked example

L6 n437 on IOI, an IOI circuit neuron. Its overlap (0.142) is below the IOI median (0.212). Other neurons go the other way: L5 n3033 reaches 0.808. The values below are derived from the checkpoint `ck/ioi_6_437.npz`.

1. The neuron has 11,970 IOI tokens. Its activation is positive on every token (range 0.233 to 2.653). Its baseline `b` is 1.424, and its median activation is 1.363.
2. The top 3% by |IG| is 359 tokens. Their median activation is 0.949, below the median of all tokens.
3. p97 of its activation is 2.181. Only 51 of the 359 top tokens are above it, so the overlap is 0.142.
4. 229 of the 359 top tokens (64%) have activation below `b`. For this neuron, the important tokens are mostly the ones where it fires less than usual.
5. Its other scores: Spearman 0.519 against `|a - b|`, -0.006 against `a`, agreement with ablation 0.997.

This case illustrates the pattern. The effect of mean ablation is large where `a` is far from `b`, and here that distance is mostly on the low side. The group medians show the same split across neurons, but single neurons vary from 0.0 to 0.808 on IOI.

## What this means

For GPT-2 small MLP neurons, "where the neuron fires most" is not "where the neuron matters most". On IOI, this is true for most neurons, including those in the IOI circuit. On WikiText, the two are related through the deviation `|a - b|`, not the signed activation. This agrees with the low-activation runs: what counts is distance from the baseline. Methods that sample only the highest activations will miss much of a neuron's effect. Future pass rules must name the activation measure. As a result, the next plan item moved up in priority. It asks if a neuron is one mechanism across its whole activation range (plan item P4).

## Limits

- The WikiText reading through `|a - b|` is post hoc. It is also partly built in: `|AtP| = |a - b| * |g|`, so `|a - b|` is a factor of the score. The real ablation column (0.552 on IOI, 0.769 on WikiText) shows the same pattern without this factor, but on 2,000 tokens only.
- On WikiText, AtP and frozen-LN linearize around the fully ablated model. The ground truth ablates one token at a time from the clean model. Agreement still passes (0.770), but this is the weakest link of the WikiText results.
- On IOI, frozen-LN agrees less with ablation (0.841) than AtP (0.999).
- Most top-damage and random neurons barely move the IOI logit difference (median |full ablation effect| 0.004 logits). Their ranks are exact, but the effects are small.
- Mac and Colab: the 29 WikiText neurons run on the Mac have median agreement 0.699 in the run review, against 0.806 for the Colab random layer-1 neurons (derived: 0.806 reproduced from summary.json; the Mac subset recomputes to 0.712 for AtP, 0.713 for IG and 0.703 for frozen-LN, so the 0.699 is not reproduced). Device and layer are confounded, and no neuron ran on both devices. The medians over all 110 neurons stay above 0.7. A CPU recompute of two or three Mac neurons would close this gap.
- Token count: the run doc states 12,960 IOI tokens per neuron. The checkpoints hold 11,970. No median changes.
- Scope: one model, layers 1, 5, 6 and 11, mean ablation only.

## Run details

- Ledger id: C51 (plan item P1). Times are IST (Indian Standard Time). Run date: 2026-11-18.
- Hardware: Colab T4 from 09:49 to 12:45 IST, 3.28 compute units (balance 186.73 to 183.45). From 11:30, a Mac (MPS) also ran WikiText neurons in reverse order. Both skipped neurons that had a checkpoint. The Mac model and memory are not recorded.
- Mac neurons (29, WikiText): L11 n2926, L6 n330, 437, 635 and the 25 random layer-5 neurons. The Mac log reports 4,512 s for its part.
- Code: `playground/attr_act/prep.py`, `run.py`, `analyze.py`, `check.py`. Figure: `playground/attr_act/plot_overlap.py`.
- Notebook: `playground/attr_act/attr_act.ipynb`.
- Checkpoints: `playground/attr_act/ck/{ioi,wiki}_<layer>_<neuron>.npz` (220 files), also R2 `runs/attr_act/ck/`. Summary: `playground/attr_act/summary.json`.
- Run doc: `docs/thesis/runs/attr_act.md`. Review: `docs/thesis/runs/review_day_one.md`.
