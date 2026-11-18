# Exp-attr-act: attribution against activation

## Experiment details

| field | value |
|---|---|
| plan item | P1 |
| ledger id | C51 |
| run date | 2026-11-18 |
| hardware | Colab T4, 3.28 units (balance 186.73 to 183.45); Mac, Apple M3 Pro (Mac15,6), 36 GB memory, MPS for 29 WikiText neurons |
| wall time | Colab 09:49 to 12:45 IST (about 3 h); Mac from 11:30, 4,512 s (75 min) |
| source | docs/thesis/runs/attr_act.md |

## Goal

Our low-activation pages ([Exp-lowact-rerun](Exp-lowact-rerun), [Exp-lowact-baselines](Exp-lowact-baselines)) show that much of a neuron's effect sits away from its top activations. Here we ask the direct question. For a neuron, are the tokens that matter most for the output the tokens where it fires most?

## Hypothesis

Pre-registered pass rule, quoted from ledger C51:

> "related" if the median Spearman is at least 0.5 and the median overlap is at least 0.5. This holds for the methods that agree with real ablation at Spearman at least 0.7.

Definitions from the pre-registration:

- Spearman: per neuron, of |attribution| against activation `a` and against |a minus mean|. The rule does not name which one.
- Overlap: the share of the top 3% attribution tokens with `a` above its p97.
- Agreement: Spearman of |attribution| against |real per-token mean ablation| on 2,000 tokens.

Compute change (not a design change): the run started on a Colab T4. From 11:30 the Mac also ran WikiText neurons in reverse order. Both runs skipped neurons with a checkpoint. The 50 C33 WikiText IG arrays were reused after a check (correlation 0.99997).

## Setup

- Model: GPT-2 small, float32. Unit: post-GELU activation `a` at the input of `mlp.c_proj`.
- Neurons (110): the 10 C34 IOI neurons, the top 25 C33 damage neurons per layer for layers 1 and 5, and 25 random neurons per layer for layers 1 and 5 (`default_rng(0)`).
- IOI: 720 held-out prompts from [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds). Metric: logit difference at the last token. Baseline `b`: mean over 1,920 ABC prompts.
- WikiText: the C33 eval set, 256 windows of 128 tokens (32,768 tokens). Metric: summed KL(clean || patched). Baseline `b`: C33 mean over 400 fit windows.
- Methods: AtP, integrated gradients (16 midpoint steps), frozen-LN gradient. Each attribution is `(a_t - b) * g_t`.
- Ground truth: 2,000 tokens per dataset (`torch` seed 1), each mean-ablated alone.
- Control: overlap after a shuffle of attribution over tokens.

## Implementation

The KL gradient is zero at the clean run. So for WikiText, AtP and frozen-LN take the gradient at the run with the neuron mean-ablated at every token.

Code: playground/attr_act/prep.py, run.py, analyze.py, check.py. Notebook: playground/attr_act/attr_act.ipynb. Checkpoints: playground/attr_act/ck/{ioi,wiki}_<layer>_<neuron>.npz (220 files), also R2 runs/attr_act/ck/. Summary: playground/attr_act/summary.json.

## Results

Verdict: the rule fails as written.

Medians over 110 neurons, IG quartiles in brackets:

| | AtP | IG | frozen-LN | ablation itself |
|---|---|---|---|---|
| IOI agreement with ablation | 0.999 | 0.999 | 0.841 | |
| IOI Spearman vs `a` | -0.005 | -0.006 [-0.113, 0.118] | -0.006 | 0.007 |
| IOI Spearman vs `|a - b|` | 0.553 | 0.553 [0.497, 0.630] | 0.559 | 0.552 |
| IOI overlap (shuffle) | 0.206 (0.028) | 0.212 [0.092, 0.400] (0.028) | 0.202 (0.031) | 0.217 |
| WikiText agreement with ablation | 0.770 | 0.770 | 0.758 | |
| WikiText Spearman vs `a` | -0.118 | -0.118 [-0.235, -0.018] | -0.115 | -0.160 |
| WikiText Spearman vs `|a - b|` | 0.707 | 0.707 [0.649, 0.756] | 0.706 | 0.769 |
| WikiText overlap (shuffle) | 0.627 (0.030) | 0.630 [0.469, 0.713] (0.030) | 0.616 (0.031) | 0.650 |

All three methods pass the agreement gate of 0.7, so all three count.

IG overlap by group (IOI / WikiText): IOI neurons 0.469 / 0.722, C33 top 0.162 / 0.597, random 0.212 / 0.655. On IOI 14% of neurons reach overlap 0.5. On WikiText 71% do.

- IOI: not related under either reading. Overlap is about 0.21 against 0.5.
- WikiText: fails against `a` (Spearman -0.12). It passes only if "Spearman" means `|a - b|` (0.71, overlap 0.63).
- Top-attribution tokens sit above p97 of activation 7 to 21 times more often than the shuffle (0.03).

Caveats from the run notes: `|AtP| = |a - b| |g|`, so part of the `|a - b|` Spearman is built in. The ablation column shows the same pattern without this factor. Spearman against `a` is near zero because GELU puts most tokens slightly below zero.

Review findings (docs/thesis/runs/review_day_one.md):

- All medians were recomputed from the 220 checkpoints and match. One count differs: IOI checkpoints hold 11,970 tokens per neuron, not 12,960. No median changes.
- Spearman ambiguity: the pre-run reading is `a`. The paper sentence says "where it fires most", the overlap uses p97 of `a`, and `analyze.py` encoded `a` at 09:35, before the Colab run. Under `a` both datasets fail. The WikiText `|a - b|` pass is post hoc and partly built in.
- The WikiText AtP gradient linearizes around the fully ablated model, while the ground truth ablates one token from the clean model. Agreement still passes (0.770). It is the weakest link in the WikiText results.
- C33 IG reuse is consistent: IG and AtP agree at median rank 0.998 in the reused group.
- Mac and Colab: no neuron ran on both devices. The 29 Mac neurons have agreement 0.699, against 0.806 for the Colab random layer-1 neurons, but device and layer are confounded. A CPU recompute of two or three Mac neurons would close this gap. Medians over all 110 neurons stay above 0.7.

## What we learned

On IOI, high attribution is mostly not high activation. Only 14% of neurons reach overlap 0.5. On WikiText the two relate through the deviation `|a - b|`, not the signed activation. This matches the low-activation pages: what matters is distance from the baseline, not firing high. Future pass rules must name the activation measure. Per today.md, P4 (writers per band) moves up.
