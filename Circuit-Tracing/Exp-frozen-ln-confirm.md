# Does freezing the LayerNorm scale make attribution patching more faithful?

An earlier one-seed run suggested a simple change to attribution patching: freeze the LayerNorm scale in the backward pass. We tested this change against plain attribution patching on held-out prompts, with three data seeds and three tasks in GPT-2 small. The pre-registered test failed. At a 5% node budget, the frozen version wins on greater-than only (error 0.018 against 0.066). It ties on the name task (error 0.128 against 0.123) and loses badly on subject-verb agreement (0.457 against 0.037). Frozen LayerNorm is not a general fix, and the earlier gain did not replicate.

## Background

A circuit is a small set of model parts that is enough to reproduce a behaviour. To find one, we score every part, keep the top share of parts, and replace all other parts with their mean output. A good score keeps a set that reproduces the full model's behaviour.

Attribution patching (AtP) is a fast score. It uses the gradient of the task metric to estimate the effect of each part, instead of a real ablation per part. LayerNorm divides each residual vector by its standard deviation (sigma). The gradient through this division can hide the true effect of a part. AtP-LN is AtP with sigma treated as a constant in the backward pass (all LayerNorms, including the final one). Attention patterns stay live, so the gradient still flows through queries and keys.

AtP-LN is not a new method. It is the LayerNorm part of RelP (arXiv 2508.21258) and of GIM (arXiv 2505.17630). Neither paper reports this part alone for circuit discovery. So the open question is whether this one part alone beats AtP.

The earlier result came from [Exp-global-walk-ioi](Exp-global-walk-ioi). There, the same frozen-LayerNorm score (called GW-LN) kept a 5% set with faithfulness 0.984, against 0.870 for AtP. That run scored on the same prompts that chose the set, used one data seed, and did not count overshoot (faithfulness above 1) as error.

Terms used on this page:

- Node: one part at one token position. Each position has the embedding, 144 attention heads (12 layers of 12 heads) and 36,864 MLP neurons (12 layers of 3,072).
- Node budget: the share of nodes we keep, here 1, 2, 5 or 10%. All other nodes take their mean output.
- Mean output: the per-position mean of a node's output on the counterfactual prompts of the fit split (defined below).
- Faithfulness F: the mean task metric with only the kept nodes live, divided by the mean task metric of the full model. F = 1 is perfect. On the name task, F is computed per prompt group.
- Error: |1 - F|. A set that overshoots (F above 1) has error, the same as a set that falls short. On the name task, the error is the mean of |1 - F| over the 16 groups.
- Fit split and test split: each seed draws new prompts. We choose the kept set on the fit split and measure F on the test split.

The three tasks. The example prompts below are built by hand from the run's templates with sample words. They are illustrations, not prompts drawn from the run's data.

- IOI (indirect object identification): the model must complete "Then, Mary and John went to the store. John gave a ring to" with " Mary". The metric is the logit difference (LD): logit of the correct name minus logit of the repeated name. The counterfactual prompts (ABC) use a third name in the second clause, so the model has no correct answer. The prompts come from 8 templates, each in two name orders, so 16 groups.
- Greater-than: the model must complete "The war lasted from the year 1732 to the year 17" with a year above 32. The metric is the probability difference (PD): total probability of two-digit tokens above the start year minus total probability of tokens at or below it. The counterfactual sets the start year to 01.
- Subject-verb agreement (SVA): the model must complete "The dog near the cats" with " is", not " are". The metric is LD between the correct and the wrong verb. The two nouns always differ in number. The counterfactual swaps the first noun to its other number form.

## Question and prediction

Hypothesis: at a 5% node budget, AtP-LN keeps a set with smaller error on held-out prompts than AtP, on all three tasks.

Pass criterion (single, pre-registered): the paired difference D = error(AtP) minus error(AtP-LN) has a 95% bootstrap CI lower bound above 0 on IOI, greater-than and SVA. Positive D favours AtP-LN. A positive lower bound on every task means the gain holds beyond one task and beyond noise.

Secondary results had no threshold: error at all budgets, scores at the head level, comparisons with other methods, and recovery of known IOI heads.

## Method

1. We put a gate g on every node. The node output becomes m + g (out - m), where m is the mean output. At g = 1 the node is normal. At g = 0 it is mean-ablated.
2. Each method scores a node by the gradient of the task metric with respect to its gate at g = 1, averaged over the fit prompts.
3. For each budget, we keep the nodes with the largest absolute scores. We run the test prompts with all other nodes mean-ablated and compute F and the error.
4. We compare the methods with a paired bootstrap. Both methods use the same resampled test prompts, so prompt difficulty cancels out of D.

The methods:

- AtP: the full gradient.
- AtP-LN: the gradient with sigma treated as a constant in every LayerNorm.
- EAP-IG (edge attribution patching with integrated gradients, here in a node gate form): the mean gradient at 8 gate values between the ablated and normal state. EAP-IG-LN adds the frozen sigma. These two test if a slower, smoother gradient does better than either AtP form.
- RelP: frozen sigma plus a fixed GELU factor (the GELU output divided by its input, treated as a constant). This is the published method that contains AtP-LN, so it shows if the extra GELU rule matters.
- Random: random nodes, with the same count per layer, part type and position as the AtP-LN set, 10 draws. It shows the error of a set chosen with no information.

A second test works at the head level. Each of the 144 heads gets one gate shared over all positions. Neurons and embeddings stay live. The score is the sum of the per-position gate gradients, and we keep the top 7, 14 or 29 heads (5, 10 and 20% of 144, derived and rounded).

A third test checks if each method finds the IOI heads that Wang et al. (2022) named by hand. These are 26 heads in 7 classes (layer.head):

- Name mover: 9.6, 9.9, 10.0.
- Backup name mover: 10.10, 10.6, 10.2, 10.1, 11.2, 9.7, 9.0, 11.9.
- Negative name mover: 10.7, 11.10.
- S-inhibition: 7.3, 7.9, 8.6, 8.10.
- Induction: 5.5, 5.8, 5.9, 6.9.
- Duplicate token: 0.1, 0.10, 3.0.
- Previous token: 2.2, 4.11.

Each class acts at one role position. The first four classes act at the final token. Induction and duplicate token heads act at the second mention of the repeated name (S2). Previous token heads act at the token after the first mention of that name (S1+1). We rank each head at these three positions, take the top 26 heads, and count a hit when a Wang head appears at its own role position. A hypergeometric test against random choice of 26 of 144 heads gives the p value.

Exact settings:

- Model: GPT-2 small, plain PyTorch port of the round-2 code (matches Hugging Face outputs to 1.7e-4).
- Data seeds 1, 2, 3 (the earlier run used seed 0).
- IOI: per group 20 fit prompts, 20 test prompts, 40 ABC prompts for the mean. Sets are chosen per group.
- Greater-than and SVA: 200 fit and 200 test prompts per seed. SVA uses half singular subjects.
- Test prompts in total: IOI 960 (16 groups x 20 x 3 seeds), greater-than 600, SVA 600.
- Bootstrap: 10,000 resamples over test prompts, stratified by seed and group, seed 0.
- Random baseline: 10 draws, node level only.

## Results

### The pre-registered test fails: AtP-LN wins on one task of three

At 5%, AtP-LN beats AtP on greater-than, ties on IOI and loses on SVA.

| Task | Error AtP | Error AtP-LN | D = AtP minus AtP-LN [95% bootstrap CI] | Pass |
|---|---|---|---|---|
| IOI | 0.123 | 0.128 | -0.005 [-0.032, 0.019] | no |
| Greater-than | 0.066 | 0.018 | +0.047 [+0.039, +0.054] | yes |
| SVA | 0.037 | 0.457 | -0.420 [-0.464, -0.354] | no |

Errors are means over the three seeds. Only greater-than has a CI wholly above 0, so the hypothesis fails.

On IOI, the earlier gap does not come back. Here AtP is already close to 1, with F 1.000, 0.991 and 0.971 for seeds 1, 2 and 3. AtP-LN overshoots, with F 1.123, 1.066 and 1.043. The earlier run did not count this overshoot as error.

On SVA, AtP-LN collapses on seed 2 (F = -0.156). On seeds 1 and 3 it gives error 0.054 and 0.160, still worse than AtP (0.009 and 0.090).

### AtP-LN has lower error at 2%, and the gap closes by 5 to 10%

![Error against node budget for AtP and AtP-LN on three tasks](images/frozen_ln_confirm_err_by_budget.png)

*AtP-LN (orange) is below AtP (blue) at the 2% budget on all three tasks. At 1% on greater-than, AtP-LN is above AtP. The lines meet by 10%, and on SVA they cross at 5%. Small dots show single seeds: on SVA they spread widely at 2% and 5%.*

| Task | Method | Error at 1% | 2% | 5% | 10% |
|---|---|---|---|---|---|
| IOI | AtP | 0.710 | 0.334 | 0.123 | 0.064 |
| IOI | AtP-LN | 0.560 | 0.242 | 0.128 | 0.074 |
| IOI | EAP-IG | 0.464 | 0.257 | 0.186 | 0.106 |
| IOI | EAP-IG-LN | 0.337 | 0.204 | 0.235 | 0.126 |
| IOI | RelP | 0.481 | 0.214 | 0.169 | 0.097 |
| IOI | Random | 1.161 | 1.199 | 1.221 | 0.819 |
| Greater-than | AtP | 0.279 | 0.176 | 0.066 | 0.020 |
| Greater-than | AtP-LN | 0.337 | 0.052 | 0.018 | 0.021 |
| Greater-than | EAP-IG | 0.191 | 0.104 | 0.034 | 0.011 |
| Greater-than | EAP-IG-LN | 0.171 | 0.070 | 0.017 | 0.009 |
| Greater-than | RelP | 0.196 | 0.097 | 0.023 | 0.023 |
| Greater-than | Random | 1.499 | 1.440 | 1.293 | 0.962 |
| SVA | AtP | 0.360 | 0.592 | 0.037 | 0.031 |
| SVA | AtP-LN | 0.308 | 0.439 | 0.457 | 0.057 |
| SVA | EAP-IG | 0.343 | 0.270 | 0.205 | 0.112 |
| SVA | EAP-IG-LN | 0.294 | 0.291 | 0.172 | 0.124 |
| SVA | RelP | 0.431 | 0.271 | 0.154 | 0.127 |
| SVA | Random | 1.087 | 1.107 | 1.223 | 1.081 |

Each cell is the error |1 - F| on test prompts, mean over 3 seeds. Every scored method is far below Random (error 0.819 to 1.499), so all scores carry real information.

Paired D (AtP minus AtP-LN) at the other budgets:

| Task | 1% | 2% | 10% |
|---|---|---|---|
| IOI | +0.150 [0.128, 0.168] | +0.091 [0.063, 0.115] | -0.010 [-0.027, 0.006] |
| Greater-than | -0.058 [-0.072, -0.045] | +0.123 [0.111, 0.137] | -0.001 [-0.006, 0.003] |
| SVA | +0.052 [0.018, 0.084] | +0.153 [0.047, 0.242] | -0.026 [-0.065, 0.020] |

At 2% the CI is above 0 on all three tasks. At 10% every CI includes 0. This small-budget pattern was not pre-registered, so it is exploratory. A likely reason, not tested here: at small budgets AtP underestimates nodes whose effect passes through the LayerNorm rescale.

SVA is unstable at every budget for both methods. Per-seed error at 2% is 0.22, 0.23 and 1.33 for AtP, and 0.99, 0.01 and 0.32 for AtP-LN. An SVA prompt has only 6 positions, so a small budget keeps few nodes per position, and one swapped node can flip the sign of the metric.

### AtP-LN against the other methods at 5%

Here D = error(other method) minus error(AtP-LN), so positive D favours AtP-LN.

| Task | RelP | EAP-IG | EAP-IG-LN |
|---|---|---|---|
| IOI | +0.041 [0.014, 0.061] | +0.058 [0.027, 0.082] | +0.107 [0.075, 0.127] |
| Greater-than | +0.004 [-0.002, 0.012] | +0.015 [0.008, 0.022] | -0.001 [-0.009, 0.005] |
| SVA | -0.303 [-0.365, -0.243] | -0.252 [-0.309, -0.194] | -0.286 [-0.341, -0.230] |

On SVA all three CIs are below 0 (bounds from `summary.json`). AtP-LN beats RelP, EAP-IG and EAP-IG-LN on IOI and loses to all three on SVA. On greater-than only the EAP-IG gap has a CI above 0. EAP-IG and RelP overshoot on IOI and SVA, with F 1.11 to 1.26 at 5%.

### At the head level, AtP-LN is worse than AtP

Error with only the top k heads live, all other heads mean-ablated at all positions:

| Task | Method | k = 7 | k = 14 | k = 29 |
|---|---|---|---|---|
| IOI | AtP | 0.724 | 0.746 | 0.359 |
| IOI | AtP-LN | 0.723 | 0.661 | 0.391 |
| IOI | EAP-IG | 0.903 | 0.706 | 0.223 |
| IOI | EAP-IG-LN | 0.801 | 0.581 | 0.212 |
| IOI | RelP | 0.717 | 0.406 | 0.151 |
| Greater-than | AtP | 0.128 | 0.048 | 0.034 |
| Greater-than | AtP-LN | 0.079 | 0.066 | 0.083 |
| Greater-than | EAP-IG | 0.133 | 0.050 | 0.018 |
| Greater-than | EAP-IG-LN | 0.133 | 0.050 | 0.055 |
| Greater-than | RelP | 0.191 | 0.111 | 0.059 |
| SVA | AtP | 0.615 | 0.311 | 0.077 |
| SVA | AtP-LN | 0.597 | 0.564 | 0.175 |
| SVA | EAP-IG | 0.133 | 0.033 | 0.065 |
| SVA | EAP-IG-LN | 0.133 | 0.033 | 0.033 |
| SVA | RelP | 0.574 | 0.485 | 0.066 |

At k = 29, AtP-LN is worse than AtP on all three tasks: D is -0.032 (IOI), -0.049 (greater-than) and -0.099 (SVA), with all CIs below 0. RelP has the lowest IOI error at k = 14 and 29.

### All methods find the known IOI heads equally well

| Method | Wang heads found of 26, seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| AtP | 18 | 19 | 19 |
| AtP-LN | 21 | 19 | 18 |
| EAP-IG | 17 | 18 | 17 |
| EAP-IG-LN | 17 | 17 | 16 |
| RelP | 19 | 20 | 18 |

Every count has p < 2e-8 (hypergeometric), so every method finds the known heads far above chance. The spread across seeds is up to 3 heads, so no method is clearly ahead.

## Worked example

SVA, seed 2, 5% budget. This case drives the SVA failure.

1. The full model gives a mean logit difference of 1.85 logits for the correct verb on the 200 test prompts.
2. We keep the top 5% of nodes by AtP score and mean-ablate the rest. F is 1.013, so the error is 0.013 (derived).
3. We keep the top 5% by AtP-LN score instead. F is -0.156, so the error is 1.156 (derived). The kept set now prefers the wrong verb: the mean logit difference is about -0.29 logits (derived, -0.156 x 1.85).
4. On seeds 1 and 3, AtP-LN gives F 1.054 and 1.160. One seed with a flipped sign is enough to raise the mean error over seeds to 0.457. Seeds 1 and 3 alone give a mean AtP-LN error of 0.107 against 0.050 for AtP (both derived), so AtP-LN is still worse there, but by far less.

The same seed shows the instability at 2% in the other direction: AtP-LN gives F 0.992 (error 0.01), and AtP gives F -0.327 (error 1.33). On 6-position prompts, small changes in the score order change which few nodes survive at each position.

## What this means

Freezing the LayerNorm scale is not a general improvement to attribution patching. It lowers error at 1 to 2% budgets on IOI and SVA (SVA is noisy), and at 2% to 5% on greater-than, where it is worse at 1%. It does not help at 10%, and at 5% it hurts on SVA. The earlier IOI gain (0.984 against 0.870) came from scoring on the fit prompts with one seed and from not counting overshoot. With held-out prompts and overshoot counted, AtP and AtP-LN tie on IOI.

For the project, AtP-LN is dropped as a method claim (ledger entry C32, status refuted). The 2% effect stays exploratory. The ranking of methods flips across budgets, so any claim at one budget is fragile in either direction. [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds) is a related run in the same round. It tests the frozen-LayerNorm score (GW-LN) against AtP on 3 IOI seeds.

## Limits

- The integrated-gradients baseline uses node gates, not edges. No edge-level scores were run, although a review asked for them.
- Each task has one counterfactual design.
- An IOI group has only 20 test prompts, so the per-group ratio F is noisy. The percentile CI of an error can sit above its point value, because resampling a ratio of means adds noise that the absolute value turns into upward bias. The paired D CIs are less affected.
- SVA uses one short template. A longer agreement template could change the result.
- The 5% budget came from the earlier run. The results show that the method ranking depends on the budget.
- The small-budget gain is a post hoc reading, not a pre-registered test.

## Run details

- Date: 2026-11-16 (round 3 of the circuit-tracing program).
- Hardware: Mac, GPU shared with other agents. The sources do not record the chip or memory. No Colab session.
- Wall time: about 55 min for the full run.
- Ledger id: C32 in `docs/thesis/ledger.md`.
- Deviation: the first launch crashed while loading one saved SVA seed 1 unit. The resume rule changed to skip existing files. No result was read before the change.
- Code: `playground/frozen_ln_confirm/` (`fl.py`, `data.py`, `run.py`, `analyze.py`, `make_nb.py`). Figure script: `playground/frozen_ln_confirm/plot_wiki.py`.
- Outputs: `playground/frozen_ln_confirm/out/*.pt` (per-prompt test metrics), `playground/frozen_ln_confirm/figdata/summary.json`, `playground/frozen_ln_confirm/run.log`.
- Notebook: `experiments/frozen_ln_confirm/frozen_ln_confirm.ipynb`.
- Run doc: `docs/thesis/runs/frozen_ln_confirm.md`.
