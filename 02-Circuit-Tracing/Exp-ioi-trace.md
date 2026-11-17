# Exp: ioi_trace

## Summary

- What: a recursive local stream-writer walk from the IOI logit difference in GPT-2 small.
- Verdict: refuted. The walk keeps 84% of writer nodes and all 144 heads, no better than random masks.
- Lesson: a per-reader cut on a dense split fills the model. Importance must be global.

Status: refuted | Ledger: C21 | Round: 1 | Date: 2026-11-15 to 2026-11-16

## What we set out to do

The induction trace worked by rank on a toy model. We wanted to test the same walk on a real model and a published circuit: IOI in GPT-2 small (Wang et al. 2022).

## Hypothesis

Pre-registered: a walk back from the IOI logit difference keeps 90% of each sign of every reader's writer split. The kept writers recover the logit difference under mean ablation of the rest. The kept heads overlap the published IOI circuit.

- P1 faithfulness: F at least 0.8, above the random p95 in at least 12 of 16 groups, size at most 20%.
- P2 overlap: recall of the 26 Wang heads at least 0.6, hypergeometric p below 0.01.

The AtP fixed-budget sweep and AtP head-level baseline were post hoc and exploratory.

## Experiment design

- Model: GPT-2 small, plain-torch port.
- Data: 8 Wang-style templates in ABBA and BABA order (16 groups), 15 clean prompts per group (240), seed 0. 40 ABC prompts per group (640) give the per-position mean.
- Writers per position: embedding, 144 heads, 36,864 MLP neurons, centered on the ABC mean.
- Metric: F = LD with only kept writers live, divided by clean LD. Size = kept nodes over all nodes. Recall and precision against 26 Wang heads (kept in at least half the groups).
- Control: random masks with the same count per (layer, writer type, position), 20 seeds per group.
- Sweep: share 0.8, 0.9 (primary), 0.95.
- Baseline: attribution patching (AtP), top nodes by |score| at the walk's count.
- Bootstrap: 10,000 resamples over 16 groups, seed 0.

## Implementation

LayerNorm scale is frozen. A reader is the logit difference, a q, k or v slot of a head at one position, or a neuron pre-activation. The read direction g is the gradient of LD with LN scale detached. The edge from writer w is `mean over prompts of center(out_w) . g`. For a neuron this equals `dLD/dpre * (W_in[r]*gamma).center(out_w)/sigma`. A kept head (l, h, p) adds q at p, and k and v at every source s up to p. Each reader keeps its largest edges up to the share of positive mass and the share of negative mass. The walk runs per group.

AtP node score: `mean over prompts of (clean - mean) . dLD/dnode`, full gradient.

Code: experiments/ioi_trace/ioi_trace.ipynb, playground/ioi_trace/walk.py, run_walks.py, masks in playground/ioi_trace/out/.

Compute: Mac. The 48 walks took about 3 hours in the scratch script.

## Results

Checks: the writer split matches the residual within 4.8e-7. Clean LD 3.19 [2.81, 3.54]. Mean ablation of all writers leaves 0.046 [-0.019, 0.113].

| Share | Size | Heads kept per group | F walk | F random | Groups above random p95 | Top-1 | F AtP, same count |
|---|---|---|---|---|---|---|---|
| 0.8 | 0.822 [0.815, 0.828] | 144 of 144 | 0.970 [0.965, 0.976] | 0.977 [0.956, 0.995] | 0 of 16 | 0.975 | 1.000 |
| 0.9 | 0.838 [0.832, 0.844] | 144 of 144 | 0.988 [0.986, 0.990] | 0.988 [0.980, 0.996] | 0 of 16 | 0.983 | 1.000 |
| 0.95 | 0.844 [0.838, 0.850] | 144 of 144 | 0.997 [0.995, 0.998] | 0.992 [0.985, 0.998] | 0 of 16 | 0.996 | 1.000 |

- P1: fail. Size 0.838 is far above 0.20, and F beats random in 0 of 16 groups.
- P2: fail. Recall 1.0 only because all 144 heads are kept. Precision 0.181 (base rate), p 1.0.

AtP head baseline (exploratory):

| AtP top heads | Recall | Precision | Hypergeometric p |
|---|---|---|---|
| 10 | 0.385 | 1.000 | 6.9e-9 |
| 26 | 0.731 | 0.731 | 1.2e-12 |
| 50 | 0.885 | 0.460 | 5.1e-10 |

AtP node budgets (exploratory, 5 random seeds):

| Budget | F AtP | F random |
|---|---|---|
| 0.1% | -0.002 [-0.109, 0.104] | -0.025 [-0.089, 0.039] |
| 1% | 0.315 [0.151, 0.478] | -0.138 [-0.267, -0.033] |
| 5% | 0.870 [0.812, 0.921] | -0.258 [-0.569, -0.023] |
| 20% | 0.975 [0.962, 0.989] | 0.758 [0.632, 0.878] |

No figure exists for this run.

## Deviations and bugs

- `transformer_lens` is not installed. The plain-torch port matches HF logits within 1.7e-4.
- Each prompt starts with `<|endoftext|>`. The pre-registration did not say this.
- The random control matches counts per (layer, writer type, position), finer than per layer.
- The walks ran in a scratch script. The notebook reruns group 0 at share 0.9 only, and its mask equals the saved mask.
- I saw F, size and head counts for 3 groups before the full evaluation. No metric or threshold changed.
- Post hoc: AtP at fixed budgets and AtP top 10, 26, 50 heads.

## What we learned

The walk saturates. One walk visits 466,000 to 664,000 readers. Each reader keeps 90% of each sign of a dense split, so the union fills the model. Share 0.5 on group 0 still kept 70% of nodes and all heads. A per-reader cut is local and has no term for how much a reader matters to LD. AtP keeps 5% of nodes for F 0.870 and finds 19 of 26 Wang heads at 26 heads.

## Follow-ups

- [Exp-global-walk-ioi](Exp-global-walk-ioi): a global walk weighted by each reader's share of LD.
- [Exp-induction-trace](Exp-induction-trace): the same local walk on a toy model.
