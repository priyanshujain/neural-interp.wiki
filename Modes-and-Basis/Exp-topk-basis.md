# Does keeping only the top k neurons work because of the neuron basis?

Some sparsity methods keep only the k most active MLP neurons per token and replace the rest with their mean. We asked if this works better in GPT-2 small's trained neuron basis than in a randomly rotated basis. We kept the top 2%, 5% or 8% of units in all 12 MLP layers at once, in both bases. At 8%, the trained basis gives a mean KL of 2.00 nats against 3.28 nats in the rotated basis, a ratio of 0.61. The rule, fixed before the run, needed a ratio of at most 0.5, so the test fails. The trained basis helps at every k. Both bases still damage the model a lot, so the result describes a broken model.

## Background

Goodfire-style top-k sparsity (the method of the interpretability company Goodfire) keeps a small number of active units per token and drops the rest. Earlier basis tests gave the trained basis only a small edge ([Exp-rotation-basis](Exp-rotation-basis), [Exp-privileged-basis](Exp-privileged-basis), [Exp-rotation-tail](Exp-rotation-tail)). This run asks the same question for top-k sparsity.

Terms used on this page:

- A unit is one coordinate of the MLP activation after GELU. GPT-2 small has 3,072 units per layer. In the trained basis, a unit is one neuron.
- A rotated basis is the same activation space seen through a random rotation `R` (an orthogonal matrix drawn uniformly, called a Haar rotation). We set `a' = R a` and `W_out' = W_out R^T`, where `W_out` is the MLP output matrix. This change leaves the model output exactly the same. Only the choice of coordinates changes.
- MLP is the feed-forward block of a transformer layer. GELU is its activation function.
- Mean ablation replaces a unit's value with its mean over a set of fit tokens.
- Top k keeps the k units that are farthest from their mean (largest |a minus mean|) and mean-ablates all others.
- KL is the Kullback-Leibler divergence KL(clean || ablated) between the next-token distributions of the clean and ablated model, in nats, averaged over all tokens. 0 means no change.
- Loss is the next-token cross-entropy in nats.

The data is WikiText-103 text in 128-token windows. The run uses no prompts.

## Question and prediction

Hypothesis: the neuron basis is privileged for top-k sparsity, so it keeps the output with far less damage than a rotated basis.

Pass rule (fixed before the run, so called pre-registered): at k 8%, the trained basis has at most half the KL of the rotated basis. The rotated KL is the mean over three rotation seeds. A factor of 2 marks an effect large enough for the paper sentence "top-k sparsity works because of the neuron basis".

## Method

1. We build each rotation in float64 and check that the rotated model gives the same output as the original. An error above 1e-9 stops the run. This check removes the false explanation that the rotated model is a different model.
2. We compute each unit's mean from 800 fit windows. The rotated mean is `R` times the trained mean, so both bases ablate to the same point. Without this, the bases would differ in the ablation target, not only in the coordinates.
3. For each token and each of the 12 layers, we keep k units and mean-ablate the rest. All layers are ablated at once, so later layers see the ablated stream.
4. We run top k, random k and bottom k (the k units closest to their mean), in both bases. The random and bottom controls test whether the top-k choice matters at all.
5. We score KL and loss on 400 held-out windows (KL on 51,200 tokens, loss on 50,800).

Exact settings:

- Model: GPT-2 small, all 12 MLP layers.
- Data: WikiText-103, 128-token windows, 80/20 split by document with seed 0 (same split as [Exp-rotation-tail](Exp-rotation-tail)). 800 fit windows (102,400 tokens) for the means. 400 test windows for KL and loss.
- Token counts: KL uses all 128 positions per window, so 51,200 test tokens. Loss predicts the next token, so it uses 127 positions per window, 50,800 tokens. The 51,200 figure holds for KL only.
- k: 61, 154 and 246 units (2%, 5% and 8% of 3,072, rounded). 8% is near the 320 of 4,096 units that Goodfire uses.
- Rotations: one Haar rotation per layer, rotation seeds 1, 2 and 3.
- Pass rule uses the seed-mean rotated KL at k 246.

## Results

### The rotation is exact

The float64 check, run on 4 test windows, passes for all three seeds. The largest logit error against the Hugging Face model is 2.1e-12. The activation error is 1.6e-14 and the orthogonality error of `R` is 2.7e-15. So any KL difference comes from the choice of basis.

### The trained basis is better, but not by a factor of 2

At k 8%, the trained KL is 0.61 of the rotated KL, above the 0.5 limit. The test fails.

![KL against k for top, random and bottom k in both bases](images/topk_basis_kl.png)

The blue line (trained top k) stays below the orange line (rotated top k) at every k, and the seed band is narrow. Random k and bottom k in both bases stay close to the dashed full-ablation line.

| k (units per layer) | trained top KL (nats) | rotated top KL (nats, mean of 3 seeds) | ratio trained / rotated | trained random KL (nats) | rotated random KL (nats) | trained bottom KL (nats) | rotated bottom KL (nats) |
|---|---|---|---|---|---|---|---|
| 61 (2%) | 2.84 | 4.15 | 0.68 | 4.66 | 4.76 | 4.73 | 4.73 |
| 154 (5%) | 2.43 | 3.69 | 0.66 | 4.51 | 4.46 | 4.73 | 4.73 |
| 246 (8%) | 2.00 | 3.28 | 0.61 | 4.38 | 4.30 | 4.72 | 4.74 |

The ratio falls as k grows but stays above 0.5. At k 8%, the rotated KL spans 3.19 to 3.38 nats over the three seeds. Against the most favourable seed, the ratio is 0.625, so no single seed passes. The trained basis gives about 39% less KL at k 8% (derived: 1 minus 0.61).

### Both bases break the model

Clean loss is 4.08 nats. With all units mean-ablated, KL is 4.73 nats and loss is 8.73 nats. With the top 246 units, loss is 6.16 nats in the trained basis and 7.22 to 7.38 nats in the rotated bases. So the trained basis recovers only 58% of the KL gap to full ablation, and the rotated basis 31% (derived: (4.73 minus KL) / 4.73). (The recovered shares are derived from the table values.) Both bases are far from the clean model. The review attributes this to errors that compound over 12 layers.

### Top-k choice matters, the controls say nothing about the basis

Top k beats random k and bottom k in both bases. Random k and bottom k give KL 4.3 to 4.8 nats in both bases, close to full ablation. So the controls show that the top-k choice matters. They give no information about the basis.

### The edge holds on most single tokens

At k 8%, the trained KL is lower than the seed-mean rotated KL on 97.1% of the 51,200 test tokens (derived from the per-token files, comparing against the mean of the three rotated KL values per token). The median token KL is 1.52 nats in the trained basis and 2.67 nats in the rotated basis (derived). So 2.9% of tokens go the other way.

## Worked example

We drew one test token at random (generator seed 0, token index 43,551: window 340, position 31). The context ends "... as first minister Mathews continued to be involved with the military and was part of". The next token is " two".

At k 8%, the KL at this token is 0.74 nats in the trained basis. In the rotated bases it is 1.84, 1.83 and 1.82 nats (seeds 1, 2, 3). On KL, this token agrees in direction with the mean, but it is more favourable than average: 0.74 against 1.83 is a ratio of 0.40 (derived), against 0.61 for the mean. The loss on the true next token does not agree so clearly: 6.07 nats in the trained basis, and 6.00, 8.19 and 6.68 nats in the rotated bases. Rotation seed 1 gives a lower loss than the trained basis here. The mean result is about KL, and single-token loss varies by seed. The run did not save the clean loss per token, so we cannot compare it here.

## What this means

The paper cannot say that top-k sparsity needs the neuron basis. The trained basis gives a consistent edge over seeds, about 40% less KL, but below the pre-registered factor of 2. This matches the small trained-basis edge in [Exp-rotation-basis](Exp-rotation-basis) and [Exp-privileged-basis](Exp-privileged-basis), and the near-null tail result in [Exp-rotation-tail](Exp-rotation-tail).

We did not run the GPT-2 medium and Pythia follow-up. The reviewer preferred this per-layer test over more models. The planned next step is P3b: the same test one MLP layer at a time, with the same k, controls and threshold. If P3b gives a ratio of at most 0.5 in any layer, the test moves to GPT-2 medium and Pythia-410m on Colab.

## Limits

- The all-layers ablation breaks the model in both bases. So "the trained basis helps by about 40%" describes a broken model, not the regime in which Goodfire-style top-k works. A per-layer ablation could move the ratio in either direction. The all-layers choice was fixed before the run, so the verdict stands.
- One model (GPT-2 small) and one dataset (WikiText-103).
- The symmetry check runs in float64 on 4 windows. The ablation runs use float32.
- Three rotation seeds. The seed spread is small, but three seeds give no CI.
- The random and bottom controls are close to full ablation, so they do not test the basis.

## Run details

- Run date: 2026-11-18 (day one of the plan). A review of the session transcripts puts the definitions note at 09:43, `run.py` at 09:45 and the checks at 09:46 local time, so the definitions came before the run.
- Hardware: Mac, as planned in plan.md. The code uses MPS when present. Chip and memory: not recorded.
- Wall time: not recorded in the run doc or ledger. `log.txt` shows 676 s from script start to the last condition.
- Ledger id: C49 (plan item P3).
- Code: `playground/topk_basis/run.py`. Outputs: `summary.json`, `checks.json`, `means.npy`, `meanall.npz`, and one npz of per-token KL and loss per condition.
- Figure and worked example: `playground/topk_basis/plot_wiki.py`.
- Notebook: none.
- Run doc: `docs/thesis/runs/topk_basis.md`. Review: `docs/thesis/runs/review_day_one.md`.
