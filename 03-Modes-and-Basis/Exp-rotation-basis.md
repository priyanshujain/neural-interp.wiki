# Exp: rotation_basis

## Summary

What: we test which writer cuts change when we rotate the GPT-2 residual basis.
Verdict: all three pre-registered parts pass. Per-dimension cuts depend on the basis. Per-writer cuts do not.
Lesson: split a reader's input by writer, not by residual dimension.

Status: supported (as a methods check) | Ledger: C22 | Round: 1 | Date: 2026-11-15 (pre-registration), 2026-11-16 (results)

## What we set out to do

Our method splits a neuron's input into parts and cuts away the small parts. We can split by residual dimension or by writer. The residual stream has no basis that the architecture privileges. So a cut that depends on the basis is suspect. This run asks which cuts survive an exact symmetry of the network.

## Hypothesis

Pre-registered (2026-11-15, before any run):

- P1: per-dimension cuts are basis-dependent. The mean Jaccard between the identity-basis kept set and a rotated kept set is below 0.5 for both per-dimension cuts. Also, the range of per-rotation mean KL (mean ablation, 90% cut) is larger than 2x the bootstrap 95% CI half-width of the identity-basis mean KL.
- P2: per-writer cuts are basis-free. For all hits and all 10 rotations, the kept writer sets are identical (Jaccard 1.0) and the patched pre-activation differs by less than 1e-4.
- P3: a rotation of the MLP hidden basis is not a symmetry. The best-matching new neuron recalls fewer than 50% of a neuron's top 1% tokens (median over neurons).

Post hoc: the finding that the identity basis gives the lowest per-dimension KL was not planned. See [Exp-privileged-basis](Exp-privileged-basis).

## Experiment design

- Model: GPT-2 small (HF `gpt2`, plain torch).
- Readers: the 7 C11 layer-1 MLP neurons (2882, 824, 79, 2730, 1823, 278, 675).
- Data: 200,000 wikitext-103 train tokens, 3,125 windows of 64, position 0 excluded.
- Hits: top 200 post-GELU activations per neuron. n = 1,400 hits.
- Rotations: Haar orthogonal maps that fix the all-ones direction, seeds 1 to 10.
- Cuts: per-dimension 90%, per-dimension elbow, per-writer 90%, per-writer elbow. Writers: 3,100 (embedding, 12+12 heads, 3,072 L0 neurons, 3 biases).
- Ablation: mean (default) and zero (secondary).
- Metric: KL(clean || patched) of the next-token distribution at the hit position, and top-1 agreement.
- Control: a random mask with matched counts, in the identity basis.
- Bootstrap: 2,000 resamples of hits, seed 0, 95% percentile CI.
- P3: 49,203 layer-1 tokens, 57 neurons (7 C11 and 50 random, seed 0).

## Implementation

- LN gamma and beta are folded into the readers. A rotation R then acts as `out R^T` on writers and `R W` on readers. R fixes the all-ones vector, so LN centering and sigma do not change.
- Per-dimension vector: `h = (W_in[r]*gamma) * center(x)/sigma`. Per-writer vector: `c_w = (W_in[r]*gamma)·center(out_w)/sigma`.
- The 90% cut keeps the entries that carry 90% of the positive mass and 90% of the negative mass. The elbow cut keeps entries up to the kneedle point of sorted |h|.
- The cut gives a new pre-activation. We patch it into the full model at the hit position and measure KL.
- P3 rotates the layer-1 MLP pre-activation basis with Haar Q (3072), applies GELU in the new basis, and compares top tokens. Partial rotations use `expm(theta*A)` with A random skew, seed 0.
- Notebook: experiments/rotation_basis/rotation_basis.ipynb. Scratch code: playground/rotation_basis/ (build.py, cells.py, script.py, rotation_check.py).
- Compute: Mac. Cut selection runs in float64 on CPU. Pool passes run in float32 on MPS. No Colab.

## Results

Symmetry check:

| check | max abs logit difference |
|---|---|
| folded model vs HF, float64 | 5.0e-12 |
| rotated vs HF, float64, worst of 10 | 1.9e-11 (pass) |
| rotated vs unrotated folded, float32 | 3.7e-3 (fails the 1e-4 bar, see deviations) |
| writer sum vs reader pre-activation | 7.5e-15 |

P1 (pass):

| cut | mean Jaccard vs identity (min) | median kept size, identity / rotated |
|---|---|---|
| dim 90% | 0.349 (0.286) | 394 / 398 to 404 |
| dim elbow | 0.064 (0.000) | 88 / 96 to 110 |

Mean-ablation KL per basis (identity first, then seeds 1 to 10):

- dim 90%: 0.0008, 0.0028, 0.0022, 0.0030, 0.0033, 0.0031, 0.0025, 0.0029, 0.0025, 0.0026, 0.0021. Range 0.0026. Identity CI [0.0007, 0.0008]. Pass.
- dim elbow: 0.063, 0.108, 0.157, 0.197, 0.129, 0.221, 0.153, 0.186, 0.133, 0.176, 0.135. Range 0.158. Identity CI [0.042, 0.090]. Pass.
- Neuron 2730 has the largest dim-elbow KL range over bases: 0.33 to 1.39.

P2 (pass): kept writer sets have Jaccard 1.0 for all 1,400 hits and all 10 rotations. This holds for the 90% cut (median 1,353 of 3,100 writers) and the elbow (median 75). The largest patched pre-activation difference is 1.4e-13.

Random-mask control (identity basis, matched counts, seed 0):

| cut | ablation | cut KL [CI] | random KL [CI] | top-1 cut / random |
|---|---|---|---|---|
| dim 90% | mean | 0.0008 [0.0007, 0.0008] | 0.115 [0.088, 0.145] | 0.980 / 0.886 |
| dim elbow | mean | 0.063 [0.042, 0.090] | 0.280 [0.228, 0.336] | 0.911 / 0.809 |
| writer 90% | mean | 0.0001 [0.0001, 0.0001] | 0.161 [0.121, 0.206] | 0.992 / 0.876 |
| writer elbow | mean | 0.0041 [0.0033, 0.0051] | 0.281 [0.229, 0.336] | 0.969 / 0.811 |
| dim 90% | zero | 0.0005 [0.0004, 0.0006] | 0.043 [0.031, 0.057] | 0.982 / 0.919 |
| dim elbow | zero | 0.032 [0.018, 0.051] | 0.253 [0.205, 0.305] | 0.930 / 0.818 |
| writer 90% | zero | 0.0005 [0.0004, 0.0006] | 0.134 [0.098, 0.174] | 0.982 / 0.894 |
| writer elbow | zero | 0.0070 [0.0057, 0.0088] | 0.269 [0.219, 0.323] | 0.964 / 0.812 |

The writer elbow keeps 75 writers. Its KL is 15 times lower than the dim elbow (about 90 to 110 dimensions).

With zero ablation, dim 90% gives 0.0005 in all 11 bases. The kept sum is close to 0.9 times the pre-activation in every basis. The sets differ, but the scalar does not.

P3 (pass): median best-match recall of a neuron's top tokens by one new neuron.

| rotation | top 1%: all / C11 / random | top 0.1%: all / C11 / random |
|---|---|---|
| full Haar | 0.154 / 0.303 / 0.146 | 0.143 / 0.122 / 0.153 |
| theta 0.1 | 0.892 / 0.963 / 0.871 | 0.878 / 0.939 / 0.857 |
| theta 0.3 | 0.650 / 0.888 / 0.630 | 0.612 / 0.816 / 0.571 |
| theta 1.0 | 0.244 / 0.500 / 0.211 | 0.204 / 0.306 / 0.204 |
| theta 3.0 | 0.159 / 0.368 / 0.154 | 0.143 / 0.143 / 0.143 |
| random-token baseline | 0.028 | 0.041 |

With `Q W_out` compensation, the layer-1 MLP output still changes by 18.5 times its own norm. Firing statistics change too. Original excess kurtosis median 1.67 (p90 6.80), rotated 0.21 (p90 0.54). Fraction positive: 0.266 original, 0.545 rotated.

Unplanned: the identity basis gives the lowest mean-ablation KL in both per-dimension cuts. Dim 90%: 0.0008 against at least 0.0021. Dim elbow: 0.063 against at least 0.108.

## Deviations and bugs

- attn-only-2l was not run. `transformer_lens` was not installed and the model was not in the HF cache. Nothing was installed.
- The float32 equivalence check gives 3.7e-3, above the 1e-4 bar. Logits are near 100 in size, so float32 rounding alone gives this. The float64 check passes. All selections use float64.
- Writer-cut KL was computed in the identity basis only, to save time. Patched scalars agree across rotations to 1.4e-13.
- A first scratch run used a full-window forward and was killed. The final notebook truncates at the hit position. Self-patch check: 1.8e-4 max log-prob difference (MPS float32).
- The patched forward runs on the unrotated model with the scalar from the rotated model. The float64 check shows they are the same function.
- One reader layer and 7 neurons only. P3 uses one seed.

## What we learned

- A per-writer cut is invariant under every residual rotation that keeps the network function. A per-dimension cut is not. So our method must split by writer.
- "Firing" is well defined for an MLP hidden unit, because GELU privileges that basis. A residual dimension does not "fire". Define residual events through a reader direction.
- The trained residual basis is better than random for per-dimension cuts. This is a property of the weights, not of the architecture. A basis-free method must not rely on it.
- Review round 1 noted that P3 is expected by construction and that the unplanned finding matches known prior work on a privileged residual basis.

## Follow-ups

- The unplanned finding led to [Exp-privileged-basis](Exp-privileged-basis), which tests whether outlier dimensions explain the advantage.
- Review round 6 lists C22 as a methods note for the paper.
