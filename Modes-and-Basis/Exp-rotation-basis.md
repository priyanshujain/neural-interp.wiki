# Should we split a neuron's input by residual dimension or by writer?

We explain a neuron by splitting its input into parts and dropping the small parts. This run asks which split survives an exact symmetry of GPT-2: a rotation of the residual stream that leaves the model output unchanged. A split by residual dimension changes under the rotation: the kept dimensions overlap with the original set by only 0.35 (90% cut) and 0.06 (elbow cut), measured as Jaccard overlap where 1.0 means identical sets. The damage of the cut also changes with the basis. A split by writer (the model component that wrote each part) gives the same kept set in all 10 rotations. So we split by writer. The run also shows, without a plan for it, that the trained basis gives the lowest damage of all 11 bases for per-dimension cuts with mean ablation. With zero ablation the elbow cut shows the reverse.

## Background

The residual stream is the running sum of vectors that each transformer block reads from and adds to. In GPT-2 small it has 768 dimensions. An MLP neuron in layer 1 (the second block, counting from 0) reads this stream through layer norm (LN) and one input weight row. Its pre-activation is one number: the input row dotted with the normalized stream.

Our method takes a neuron's pre-activation on one token and splits it into parts. It then keeps the parts that carry most of the value and drops the rest. Two splits are possible:

- Per dimension: one part per residual dimension. Part i is the input weight i times the normalized stream entry i (an elementwise product, a "Hadamard" product).
- Per writer: one part per component that wrote into the stream. There are 3,100 writers: the embedding, 24 attention head outputs (12 heads in each of layers 0 and 1), the 3,072 layer-0 MLP neurons and 3 bias terms. A neuron's activation is GELU of its pre-activation, a smooth function applied to each neuron separately.

The architecture does not prefer any residual basis. Rotate the stream by an orthogonal matrix R, rotate every writer output by R and every reader weight by R in reverse. The model then computes the same function. LN subtracts the mean over dimensions, so R must also fix the all-ones direction. A cut whose result depends on R depends on an arbitrary choice, so it is suspect. The page [Exp-hadamard-residual-cut](Exp-hadamard-residual-cut) uses some of the numbers below.

Terms used later:

- Hit: one token where a neuron has one of its 200 highest post-activation values (after GELU) in the dataset.
- KL: the Kullback-Leibler divergence from the clean next-token distribution to the patched one, at the hit position, in nats (natural log, from the notebook code). Lower means the cut keeps the model output.
- Top-1 agreement: the share of hits where the patched model predicts the same next token as the clean model.
- Mean ablation: a dropped part is replaced by its dataset mean. Zero ablation: a dropped part is set to 0.
- Jaccard: the size of the overlap of two sets divided by the size of their union. 1.0 means identical sets.
- Haar random rotation: an orthogonal matrix drawn uniformly at random.
- Excess kurtosis: a measure of heavy tails. It is 0 for a Gaussian.

## Question and prediction

Hypothesis: per-dimension cuts depend on the residual basis, and per-writer cuts do not. A rotation of the MLP hidden basis (the 3,072 neurons) is not a symmetry, because GELU acts on each neuron separately.

Pass criteria (fixed before the run):

- Per-dimension sets change (P1). In both per-dimension cuts, the mean Jaccard between the kept set in the trained basis and in a rotated basis is below 0.5. Also, the range of mean KL over the 11 bases (90% cut, mean ablation) is larger than twice the half-width of the trained-basis 95% confidence interval (CI). This tests that both the set and its effect change.
- Per-writer sets do not change (P2). For all hits and all 10 rotations, the kept writer sets are identical (Jaccard 1.0) and the patched pre-activation differs by less than 1e-4. This tests that the writer split is free of the basis.
- Hidden rotation moves the hits (P3). After a random rotation of the layer-1 MLP hidden basis, the best-matching new neuron recalls fewer than 50% of an old neuron's top 1% tokens (the 1% of tokens with its highest activations), median over neurons. This tests that the hidden basis, unlike the residual basis, carries meaning.

## Method

1. Fold the LN scale and shift into the reader weights. Then a rotation acts on writers and readers only.
2. Draw 10 random rotations (seeds 1 to 10) that fix the all-ones direction. Check that the rotated model gives the same logits as Hugging Face GPT-2.
3. Collect hits for 7 layer-1 neurons (2882, 824, 79, 2730, 1823, 278, 675). These neurons come from an earlier study (ledger C11), which kept neurons whose ablation measurably changes the model output.
4. On each hit and in each of the 11 bases (trained plus 10 rotations), apply four cuts:
   - 90% cut: keep the parts that carry 90% of the positive sum and 90% of the negative sum.
   - Elbow cut: sort parts by size and keep them up to the elbow point of the curve (the "kneedle" method).
   - Each cut runs per dimension and per writer. Each runs with mean ablation (the default) and zero ablation (secondary).
5. Build the new pre-activation from the kept parts plus the ablated dropped parts. Patch it into the full model at the hit position and measure KL and top-1 agreement.
6. Control: a random mask with the same number of kept parts, in the trained basis. It shows how much a cut beats chance at equal size.
7. For P3, rotate the 3,072-dimensional hidden basis of the layer-1 MLP, apply GELU in the new basis, and ask where each old neuron's top tokens land. Partial rotations (angle theta) show the change from no rotation to full rotation.

Exact settings:

- Model: GPT-2 small (Hugging Face `gpt2`, plain torch).
- Data: 200,000 wikitext-103 train tokens in 3,125 windows of 64, position 0 excluded. 1,400 hits (7 neurons times 200).
- Rotations: Haar random orthogonal maps that fix the all-ones direction, seeds 1 to 10.
- Bootstrap: 2,000 resamples of hits, seed 0, 95% percentile CI.
- Random-mask control: seed 0.
- Cut selection in float64 on CPU. Model passes in float32 on MPS (the Apple GPU backend).
- P3: 49,203 layer-1 tokens (50,000 planned, see Limits), 57 neurons (the 7 above and 50 random ones, seed 0). Full rotation: one Haar matrix, seed 0. Partial rotation: the matrix exponential of theta times a random skew matrix, seed 0.

## Results

### The rotation is an exact symmetry in float64

| check | max absolute difference |
|---|---|
| folded model against Hugging Face GPT-2, float64 | 5.0e-12 logits |
| rotated model against Hugging Face GPT-2, float64, worst of 10 | 1.9e-11 logits |
| rotated model against unrotated folded model, float32 | 3.7e-3 logits |
| sum of writer parts against neuron pre-activation, float64 | 7.5e-15 |

The float32 check fails the planned bar of 1e-4. The run doc attributes this to float32 rounding, because logits are near 100 in size. This explanation was not tested separately. The float64 check passes, and all cut selections use float64.

### Per-dimension cuts change with the basis (P1, pass)

![Mean KL per basis for the per-dimension cuts, and the hidden-rotation recall curve](images/rotation_basis_kl_by_basis.png)

Panels A and B: each bar is the mean KL (nats) of a per-dimension cut over 1,400 hits in one basis, and the trained basis (blue) is lowest in both. The orange line is the per-writer cut in the trained basis, which is far lower. Panel C (P3 section below): the median share of a neuron's top 1% tokens that a best-matching new neuron keeps falls from 0.89 at theta 0.1 to 0.16 at theta 3.0, near the 0.154 of a full rotation.

| cut | mean Jaccard against trained basis (minimum) | median kept dimensions, trained / rotated |
|---|---|---|
| per-dimension 90% | 0.349 (0.286) | 394 / 398 to 404 |
| per-dimension elbow | 0.064 (0.000) | 88 / 96 to 110 |

Both mean Jaccard values are below 0.5. A rotation keeps about the same number of dimensions, but mostly different ones.

| cut | mean KL, trained basis [95% bootstrap CI] | mean KL over the 10 rotations, range | range over all 11 bases |
|---|---|---|---|
| per-dimension 90% | 0.0008 [0.0007, 0.0008] | 0.0021 to 0.0033 | 0.0026 |
| per-dimension elbow | 0.063 [0.042, 0.090] | 0.108 to 0.221 | 0.158 |

The KL range over bases is far larger than the CI width: 0.0026 against 0.0002, and 0.158 against 0.048 (the run reports both widths from unrounded bounds). So the effect of the cut changes with the basis, not only the kept set.

With zero ablation the per-dimension 90% cut gives KL 0.0005 in all 11 bases. The cut keeps 90% of the positive and 90% of the negative sum, so the kept sum is close to 0.9 times the pre-activation in every basis. The sets differ, but the patched number does not. Mean ablation breaks this, because the mean of the dropped dimensions depends on the basis. The per-dimension elbow with zero ablation gives 0.005 to 0.032 over the 11 bases, and the trained basis has the highest value (0.032). The trained-basis advantage therefore holds for mean ablation only.

### Per-writer cuts do not change (P2, pass)

For all 1,400 hits and all 10 rotations, the kept writer sets are identical (Jaccard 1.0). The 90% cut keeps a median of 1,353 of 3,100 writers, and the elbow keeps a median of 75. The largest difference in patched pre-activation across bases is 1.4e-13. This result follows from the math: each writer part is a dot product, and a rotation does not change a dot product. The check confirms the code.

### Writer cuts beat matched random masks and per-dimension cuts

All values are in the trained basis, with the random mask at the same kept count.

| cut | ablation | cut KL [CI] | random-mask KL [CI] | top-1 agreement, cut / random |
|---|---|---|---|---|
| per-dimension 90% | mean | 0.0008 [0.0007, 0.0008] | 0.115 [0.088, 0.145] | 0.980 / 0.886 |
| per-dimension elbow | mean | 0.063 [0.042, 0.090] | 0.280 [0.228, 0.336] | 0.911 / 0.809 |
| per-writer 90% | mean | 0.0001 [0.0001, 0.0001] | 0.161 [0.121, 0.206] | 0.992 / 0.876 |
| per-writer elbow | mean | 0.0041 [0.0033, 0.0051] | 0.281 [0.229, 0.336] | 0.969 / 0.811 |
| per-dimension 90% | zero | 0.0005 [0.0004, 0.0006] | 0.043 [0.031, 0.057] | 0.982 / 0.919 |
| per-dimension elbow | zero | 0.032 [0.018, 0.051] | 0.253 [0.205, 0.305] | 0.930 / 0.818 |
| per-writer 90% | zero | 0.0005 [0.0004, 0.0006] | 0.134 [0.098, 0.174] | 0.982 / 0.894 |
| per-writer elbow | zero | 0.0070 [0.0057, 0.0088] | 0.269 [0.219, 0.323] | 0.964 / 0.812 |

Every cut has a much lower KL than its random mask. The per-writer elbow keeps 75 writers and has a KL 15 times lower (derived: 0.063 / 0.0041 = 15.4) than the per-dimension elbow, which keeps 88 to 110 dimensions (mean ablation). The cuts keep different numbers of parts, so this compares KL at similar size only roughly.

### A rotation of the hidden basis scatters the hits (P3, pass)

A hidden rotation is not a symmetry. GELU acts on each neuron, so GELU of a rotated vector differs from the rotated GELU. Even with the output weights rotated to match, the layer-1 MLP output changes by 18.5 times its own norm (on 2,000 tokens). The test only asks where the top tokens land.

| rotation | top 1%: all 57 / 7 study neurons / 50 random | top 0.1%: all / study / random |
|---|---|---|
| full random rotation | 0.154 / 0.303 / 0.146 | 0.143 / 0.122 / 0.153 |
| theta 0.1 | 0.892 / 0.963 / 0.871 | 0.878 / 0.939 / 0.857 |
| theta 0.3 | 0.650 / 0.888 / 0.630 | 0.612 / 0.816 / 0.571 |
| theta 1.0 | 0.244 / 0.500 / 0.211 | 0.204 / 0.306 / 0.204 |
| theta 3.0 | 0.159 / 0.368 / 0.154 | 0.143 / 0.143 / 0.143 |
| random tokens (chance) | 0.028 | 0.041 |

Each cell is the median, over neurons, of the share of a neuron's top tokens that land in the top tokens of its best-matching new neuron. Under a full rotation about 15% land there (panel C of the figure). This is above chance (2.8%), but no single new neuron takes the hits. The mean absolute diagonal of the partial rotation matrix is 0.995, 0.956, 0.577 and 0.092 for theta 0.1, 0.3, 1.0 and 3.0. A full Haar rotation gives about 0.014 (derived: sqrt(2 / (pi * 3072))), so theta 3.0 still keeps a little of the identity, but its recall (0.159) matches the full rotation (0.154). The 7 study neurons keep more (0.303 at top 1%) than the 50 random neurons (0.146), and this page does not explain why.

The firing statistics also change. Across neurons, trained pre-activations have a median excess kurtosis of 1.67 (90th percentile 6.80) and a median 0.266 of tokens above zero. Rotated pre-activations have 0.21 (90th percentile 0.54) and 0.545 (median over neurons). The trained hidden basis is sparse and heavy-tailed, and a random basis is close to Gaussian.

## Worked example

The per-neuron view shows where the per-dimension elbow KL comes from. The table lists the range of mean KL over the 11 bases for each of the 7 neurons (mean ablation).

| neuron | per-dimension 90% KL range | per-dimension elbow KL range |
|---|---|---|
| 2882 | 0.000 to 0.000 | 0.000 to 0.002 |
| 824 | 0.001 to 0.006 | 0.008 to 0.023 |
| 79 | 0.001 to 0.007 | 0.015 to 0.040 |
| 2730 | 0.000 to 0.005 | 0.330 to 1.388 |
| 1823 | 0.001 to 0.003 | 0.010 to 0.026 |
| 278 | 0.000 to 0.003 | 0.006 to 0.015 |
| 675 | 0.002 to 0.008 | 0.051 to 0.086 |

Neuron 2730 is the extreme case. Its elbow-cut KL is 0.33 in the best basis and 1.39 in the worst, so the basis alone changes the damage about four times (derived: 1.388 / 0.330 = 4.2). Neuron 2882 is the opposite case: its KL stays at or below 0.002 in every basis, so the basis changes nothing for it. The other five neurons have elbow KL between 0.006 and 0.086 in every basis. So the basis effect is present in every neuron except 2882. Neuron 2730 contributes at least 63% of the mean elbow KL in every basis (derived from the table: 0.33 / (0.33 + sum of the other six maxima 0.192)). The notebook prints only per-neuron summaries, so this page has no single-hit values.

## What this means

Split a neuron's input by writer, not by residual dimension. A per-writer cut gives the same answer under every rotation that keeps the model function. A per-dimension cut does not, so its kept set is partly an artefact of the basis.

"Firing" is well defined for an MLP neuron, because GELU fixes the hidden basis. A single residual dimension does not "fire". A residual event must be defined through a reader: the reader's weight row gives one number that is free of the basis.

With mean ablation, the trained residual basis gives the lowest per-dimension KL of all 11 bases: 0.0008 against at least 0.0021 for the 90% cut, and 0.063 against at least 0.108 for the elbow. With zero ablation the 90% cut shows no difference, and the elbow cut is worst in the trained basis (0.032 against 0.005 to 0.032). This was not part of the plan. It means the trained weights align with the standard basis to some degree, although the architecture does not require it. A method that is free of the basis must not depend on this. [Exp-privileged-basis](Exp-privileged-basis) tests where this advantage comes from.

## Limits

- One reader layer (layer 1) and 7 neurons only.
- The trained-basis advantage appears only with mean ablation, and 2730 drives much of the elbow numbers. A reviewer noted it matches prior work on privileged residual bases (Elhage et al. 2023; Dettmers et al. 2022). We did not verify those citations.
- A reviewer also called P3 expected by construction, because GELU acts per coordinate. One rotation seed makes it thin.
- P1 and P2 follow from linear algebra. A reviewer called them a methods check, not a result. The run confirms the code more than it tests an open question.
- The float32 symmetry check fails its bar (3.7e-3 against 1e-4). Only the float64 check passes.
- Per-writer KL was computed in the trained basis only, to save run time. The patched pre-activations agree across all rotations to 1.4e-13, so the KL would agree to float32 noise.
- The patched forward pass runs on the unrotated model, with the pre-activation from the rotated model. The float64 check shows the two models are the same function. Patching a neuron with its own value changes log-probabilities by at most 1.8e-4 (float32 on MPS).
- P3 used 49,203 tokens, not the 50,000 in the pre-registration. This deviation is not declared in the run doc. It comes from the notebook: 781 windows of 64 tokens, minus position 0 in each (derived: 781 x 63 = 49,203).
- A first scratch run was killed. The final notebook truncates each window at the hit position, which gives the same function.
- The plan named a second model (attn-only-2l, a small 2-layer transformer with attention only). It was not run: the required package was not installed and the model was not cached, and the rules forbid new installs.

## Run details

- Ledger id: C22 (status: supported, as a methods check).
- Pre-registration written 2026-11-15. Results dated 2026-11-16.
- Hardware: Mac, model passes on MPS. Chip and memory: not recorded.
- Wall time: not in the run doc or ledger. The notebook cell times sum to about 28 minutes (derived).
- Notebook: `experiments/rotation_basis/rotation_basis.ipynb`.
- Code: `playground/rotation_basis/` (`build.py`, `cells.py`, `script.py`) and `playground/rotation_check.py`. Figure script: `playground/rotation_basis/plot_wiki.py`.
- Run doc: `docs/thesis/runs/rotation_basis.md`.
