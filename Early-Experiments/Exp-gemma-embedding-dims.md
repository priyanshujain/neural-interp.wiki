# Do single embedding dimensions of Gemma 3 act like neurons?

We asked whether the 640 dimensions of the Gemma 3 270M embedding matrix are real units, and what a single dimension responds to. We compared the trained axes against a random rotation of the same matrix. 302 of 640 dimensions have heavier tails than any rotated dimension, so the model uses its axes. Then we clustered the tokens that one dimension responds to most strongly. Each side of a dimension split into 298 to 937 small groups, mostly one language or script each. A dimension behaves like a feature detector, but this test is too weak to say much about real neurons.

![Step 1 and step 2 numbers](images/gemma_embedding_dims_summary.png)

*Panel A: the trained axes have far heavier tails and stronger cross-dimension correlation than rotated axes. Panels B and C: each dimension side has thousands of hit tokens, split into hundreds of trees.*

## Background

The project asks whether one neuron responds to several separate input groups, each with its own meaning. We call such a group a "world". In a vision model (InceptionV1, layer mixed4e, channel 55), 14,240 strong inputs split into about 41 groups ([Exp-mixed4e-55-modes](Exp-mixed4e-55-modes)). This page asks if a language model shows the same pattern. A project collaborator, Hariom, proposed a first, cheap step: treat the columns of an embedding matrix as units.

A language model cuts text into tokens: whole words, word parts, characters, punctuation and byte pieces. The embedding matrix `W_E` maps each token to a vector. For `google/gemma-3-270m`, `W_E` has 262,144 rows (tokens) and 640 columns (dimensions). Gemma ties the output layer to `W_E`, so the same matrix also predicts tokens. We drop reserved `<unusedN>` placeholders and special tokens such as `<bos>`. That leaves 255,893 tokens.

Terms used below:

- Dimension value: the entry `W_E[token, d]`. It plays the role of a neuron activation.
- Excess kurtosis: a measure of heavy tails. A high value means most tokens sit near zero and a few are very large. Feature detectors look like this. A Gaussian has excess kurtosis 0.
- Random rotation: `W_E` times a random orthogonal 640 by 640 matrix. It keeps every distance between tokens and changes only the axes.
- Elbow: the bend point in a sorted list of values. Values past it count as strong.
- Hits: the tokens past the elbow on one side of zero for one dimension. "High" is the positive side, "low" the negative side.
- Forest and trees: our clustering method. Each point links to a denser neighbour among its k nearest neighbours. Links form trees, and each tree is one cluster. Our method doc gives the full algorithm (`docs/thesis/method.md` in the code repository).

## Question and prediction

Hypothesis 1: the Gemma embedding dimensions are a privileged basis. That means the model uses these axes, and a rotation of them would look different. No pass threshold was fixed before the run.

Hypothesis 2: one dimension, run as a neuron, responds to many separate worlds. This claim had no control.

## Method

Step 1 tests the basis. Each of the 640 dimensions becomes a point with 255,893 values, one per token. We centre and normalise each point, so cosine distance between two dimensions equals correlation distance. We build a forest with k = 5. We measure excess kurtosis per dimension and the largest correlation between two dimensions. The random rotation is the control. If the trained axes were arbitrary, they would match rotated axes on both measures. The rotation removes the false explanation that heavy tails come from token geometry alone.

Step 2 runs one dimension as a neuron. We ran dimensions 421 and 218, chosen from the step 1 readings. The sources give no selection rule. For each side we take the hits. A vision neuron's hit vector comes from an exact split of its input. An embedding has no input to split, so the hit vector is the token's full 640-value embedding row. We centre each row on the vocabulary mean and normalise it. We cluster the hits by cosine distance with a forest, k = 10. We count trees per side. Step 2 had no control.

Exact settings:

- Model: `google/gemma-3-270m`, 255,893 kept tokens.
- Step 1: forest k = 5, one random orthogonal rotation. The seed is not recorded.
- Step 2: forest k = 10, cosine distance on centred, normalised rows, dimensions 421 and 218, both sides.

## Results

### The trained axes are not arbitrary

| Measure | Trained axes | Rotated axes |
|---|---|---|
| Trees among the 640 dimensions | 28 | 2 |
| Largest correlation between two dimensions | 0.74 | 0.43 |
| Median excess kurtosis | 0.21 | 0.05 |
| Largest excess kurtosis | 2.1 | 0.2 |

302 of 640 trained dimensions (47%, derived) have higher kurtosis than any rotated dimension. The trained median is about four times the rotated median (0.21 against 0.05, derived ratio 4.2). A rotation keeps all token distances, so this difference comes from the axes alone.

### Dimensions form only weak families

The 28 trees among dimensions are loose. Mean correlation inside a tree is 0.03 to 0.10. Their top tokens are mixed fragments from many languages. With only 640 points the elbow cut that splits the forest is fragile. Do not rely on the count of 28.

### Single dimensions mostly encode script and form

The sources report four example dimensions. Dimension 421 separates "Vietnamese capitals" (the run doc wording) from CJK (Chinese, Japanese, Korean) nouns. Dimension 163 separates byte tokens from Bengali. Dimension 239 marks digits. Dimension 218 marks code identifiers. The sources do not record a reading for the other 636 dimensions.

### One dimension splits into hundreds of small groups

| Dimension and side | Hit tokens | Trees | Hit tokens per tree (derived) |
|---|---|---|---|
| 421 high | 5,629 | 298 | 18.9 |
| 421 low | 16,475 | 614 | 26.8 |
| 218 high | 8,822 | 589 | 15.0 |
| 218 low | 10,142 | 937 | 10.8 |

Every side splits into hundreds of trees, with 11 to 27 tokens per tree on average. The vision channel had about 347 hits per group (derived, 14,240 / 41). Most trees are one language or script. Next come word parts, for example -ize, -ist, Russian adjective endings and Slavic -ský. A minority are semantic, some across languages: "known" in several languages, Romance subjunctives. Dimension 421 low holds Indonesian verbs, Japanese particles, Portuguese nouns, rare CJK characters and medical professions (physicians, psychiatrist, cardiologist).

## Worked example

No worked example is possible. The sources keep no per-token values, tree members or saved outputs for this run. The token groups above are the only recorded cases. They come from the run doc, not from data that we can check again.

## What this means

Gemma's embedding axes are real units. They are heavy-tailed, unlike a rotated basis. The four dimensions that were read each detect something specific, mostly script and form. The other 636 were not read. A random rotation is the right control for any claim about a basis.

A single dimension responds to many separate groups, organised by language and script. So the "worlds" picture carries over in a weak form. But this is not a fair test of the project's thesis. A dimension has no nonlinearity, no upstream input and no exact split of its value. Also 640 dimensions serve 262,144 tokens, so each dimension may carry parts of many unrelated features. Researchers call this superposition: more features than axes, so features share axes. It would break the groups up more than in a neuron, but this run does not test that.

The fair test is an MLP (feed-forward layer) neuron in a real language model: [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation). Questions about bases came back for the residual stream (the vector each layer reads and writes) in [Exp-hadamard-residual-cut](Exp-hadamard-residual-cut). A planned rerun of the embedding case (`experiments/embedding_neuron/embedding_neuron.md`) adds a weighted Jaccard distance and the rotation control in step 2.

## Limits

- No pass threshold was set before step 1. The result is clear, but not pre-registered.
- Step 2 had no control. A rotated dimension could also give hundreds of trees.
- The tree count among dimensions (28) depends on a fragile cut.
- Only two dimensions were run in step 2. The sources give no rule for that choice.
- An earlier report read the forest's internally sorted points in input order, so its tree contents were wrong. All numbers here come from the corrected run.
- The run left no code or data in the repository. We cannot recompute any number on this page.

## Run details

- Run date: not recorded.
- Hardware and wall time: not recorded.
- Ledger ids: C5 (basis claim, supported) and C7 (worlds claim, unverified) in `docs/thesis/ledger.md`.
- Run doc: `docs/thesis/gemma_embedding_dims.md`. There is no file in `docs/thesis/runs/`.
- Code and notebook: none in `docs/implementation/`, `playground/` or `experiments/`.
- Figure script: `playground/gemma_embedding_dims/plot_summary.py`. It plots the numbers from the run doc tables.
