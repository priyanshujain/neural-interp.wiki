# Can we drop sparse hits as noise, and does density track meaning?

We asked if low-density hits are noise that we can drop. We also asked if a dense cluster core carries more meaning than its sparse edge. We clustered the 255,893 token embedding rows of Gemma 3 270M and compared them with a Gaussian null. Geometry follows density: local intrinsic dimension falls from 71 at the edge of a cluster to 18 at its core. Meaning does not follow density: the whole-word share stays at about 0.44 at every density. A known bug affects these within-cluster curves, and the corrected rerun did not finish. Separately, sparse hits on two-layer induction heads are real, used behaviour. So we cannot drop sparse hits, and density alone does not mark meaning.

## Background

A neuron or head responds strongly to some inputs. We call each such input a **hit**: an input position past the elbow of the sorted activations. The **elbow** is the point on the sorted curve furthest from the straight line between its first and last values. We cluster hits into **modes**: groups of hits that the unit treats alike.

Our first clustering method was HDBSCAN, a density clustering method that labels points in sparse regions as noise. It labelled 50 to 95% of hits as noise. The sources do not list the runs behind this range. If these **sparse hits** are meaningless, a claim about a unit can ignore them. If they carry meaning, every claim must cover them.

A cheap test bed is the token embedding matrix `W_E` of `google/gemma-3-270m`. It has 262,144 rows (tokens) and 640 columns. We drop the `<unusedN>` placeholders and special tokens such as `<bos>`, which leaves 255,893 kept tokens. Each kept row is one point.

We cluster with a **density-peak forest** (Rodriguez and Laio 2014, cited in our glossary). Each point gets a **density** from the distance to its k-th nearest neighbour (kNN): a smaller distance means a denser point. Each point links to a nearby denser point. The links end at a root, and all points that reach one root form a **tree**. A tree is one cluster. Identical points merge into one point with a count, called **copies**.

Terms used later:

- **Within-tree density percentile**: the density rank of a token inside its own tree, from 0 (sparsest, the **edge**) to 1 (densest, the **core**).
- **Share of neighbours in own tree**: the fraction of a point's kNN that belong to its own tree.
- **Mutual kNN**: the share of a point's neighbours that list the point back among their own neighbours. Noise gives low values.
- **Local intrinsic dimension**: the Levina-Bickel estimate `1 / mean_j log(d_k / d_j)` over neighbours 1 to 20, where `d_j` is the distance to neighbour j. A low value means a smooth, low-dimensional surface.
- **Hubness skew**: the skew of how often each point appears in other points' kNN lists. High skew means a few points are everyone's neighbour.
- **Path gap**: we step 16 times along the great circle between two tokens of one tree. At each step we measure the distance to the nearest real token. A small gap means a filled, continuous region.
- **Whole word**: a token that starts a word, is alphabetic and has at least two letters.
- **WordNet coverage**: the share of tokens that appear in the WordNet word list.
- **Byte token**: a token `<0xNN>` that stands for one raw byte.
- **Undertrained token** (Land and Bartolo 2024): remove the first principal component of the rows. Then flag a token if its cosine to the mean unused-token row is at least the 5th percentile of the unused tokens' own cosines.
- **Frequency**: the token count in the first 400,000 non-empty lines of WikiText-103, a corpus of Wikipedia text.

## Question and prediction

The run tested two claims.

- **Sparse hits are noise** (claim C4 in our claim ledger, a log of claims with status): hits outside every mode are not used, so we can drop them.
- **Density tracks meaning** (ledger C6): inside a tree, points near the core carry continuous meaning. Points at the sparse edge are discrete and carry little meaning.

The second claim has two parts that can fail apart:

- **Geometry**: the core is smoother and better connected than the edge. This tests the "continuous" part of the claim.
- **Meaning**: core tokens are more often whole words, WordNet words and frequent tokens, and edge tokens are more often byte or undertrained tokens. This tests the "carries meaning" part.

Nobody fixed a numeric pass threshold before the run.

## Method

1. **Run A, every token row.** We centred and L2-normalised all 255,893 kept rows and used cosine distance. We built the forest with k = 10. We then computed the geometry and meaning measures against the within-tree density percentile.
2. **Gaussian null.** We drew random points with the same covariance as the real rows and ran the same pipeline. This control removes one false explanation: that the structure comes only from the overall shape (covariance) of the embeddings.
3. **Run B, text occurrences.** We took ten random 5,000-token windows of WikiText-103 and sampled 14,240 token occurrences. This number matches the hit count of mixed4e:55, a neuron of the image model InceptionV1. Each occurrence is its token's row of `W_E`. Repeats merge as copies, which leaves 3,752 distinct tokens. This run shows how repetition changes density.
4. **Sparse hits on induction heads.** A separate experiment on a two-layer attention-only model checked whether sparse hits on induction heads are used. An induction head copies the token that followed an earlier copy of the current token. See [Exp-attn-2l-heads](Exp-attn-2l-heads).

We did not use the Rodriguez and Laio halo (points less dense than the border density of their tree). It covered 99% of tokens, so it could not separate edge from core.

Exact settings:

- Model: `google/gemma-3-270m`, matrix `W_E`, 255,893 kept rows of 262,144.
- Run A: centred, L2-normalised rows, cosine distance, k = 10.
- Run B: ten random 5,000-token windows of WikiText-103, 14,240 occurrences, 3,752 distinct tokens.
- Local intrinsic dimension: neighbours 1 to 20. Path gap: 16 steps.
- Random seeds: not recorded.

## Results

### Real token rows have structure that the Gaussian null lacks

| Measure | Real rows | Gaussian null |
|---|---|---|
| Trees (count) | 1,007 | 2 |
| Median local intrinsic dimension | 26.7 | 127.8 |
| Mean mutual kNN (share, 0 to 1) | 0.405 | 0.029 |
| Hubness skew | 76 | 35 |

The real rows form about 500 times more trees than the null (derived: 1,007 / 2 = 503.5). Their median local dimension is about one fifth of the null's (derived: 26.7 / 127.8 = 0.21). Covariance alone does not explain this structure.

![Bar charts of Run A summary measures](images/sparse_hits_density_summary.png)

Panel A shows that real rows have more trees, lower local dimension, higher mutual kNN and higher hubness than the null. Panel B shows that the dense core of a tree has lower local dimension and more neighbours in its own tree than the sparse edge. The bug below may affect Panel B, because it uses tree contents. The figure uses only the summary values in the source doc, because no per-token run data is in the repo.

### Geometry follows density

From the sparse edge to the dense core, local intrinsic dimension falls from 71 to 18. The share of neighbours in the own tree rises from 0.46 to 0.89. So the core is smoother and better connected than the edge, as the geometry part predicts. The bug below may affect these two values, which the source does not settle. Panel B of the figure shows these two values.

### Meaning does not follow density

The whole-word share stays at about 0.44 at every density. WordNet coverage falls slightly toward the core, which is the opposite of the prediction. Undertrained tokens sit at median density, not at the edge. Density and frequency have Spearman rank correlation -0.05, so they are unrelated in Run A. The source gives no numbers for the curves beyond these values.

### A known bug affects the meaning curves

The Run A report read the forest's internally sorted points in input order. So its tree contents and within-tree meaning curves are wrong. Tree counts, the null comparison and the global curves are not affected, says the source. A corrected rerun stopped before it finished. The meaning result must be rechecked before anyone cites it.

### Repetition makes peaks in text occurrences

Run B gave 206 trees. Common tokens become density peaks by repetition: `the`, `and`, `to`. Some trees group tokens by meaning: speech verbs (mentioned, described, stated), making verbs (made, built, designed), digits and punctuation. The input has no context, so this is a frequency-weighted view of the vocabulary, not of meaning in context.

### Sparse hits on induction heads are used

On the induction heads L1H10 and L1H4 (two-layer attention-only model), many hits fall outside every mode. These sparse hits are real name induction: the model uses them a little, not zero. On these heads, density tracks token frequency, not how central a hit is to a meaning. This evidence comes from HDBSCAN clusters, not the forest.

## Worked example

No per-token values from these runs are in the repo, so this page cannot follow one token through the pipeline. The only named cases are the Run B trees above (`the`, `and`, `to`, and the speech-verb and making-verb trees). The source lists them as examples and gives no density values for them.

## What this means

Density predicts geometry but not meaning. Where density moves with anything, it moves with repetition. Sparse hits on induction heads are used behaviour. So the sparse-hit claim fails. The density claim fails on meaning, and its geometry part holds. The meaning result waits for the corrected rerun.

This changed the project rule: every claim must cover all hits or say what the rest are. The density-peak forest assigns every hit to a mode for this reason, unlike HDBSCAN. The open next tests are density within a single token and density matched on token frequency. The later Gemma work clustered the 640 dimensions instead of the tokens: [Exp-gemma-embedding-dims](Exp-gemma-embedding-dims).

## Limits

- The meaning result rests on curves that the known bug affects. The corrected rerun did not finish.
- The edge-to-core geometry values also use the within-tree percentile. The source does not say whether the bug affects them.
- Nobody fixed a pass threshold before the run.
- Embedding rows have no context. They stand in for hits of a real neuron, and are not hits of a neuron.
- The induction-head evidence uses HDBSCAN and has no rerun with the forest.
- The source for the 50 to 95% HDBSCAN noise range does not name its runs.
- Run A says density is unrelated to frequency (Spearman -0.05). The ledger and the head results say density tracks frequency. Run B shows peaks from repetition, which is a count of copies, not vocabulary frequency. The sources do not reconcile these.

## Run details

- Run date: not recorded.
- Hardware and wall time: not recorded.
- Ledger ids: C4 (sparse hits are noise, refuted) and C6 (density tracks meaning, refuted pending the corrected rerun).
- Run doc: none. Sources are `docs/thesis/density_and_meaning.md`, `docs/thesis/open_problems.md` and `docs/thesis/attention.md`.
- Code and notebook: not in the repo. The source says implementation notes move to `docs/implementation/` on a rerun.
- Figure script: `playground/sparse_hits_density/plot_summary.py`.
