# Does the "few inputs, more damage" link survive a new tolerance and a second model?

In GPT-2 small, neurons whose input is carried by few upstream units are more important to the output. That link held after a control for the neuron's size. This run repeats the test with two other tolerances (5% and 20% instead of 10%) and in a second model, Pythia-160m (a 160-million-parameter open language model from EleutherAI). Only 3 of the 6 test cells pass the pre-set bar of partial Spearman at most -0.2. The sign is negative in all 6 cells, but in Pythia the link is weak: -0.107 in layer 1 and -0.125 in layer 5. The effect is consistent in sign and modest in size, and it is strongest in GPT-2 layer 1.

## Background

A multilayer perceptron (MLP) neuron in a transformer reads the residual stream, the running sum of all earlier outputs. So its pre-activation (the value before the nonlinearity) is a sum of parts, one from each earlier unit. We call each such unit a **writer**: the token embedding, the position embedding (GPT-2 only), each attention head of earlier layers, each MLP neuron of earlier layers, and one constant bias term. Layers count from 0. With the LayerNorm scale frozen per token, this sum is exact.

We subtract from each writer's part its mean over all tokens. Then the parts sum to the pre-activation minus its mean. We call this sum the **net input**. On one **hit** (a token where the neuron has one of its 200 largest positive pre-activations), we sort the writers by the size of their part. **k** is the smallest number of top writers whose sum stays within a **tolerance** (10% by default) of the full sum, for every larger count too. **Median k** is the median of k over the neuron's hits. A low median k means a few writers carry the neuron's net input, and the rest cancel.

The earlier runs found this:

- In GPT-2 small layer 1, only 5.2% of neurons have median k at most 50 ([Exp-sparse-neuron-census](Exp-sparse-neuron-census)).
- Low median k goes with high estimated damage. The partial Spearman is -0.420 (p 6.3e-130, 3,039 neurons) after a control for scale ([Exp-sparse-input-importance](Exp-sparse-input-importance)).
- The link held in layer 5 (-0.265) and with firing sparsity as a third control: -0.371 in layer 1, -0.275 in layer 5.

**Estimated damage** is a first-order (gradient times change) estimate of how much the next-token loss changes when the neuron is fixed to its mean. The code averages this absolute change over all fit tokens (the 80% of windows used for fitting, see Method). We read its unit as nats per token (inferred from the code, the sources state no unit). In GPT-2 layer 1 it tracks real ablation damage (mean KL divergence after ablating the neuron) with Spearman 0.76.

**Partial Spearman** is the rank correlation of two quantities after the ranks of control variables are regressed out of both. Here the controls are: the median size of the net input over the neuron's hits, the variance of the pre-activation, and its excess kurtosis (a measure of how rarely the neuron fires strongly).

Two risks stayed open. We chose the 10% tolerance ourselves. A larger tolerance gives smaller k, so the link could depend on that choice. And all results came from one model.

## Question and prediction

Hypothesis: low median k goes with high estimated damage, beyond scale, under a changed tolerance and in a second model.

Pass criteria, fixed before the run:

- **Tolerance check** (part A): in GPT-2 small layers 1 and 5, at 5% and at 20% tolerance, partial Spearman at most -0.2 with p below 1e-6. This tests whether the link depends on our tolerance choice.
- **Second model check** (part B): in Pythia-160m layers 1 and 5, at 10% tolerance, the same bar. This tests whether the link is a property of GPT-2 only.

The claim is supported only if all six cells pass.

## Method

1. We took 1M tokens of WikiText-103 (train) in windows of 128 tokens. We split the windows 80/20 by document. Only the fit part (80%) is used here.
2. For each neuron in a layer, we found its 200 largest positive pre-activations (its hits).
3. For each hit, we computed every writer's part, minus that writer's mean part over all fit tokens.
4. We computed k per hit at each tolerance, and the median per neuron.
5. Writer sum check: on each hit, the sum of all parts plus the neuron's fixed offset (input bias and LayerNorm bias term) must equal the hooked pre-activation. This check rules out a bug in the decomposition.
6. For Pythia we computed estimated damage, scale, variance and kurtosis anew. For GPT-2 we reused damage, scale and variance from the earlier census runs and computed kurtosis anew. These do not depend on the tolerance.
7. We computed the partial Spearman of median k against damage, with the three controls, in each cell.

Pythia-160m runs attention and MLP in parallel in each block. So the writers of a layer-L MLP neuron are the embeddings, and the heads and MLP neurons of layers below L only. In GPT-2 the heads of layer L also count. Pythia has no learned position embedding, so it has no position writer.

Exact settings:

- Data: WikiText-103 raw train, first parquet shard, 1,000,000 tokens, 7,812 windows of 128. Document split with seed 0.
- Fit windows: 6,206 (GPT-2), 6,096 (Pythia).
- Hits: top 200 positive pre-activations per neuron. GPT-2 layer 1 has 605,137 hit pairs, not 614,400, because some neurons have fewer than 200 positive values.
- Writers: GPT-2 layer 1 3,099, layer 5 15,435. Pythia layer 1 3,086, layer 5 15,422.
- Tolerances: 5% and 20% (GPT-2), 10% (Pythia).
- Model weights in float32.

## Results

### Three of six cells pass, so the claim fails at the pre-set strength

![Partial Spearman per cell and Pythia layer 1 scatter](images/robustness_tolerance_pythia_cells.png)

Panel A shows that both GPT-2 layer 1 cells and GPT-2 layer 5 at 5% pass, while GPT-2 layer 5 at 20% and both Pythia cells fail. Panel B shows that in Pythia layer 1 the ranks of median k and damage form an almost flat cloud.

| Model | Layer | Tolerance | Partial Spearman | p | Neurons | Median k (p10, p50, p90) | Share with median k at most 50 | Pass |
|---|---|---|---|---|---|---|---|---|
| GPT-2 small | 1 | 5% | -0.337 | 2.3e-81 | 3,039 | 352, 656, 900 | 0.8% | yes |
| GPT-2 small | 1 | 20% | -0.344 | 7.9e-85 | 3,039 | 18, 43, 121 | 58.5% | yes |
| GPT-2 small | 5 | 5% | -0.262 | 3.2e-49 | 3,072 | 2,544, 3,711, 4,740 | 0.0% | yes |
| GPT-2 small | 5 | 20% | -0.196 | 4.4e-28 | 3,072 | 36, 153, 963 | 18.7% | no |
| Pythia-160m | 1 | 10% | -0.107 | 2.4e-9 | 3,072 | 206, 382, 572 | 1.9% | no |
| Pythia-160m | 5 | 10% | -0.125 | 3.4e-12 | 3,072 | 973, 1,834, 2,946 | 0.03% | no |

In GPT-2 the 5% and 20% median k differ by 15 times (layer 1) and 24 times (layer 5) (derived from the layer p50 values), but the correlation in layer 1 stays near -0.34. GPT-2 layer 5 at 20% misses the bar by 0.004. Pythia misses it by a wide margin. GPT-2 layer 1 has 3,039 measured neurons because 33 neurons have no positive hits (derived from the code: 3,072 minus 3,039; the saved GPT-2 layer 1 file has 33 undefined median k values).

### The sign is negative in every cell

All six correlations are negative, with p below 1e-8 in each. This reading was not part of the pre-registration, so it is post hoc.

### The Pythia effect is about a third to a half of the GPT-2 effect

The source decision says the effect is "about half" in Pythia. Our derived ratios against the GPT-2 10% values with the same three controls (-0.371 and -0.275) are 0.29 in layer 1 and 0.45 in layer 5. So "about half" holds for layer 5 only. In layer 1 it is closer to a third.

In Pythia layer 1 the plain Spearman (no controls) is only -0.050 (p 0.005, derived). The controls make the link stronger, not weaker. Median k in Pythia also relates to scale: Spearman -0.19 (layer 1) and -0.22 (layer 5) with median net size (derived). In GPT-2 layer 1 that value was 0.047. The plain Spearman in Pythia layer 5 is -0.108 (derived), close to its partial value.

So the Pythia layer 1 link is weak even with controls, and nearly absent without them. Of the 3,072 neurons, 51.7% pair low k with low damage, or high k with high damage, as the negative sign predicts (derived). Chance gives 50%.

### The decomposition is exact

The maximum error of the writer sum check is 2.3e-5 (GPT-2 layer 1), 9.5e-6 (GPT-2 layer 5), 4.6e-5 (Pythia layer 1) and 1.0e-5 (Pythia layer 5). All are below 5e-5 in pre-activation units.

## Worked example

We drew one Pythia layer 1 neuron at random (seed 0): neuron 2613. It is ringed in panel B.

- Median k: 410 writers of 3,086. The layer median is 382, so this neuron sits at rank 0.59.
- Estimated damage: 0.0050. The layer median is 0.0069, so this neuron sits at rank 0.19.
- Median net input size over its hits: 3.47.

This neuron needs slightly more writers than the median (rank 0.59) and does clearly less damage than the median (rank 0.19, 28% lower, derived). That agrees with the negative sign, but one random draw is weak evidence.

Neuron 3038 goes against the trend. Its median k is 28 writers (rank 0.01) and its estimated damage is 0.0044 (rank 0.09), so few writers came with low damage. It was the lowest-k neuron among the five with k rank below 0.05 and damage rank below 0.10 (derived). A correlation of -0.107 means one neuron's k says little about its damage.

## What this means

The link between few writers and high damage is not an artifact of the 10% tolerance in GPT-2 layer 1. It is weaker in layer 5 at a loose tolerance and weak in Pythia-160m. So the project can state the effect only as consistent in sign and modest, strongest in GPT-2 layer 1. It cannot state it as a general, strong property of transformer MLP neurons.

The next run, [Exp-weight-confounders](Exp-weight-confounders), tests whether weight properties of the neuron (input and output weight norms, input bias) explain the link.

## Limits

- The pre-registered claim is refuted: 3 of 6 cells pass.
- "Negative in every cell" is a post hoc reading.
- In Pythia layer 1 the plain Spearman is -0.050. The link appears only after the scale controls, so "modest" is the upper reading there.
- Damage is a first-order estimate in all six cells. Real ablation was checked only in GPT-2 layer 1, in an earlier run.
- k depends on the layer's writer count, so compare k only within one layer and one model.
- Only two layers per model, and only two small models (GPT-2 small, Pythia-160m), are tested.
- Only the positive pole (largest positive pre-activations) is used.

## Run details

- Date: 2026-11-15 (ledger).
- Hardware: Mac, PyTorch MPS device (notebook output). Chip and memory: not recorded.
- Wall time: 11.1 minutes total, as printed by the notebook.
- Ledger id: C18 in `docs/thesis/ledger.md`.
- Notebook: `docs/implementation/mode_ablation/robustness_c18.ipynb`, copy in `experiments/mode_ablation/robustness_c18.ipynb`.
- Data files: `playground/mode_ablation/c18_pythia_layer1.npz`, `c18_pythia_layer5.npz`. Log: `playground/mode_ablation/run_c18.log`.
- Figure script: `playground/mode_ablation/plot_wiki_c18.py`.
- Run doc: none. This early experiment has only the ledger entry and the notebook.
