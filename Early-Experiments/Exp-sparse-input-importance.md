# Do GPT-2 neurons with few strong inputs matter more to the output?

In GPT-2 small, some MLP neurons get most of their input from a few upstream components, and most need hundreds. An earlier census found that the few-input neurons also do more damage when removed (Spearman -0.34 in layer 1). We tested whether the size of the neuron's activation explains this link, and then repeated the test under three stricter conditions. The link survives every test: partial Spearman -0.420 in layer 1 with scale controls, -0.232 under real ablation, and -0.265 in layer 5. Within one layer of GPT-2 small, neurons with concentrated inputs have more causal effect, but the effect is modest.

## Background

GPT-2 small is a 12-layer transformer with 3,072 MLP neurons per layer. We read each neuron before its GELU nonlinearity. We call this value the pre-activation.

A **writer** is one component that adds a vector to the residual stream before the neuron reads it. The writers are the token embedding, the position embedding, each attention head of the same and earlier layers, each MLP neuron of earlier layers, and one constant for all biases. A layer-1 neuron has 3,099 writers. A layer-5 neuron has 15,435. With the LayerNorm scale held fixed per token, the pre-activation is exactly a sum of one contribution per writer.

The **mean-baseline contribution** of a writer on a token is its contribution minus its mean contribution over all fit tokens. The sum of these values equals the pre-activation minus its mean. A **hit** is one of the neuron's 200 highest positive pre-activations on the fit set.

**Median k** measures how concentrated a neuron's input is. On each hit, sort the writers by the size of their mean-baseline contribution. k is the smallest number of top writers whose sum stays within 10% of the full sum for every larger count. Median k is the median of k over the neuron's hits. Low median k means a few writers carry the neuron.

The parent experiment, [Exp-sparse-neuron-census](Exp-sparse-neuron-census), measured median k for all layer-1 neurons. Only 5.2% of the 3,039 measured neurons had median k of at most 50. Median k correlated with estimated damage at Spearman -0.34.

**Estimated damage** is a first-order estimate of the loss change when the neuron's pre-activation is set to its mean. Per token it is |(mean pre-activation minus pre-activation) times the gradient of the loss with respect to the pre-activation|. We average it over all fit tokens. The loss is next-token cross-entropy in nats.

**Real ablation damage** sets the neuron's pre-activation to its fit-set mean on every token. It then measures the mean KL divergence (Kullback-Leibler divergence, in nats per token) between the clean and the edited next-token distributions.

A **partial Spearman** correlation measures the rank correlation of two variables after it removes the linear effect of other variables (covariates) from both ranks. **Excess kurtosis** measures how heavy-tailed a distribution is. A high value means the neuron is near its mean most of the time and fires strongly on a few tokens.

## Question and prediction

Hypothesis: neurons with low median k have higher damage, and the size of the neuron's pre-activation does not explain this. A second hypothesis is that the link holds under real ablation, in a deeper layer, and with firing sparsity controlled.

Why scale is a threat: the 10% tolerance in k is relative to the full sum. A neuron with a large pre-activation has a wide tolerance band, so fewer writers can fall inside it. The same large neuron can also do more damage. Scale could then cause both low k and high damage.

Pass criteria, fixed before each run:

- Scale control (C16): in layer 1, partial Spearman of median k against estimated damage at most -0.2, with p below 1e-6. The covariates are the median absolute net pre-activation over hits and the pre-activation variance over fit tokens. This removes the scale explanation.
- Real ablation (C17 part A): in a random sample of layer-1 neurons, Spearman of median k against real ablation damage at most -0.2, with p below 1e-3. This removes the explanation that the first-order estimate is biased.
- Deeper layer (C17 part B): the scale-control test on all layer-5 neurons, same bar as C16. This tests whether the link is a layer-1 effect only.
- Firing sparsity (C17 part C): add excess kurtosis as a third covariate, in layers 1 and 5, same bar. This removes the explanation that sparsely firing neurons both have low k and matter more.

The replication claim is supported only if all three C17 parts pass.

## Method

1. We took 1,000,000 tokens of WikiText-103 train in windows of 128 tokens. We split the documents 80/20 into fit and test sets. This gave 6,206 fit windows and 1,606 test windows.
2. For each neuron, we found its top 200 positive pre-activations on the fit set. 33 layer-1 neurons had no positive hit and are not measured.
3. On each hit we computed all mean-baseline contributions and k. We checked that the contributions sum to the hooked pre-activation.
4. We computed estimated damage for every neuron from one backward pass per fit batch.
5. We computed the scale and kurtosis covariates from the moments of each neuron's pre-activation over fit tokens.
6. We ran the partial Spearman tests (C16, C17 parts B and C).
7. For part A, we drew 300 layer-1 neurons and 200 fit windows at random. We ran real ablation on each neuron. 4 of the 300 neurons (2448, 2095, 2541, 1234) have no positive hit and therefore no median k, so the test uses 296.

The partial Spearman ranks all variables, regresses the covariate ranks out of both variables, and correlates the residuals.

Exact settings:

- Model: GPT-2 small, Hugging Face `gpt2`.
- Data: WikiText-103 raw train, first parquet shard, 7,812 windows from 274 documents. Document split seed 0.
- Tolerance for k: 10%.
- Part A: 300 neurons and 200 windows, both drawn with seed 0, batch 16.
- Statistics: two-sided p values from the t distribution.

## Results

### Scale does not explain the link in layer 1

The partial Spearman with scale controls is -0.420 (p 6.3e-130, 3,039 neurons). This passes the bar of -0.2.

| Quantity, layer 1 | Spearman | p |
|---|---|---|
| Median k against estimated damage, no controls | -0.339 | 7.6e-83 |
| Median k against estimated damage, scale controls | -0.420 | 6.3e-130 |
| Median k against median absolute net pre-activation | 0.047 | 0.0088 |
| Median k against pre-activation variance | 0.028 | 0.12 |
| Estimated damage against median absolute net pre-activation | -0.146 | 6.4e-16 |
| Estimated damage against pre-activation variance | 0.275 | 6.2e-54 |

Median k is almost unrelated to either scale measure, so scale cannot carry the link. The link becomes stronger after the controls, not weaker.

### The link holds under all three stricter conditions

All four C17 tests pass.

| Test | Spearman | p | Neurons | Bar |
|---|---|---|---|---|
| A. Layer 1 sample, real ablation KL, no controls | -0.232 | 5.7e-05 | 296 | -0.2, p below 1e-3 |
| B. Layer 5, estimated damage, scale controls | -0.265 | 1.4e-50 | 3,072 | -0.2, p below 1e-6 |
| C. Layer 1, scale and kurtosis controls | -0.371 | 5.7e-100 | 3,039 | -0.2, p below 1e-6 |
| C. Layer 5, scale and kurtosis controls | -0.275 | 2.7e-54 | 3,072 | -0.2, p below 1e-6 |

Part A passes by a margin of 0.032 (derived). Estimated damage and real ablation KL agree well on the 300 sampled neurons: Spearman 0.76 (p 1.4e-57). This supports the use of the estimate for the full-layer tests.

![Three rank scatter plots of median k against damage](images/sparse_input_importance_ranks.png)

Each dot is one neuron, placed by its rank of median k (x) and its rank of damage (y). In layer 1 (A), neurons with few writers cluster at high damage. In layer 5 (B), the plain cloud has almost no trend. In the real-ablation sample (C), the trend is weak and single neurons vary widely. The ring marks neuron 2643, the worked example below.

The plain Spearman values in the panel titles are derived from the saved arrays. Layer 5 shows a plain Spearman of only -0.11 (derived), against -0.265 with scale controls. The layer-5 link is weak in the plain data and stronger after the controls remove the scale effect, so the plain plot barely shows it.

### Few-writer neurons are much rarer in layer 5

Layer 5 has 15,435 writers per neuron. Its median k has percentiles 683 (10th), 1,574 (50th) and 2,684 (90th). Only 0.13% of layer-5 neurons (4 of 3,072, derived) have median k of at most 50. Layer 1 has 5.2%. k depends on the number of writers, so the two layers are not comparable on k. Each test compares neurons only within one layer.

## Worked example

Neuron 2643 in layer 1 goes against the trend. It is in the real-ablation sample of part A.

1. Its median k is 22 writers. Only 3 of the 296 sample neurons have a lower median k (derived). By the hypothesis it should do much damage.
2. Its estimated damage is 0.0019 nats per token. This is lower than 99% of layer-1 neurons (derived), so the estimate also misses it.
3. Its real ablation KL is 1.7e-06 nats per token. No other sample neuron is lower (derived). The sample median is 2.8e-05 nats per token.
4. So this few-writer neuron is the least damaging neuron in the sample. Panel C of the figure shows it ringed at the bottom left. We chose it as the strongest counterexample among the 15 sample neurons with median k of at most 50.

Single neurons vary a lot. Only one other of the 15 low-k neurons (1653) is below the sample median KL (derived). The trend is still there: the 15 sample neurons with median k of at most 50 have a median real KL of 6.3e-05 nats per token. The other 281 have 2.7e-05 (both derived). Of the 15, 13 lie above the sample median KL (derived). The correlation of -0.232 is a tendency over the layer, not a rule for each neuron.

## What this means

In GPT-2 small layers 1 and 5, a neuron with concentrated inputs tends to have more causal effect on the output. Activation scale and firing sparsity do not explain this. This was the one positive result of the writer-level runs on GPT-2. It suggests that a few-writer trace is most useful on the neurons that matter most. But such neurons are rare: about 5% of layer 1 and 0.13% of layer 5.

The ledger decision was to keep the claim, with three cautions: part A only just clears its bar, k is only comparable within a layer, and the run uses one model.

Next experiments: [Exp-robustness-tolerance-pythia](Exp-robustness-tolerance-pythia) changes the tolerance and tests a second model. [Exp-weight-confounders](Exp-weight-confounders) adds weight properties as covariates.

## Limits

- One model, two layers.
- The real-ablation test uses 296 neurons and 200 windows, and passes by 0.032.
- The full-layer tests use the first-order damage estimate, not real ablation.
- Real ablation KL is small for most neurons: the sample median is 2.8e-05 nats per token.
- The 10% tolerance and the 200-hit rule were our choices. The child experiment tests other tolerances.
- Correlation does not show that concentrated input causes importance.
- The run measures only positive hits. Neurons with no positive hit are left out.

## Run details

- Date: 2026-11-15 (ledger).
- Hardware: Mac, PyTorch MPS device. Chip and memory not recorded.
- Wall time: the C16 notebook reached 4.3 minutes at the end of the census. The C17 notebook reported 20.8 minutes elapsed in total.
- Ledger ids: C16 and C17 in docs/thesis/ledger.md.
- Notebooks: docs/implementation/mode_ablation/partial_c16.ipynb and docs/implementation/mode_ablation/replication_c17.ipynb, copies in experiments/mode_ablation/.
- Data: playground/mode_ablation/c15_neurons.npz, c17_layer5_neurons.npz, c17_part_a.npz.
- Figure script: playground/sparse_input_importance/plot_wiki.py.
- Run doc: none. This early experiment has only the ledger entries and the notebooks. Summary in docs/thesis/gpt2_writer_runs.md.
