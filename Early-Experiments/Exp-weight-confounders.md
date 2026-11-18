# Do weight properties explain why sparse-input neurons matter more?

Earlier runs on GPT-2 small found a link: neurons whose input comes from few upstream sources do more damage when removed. Here we test if simple weight properties of each neuron explain that link. We add four weight measures as controls and recompute the rank correlation in three pre-set cells. Two of three cells pass. GPT-2 layer 1 keeps the link (partial Spearman -0.349), but GPT-2 layer 5 drops to -0.169, above its pass line of -0.2. The link holds at the pre-set strength only in GPT-2 layer 1, so we treat it as a GPT-2 layer 1 observation.

## Background

The unit of study is one MLP neuron in GPT-2 small, read before its GELU nonlinearity. We call this value the pre-activation. GPT-2 small has 3,072 such neurons per layer.

**Writers.** The residual stream at a token is a sum of outputs from earlier parts of the model. We call each part a writer: the token embedding, the position embedding, each earlier attention head, each earlier MLP neuron, and one constant bias term. Layer 1 neurons have 3,099 writers. Layer 5 neurons have 15,435 writers. With the LayerNorm scale frozen per token, the pre-activation is an exact sum of one contribution per writer. The run checks this sum against the real pre-activation (maximum error 2.3e-5 in layer 1, 9.5e-6 in layer 5).

**Hits.** For each neuron, the hits are its 200 largest positive pre-activations on the fit set (80% of the text, split by document). A neuron with no positive value among its top 200 has no hits and no median k.

**Median k.** On each hit, we subtract from each writer contribution its mean over all fit tokens. We then sort writers by the size of this centred contribution. k is the smallest count such that the top k writers, and every larger count, stay within 10% of the full sum. Median k is the median of k over the neuron's hits. Low median k means few writers carry the neuron's input.

**Damage.** The first-order damage is a gradient estimate of how much the next-token loss changes when the neuron is fixed at its mean. Per token it is |(mean pre-activation minus pre-activation) times the gradient of the loss with respect to the pre-activation|, averaged over fit tokens. Real damage is the mean KL divergence (Kullback-Leibler, in nats) of the next-token distribution when the neuron is set to its mean, on 200 windows.

**Partial Spearman.** Spearman's rho is a correlation of ranks. The partial version first removes from both ranked variables the part that a linear fit on the ranked controls explains. It then correlates what is left. A negative value means low median k goes with high damage, after the controls.

**The earlier result.** In GPT-2 layer 1, the partial Spearman of median k against first-order damage was -0.420 with two scale controls (n 3,039 neurons) ([Exp-sparse-input-importance](Exp-sparse-input-importance)). With activation kurtosis as a third control, it was -0.371 in layer 1 and -0.275 in layer 5. On 296 layer 1 neurons with real damage (the real-ablation sample: 300 neurons drawn at random, seed 0, 4 without median k), the plain Spearman was -0.232. A literature check cited Gurnee et al. 2024, who report weight norm and input bias as traits of "universal" neurons. Such weight properties could drive both median k and damage, and create the link with no real dependence between them.

## Question and prediction

Hypothesis: the link between low median k and high damage survives controls for weight properties.

The pass criteria are fixed before the run:

- **Layer 1, all neurons** (full layer 1 cell): partial Spearman at most -0.2 with p below 1e-6. This cell tests the original finding.
- **Layer 5, all neurons** (full layer 5 cell): the same bar. This cell tests if the finding holds deeper in the model.
- **Layer 1, real-ablation sample** (296-neuron cell): at most -0.15 with p below 0.01. This cell tests if the finding holds for real damage, not only the gradient estimate. The ledger gives no reason for the weaker bar.

The claim is supported only if all three pass.

## Method

1. Load the saved per-neuron median k, damage and median absolute net pre-activation (the absolute centred writer sum over the neuron's hits, a scale measure) from the earlier runs (layer 1 census, layer 5 census, and the 300-neuron real-ablation sample).
2. Run GPT-2 small on the fit set again and record, per neuron, the activation variance and excess kurtosis over fit tokens.
3. Compute four new weight controls per neuron:
   - **Input weight norm**: the norm of the neuron's input weight vector times the LayerNorm gain. A large input norm can make the neuron both louder and easier to drive from few writers.
   - **Output weight norm**: the norm of the neuron's output weight vector. A large output norm can make any change to the neuron cost more loss.
   - **Input bias**: the neuron's bias. The bias shifts how often and how strongly the neuron fires.
   - **Writer spread**: the median over hits of the standard deviation of the centred writer contributions. It measures how spread out the contributions are, separate from their count.
4. Compute the partial Spearman of median k against damage in each cell, with seven controls: median absolute net pre-activation, variance, kurtosis, and the four weight controls.
5. Report the plain Spearman of damage against each weight control, to see which control carries the effect.
6. As an exploratory step outside the pre-set bars, repeat steps 2 to 5 on Pythia-160m layers 1 and 5.

Exact settings:

- Data: WikiText-103 train, first 1,000,000 tokens in windows of 128 (7,812 windows). Fit split: 80% of documents, seed 0. GPT-2: 6,206 fit windows. Pythia-160m: 6,096 fit windows.
- Hits: top 200 positive pre-activations per neuron. Tolerance for k: 10%.
- Valid neurons: 3,039 in GPT-2 layer 1 (the other 33 have no positive value among their top 200 pre-activations, so no hits and no median k, per the census log), 3,072 in layer 5, 296 of the 300 sampled neurons (the other 4 lack a median k, derived from the saved arrays).
- p values: from a t distribution with n minus 2 minus 7 degrees of freedom.

## Results

### The link survives in layer 1 and fails in layer 5

Two of three cells pass. The weight controls barely move the layer 1 values, but they cut the layer 5 value by about 39% (derived: from -0.275 to -0.169) and the layer 1 value by 6% (derived).

| Cell | Neurons | Partial Spearman, 3 scale controls | Partial Spearman, 7 controls | p (7 controls) | Pass line | Result |
|---|---|---|---|---|---|---|
| GPT-2 layer 1, all neurons, first-order damage | 3,039 | -0.371 | -0.349 | 8.4e-88 | -0.2 | pass |
| GPT-2 layer 1, real-ablation sample | 296 | -0.246 (derived) | -0.254 | 1.2e-5 | -0.15 | pass |
| GPT-2 layer 5, all neurons, first-order damage | 3,072 | -0.275 | -0.169 | 4.9e-21 | -0.2 | fail |

The 3-control values for the full layers come from the earlier run. The 3-control value for the sample is recomputed here from saved data (derived). The layer 5 value is still negative with a small p value, but it does not reach the pre-set strength.

![Partial Spearman per cell before and after weight controls, and plain Spearman of each weight property against damage](images/weight_confounders_cells.png)

Panel A shows each cell with 3 scale controls (grey) and with all 7 controls (blue pass, orange fail), against the cell's pass line. Panel B shows the plain Spearman of damage against each weight property: input weight norm and input bias stand out only in layer 5. Writer spread is largest (0.31) in the layer 1 sample.

### In layer 5, input weight norm and input bias track damage

In layer 5, damage has a plain Spearman of -0.44 with input weight norm and 0.40 with input bias. In layer 1 the same values are -0.08 and 0.17. So the weight controls absorb part of the layer 5 link, and little of the layer 1 link.

| Weight property | Layer 1, all (first-order) | Layer 1 sample (real KL) | Layer 5, all (first-order) |
|---|---|---|---|
| Input weight norm | -0.085 | 0.219 | -0.443 |
| Output weight norm | 0.216 | 0.150 | 0.128 |
| Input bias | 0.166 | 0.003 | 0.399 |
| Writer spread | 0.028 | 0.309 | -0.218 |

All values are plain Spearman rho of damage against the property. The input weight norm has opposite signs for first-order damage (-0.085) and real damage (0.219) in layer 1.

### In Pythia-160m the link almost vanishes (exploratory)

This step was not pre-registered. With the same seven controls, the partial Spearman is -0.046 (p 0.011) in Pythia layer 1 and 0.005 (p 0.80) in layer 5, both on 3,072 neurons. Without the weight controls, the earlier robustness run gave -0.107 and -0.125 ([Exp-robustness-tolerance-pythia](Exp-robustness-tolerance-pythia)). In Pythia layer 1, damage tracks input bias (0.48), input weight norm (-0.43) and output weight norm (-0.30).

## Worked example

We drew one GPT-2 layer 5 neuron at random (seed 0): neuron 2613. It was not chosen by its values.

1. Its median k is 1,756 writers, above the layer median of 1,573.5. Its k rank is the 60th percentile (derived).
2. Its first-order damage is 0.0036, below the layer median of 0.0056. Its damage rank is the 9th percentile (derived).
3. So it fits the negative link: many writers, low damage.
4. Its input weight norm is 1.106, at the 76th percentile (derived). A high input norm goes with low damage in layer 5 (rho -0.44).
5. So the weight property gives the same prediction as median k for this neuron.

This neuron agrees with the mean trend, and the random draw does not make it typical. A partial rho of -0.169 means many neurons go the other way. One neuron cannot show the size of the effect. The table above gives the effect over the full layer.

## What this means

The link between sparse input and importance holds in GPT-2 layer 1 under every control tried. In GPT-2 layer 5 it weakens below the pre-set bar once weight properties are controlled, and in Pythia-160m it nearly disappears. The ledger therefore demotes it to a GPT-2 layer 1 observation. The project's firm findings stay two: modes do not have separate functions ([Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation)), and writer inputs are dense ([Exp-mode-compactness](Exp-mode-compactness)). The run records no follow-up experiment.

## Limits

- The layer 5 failure is a failure at the pre-set strength. The sign is still negative with p 4.9e-21.
- The full-layer cells use the first-order damage estimate, not real ablation. Real damage exists only for the 296-neuron layer 1 sample.
- The controls are linear fits on ranks. A non-linear relation between weights, k and damage can survive them.
- The Pythia result is exploratory and has no pre-set bar.
- Only two layers of two models are tested.
- The input weight norm changes sign between first-order and real damage in layer 1. The run gives no explanation for this.

## Run details

- Date: 2026-11-15 (ledger).
- Hardware: Mac, MPS backend. Chip and memory: not recorded.
- Wall time: 4.1 min on the notebook timer (GPT-2 part 2.2 min, Pythia part ends at 4.1 min). It reuses saved arrays from the earlier census runs, whose compute is not included.
- Ledger id: C19 in `docs/thesis/ledger.md`. There is no run doc for this experiment.
- Notebook: `docs/implementation/mode_ablation/confounders_c19.ipynb` (copy in `experiments/mode_ablation/`). Cells: `playground/mode_ablation/cells_c19.py`. Output: `playground/mode_ablation/c19_covariates.npz`.
- Figure script: `playground/weight-confounders/plot_wiki.py`.
- Parent experiments: [Exp-sparse-input-importance](Exp-sparse-input-importance), [Exp-robustness-tolerance-pythia](Exp-robustness-tolerance-pythia).
