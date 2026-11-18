# Does each input mode of a GPT-2 neuron have its own downstream function?

We asked if the separate input patterns ("modes") of one GPT-2 MLP neuron also have separate effects on the model output. We removed the inputs of one mode and measured the output change on the tokens of each mode. On 7 neurons with a measurable effect, real modes did no better than random splits of the same tokens. The 3x pass rule failed on 7 of 7 neurons. Example: neuron 79 had selectivity 3.38 with real modes and 3.34 with shuffled modes. So these 7 neurons show no separate function per mode. A structural argument says no single neuron can have one, so modes can only describe why the neuron fires.

## Background

The project claim is that the unit of meaning is a (neuron, mode) pair, not a whole neuron. A neuron's "hits" are the tokens where it fires most strongly. A "mode" is a cluster of hits that share a similar input pattern. If a mode is a real unit, it should have its own function, not only its own inputs. The earlier page [Exp-gemma-embedding-dims](Exp-gemma-embedding-dims) argued that the fair test of this claim is an MLP neuron in a real language model. This page is the first causal test of the claim. It reports two runs: run 1 on 10 random neurons, and run 2 on neurons ranked by effect.

Terms used on this page:

- **Reader**: the neuron under test. We read its value before the GELU activation function ("pre-activation"), and only its positive side (the "positive pole").
- **Writer**: one model part that adds a vector to the residual stream before the reader. The residual stream is the running sum of all layer outputs that each layer reads. The writers for a layer-1 neuron are the token embedding, the position embedding and 24 attention heads. They also include 3,072 layer-0 MLP neurons and one constant for all bias terms. That is 3,099 writers.
- **Writer contribution**: the part of the reader's pre-activation that comes from one writer. With the LayerNorm scale frozen per token, the contributions plus the reader bias add up exactly to the pre-activation.
- **KL**: the Kullback-Leibler divergence of the next-token distribution after an edit against the clean distribution, in nats (natural-log units). It measures how much the edit changes the model output on one token.
- **Fit set and test set**: the 80% and 20% split of the text, described in Method. "A tokens" and "B tokens" are the test tokens that belong to mode A and mode B.
- **Mean ablation**: replace a value with its mean over all fit tokens. This removes the token-specific signal and keeps the average level.

## Question and prediction

Hypothesis (ledger C10): removal of the writer contributions of mode A raises KL on tokens of mode A, and not on tokens of mode B.

Pass criteria, fixed before the run:

- **Selectivity**: selectivity(A) is mean KL on A tokens divided by mean KL on B tokens, after removal of A's writers. It must be at least 3 for A and for B. It tests if the damage lands where the mode is.
- **Selectivity over control**: each selectivity must also be at least 3 times the median of the control. It tests if the mode partition, not the token sets alone, causes the selectivity.
- **One mode, one function**: the overlap of affected vocabulary tokens across modes must be at most half of the overlap within one mode. It tests if the two modes change different output tokens. We added this criterion before run 2.
- **Precondition (not a pass criterion)**: whole-neuron mean ablation must give mean KL of at least 0.01 nats on A tokens and on B tokens. A neuron with no output effect cannot test the claim.

## Method

1. **Data.** WikiText-103 train, about 1M tokens in windows of 128 tokens. We split the windows 80/20 by document into a fit set and a test set.
2. **Hits.** The top 2,000 positive pre-activations of the reader on the fit set.
3. **Hit vectors.** For each hit, the vector of its 3,099 writer contributions.
4. **Modes.** We cluster the hit vectors. The similarity is a weighted Jaccard score, with positive and negative contributions kept apart. A density-peak forest links each hit to a nearby denser hit. Each tree of links is a mode. Modes A and B are the two largest trees.
5. **Writer sets.** The writer set of mode A is the smallest set of writers that covers 90% of the mean positive contribution of A's hits. The same rule gives the writer set of B.
6. **Test tokens.** The top 2,000 positive pre-activations on the test set. Each test token takes the mode of its nearest fit hit.
7. **Ablation.** We mean-ablate the contributions of one writer set, only inside the reader's pre-activation. The edit flows forward through this one neuron. All other model parts see the clean values.
8. **Measure.** KL per test token, then the mean over A tokens and over B tokens.
9. **Function overlap.** For each test token we take the 20 vocabulary tokens whose log-probability drops most under the ablation. Function overlap is the mean Jaccard score of these sets. The Jaccard score is the size of the intersection divided by the size of the union. We compare A-ablation on A tokens with B-ablation on B tokens. The baseline is the same score between two random halves of the A tokens under A-ablation.

**Control.** The planned control was a random writer set of the same size, matched on total contribution within 10%. It was infeasible: 0 of 2 seeds on neuron 2730 came within 10%. Before any run 2 metric was seen, shuffled modes replaced it. We split the fit hits at random into two groups with the sizes of A and B. Then we repeat steps 5 to 9. This removes one false explanation: that any split of the hits gives the same selectivity. The old control could not test that.

**Candidate choice.** Run 1 used 10 random layer-1 neurons: 957, 1449, 2525, 106, 2912, 1568, 442, 2314, 2914, 765. Run 2 ranked all 3,072 layer-1 neurons by a first-order estimate of mean-ablation damage. The estimate is the mean over tokens of |(mean activation minus activation) times the loss gradient on the activation|. Run 2 screened neurons in that order, against the precondition.

Exact settings:

- Model: GPT-2 small, layer 1 MLP neurons, pre-GELU, positive pole.
- Hits: top 2,000 on fit. Test tokens: top 2,000 on test.
- Mode size rule: a neuron qualifies with two modes of at least 10% of hits.
- Writer set cover: 90% of mean positive contribution.
- KL floor: 0.01 nats on both mode token sets.
- Function overlap: top 20 vocabulary tokens per test token.
- Shuffled control: 20 seeds.
- Run 2 screening cap: 30 minutes.

## Results

### Random layer-1 neurons have almost no output effect (run 1)

Run 1 stopped at the precondition, so it did not test the claim. The writer sum check passed: contributions plus bias matched the hooked pre-activation with a maximum error of 5.7e-06. 7 of 10 random neurons had two modes of at least 10%. Whole-neuron mean ablation gave mean KL from 0.0001 to 0.0029 nats on their mode tokens. All values are under the 0.01 floor, so no selectivity was computed.

### Real modes are no more selective than shuffled modes (run 2)

Run 2 screened 70 neurons in rank order before the 30-minute cap. 7 passed the precondition: 2882, 824, 79, 2730, 1823, 278, 675. The selectivity rule failed on 7 of 7. The function overlap rule passed on 3 of 7 (824, 79, 1823), but shuffled modes passed on the same neurons.

![Per-neuron selectivity and function overlap for real and shuffled modes](images/gpt2-mode-ablation_selectivity.png)

*Left and middle: selectivity of mode A and of mode B for each neuron. Blue dots show real modes. Orange bars show the range over 20 shuffled splits. Only neuron 79 mode A passes the line at 3, and its shuffled range passes it too. Right: function overlap divided by the within-mode baseline (derived ratio). Real and shuffled values sit together, on the same side of the 0.5 line for every neuron.*

Read the figure per row: a real result counts only if the blue dot sits far from the orange marks. On every neuron, the blue dot is inside the shuffled range or next to it. Neuron 278 mode A is the largest gap: 1.52 against a shuffled range of [1.29, 1.36]. It still fails the 3x rule.

| Neuron | Writers in set A | Writers in set B | Selectivity A, real | Selectivity A, shuffled median | Selectivity B, real | Selectivity B, shuffled median |
|---|---|---|---|---|---|---|
| 2882 | 480 | 438 | 0.94 | 0.99 | 0.98 | 1.01 |
| 824 | 691 | 734 | 2.08 | 2.18 | 0.46 | 0.46 |
| 79 | 680 | 708 | 3.38 | 3.34 | 0.27 | 0.30 |
| 2730 | 596 | 596 | 0.80 | 0.80 | 1.22 | 1.24 |
| 1823 | 724 | 723 | 0.86 | 0.86 | 1.17 | 1.17 |
| 278 | 759 | 704 | 1.52 | 1.33 | 0.71 | 0.76 |
| 675 | 832 | 802 | 0.79 | 0.79 | 1.25 | 1.26 |

Values come from `playground/mode_ablation/run_c11_measure.log`, rounded to two decimals. Selectivity is a ratio of two mean KL values, so it has no unit. Real and shuffled selectivity differ by at most 0.19 (neuron 278, derived).

### Writer sets are large and shared

Each writer set holds 438 to 832 of the 3,099 writers. The sets of A and B share most members: 495 of 596 on neuron 2730. So 90% of one mode's input needs hundreds of writers, and two modes draw on mostly the same writers.

## Worked example

Neuron 79 is the one case where real selectivity passes the line at 3. We follow it step by step.

1. Whole-neuron mean ablation gives mean KL 0.163 nats on A tokens and 0.052 nats on B tokens. Both pass the 0.01 floor.
2. Mode A has 975 test tokens and mode B has 136.
3. Removal of A's 680 writers gives mean KL 0.434 nats on A tokens and 0.129 nats on B tokens.
4. Selectivity(A) is 0.434 / 0.129 = 3.38 (computed from unrounded KL values). This passes the line at 3.
5. 20 shuffled splits give a median selectivity(A) of 3.34, range [3.27, 3.46]. The rule needs at least 3 x 3.34 = 10.0 (derived). So A fails.
6. Removal of B's 708 writers gives selectivity(B) 0.27. B tokens take less damage than A tokens, against the hypothesis.

The high selectivity of A comes from the token sets, not from the mode partition. A random split of the hits with the same sizes gives nearly the same value.

Neuron 278 is the case that goes most against this. Removal of A's 759 writers gives mean KL 0.0172 nats on A tokens and 0.0113 nats on B tokens. Selectivity(A) is 1.52, and the shuffled range is [1.29, 1.36]. Real modes beat all 20 shuffled splits here, by 0.19 over the median (derived). Selectivity(A) still sits far below 3, and selectivity(B) is 0.71 against a shuffled median of 0.76. So real modes add a small effect on one neuron and none on the other six.

## What this means

The functional form of the mode claim is false for single neurons. A neuron writes its activation times one fixed output vector. Any input ablation reaches the output only through that one number per token. So any split of the hits gives similar downstream effects, and run 2 agrees: real and shuffled selectivity differ by at most 0.19. The same argument applies to the per-mode damage analysis of Goodfire (an interpretability company whose posts make a similar mode claim; see `docs/thesis/cammarata.md`). Per-mode damage says where damage falls, not that modes are separate mechanisms.

Modes can still explain why a neuron fires. [Exp-mode-compactness](Exp-mode-compactness) tests that next. Writer input into layer 1 is dense, and [Exp-net-fidelity](Exp-net-fidelity) measures how many writers each single hit needs. Run 1 also showed that the 7 measured random layer-1 neurons have almost no output effect. So later runs choose neurons by estimated damage.

## Limits

- Only 70 of 3,072 neurons were screened in run 2. Neurons past rank 70 were not tested. The 7 tested neurons rank high by estimated damage, so they do not represent a random layer-1 neuron.
- The function overlap scores are very small. Real overlap is 0.0008 to 0.0050 and the within-mode baseline is 0.0017 to 0.0146 (Jaccard). Two sets of 20 tokens from a large vocabulary rarely overlap, so this test has low resolution.
- The structural argument is a derivation, not a measurement. Run 2 tests it only on 7 neurons.
- One model, one layer, positive pole only.
- The planned control was replaced by shuffled modes. The change was recorded before any run 2 metric was seen.
- Modes come from writer contributions. So selectivity can pass from input separation alone. The shuffled control guards this.
- The structural argument covers MLP neurons, which write one fixed vector. It does not cover attention heads.
- The engineer (PJ) fixed the thresholds on 2026-11-15 without review by the researcher Hariom.

## Run details

- Date: 2026-11-15 (ledger C10 and C11).
- Hardware: the spec plans a Mac (MPS, Apple GPU backend). Both run logs print the device as `mps`, which supports this. Chip and memory are not recorded.
- Wall time, as printed in notebook output (not independently timed): run 2 screening cell 27 min 34 s (`run_c11.log`), stopped by the 30-minute cap. The measure step took 24 min 28 s for 7 neurons (`run_c11_measure.log`). Run 1 total wall time is not recorded.
- Ledger ids: C10 (run 1), C11 (run 2).
- Spec: `docs/implementation/mode_ablation/README.md`.
- Notebooks: `docs/implementation/mode_ablation/mode_ablation.ipynb` (run 1), `docs/implementation/mode_ablation/mode_ablation_c11.ipynb` (run 2). Copies are in `experiments/mode_ablation/`.
- Code and logs: `playground/mode_ablation/` (`cells.py`, `cells_c11.py`, `run.log`, `run_c11.log`, `run_c11_measure.log`, results in `c11_results/`). The writer split code is in the notebook, not in `src/neural_interp/`.
- Figure script: `playground/mode_ablation/plot_wiki_c11.py`.
- Run doc: none. This early run has no file in `docs/thesis/runs/`. The ledger and `docs/thesis/gpt2_writer_runs.md` are the sources.
