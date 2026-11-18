# Do a reader neuron's top writers carry almost all of its function?

Status: planned, not run. The experiment asks a causal question: if we keep only a neuron's few largest input sources and remove the rest, does the model's output stay the same? The plan copies a test from Goodfire. On Qwen3.6-35B-A3B, Goodfire kept the top 320 of 4,096 routed neurons per token, and the loss went from 1.886 to only 1.940. No GPT-2 number exists for our version. Later runs on GPT-2 small layer 1 found input spread over hundreds of sources for most neurons. We infer that a small top-writer set would fail there. The ledger decision stays open.

## Background

A transformer layer adds its output to the residual stream, the running vector that every later layer reads. We call a neuron that reads the stream a reader. We call each earlier component that writes into the stream a writer: an MLP (multi-layer perceptron) neuron, an attention head or the embedding. The input of a reader splits into one term per writer. Each term is the writer's activation times the dot product of its output weights with the reader's input weights. With the normalization scale held fixed, this split gives the same terms in every basis of the residual stream. The project uses it because an earlier split over single residual dimensions depends on the basis (claim C8 in our ledger, the project's list of numbered claims, dropped).

KL (Kullback-Leibler divergence) measures how far the edited model's next-token distribution moves from the original. Mean ablation replaces a component's contribution with its mean over a reference text, in place of its real value on the current token. Loss is Goodfire's reported loss for the model. Our notes do not give its unit.

The idea came from Goodfire's post "Neurons as an Interpretable Basis" (Tigges, Kowal, McGrath, Lewis, Cammarata, 10 November 2026), as our notes in `docs/thesis/cammarata.md` record it. Qwen3.6-35B-A3B is a mixture-of-experts model: a router picks some experts per token, and "routed neurons" are the neurons in those experts. Goodfire's numbers:

- Full model (all 4,096 routed neurons kept): loss 1.886.
- Keep the top 320 of 4,096 routed neurons per token (92.2% removed, derived: 3,776 of 4,096): loss 1.940, KL 0.140.
- Keep a random 64: loss 4.214.
- Keep the bottom 448: loss 4.587.

![Bar chart of Goodfire's loss for four conditions](images/top_writers_kl_goodfire_loss.png)

*Goodfire's numbers, not ours: the top 320 neurons keep the loss near the full model, while the random and bottom sets raise it above 4.*

Goodfire keeps the strongest neuron activations per token. Our plan keeps the strongest writers into one reader. These two quantities are related but not the same (our inference, no source states it).

## Question and prediction

Hypothesis (claim C9): for each reader, a small set of top writers carries almost all of its effect on the model output.

- Small output change: KL on held-out text stays small when only the top k writers per reader stay and the rest are mean-ablated. This tests whether the other writers matter for the output.
- Beats random and bottom sets: the same k of random writers, and the bottom k writers, give a larger KL. This removes the explanation that any k writers would do.

The pass threshold was "to agree before the run". No one fixed one.

## Method

Not built. The ledger fixes only the metric and the two controls above. The model, the held-out text, the values of k, the sample size and the seeds were never fixed.

## Results

No results. The ledger status is "planned" and the decision is "open". The draft paper (`docs/draft/paper.md`) also lists C9 as planned.

## Worked example

None. The experiment has no run data.

## What this means

The project never got a causal number for writer-level sparsity. Later GPT-2 small runs measured how many writers a neuron's input needs, and they found it dense for most neurons. The first three used 7 layer-1 neurons (2882, 824, 79, 2730, 1823, 278, 675) and the last used all layer-1 neurons. A mode is a group of one neuron's strong activations that share similar writer contributions.

- [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation) (C11): the writer sets that hold 90% of a mode's input mass have 438 to 832 writers.
- [Exp-mode-compactness](Exp-mode-compactness) (C12): 90% of one activation's positive input needs a median of 483 to 818 of 3,099 writers, depending on the neuron.
- [Exp-net-fidelity](Exp-net-fidelity) (C14): only neuron 1823 reproduces its net input within 10% with a median of at most 50 writers (34).
- [Exp-sparse-neuron-census](Exp-sparse-neuron-census) (C15): 5.2% of 3,039 measured layer-1 neurons (157 neurons) have a median of at most 50 writers.

These results do not test C9 directly. They measure input, not output KL. They suggest that a small top-k writer set would not reproduce most GPT-2 layer-1 neurons (our inference). They say nothing about other layers.

## Limits

- The experiment has no run, so the page gives no evidence for or against the hypothesis.
- All numbers in Background come from Goodfire, through our notes. We did not check them against the post itself.
- Goodfire's control sets (random 64, bottom 448) do not have the same size as the kept set (320). So the comparison does not control for set size (our inference).
- Goodfire's loss scale is not recorded in our notes, so the figure axis has no unit. No saved copy of the Goodfire post exists in the repo to check this.

## Run details

- Status: planned, not run. Run date, hardware and wall time: none.
- Ledger id: C9, in `docs/thesis/ledger.md`.
- Run doc: none. Code, notebook: none.
- Figure script: `playground/top_writers_kl/plot_goodfire_loss.py`.
