# Exp-top-writers-kl

## Goal

Goodfire keep the top 320 of 4,096 routed neurons per token in Qwen3.6-35B-A3B. They report KL 0.140, against loss 4.2 for a random 64. We wanted the same kind of causal number for our writer-level splits. This experiment was planned and never run.

## Hypothesis

The top writers into a reader carry almost all of its function.

## Setup

- Metric: KL of the model output on held-out text when only the top k writers per reader are kept and the rest are mean-ablated.
- Control: k random writers, and the bottom k writers.
- Threshold: never agreed.
- Model, data, n, seeds: not fixed.

## Implementation

Not built.

## Results

Not run. The only numbers are Goodfire's: KL 0.140 for top 320 of 4,096, loss 4.2 for random 64.

## What we learned

Nothing from a run. Later results suggest the plan would be hard in GPT-2. Writer-level input is dense: 90% of a mode's mass needs hundreds of writers ([Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation), [Exp-mode-compactness](Exp-mode-compactness)). Per-hit writer sparsity was measured instead in [Exp-net-fidelity](Exp-net-fidelity) and [Exp-sparse-neuron-census](Exp-sparse-neuron-census).
