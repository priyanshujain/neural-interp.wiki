# Exp-hadamard-residual-cut

## Goal

The mixed4e:55 method uses a Hadamard vector over upstream channels ([Exp-mixed4e-55-modes](Exp-mixed4e-55-modes)). The plan for LLMs was the same vector over residual dimensions. Hariom's notes proposed to keep only the large terms.

## Hypothesis

Large entries of a reader's Hadamard vector over residual dimensions carry the signal. Take an elbow or a 90% cumulative cut over the per-dimension terms `w_i * x_i`, and keep the large terms.

## Setup

No run. We checked the claim by argument. A rotation of the residual stream, folded into writers and readers, keeps the model the same. It changes which per-dimension terms are large. So the cut depends on an arbitrary basis.

## Implementation

The replacement split, used in all later GPT-2 runs: `act_writer * (W_out[:, writer] · W_in[reader, :])`. With LayerNorm scale frozen, the reader's pre-activation is `pre = b_in + sum_w c_w`, with `c_w = (W_in[r] * gamma) · center(out_w) / sigma`. Each `c_w` is basis-free. Goodfire uses the same split (docs/thesis/cammarata.md).

- Docs: docs/implementation/mode_ablation/README.md.
- Compute: none.

## Results

No numbers. The claim fails by construction, so we dropped it.

## What we learned

A per-dimension cut over the residual stream measures the basis, not the model. Gemma embedding axes are privileged ([Exp-gemma-embedding-dims](Exp-gemma-embedding-dims)), but that does not carry over to the residual stream. Split a reader's input by upstream writer instead, which is the same in every basis. All later writer-level runs use this split, starting with [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation).
