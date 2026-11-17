# Exp-hadamard-residual-cut

## Summary

- What: a proposal to cut a reader's per-dimension Hadamard terms over the residual stream at an elbow or 90%.
- Verdict: dropped by argument before any run. The residual stream has no privileged basis.
- Lesson: split a reader's input by upstream writer, which is the same in every basis.

Status: dropped. Ledger: C8. Round: pre-program. Date: 2026-11-14 (Hariom's notes).

## What we set out to do

The mixed4e:55 method uses a Hadamard vector over upstream channels ([Exp-mixed4e-55-modes](Exp-mixed4e-55-modes)). The plan for LLMs was the same vector over residual dimensions. Hariom's notes of 2026-11-14 proposed to keep only the large terms.

## Hypothesis

Large entries of a reader's Hadamard vector over residual dimensions carry the signal. Take an elbow or a 90% cumulative cut over the per-dimension terms `w_i * x_i`, and keep the large terms.

## Experiment design

No run. The claim was checked by argument. A rotation of the residual stream, folded into writers and readers, keeps the model the same. It changes which per-dimension terms are large. So the cut depends on an arbitrary basis.

## Implementation

The replacement split, used in all later GPT-2 runs: `act_writer * (W_out[:, writer] · W_in[reader, :])`. With LayerNorm scale frozen, the reader's pre-activation is `pre = b_in + sum_w c_w`, with `c_w = (W_in[r] * gamma) · center(out_w) / sigma`. Each `c_w` is basis-free. Goodfire uses the same split (docs/thesis/cammarata.md).

- Docs: docs/thesis/ledger.md (C8), docs/implementation/mode_ablation/README.md.
- Compute: none.

## Results

No numbers. The claim fails by construction.

## Deviations and bugs

None. The claim was dropped before any run.

## What we learned

A per-dimension cut over the residual stream measures the basis, not the model. Gemma embedding axes are privileged ([Exp-gemma-embedding-dims](Exp-gemma-embedding-dims)), but that does not carry over to the residual stream. Per-writer splits avoid the problem.

## Follow-ups

- Writer-level splits in [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation) and all later C10 to C19 runs.
- The rotation_basis run (ledger C22) later checked the claim empirically: per-dimension cuts depend on the basis, per-writer cuts do not.
