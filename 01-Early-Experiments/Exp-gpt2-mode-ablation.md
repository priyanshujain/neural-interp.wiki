# Exp-gpt2-mode-ablation

This page merges ledger C10 and C11. C11 is run 2 of C10 with a new candidate rule and a new control.

## Summary

- What: ablate the writers of one mode of a GPT-2 layer-1 neuron, and check that only that mode's tokens are hurt.
- Verdict: run 1 never tested the claim. Run 2 failed 7 of 7 neurons, and real modes equal shuffled modes.
- Lesson: a neuron writes `act * W_out`, so its modes cannot have separate downstream functions.

Status: refuted (C11). C10 stays planned: run 1 did not test it. Ledger: C10, C11. Round: pre-program (GPT-2 writer runs). Date: 2026-11-15.

## What we set out to do

The fair test of the thesis is an MLP neuron in a real LLM ([Exp-gemma-embedding-dims](Exp-gemma-embedding-dims)). If modes are real units, each mode should have its own function. This was the first causal test of the (neuron, mode) claim.

## Hypothesis

C10, pre-registered: "if modes are real units, removal of the writer contributions of mode A raises KL on tokens where mode A is active, and not on tokens where mode B is active."

C11 added a second test, fixed before the run: "one mode, one function". Function overlap across modes must be at most half of the within-mode baseline.

## Experiment design

- Model: GPT-2 small, layer 1 MLP neurons, pre-GELU, positive pole.
- Data: WikiText-103 train, 1M tokens in windows of 128, split 80/20 by document into fit and test.
- Writers: 3,099 (token and position embeddings, 24 heads, 3,072 layer-0 MLP neurons, one constant).
- Hits: top 2,000 positive pre-activations on fit. Test tokens: top 2,000 on test, assigned to the nearest fit mode.
- Modes: sign-split weighted Jaccard, density-peak forest, soft membership. A and B are the two largest trees.
- Writer sets: `S_A` is the smallest set that covers 90% of mode A's mean positive mass.
- Metric 1: `selectivity(A) = mean KL on T_A / mean KL on T_B` after ablation of `S_A`.
- Metric 2 (C11): top 20 vocabulary tokens by log-prob drop per test token. Function overlap is the mean Jaccard of these sets between A-ablation on T_A and B-ablation on T_B. Baseline: two random halves of T_A.
- Precondition: whole-neuron mean ablation gives mean KL of at least 0.01 nats on T_A and T_B.
- Threshold: selectivity at least 3 for A and B, and at least 3 times the control median. Function overlap at most half the within-mode baseline.
- Run 1 candidates: 10 random layer-1 neurons.
- Run 2 candidates: all 3,072 ranked by first-order damage, screened in rank order.
- Control, planned: random writer set of size |S_A| matched on mass within 10%, 20 seeds. Control, used in C11: shuffled modes, 20 seeds.

## Implementation

With LayerNorm scale frozen, `pre = b_in + sum_w c_w`, `c_w = (W_in[r] * gamma) · center(out_w) / sigma`. The ablation edits only the reader: `pre' = pre - sum_{w in S} (c_w - mean_c_w)`. The edit flows forward through this one neuron. KL compares the edited and clean next-token distributions.

First-order damage (C11 ranking): mean over tokens of `|(mean_act - act) * dL/dact|`, from one backward pass per window.

Shuffled-mode control: split fit hits at random into two groups with the sizes of A and B. Build `S_A'` and `S_B'` by the same 90% rule. Run both metrics on the same T_A and T_B.

- Spec: docs/implementation/mode_ablation/README.md.
- Notebooks: docs/implementation/mode_ablation/mode_ablation.ipynb (C10), docs/implementation/mode_ablation/mode_ablation_c11.ipynb (C11). Copies in experiments/mode_ablation/.
- Writer split code lives in the notebook, not in `src/neural_interp/`.
- Compute: Mac (MPS), per the spec.

## Results

Run 1 (C10), stopped at the precondition:

| Check | Result |
|---|---|
| Writer sum max error | 5.7e-06 (pass) |
| Neurons with two modes of at least 10% | 7 of 10 |
| Whole-neuron mean KL on mode tokens | 0.0001 to 0.0029 nats, all under the 0.01 floor |
| Selectivity | not computed |

Run 2 (C11):

| Test | Result |
|---|---|
| Neurons screened (30-minute cap) | 70 |
| Neurons that passed the precondition | 7: 2882, 824, 79, 2730, 1823, 278, 675 |
| Selectivity threshold | fails on 7 of 7 |
| Function overlap threshold | passes on 3 of 7 (824, 79, 1823), but shuffled modes pass equally |
| Neuron 79 example | sel(A) 3.38, shuffled 3.34 |
| Writer set sizes | 438 to 832 writers each |
| Overlap of S_A and S_B on 2730 | 495 of 596 shared |

On every neuron, real selectivity and overlap lie inside or next to the shuffled range.

## Deviations and bugs

- Run 1: random layer-1 neurons barely affect the output. The claim was not tested. Run 2 became a new entry.
- Run 2: screening stopped at a 30-minute cap after 70 neurons. Recorded before the measure step.
- Amendment before any C11 metric was seen: the random-writer control is infeasible. No random set of size |S_A| came within 10% of S_A's mass (0 of 2 seeds on neuron 2730). Shuffled modes replaced it.
- Caveat recorded before the run: modes are clustered by writer contributions, so selectivity can pass from input separation alone.

## What we learned

- The functional form of the mode claim is false for single neurons. A neuron writes `act * W_out`. Any input ablation reaches the output only through the scalar `act` per token. So any hit partition gives the same downstream effects.
- This also applies to Goodfire's per-mode damage. It says where damage falls, not that modes are separate mechanisms.
- Modes can only explain why a neuron fires.
- Writer-level input into layer 1 is dense: 90% of a mode's mass needs hundreds of writers.
- Most random layer-1 neurons have almost no causal effect, so candidates must be chosen by effect.

## Follow-ups

- Modes as an input explanation: [Exp-mode-compactness](Exp-mode-compactness).
- Writer sparsity per hit: [Exp-net-fidelity](Exp-net-fidelity).
- Round 1 review later counted this as a supported finding: one output channel per neuron, with the C11 shuffled control.
- Head modes, where the argument does not apply, were tested later (ledger C27).
