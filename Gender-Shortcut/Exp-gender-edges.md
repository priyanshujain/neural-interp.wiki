# Exp-gender-edges: edge-level circuit methods on STD, SAME and MIX

## Goal

The gender result of [Exp-ioi-gender](Exp-ioi-gender) used only gradient node methods from one family. This run adds two edge-level methods: EAP (Syed et al. 2023) and a reduced ACDC (Conmy et al. 2023).

## Hypothesis

Edge-level circuits on STD include more gender-carrying components than circuits on SAME.

- E1: EAP at k 200, paired STD minus SAME gender fraction has a lower CI bound above 0.
- E2: ACDC at tau 0.01, the same test.
- E3: neuron gender-edge fraction, STD minus SAME lower bound above 0 and at least half of the STD value.
- Control: E1 and E2 count only if above the p95 of 1,000 layer-matched random head sets.

## Setup

- Model: GPT-2 small. ioi_gender prompts, seeds 1 to 3, 72 groups, sets STD, SAME, MIX.
- Graph: 161 upstream and 161 downstream nodes, 12,243 edges. Nodes: embedding, 144 heads, 12 MLP layers, and 4 split neurons (L5 n1319, L11 n2926, controls L5 n2047, L11 n1000).
- Edge removal: replace the contribution of u in the input of v with the ABC mean of u.
- EAP: score of edge = `(mean_u - out_u) * dLD/d(input_v)`, summed over positions. k = 50, 100, 200, 500, 1000.
- ACDC: reverse topological order, remove an edge if `d(new) - d(current) < tau`, with `d(C) = |LD(C) - LD_clean| / |LD_clean|`. tau 0.01. STD and SAME use 16 groups (seed 1, groups 0 to 15). MIX uses 3 groups.
- Gender heads: seed-4 data, mean ablation of each head. Rule: paired MIX minus SAME e at least 0.02 and lower CI bound above 0.
- Metrics: gender fraction, neuron gender fraction, F on 15 test prompts, size, Wang recall.
- Statistics: 10,000 bootstrap resamples over groups, seed 0.

## Implementation

A custom edge graph builds each node input as biases plus ABC means plus kept edge deltas. With all edges kept it matches the plain forward (LD 3.75463 against 3.75464). With all edges removed it equals full mean ablation (-0.18980).

ACDC was slow on the Mac CPU (1,200 s to 2,400 s per unit), so it was cut from 24 to 16 groups and the tau sweep (0.003, 0.03) did not run.

- Code: playground/gender_edges/edges.py, runs.py, ge_analyze.py, ge_examples.py, make_nb.py
- Outputs: playground/gender_edges/out/, figdata/
- Notebook: experiments/gender_edges/gender_edges.ipynb
- Compute: Mac only. EAP and head test on MPS, ACDC on CPU in 3 to 5 workers.

## Results

Seven gender heads pass the seed-4 rule: L3H6, L4H3, L5H10, L6H0, L7H3, L9H7, L11H1. L9H7 has MIX minus SAME e 0.057 [0.045, 0.070].

| test | STD | SAME | STD minus SAME | random p95 | pass |
|---|---|---|---|---|---|
| E1 EAP k 200 | 0.1015 | 0.0792 | 0.0224 [0.0171, 0.0278] | 0.0035 | yes |
| E2 ACDC tau 0.01 | 0.1017 | 0.0846 | 0.0170 [0.0047, 0.0286] | 0.0072 | yes |
| E3 EAP neuron | 0.0076 | 0.0019 | 0.0058 [0.0045, 0.0071] (76%) | | yes |
| E3 ACDC neuron | 0.0093 | 0.0024 | 0.0069 [0.0047, 0.0093] (74%) | | yes |

Faithfulness on held-out prompts:

| method, set | abs(1 - F) | edges |
|---|---|---|
| EAP 200, STD | 0.954 [0.907, 1.004] | 200 |
| EAP 200, SAME | 0.969 [0.921, 1.017] | 200 |
| ACDC 0.01, STD | 0.147 [0.094, 0.211] | 367.9 |
| ACDC 0.01, SAME | 0.128 [0.090, 0.170] | 355.6 |

EAP abs(1 - F) is 0.457 to 0.486 even at k 1000.

Fraction of EAP 200 circuits with each edge (STD, SAME, MIX):

- L11 n2926 to logits: 0.806, 0.069, 0.861
- L9H7 to L11 n2926: 0.444, 0.000, 0.944
- L10H9 to L11 n2926: 0.139, 0.000, 0.583

The control neurons are in no circuit. MIX > STD > SAME holds at every k.

![Circuit methods](images/circuit_methods.png)

## What we learned

The shortcut also enters edge-level circuits. The main path is L9H7 to L11 n2926 to logits. EAP top-k circuits are not faithful under mean ablation, so the EAP result is about ranking, not a working circuit. ACDC circuits are faithful and show the same shift. The shift is about 2 percentage points of a circuit.

The gender head list came from relative e, which a lower SAME LD inflates. L5H10 passed on relative e only. This list conflicted with [Exp-gender-mechanism](Exp-gender-mechanism). [Exp-gender-heads-reconcile](Exp-gender-heads-reconcile) sets one head rule: there the EAP shift falls to 0.0136 and the ACDC shift rises to 0.0325. [Exp-gender-paths](Exp-gender-paths) path-patches 9.7 to L11 n2926.
