# Exp-second-model-ioi-neurons: IOI neurons in GPT-2 medium (second_model part 2)

## Summary

- What: we tested if the round-3 IOI neuron result replicates in GPT-2 medium, with gender-controlled selection.
- Verdict: fails its rule. 5 of 10 candidates pass B1 (8 needed). B2 passes.
- Lesson: S2 duplicate-name neurons exist in medium, but the run changed model and selection method at once.

Status: partly supported | Ledger: C38 | Round: 4 | Date: 2026-11-16

Part 1 of second_model (low activations in GPT-2 medium) is on its own page in the low-activation folder.

## What we set out to do

Review round 3, item 2, asked if the strongest round-3 results hold in a larger model. Round 3 (ioi_neurons_seeds, C34) found causal IOI neurons in GPT-2 small. It also found post hoc that some of them read gender. So selection here uses same-gender prompts only.

## Hypothesis

Pre-registered:

- B1 (per candidate): sign(score) times e at least 0.02 and above the p99 of |e| of 100 random neurons.
- B2 (positive set): e at least 0.10, lower CI above 0, above the p95 of matched random sets.
- Replication: at least 8 of 10 pass B1, and B2 passes.
- Gender neuron: sign(score) times (e_opp minus e_same) lower CI above 0, and |e_same| at most 0.25 times |e_opp|.
- Expectation, not a threshold: gender-controlled selection gives few or no gender neurons.

## Experiment design

- Model: GPT-2 medium (24 layers).
- Data: ioi_neurons_seeds templates (8 templates, ABBA and BABA, 16 groups), 30 names.
- Selection: same-gender prompts, seed 0, 30 per group (480 prompts).
- Held-out test: same-gender, seeds 1 to 3, 48 groups, 720 prompts.
- Gender test: mixed prompts, seeds 1 to 3, 1,440 prompts.
- Selection method: AtP, score `(a - abc_mean) * dLD/da`, all neurons at END, S2, S1+1. Top 10 by |score|.
- Intervention: mean ablation to the group ABC mean. `e = (LD_clean - LD_ablated) / LD_clean`.
- Controls: 100 random same-layer neurons (torch seed 0), 100 matched random sets (seed 1).
- Statistics: 10,000 bootstrap resamples, seed 0.

## Implementation

AtP replaced GW-LN, because the GW-LN code is written for GPT-2 small. Output tokens and WikiText-103 top contexts were read for each candidate.

- Code: playground/second_model/ioi.py, analyze_ioi.py, make_ioi_nb.py
- Outputs: playground/second_model/ioi_out/, figdata/ioi_summary.json, ioi_medium.npz, reading.json, contexts.json
- Notebook: experiments/second_model/second_model_ioi.ipynb
- Compute: Mac MPS, about 2 h 45 min. The low-activation part used Colab (about 1.1 units, L4).

## Results

Mean clean LD 3.17 on selection and on held-out test.

| neuron | position | AtP prediction | e [CI] | B1 |
|---|---|---|---|---|
| L10 n1028 | S2 | +0.202 | +0.097 [0.070, 0.127] | pass |
| L10 n882 | S2 | -0.183 | -0.091 [-0.119, -0.065] | pass |
| L7 n2014 | S2 | +0.122 | +0.016 [0.011, 0.021] | fail |
| L13 n3806 | END | -0.118 | -0.096 [-0.126, -0.069] | pass |
| L7 n1015 | S2 | -0.110 | +0.005 [0.003, 0.008] | fail (sign) |
| L13 n1238 | END | +0.099 | +0.092 [0.065, 0.120] | pass |
| L10 n2673 | S2 | +0.065 | +0.004 [0.003, 0.005] | fail |
| L9 n367 | S2 | +0.059 | +0.025 [0.021, 0.030] | pass |
| L8 n2667 | S2 | +0.058 | +0.002 [-0.002, 0.006] | fail |
| L10 n3039 | S2 | +0.052 | +0.006 [0.000, 0.012] | fail |

| set | e [CI] | random p5, p95 |
|---|---|---|
| 6 positive | +0.194 [0.151, 0.239] | -0.002, +0.003 |
| 4 negative | -0.236 [-0.307, -0.168] | -0.001, +0.001 |
| all 10 | +0.049 [0.036, 0.062] | -0.002, +0.002 |

- B1: 5 of 10. The replication rule fails.
- B2 passes.
- AtP overpredicts: e is 0.43 to 0.93 of the prediction for passing neurons, 0.03 to 0.13 or wrong sign for failing ones.
- Gender test: no candidate is a gender neuron. L10 n1028 e is 0.070 on opposite-gender and 0.102 on same-gender prompts. Clean LD is 3.81 on opposite-gender and 3.24 on same-gender prompts.
- Eight of 10 candidates fire at S2 only. WikiText top contexts of L10 n1028 are repeated surname pieces, for example "Moor[[craft]] and McLaughlin" (5.29). They read as duplicate-token neurons.

## Deviations and bugs

1. The pre-registered score sign conflicted with its stated meaning. The code used `(a - abc_mean) * dLD/da`.
2. Each group has its own generator, `default_rng(1000 * seed + group)`, plus 500 for the mixed set.
3. Colab spend was shared with another agent. The balance fell from 194.11 to 191.57. This run's share is about 1.1 units (estimate).
4. IOI ran as a detached script. The notebook reloads its checkpoints.
5. Selection used AtP, not GW-LN. So the run changed model and selection method at the same time.

## What we learned

A small set of MLP neurons still carries a large share of IOI in GPT-2 medium (19% and -24%). The main class is the same as in small: S2 neurons that fire on the repeated name. The rule failed, likely because AtP overestimates 5 neurons. This cause was not tested. The model also showed a 0.56 LD gain on mixed-gender prompts that these neurons do not carry. This was a first sign that GPT-2 medium handles gender differently.

## Follow-ups

- [Exp-gender-names-models](Exp-gender-names-models): STD selection in GPT-2 medium, still no gender neuron (M2 fails).
- [Exp-gender-medium-heads](Exp-gender-medium-heads): the GPT-2 medium gap is a readout effect.
