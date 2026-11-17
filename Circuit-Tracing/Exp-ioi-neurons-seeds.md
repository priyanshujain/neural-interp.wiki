# Exp: ioi_neurons_seeds

## Goal

This experiment asks two things. First, are the MLP neurons at the top of the IOI writer graph in [Exp-global-walk-ioi](Exp-global-walk-ioi) causal? Second, do the IOI and induction conclusions of [Exp-global-walk-ioi](Exp-global-walk-ioi) and [Exp-global-walk-induction](Exp-global-walk-induction) survive new seeds and held-out splits?

## Hypothesis

Part A: the positive-score candidates are causally needed for IOI. Mean ablation of each alone, and of the positive set, lowers LD more than matched random neurons.

- A1 (per neuron): sign(score) times e at least 0.02, and above the p99 of |e| over 100 random neurons.
- A2 (6 positive neurons together): e at least 0.10, CI lower bound above 0, above the p95 of 100 random sets.

Part B: "holds" rules I1 to I5 (IOI), J1 to J3 (attn-only-2l), K1 to K4 (GPT-2 induction). Each rule must hold in every seed.

## Setup

- Model: GPT-2 small; attn-only-2l for J tests.
- IOI data: seeds 1, 2, 3. Per group: 15 fit, 15 test, 40 ABC prompts. 48 groups, 720 test prompts. The source experiment used seed 0, so Part A data is held out.
- Induction data: RR fit and test pairs (2, 3), (4, 5), (6, 7).
- Candidates: top 10 (layer, neuron, role position) by |summed GW-LN score| from the seed-0 arrays of [Exp-global-walk-ioi](Exp-global-walk-ioi).
- Part A metric: `e = (LD_clean - LD_ablated) / LD_clean`, mean over 48 groups.
- Controls: 100 random neurons per candidate (same layer and position, seed 0); 100 matched random sets (seed 1).
- Part B: GW, GW-LN, AtP, EAP-IG, LOC as in [Exp-global-walk-ioi](Exp-global-walk-ioi), fit on fit prompts, F on test prompts. Random 5 draws (IOI), 30 draws (GPT-2 induction). These are fewer random draws than the source experiments.
- Bootstrap: 10,000 resamples over groups (IOI), 1,000 over sequences (induction), seed 0.

## Implementation

Part A replaces a neuron's GELU output at its role position with the group's ABC mean there. Attention and LN stay live. Secondary: ablation at all positions. The neuron read uses 200,000 WikiText-103 validation tokens for top contexts, and `W_out[n]` times ln_f weight times `W_U` for output tokens. A split of neuron effects by name gender (`gender.py`) was added post hoc, after a read of the outputs of L11 n2926.

Part B reuses playground/global_walk_ioi/gw.py and playground/global_walk_induction/attn.py, gpt2.py. It adds GW-sum: for each head, the sum of |grad| over every edge where it is writer or reader.

Code: playground/ioi_neurons_seeds/common.py, parta.py, analyze_a.py, read.py, gender.py, runb_ioi.py, analyze_b.py, runb_attn.py, runb_gpt2.py, analyze_ind.py, rerank_r2.py, make_nb.py, candidates.json. Figure data: playground/ioi_neurons_seeds/figdata/. Notebook: experiments/ioi_neurons_seeds/ioi_neurons_seeds.ipynb.

Compute: Mac.

## Results

### Part A: IOI writer neurons

Mean clean LD 3.22. The AtP prediction column uses this pooled clean LD of the new test prompts. The source score column comes from [Exp-global-walk-ioi](Exp-global-walk-ioi).

| Neuron | Position | Source score | e [95% CI] | Control p99 | AtP prediction | A1 |
|---|---|---|---|---|---|---|
| L6 n330 | S2 | +4.96 | +0.083 [0.078, 0.088] | 0.0075 | +0.096 | pass |
| L5 n1864 | S2 | -4.19 | -0.062 [-0.081, -0.044] | 0.0034 | -0.081 | pass |
| L6 n635 | S2 | -3.59 | -0.065 [-0.076, -0.056] | 0.0107 | -0.070 | pass |
| L5 n64 | S2 | +2.92 | +0.051 [0.040, 0.062] | 0.0029 | +0.057 | pass |
| L5 n1319 | S2 | +2.59 | +0.055 [0.045, 0.067] | 0.0055 | +0.050 | pass |
| L5 n3033 | S2 | -2.42 | -0.036 [-0.048, -0.025] | 0.0041 | -0.047 | pass |
| L5 n477 | S2 | -2.34 | -0.037 [-0.045, -0.029] | 0.0098 | -0.045 | pass |
| L5 n794 | S2 | +2.30 | +0.062 [0.053, 0.073] | 0.0027 | +0.045 | pass |
| L6 n437 | S2 | +1.96 | +0.022 [0.019, 0.025] | 0.0145 | +0.038 | pass |
| L11 n2926 | END | +1.86 | +0.048 [0.037, 0.063] | 0.0011 | +0.036 | pass |

| Set | e [95% CI] | Random sets p5, p95 |
|---|---|---|
| 6 positive | +0.288 [0.252, 0.326] | -0.007, +0.002 |
| 4 negative | -0.218 [-0.272, -0.167] | -0.002, +0.008 |
| all 10 | +0.106 [0.089, 0.124] | -0.006, +0.008 |
| 6 positive, all positions | +0.305 [0.263, 0.350] | not run |

A1 passes for all 10. A2 passes.

Neuron reading (post hoc gender split):

- L11 n2926 (END) raises " man", " men" and lowers " woman", "Mrs". LD effect +0.260 (IO male, S female, n = 196) and +0.272 (IO female, S male, n = 174). Near zero when names share a gender (+0.001, -0.003).
- L5 n1319 (S2) fires on female names. Largest effect +0.455 when IO is female and S male, -0.024 when both are female.
- L6 n330, L5 n1864, L6 n635 fire on the second copy of a rare name token. L6 n330 has a gender-independent effect (+0.21 to +0.34 LD in all four cells). L5 n794 is also gender independent (+0.17 to +0.21).

### Part B: IOI, 3 seeds

F_mean on test prompts, pooled over 48 groups:

| Method | 1% | 2% | 5% | 10% | abs(1 - F) at 5% |
|---|---|---|---|---|---|
| GW | 0.144 | 0.206 | 0.544 [0.42, 0.66] | 0.783 | 0.465 |
| GW-LN | 0.423 | 0.779 | 1.081 [1.05, 1.12] | 1.054 | 0.117 [0.093, 0.142] |
| AtP | 0.276 | 0.623 | 0.980 [0.86, 1.06] | 0.986 | 0.167 [0.100, 0.272] |
| EAP-IG | 0.587 | 0.998 | 1.143 [1.09, 1.19] | 1.060 | 0.177 [0.139, 0.218] |
| LOC | -0.119 | 0.159 | 0.628 [0.48, 0.77] | 0.912 | 0.482 |
| Random | -0.055 | -0.077 | -0.093 | -0.038 | 1.093 |

| Test | Result | Evidence |
|---|---|---|
| I1 GW-LN at least AtP | holds | +0.101 [0.031, 0.210] |
| I2 GW well below AtP | holds | 0.42 to 0.54 below in each seed |
| I3 EAP-IG overshoots | holds | GW-LN minus EAP-IG error -0.060 [-0.094, -0.026] |
| I4 global beats local cut | holds | 9 to 11 heads more; LOC 7 of 26 in each seed |
| I5 equal recall across reads | does not hold | seed 1: GW 16, GW-LN 20 |

### Part B: induction, 3 seed pairs

| Pair | GW-grad KL N = 10, 20, 40 | AtP-edge KL N = 10, 20, 40 | GW-grad@41 minus trivial | A1 GW-grad | A1 AtP-edge |
|---|---|---|---|---|---|
| (2, 3) | 1.435, 0.475, 0.518 | 1.005, 0.526, 0.759 | +0.173 [0.167, 0.180] | fail | fail |
| (4, 5) | 1.400, 0.477, 0.509 | 1.686, 0.587, 0.765 | +0.182 [0.175, 0.190] | fail | pass |
| (6, 7) | 1.460, 0.489, 0.475 | 1.726, 0.608, 0.781 | +0.176 [0.170, 0.183] | fail | pass |

| Pair | Recall k = 20: GW-first, GW-sum, AtP | KL k = 20: GW-first, GW-sum, AtP | AUC GW, AtP-product |
|---|---|---|---|
| (2, 3) | 0.615, 0.577, 0.346 | 3.54, 7.68, 11.37 | 0.934, 0.792 |
| (4, 5) | 0.615, 0.615, 0.346 | 3.00, 5.07, 11.52 | 0.933, 0.798 |
| (6, 7) | 0.615, 0.654, 0.385 | 3.46, 4.27, 12.42 | 0.933, 0.812 |

- J1 holds. J2 holds. J3 does not hold: AtP-edge fails A1 in pair (2, 3) through L0H4.
- K1 holds. K2 does not hold: GW-sum finds 6 previous-token heads over 3 pairs, GW-first 9. K3 holds. K4 holds.

## What we learned

The writer walk points to real causal neurons. The 6 positive neurons remove 29% of LD, against at most 1.2% for random sets. But the prompt set mixes genders at random, and the two most-cited neurons help only through a gender cue. That is a confound in IOI prompt design, found post hoc. [Exp-ioi-gender](Exp-ioi-gender) tests this reading. Most method conclusions survive new seeds. Equal head recall across read directions is seed dependent. AtP-edge passing A1 is seed dependent. Summed-edge ranking does not fix the weak recall of previous-token heads. So first-appearance ranking did not create the induction-head advantage. Held-out AtP (0.980) is higher than the in-sample AtP of [Exp-global-walk-ioi](Exp-global-walk-ioi) (0.870), so the GW-LN gap shrinks.
