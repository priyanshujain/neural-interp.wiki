# Exp-gender-mechanism: where the MIX minus SAME gap lives in GPT-2 small

## Summary

- What: we located the gender gap with S-swap and IO-swap activation patching, mean ablation and attention reads.
- Verdict: partly supported. P2 and P3 pass, P1 and P4 fail.
- Lesson: the gender signal is not in 2 neurons; it flows through S-inhibition heads and head 9.7 to L11 n2926.

Status: partly supported | Ledger: C39 | Round: 5 | Date: 2026-11-16

## What we set out to do

[Exp-ioi-gender](Exp-ioi-gender) found clean LD 3.814 on MIX and 2.802 on SAME. Two named neurons held only a small part of this gap. Review round 4, item 1, asked which components carry the gender signal.

## Hypothesis

Pre-registered tests:

- P1: the 6 gender neurons jointly explain less than half of G_S.
- P2: the name-mover class (9.6, 9.9, 10.0) carries gender signal.
- P3: name movers read gender. Their summed END attention to S2 is lower in Sn than in Sg (mean at most -0.01, CI upper bound below 0).
- P4: the direct path from the name embeddings carries gender signal.

The graph node choice is post hoc by the pre-registered rule.

## Experiment design

- Model: GPT-2 small. ioi_gender prompts, seeds 1 to 3, 72 groups, 2,160 MIX prompts.
- Counterfactuals per prompt x (IO a, S b): Sg (S becomes a name of the gender of a), Sn (S becomes a new name of the gender of b), Ig and In for IO. Generator `default_rng([seed, group, 77])`.
- Gap: `G_S = mean LD(Sn) - mean LD(Sg)`, own tokens.
- Patch effect: `Delta_c = LD(x, c from Sn) - LD(x, c from Sg)`, with the tokens of x. `share_c = Delta_c / G_S`.
- Components: 6 neurons, 144 heads, MLP layers (all, END, S2), Wang classes, all heads, all MLPs, the name embedding, and the direct OV path.
- Mean ablation on SAME and MIX test sets, with absolute drops in logits.
- Carrier rule: share at least 0.05 and lower CI bound above 0.
- Statistics: 10,000 bootstrap resamples over 72 groups, seed 0.

## Implementation

Names are single tokens, so counterfactuals replace token ids in place. Each component is patched from the Sn run and from the Sg run, and the two LDs are compared. The direct path sends the embedding difference through each head OV circuit with attention and LayerNorm of x fixed. A graph uses mediated edges: `Delta_c - Delta_c(d frozen)`.

- Code: playground/gender_mechanism/gm.py, ma.py, gm_graph.py, analyze.py, analyze_ma.py, analyze_graph.py, examples.py, make_nb.py
- Outputs: playground/gender_mechanism/out/, outm/, outg/, figdata/
- Notebook: experiments/gender_mechanism/gender_mechanism.ipynb
- Compute: Mac (MPS). Colab 0 units.

## Results

G_S = 1.018 [0.948, 1.090] logits. G_I = 0.997 [0.927, 1.067]. The unpaired gap reproduces (1.012).

| component | Delta (logits) | share of G_S |
|---|---|---|
| S name embedding | 0.701 [0.621, 0.781] | 0.739 [0.646, 0.833] |
| all 12 MLP layers | 0.892 [0.815, 0.967] | 0.956 [0.851, 1.065] |
| L11 n2926 END | 0.979 [0.935, 1.021] | 1.075 [0.974, 1.181] |
| L5 n1319 S2 (S2 only) | 0.457 [0.438, 0.477] | 0.490 [0.453, 0.531] |
| 6 neurons together | 1.349 [1.292, 1.406] | 1.471 [1.340, 1.609] |
| MLP0 at S2 (S2 only) | 2.446 [2.329, 2.564] | 2.637 [2.412, 2.880] |
| MLP0, all positions | 0.578 [0.501, 0.654] | 0.593 [0.515, 0.671] |
| MLP11 at END | 0.577 [0.546, 0.607] | 0.633 [0.571, 0.698] |
| head 9.7 | 0.746 [0.700, 0.795] | 0.802 [0.730, 0.882] |
| head 8.10 | 0.643 [0.608, 0.677] | 0.691 [0.631, 0.756] |
| S-inhibition class | 1.684 [1.591, 1.777] | 1.801 [1.652, 1.961] |
| name movers (9.6, 9.9, 10.0) | 0.172 [0.153, 0.192] | 0.185 [0.161, 0.210] |
| negative name movers | -0.299 [-0.331, -0.263] | -0.320 [-0.367, -0.271] |
| direct path | -0.039 [-0.042, -0.037] | -0.042 [-0.046, -0.038] |

Shares do not add. Single-head shares sum to 2.633 and single MLP shares to 2.480. 50 components pass the carrier rule.

Mean ablation: the 6 neurons give a gap share of 0.612 [0.495, 0.779], median 0.462. L11 n2926 drops LD by 0.270 on MIX and -0.002 on SAME.

Attention at END: name movers attend to S2 less in MIX by -0.015 [-0.019, -0.012]. They attend to IO more by +0.182 [0.173, 0.192].

| test | result | pass |
|---|---|---|
| P1 | joint share 1.471, mean-ablation share 0.612 | fail |
| P2 | name movers 0.185 [0.161, 0.210] | pass |
| P3 | -0.015, CI upper -0.012 | pass (small effect) |
| P4 | direct path -0.042 | fail |

## Deviations and bugs

- A star import replaced a path variable. The first 8 groups and 41 mean-ablation files went to playground/ioi_neurons_seeds/out*. They were moved, and the path was fixed.
- After group 1 0, LD is a dot product with the IO and S unembedding rows. It matched the old code with max difference 0.0.
- graph.py was renamed gm_graph.py because of a module name clash.
- Found after the run: an S2-only patch gives S1 and S2 different genders. So S2-only shares mix gender with a S1/S2 mismatch. MLP0@S2 2.637 is an artefact. [Exp-gender-paths](Exp-gender-paths) fixed this.

## What we learned

The gap enters at the S name tokens (MLP0 and the embedding). It passes through S-inhibition heads 8.10, 7.3, 7.9 and head 9.7. It reaches L11 n2926 and MLP11 at END. Name movers read gender as more attention to IO, not as less attention to S. This corrects [Exp-ioi-gender](Exp-ioi-gender): the Wang head set is the same, but heads in it carry gender. Single-component patch shares exceed 1 and do not add, so they rank components but do not split the gap.

## Follow-ups

- [Exp-gender-paths](Exp-gender-paths): S1+S2 joint patches, path patching, joint-patch curve.
- [Exp-gender-heads-reconcile](Exp-gender-heads-reconcile): one rule for gender heads.
- [Exp-gender-medium-heads](Exp-gender-medium-heads): the same design in GPT-2 medium.
