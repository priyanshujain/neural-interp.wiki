# Methods glossary

These terms are used on the experiment pages. The full project glossary is `docs/thesis/glossary.md` in the repository.

**Hit.** A strong activation of a unit at one input position. Hits are chosen with a cut, for example an elbow (kneedle) or a percentile.

**Hadamard vector.** For one hit, the elementwise product of upstream activations and their attributions, one entry per upstream channel. The original TARA method clusters these vectors. See [Exp-mixed4e-55-modes](Exp-mixed4e-55-modes).

**Writer split.** The input of a reader (a neuron or head) split by upstream writer: `act_writer * (W_out[:, writer] · W_in[reader, :])`. The term is the same in every residual basis, unlike a per-dimension split. See [Exp-hadamard-residual-cut](Exp-hadamard-residual-cut) and [Exp-rotation-basis](Exp-rotation-basis).

**Net-fidelity k.** The number of top writers (by `|d_w|`) that reproduce a hit's mean-baseline pre-activation within 10%, and stay within 10% for every larger k. Low median k means a sparse-input neuron. See [Exp-net-fidelity](Exp-net-fidelity).

**Mode.** A cluster of a unit's hits, built from their input vectors with a density-peak forest. A (unit, mode) pair is the proposed unit of meaning. See [Exp-continuity-modes](Exp-continuity-modes).

**AtP (attribution patching).** A first-order estimate of the effect of a node: the change in the node output times the gradient of the metric. It replaces one patch per node with one backward pass.

**EAP (edge attribution patching).** AtP applied to edges between nodes (Syed et al. 2023). The edge score is the upstream change times the gradient at the downstream input.

**EAP-IG.** EAP or AtP with integrated gradients. In the node gate form, each output becomes `m + g (out - m)`, and the score is the mean of `dLD/dg` over 8 midpoints `alpha = (k + 0.5) / 8`. At alpha 1 this is AtP.

**ACDC.** Automatic circuit discovery (Conmy et al. 2023). It removes edges one at a time and keeps an edge if removal changes the output above a threshold. We used a reduced version. See [Exp-gender-edges](Exp-gender-edges).

**GW (global walk).** A score per writer: the mean over prompts of `center(out_w) . dLD/dresid`, with LN scale and attention patterns frozen. It equals the sum over readers of the edge term times the reader gradient. The round-2 review notes that GW is AtP with frozen parts. See [Exp-global-walk-ioi](Exp-global-walk-ioi).

**GW-LN (frozen-LN AtP, AtP-LN).** The same score with only the LN scale frozen, and live attention. Not pre-registered in round 2; refuted on held-out data in round 3. See [Exp-frozen-ln-confirm](Exp-frozen-ln-confirm).

**LD (logit difference).** For IOI, the logit of the indirect object (IO) name minus the logit of the subject (S) name. Higher LD means the model prefers the correct name.

**F (faithfulness).** The mean metric on the test split with only kept nodes live and the rest at the mean, divided by the clean mean metric. F 1 means the kept circuit reproduces the full model.

**Mean ablation.** A node or activation is set to its mean over fit data. This is the default ablation.

**Zero ablation.** The activation is set to 0.

**Resample ablation.** The activation is replaced by the same unit's clean activation at another position, `r_t = a_{pi(t)}` for a random permutation `pi`. See [Exp-lowact-baselines](Exp-lowact-baselines).

**Shapley split.** An exact split of an ablation effect between low (L) and high (H) activations. `phi_L = 0.5 * (v(L) + v(all) - v(H))` and `phi_H = v(all) - phi_L`. The low share is `phi_L / v(all)`. See [Exp-lowact-rerun](Exp-lowact-rerun).

**Path patching.** A patch of one component's effect only along a chosen path, for example from one head into one neuron. The rest of the model keeps its clean values. See [Exp-gender-mechanism](Exp-gender-mechanism) and [Exp-gender-paths](Exp-gender-paths).

**STD, SAME, MIX.** Three IOI prompt sets. STD draws names at random, as in the standard dataset. SAME uses IO and S of the same gender. MIX uses IO and S of different gender. The MIX minus SAME gap in LD measures the gender shortcut. See [Exp-ioi-gender](Exp-ioi-gender).

**G_S.** The paired behavioural gap: mean LD when S is swapped to a name of the other gender, minus mean LD with a same-gender swap. See [Exp-gender-mechanism](Exp-gender-mechanism).
