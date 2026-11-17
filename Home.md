# neural-interp research wiki

The project asks if single neurons and heads can be split into meaningful parts by their exact input contributions. Each strong activation gets a per-writer split, and we cluster those splits into modes. The work then tests if modes or writer walks trace circuits in GPT-2. That line led to a gender shortcut in the standard IOI dataset. Each page below gives the question, design, results and lesson of one experiment. [Methods-Glossary](Methods-Glossary) defines the terms.

## Early experiments

| Experiment | Question | Result |
|---|---|---|
| [Exp-mixed4e-55-modes](Exp-mixed4e-55-modes) | Do the inputs of InceptionV1 `mixed4e:55` split into cat and car modes? | Cat hits and vehicle hits split (purity 0.82), with no metric or control. |
| [Exp-attn-2l-heads](Exp-attn-2l-heads) | Do heads of a 2-layer attention model have input modes? | L0H7 takes 99% of its score margin from position; induction modes had no control. |
| [Exp-sparse-hits-density](Exp-sparse-hits-density) | Do sparse hits and density peaks mark meaning? | Sparse hits are name induction; density tracks geometry and frequency. |
| [Exp-gemma-embedding-dims](Exp-gemma-embedding-dims) | Are Gemma embedding dimensions special? | 302 of 640 dimensions are more heavy-tailed than any rotated dimension. |
| [Exp-hadamard-residual-cut](Exp-hadamard-residual-cut) | Is a per-dimension residual cut well defined? | No, it depends on the basis, so we use a per-writer split. |
| [Exp-top-writers-kl](Exp-top-writers-kl) | Do top-k writers keep the output KL low? | Planned, never ran. |
| [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation) | Does ablating one mode of a GPT-2 neuron have a separate effect? | Fails on 7 of 7 neurons; real modes match shuffled modes. |
| [Exp-mode-compactness](Exp-mode-compactness) | Are modes more compact than whole neurons? | No, 0 of 7. |
| [Exp-net-fidelity](Exp-net-fidelity) | Do few writers reproduce a neuron? | Only 1 of 7 neurons has net k at most 50. |
| [Exp-sparse-neuron-census](Exp-sparse-neuron-census) | Are many layer-1 neurons sparse in writers? | 5.2%, against a 25% threshold. |
| [Exp-sparse-input-importance](Exp-sparse-input-importance) | Does low writer count predict ablation damage? | Yes, after scale and kurtosis controls. |
| [Exp-robustness-tolerance-pythia](Exp-robustness-tolerance-pythia) | Does that result hold across tolerances and in Pythia? | 3 of 6 cells pass; both Pythia layers fail. |
| [Exp-weight-confounders](Exp-weight-confounders) | Does it survive weight covariates? | Only GPT-2 layer 1 passes. |

## Circuit tracing

| Experiment | Question | Result |
|---|---|---|
| [Exp-induction-trace](Exp-induction-trace) | Does a local writer walk recover the induction circuit? | It finds L1H6, but composition precision is 0.25. |
| [Exp-ioi-trace](Exp-ioi-trace) | Does a local writer walk recover the IOI circuit? | It keeps 84% of nodes and all 144 heads. |
| [Exp-global-walk-ioi](Exp-global-walk-ioi) | Does a global walk beat AtP on IOI? | F 0.499 against AtP 0.870 at a 5% budget; GW-LN gets 0.984. |
| [Exp-global-walk-induction](Exp-global-walk-induction) | Does the global walk work on induction? | 3 of 8 tests pass. |
| [Exp-frozen-ln-confirm](Exp-frozen-ln-confirm) | Does frozen-LN AtP win on held-out data? | No, it does not win at 5%. |
| [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds) | Are the top IOI neurons causal? | All 10 are; L11 n2926 shows a gender cue. |

## Modes and basis

| Experiment | Question | Result |
|---|---|---|
| [Exp-rotation-basis](Exp-rotation-basis) | Do cuts change under a residual rotation? | Per-dimension cuts change; per-writer cuts do not. |
| [Exp-privileged-basis](Exp-privileged-basis) | Do a few residual dimensions carry the rotation cost? | The top 32 dimensions remove 0.94 to 0.95 of it. |
| [Exp-continuity-modes](Exp-continuity-modes) | Are modes discrete or a continuum? | Weak nulls make modes look discrete; mixed hits are not mixtures. |
| [Exp-head-modes-gpt2](Exp-head-modes-gpt2) | Do GPT-2 heads have content modes? | 0 of 26 head-sets escape; escapes are BOS splits. |
| [Exp-inception-k](Exp-inception-k) | Are random mixed4e channels sparse in writers? | No, they are dense; sparsity comes from exact zeros. |

## Low activations

| Experiment | Question | Result |
|---|---|---|
| [Exp-sampling-lowact](Exp-sampling-lowact) | Do low activations carry signal, and is IG sampling better? | Low activations carry signal; IG sampling is not better. |
| [Exp-lowact-rerun](Exp-lowact-rerun) | How much damage comes from low activations? | The p90 low share is 0.269 in L1 and 0.207 in L5. |
| [Exp-lowact-baselines](Exp-lowact-baselines) | Does the per-neuron result hold across baselines? | Yes, in all 12 cells. |
| [Exp-second-model-lowact](Exp-second-model-lowact) | Does it hold in GPT-2 medium? | Yes, p90 share 0.308 in L2 and 0.418 in L10. |
| [Exp-lowact-weighted](Exp-lowact-weighted) | Does it hold with effect weights? | No, one neuron dominates each early layer. |

## Gender shortcut

| Experiment | Question | Result |
|---|---|---|
| [Exp-ioi-gender](Exp-ioi-gender) | Does the IOI dataset have a gender shortcut? | Yes, LD is 3.814 on MIX and 2.802 on SAME. |
| [Exp-second-model-ioi-neurons](Exp-second-model-ioi-neurons) | Are GPT-2 medium IOI neurons causal? | 5 of 10 pass; the rule needs 8. |
| [Exp-gender-mechanism](Exp-gender-mechanism) | Which components carry the gender gap? | It passes from MLP0 through heads to L11 n2926. |
| [Exp-gender-edges](Exp-gender-edges) | Do circuit methods pick up gender edges? | EAP and ACDC keep more gender edges on STD than on SAME. |
| [Exp-gender-names-models](Exp-gender-names-models) | Does the gap hold with new names and models? | Yes, with new names and in 4 models. |
| [Exp-gender-direction](Exp-gender-direction) | Is the gap a gender signal or name similarity? | Name-similarity controls keep 89% to 95% of it. |
| [Exp-gender-paths](Exp-gender-paths) | Which paths carry the gap? | Edges E1 and E2 each carry about half of G_S. |
| [Exp-gender-heads-reconcile](Exp-gender-heads-reconcile) | Do the head lists agree under one rule? | One rule gives 10 gender heads; the edge result holds, weaker for EAP. |
| [Exp-mib-ioi-gender](Exp-mib-ioi-gender) | Does the MIB benchmark have the gap? | Gap 0.505, but the benchmark mean moves only 2% to 3%. |
| [Exp-gender-medium-heads](Exp-gender-medium-heads) | Does GPT-2 medium use a context path? | No context path for the gap. |
