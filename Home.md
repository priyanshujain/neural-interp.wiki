# neural-interp research wiki

This wiki records every experiment of the neural-interp project, by Hariom Narang and Priyanshu Jain. Each page states the goal, the hypothesis, the design, the implementation, the results and the lesson. Failed experiments get the same detail as successful ones.

## The research program

**The original idea (TARA project).** A neuron is polysemantic as a whole. Each activation can still get one meaning. We split each strong activation (a hit) into the exact per-input contributions that the model computes. For each hit this gives a Hadamard vector: upstream activation times attribution. We cluster these vectors into modes with a density-peak forest. A (neuron, mode) pair is then the unit of meaning. Because the split is exact, we planned to trace circuits neuron by neuron through modes. The first test was InceptionV1 `mixed4e:55`, the cat and car neuron. See [Exp-mixed4e-55-modes](Exp-mixed4e-55-modes).

**Hariom's notes on basis and sampling (2026-11-14).** The residual stream has no privileged basis. A rotation of the stream keeps the model the same and changes which per-dimension terms are large. So an elbow or 90% cut over residual dimensions is not well defined. We dropped that cut and split a reader's input by upstream writer: `act_writer * (W_out[:, writer] · W_in[reader, :])`. That term is the same in every basis. See [Exp-hadamard-residual-cut](Exp-hadamard-residual-cut) and [Exp-rotation-basis](Exp-rotation-basis). The notes also asked which hits to sample, and if low activations matter. See [Exp-sampling-lowact](Exp-sampling-lowact).

**The Goodfire posts (October and November 2026).** Cammarata's essay "Neural Networks Are Already Clean" reads `mixed4e:55` as one V-shape detector. The companion post "Neurons as an Interpretable Basis" splits neuron inputs by writer, clusters them into modes and measures damage per mode, at scale. So "split a neuron into modes by its inputs" is no longer new. The posts also gave us metrics to adopt: KL after sparsification against random and bottom controls.

**How the direction moved.** The GPT-2 writer runs (C10 to C19) showed that modes of one neuron cannot have separate downstream functions. A neuron writes `act * W_out`, so every input reaches the output through one scalar. Round 1 tested a local writer walk for circuits. It filled the model. Round 2 tested a global walk; it is attribution patching with frozen parts. Rounds 2 to 5 closed the mode line: head modes are BOS against content splits, and image sparsity comes from exact zeros. In round 3, a causal IOI neuron (L11 n2926) showed a gender cue. Round 4 confirmed that the standard IOI dataset has a gender shortcut. Rounds 5 and 6 traced the shortcut through heads and paths, tested other models and checked the MIB benchmark. The paper now reports the gender shortcut. See [Program-Timeline](Program-Timeline) and [Paper-Drafts](Paper-Drafts).

## Overview pages

- [Program-Timeline](Program-Timeline): rounds 0 to 6, what ran and why.
- [Claims-Ledger](Claims-Ledger): C1 to C47 with status and page.
- [Methods-Glossary](Methods-Glossary): the methods and terms used on the pages.

## Experiment pages

Round 0 means the work before the circuit-tracing program (C1 to C19).

| Page | Round | Ledger | Status | Result |
|---|---|---|---|---|
| [Exp-mixed4e-55-modes](Exp-mixed4e-55-modes) | 0 | C1 | unverified | Cat hits and vehicle hits split (37 clusters against 41, purity 0.82), with no metric or control. |
| [Exp-attn-2l-heads](Exp-attn-2l-heads) | 0 | C2, C3 | C2 supported, C3 unverified | L0H7 takes 99% of its score margin from position; induction head modes had no control. |
| [Exp-sparse-hits-density](Exp-sparse-hits-density) | 0 | C4, C6 | refuted | Sparse hits are real name induction; density tracks geometry and frequency, not meaning. |
| [Exp-gemma-embedding-dims](Exp-gemma-embedding-dims) | 0 | C5, C7 | C5 supported, C7 unverified | 302 of 640 Gemma dimensions are more heavy-tailed than any rotated dimension. |
| [Exp-hadamard-residual-cut](Exp-hadamard-residual-cut) | 0 | C8 | dropped | A per-dimension cut depends on the basis, so we use a per-writer split. |
| [Exp-top-writers-kl](Exp-top-writers-kl) | 0 | C9 | unverified (planned) | A top-k writer KL test that never ran. |
| [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation) | 0 | C10, C11 | refuted | Mode ablation fails on 7 of 7 neurons; real modes match shuffled modes. |
| [Exp-mode-compactness](Exp-mode-compactness) | 0 | C12, C13 | refuted | Modes are no more compact than whole neurons (0 of 7). |
| [Exp-net-fidelity](Exp-net-fidelity) | 0 | C14 | refuted | Only 1 of 7 neurons has net k at most 50. |
| [Exp-sparse-neuron-census](Exp-sparse-neuron-census) | 0 | C15 | refuted | 5.2% of layer-1 neurons are sparse, against a 25% threshold. |
| [Exp-sparse-input-importance](Exp-sparse-input-importance) | 0 | C16, C17 | supported | Low k predicts damage after scale and kurtosis controls. |
| [Exp-robustness-tolerance-pythia](Exp-robustness-tolerance-pythia) | 0 | C18 | refuted | 3 of 6 cells pass; both Pythia layers fail. |
| [Exp-weight-confounders](Exp-weight-confounders) | 0 | C19 | refuted as general | With weight covariates, only GPT-2 layer 1 passes. |
| [Exp-induction-trace](Exp-induction-trace) | 1 | C20 | refuted | The local walk finds L1H6, but composition precision is 0.25. |
| [Exp-ioi-trace](Exp-ioi-trace) | 1 | C21 | refuted | The local walk keeps 84% of nodes and all 144 heads. |
| [Exp-rotation-basis](Exp-rotation-basis) | 1 | C22 | supported | Per-dimension cuts change under rotation; per-writer cuts do not. |
| [Exp-sampling-lowact](Exp-sampling-lowact) | 1 | C23 | partly supported | Low activations carry signal; IG sampling is not better. |
| [Exp-continuity-modes](Exp-continuity-modes) | 1, 2 | C24, C30 | refuted, dropped | Weak nulls make modes look discrete; mixed hits are not mixtures. |
| [Exp-global-walk-ioi](Exp-global-walk-ioi) | 2 | C25 | refuted | F 0.499 against AtP 0.870 at a 5% budget; GW-LN gets 0.984. |
| [Exp-global-walk-induction](Exp-global-walk-induction) | 2 | C26 | partly supported | 3 of 8 tests pass. |
| [Exp-head-modes-gpt2](Exp-head-modes-gpt2) | 2, 3, 5 | C27 | refuted | 0 of 26 within-dataset head-sets escape; escapes are BOS splits. |
| [Exp-inception-k](Exp-inception-k) | 2 | C28 | refuted | Random mixed4e channels are dense; sparsity comes from exact zeros. |
| [Exp-privileged-basis](Exp-privileged-basis) | 2, 3 | C31 | partly supported | The top 32 dimensions by mean abs value remove 0.94 to 0.95 of the rotation cost. |
| [Exp-lowact-rerun](Exp-lowact-rerun) | 2, 3 | C29, C33 | supported | The p90 low share is 0.269 in L1 and 0.207 in L5. |
| [Exp-frozen-ln-confirm](Exp-frozen-ln-confirm) | 3 | C32 | refuted | Frozen-LN AtP does not win at 5% on held-out data. |
| [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds) | 3 | C34, C35 | supported | All 10 top IOI neurons are causal; L11 n2926 shows a gender cue. |
| [Exp-ioi-gender](Exp-ioi-gender) | 4 | C36 | supported | IOI LD is 3.814 on MIX and 2.802 on SAME. |
| [Exp-lowact-baselines](Exp-lowact-baselines) | 4 | C37 | supported | The per-neuron claim holds in all 12 cells. |
| [Exp-second-model-lowact](Exp-second-model-lowact) | 4 | C38 | supported | GPT-2 medium p90 share is 0.308 in L2 and 0.418 in L10. |
| [Exp-second-model-ioi-neurons](Exp-second-model-ioi-neurons) | 4 | C38 | partly supported | 5 of 10 GPT-2 medium candidates pass B1; the rule needs 8. |
| [Exp-gender-mechanism](Exp-gender-mechanism) | 5 | C39 | partly supported | The gap passes from MLP0 through heads to L11 n2926. |
| [Exp-gender-edges](Exp-gender-edges) | 5 | C40 | supported | EAP and ACDC circuits keep more gender edges on STD than on SAME. |
| [Exp-gender-names-models](Exp-gender-names-models) | 5 | C41 | partly supported | The gap holds with new names and in 4 models. |
| [Exp-lowact-weighted](Exp-lowact-weighted) | 5 | C42 | refuted | One neuron dominates the effect-weighted share of each early layer. |
| [Exp-gender-direction](Exp-gender-direction) | 6 | C43 | supported | Name-similarity controls keep 89% to 95% of the gap. |
| [Exp-gender-paths](Exp-gender-paths) | 6 | C44 | partly supported | Edges E1 and E2 each carry about half of G_S. |
| [Exp-gender-heads-reconcile](Exp-gender-heads-reconcile) | 6 | C45 | supported | One rule gives 10 gender heads; the edge result holds, weaker for EAP. |
| [Exp-mib-ioi-gender](Exp-mib-ioi-gender) | 6 | C46 | supported | The MIB gap is 0.505, but the benchmark mean moves by only 2% to 3%. |
| [Exp-gender-medium-heads](Exp-gender-medium-heads) | 6 | C47 | refuted | GPT-2 medium has no context path for the gap. |

Reviews: [Review-Round-One](Review-Round-One), [Review-Round-Two](Review-Round-Two), [Review-Round-Three](Review-Round-Three), [Review-Round-Four](Review-Round-Four), [Review-Round-Five](Review-Round-Five), [Review-Round-Six](Review-Round-Six), [Paper-Drafts](Paper-Drafts).

## How to read a page

Each experiment page has nine sections. The summary gives the status, the ledger IDs, the round and the date. The hypothesis is the pre-registered claim; the page marks any part that was post hoc. The results section gives the exact numbers with pass or fail per test. The deviations section lists crashes, bugs and changes after pre-registration. Status values follow the ledger: supported, refuted, partly supported, unverified, dropped. The source of truth is `docs/thesis/ledger.md` and `docs/thesis/runs/` in the repository.
