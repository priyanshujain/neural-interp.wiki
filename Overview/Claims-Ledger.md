# Claims ledger

Every claim C1 to C47 from `docs/thesis/ledger.md`, with its final status and the page that documents it. The status text follows the ledger. Some claims have updates in later rounds (C27, C31); the table gives the last status.

| ID | Claim | Status | Page |
|---|---|---|---|
| C1 | mixed4e:55 splits into separate worlds for cats and cars | unverified | [Exp-mixed4e-55-modes](Exp-mixed4e-55-modes) |
| C2 | L0H7 is a previous-token head driven by position alone | supported, threshold set after the result | [Exp-attn-2l-heads](Exp-attn-2l-heads) |
| C3 | Induction head modes predict downstream use | unverified | [Exp-attn-2l-heads](Exp-attn-2l-heads) |
| C4 | Sparse hits outside every mode are noise and can be dropped | refuted | [Exp-sparse-hits-density](Exp-sparse-hits-density) |
| C5 | Gemma 3 embedding dimensions are a privileged basis | supported | [Exp-gemma-embedding-dims](Exp-gemma-embedding-dims) |
| C6 | Density inside a cluster tracks meaning | refuted, pending a corrected rerun | [Exp-sparse-hits-density](Exp-sparse-hits-density) |
| C7 | A single embedding dimension fires through many separate worlds | unverified | [Exp-gemma-embedding-dims](Exp-gemma-embedding-dims) |
| C8 | Large entries of a reader's Hadamard vector over residual dimensions carry the signal | dropped | [Exp-hadamard-residual-cut](Exp-hadamard-residual-cut) |
| C9 | The top writers into a reader carry almost all of its function | planned, not run | [Exp-top-writers-kl](Exp-top-writers-kl) |
| C10 | Ablation of one mode damages only that mode's tokens | planned, run 1 did not test it | [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation) |
| C11 | Mode-selective ablation on neurons with causal effect | refuted | [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation) |
| C12 | Modes give a more compact explanation than the whole neuron | refuted | [Exp-mode-compactness](Exp-mode-compactness) |
| C13 | Mean-baseline contributions are sparse, and modes on them are compact | refuted | [Exp-mode-compactness](Exp-mode-compactness) |
| C14 | A few writers carry the net pre-activation, and the rest cancel | refuted | [Exp-net-fidelity](Exp-net-fidelity) |
| C15 | Sparse-neuron census of GPT-2 layer 1 | refuted, the sparse kind is rare | [Exp-sparse-neuron-census](Exp-sparse-neuron-census) |
| C16 | Sparse-input neurons matter more, beyond scale | supported, GPT-2 layer 1 | [Exp-sparse-input-importance](Exp-sparse-input-importance) |
| C17 | Replication with real ablation, a deeper layer, firing sparsity | supported, GPT-2 small layers 1 and 5 | [Exp-sparse-input-importance](Exp-sparse-input-importance) |
| C18 | Robustness to tolerance and a second model | refuted at the pre-set strength | [Exp-robustness-tolerance-pythia](Exp-robustness-tolerance-pythia) |
| C19 | Weight confounders for C16 and C17 | refuted as general, supported for GPT-2 layer 1 | [Exp-weight-confounders](Exp-weight-confounders) |
| C20 | The writer walk recovers the induction circuit without supervision | refuted as pre-registered | [Exp-induction-trace](Exp-induction-trace) |
| C21 | The writer walk traces the IOI circuit in GPT-2 | refuted | [Exp-ioi-trace](Exp-ioi-trace) |
| C22 | Per-dimension cuts depend on the basis, per-writer cuts do not | supported, as a methods check | [Exp-rotation-basis](Exp-rotation-basis) |
| C23 | Sampling by attribution and the signal in low activations | partly supported | [Exp-sampling-lowact](Exp-sampling-lowact) |
| C24 | Modes are discrete, and mixed hits are mixtures | undecided for discreteness, refuted for mixtures | [Exp-continuity-modes](Exp-continuity-modes) |
| C25 | A global walk on the writer split matches attribution patching on IOI | refuted as pre-registered | [Exp-global-walk-ioi](Exp-global-walk-ioi) |
| C26 | The global walk recovers induction circuits | partly supported (3 of 8 tests) | [Exp-global-walk-induction](Exp-global-walk-induction) |
| C27 | Attention-head modes have separate output channels | refuted (final, round 5) | [Exp-head-modes-gpt2](Exp-head-modes-gpt2) |
| C28 | Inputs are sparse in InceptionV1 and dense in GPT-2 | refuted for the vision contrast | [Exp-inception-k](Exp-inception-k) |
| C29 | Low activations carry signal (rerun) | unverified, moved to Colab | [Exp-lowact-rerun](Exp-lowact-rerun) |
| C30 | Modes are continuous or discrete (density-matched nulls) | undecided for GPT-2 | [Exp-continuity-modes](Exp-continuity-modes) |
| C31 | The trained basis advantage comes from outlier dimensions | supported in direction, S1 failed | [Exp-privileged-basis](Exp-privileged-basis) |
| C32 | Frozen-LN attribution beats attribution patching on held-out prompts | refuted | [Exp-frozen-ln-confirm](Exp-frozen-ln-confirm) |
| C33 | Low activations hold a material share of a neuron's effect (rerun) | supported, scoped | [Exp-lowact-rerun](Exp-lowact-rerun) |
| C34 | IOI circuit neurons found at writer level are causal | supported | [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds) |
| C35 | Round-2 method comparisons hold over 3 seeds | supported | [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds) |
| C36 | The standard IOI dataset contains a gender shortcut that neuron-level circuits absorb | supported, GPT-2 small | [Exp-ioi-gender](Exp-ioi-gender) |
| C37 | Low-activation share is robust to the ablation type | supported per neuron | [Exp-lowact-baselines](Exp-lowact-baselines) |
| C38 | Second model (GPT-2 medium) | partly supported | [Exp-second-model-lowact](Exp-second-model-lowact), [Exp-second-model-ioi-neurons](Exp-second-model-ioi-neurons) |
| C39 | Mechanism of the gender gap in GPT-2 small | partly supported | [Exp-gender-mechanism](Exp-gender-mechanism) |
| C40 | Edge-level circuit methods also absorb the shortcut | supported | [Exp-gender-edges](Exp-gender-edges) |
| C41 | The shortcut holds with new names and in other models | supported for behaviour, mechanism in GPT-2 small only | [Exp-gender-names-models](Exp-gender-names-models) |
| C42 | Effect-weighted low-activation share | refuted as pre-registered | [Exp-lowact-weighted](Exp-lowact-weighted) |
| C43 | The gap comes from gender, not name similarity | supported | [Exp-gender-direction](Exp-gender-direction) |
| C44 | Path-patched gender edges in GPT-2 small | supported for E1 and E2 | [Exp-gender-paths](Exp-gender-paths) |
| C45 | One gender-head rule; the edge result holds | supported, weaker for EAP | [Exp-gender-heads-reconcile](Exp-gender-heads-reconcile) |
| C46 | The shortcut in the MIB IOI benchmark | supported as a dilution note | [Exp-mib-ioi-gender](Exp-mib-ioi-gender) |
| C47 | GPT-2 medium mechanism | holds for GPT-2 small only | [Exp-gender-medium-heads](Exp-gender-medium-heads) |
