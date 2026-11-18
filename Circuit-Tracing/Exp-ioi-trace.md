# Does a local backward walk find the IOI circuit in GPT-2 small?

We walked back from the model output through GPT-2 small and kept, at each step, the inputs that carry most of the signal. The goal was a small circuit for the indirect object identification task. The walk failed. At its main setting it kept 83.8% of all model parts and all 144 attention heads. Random selections of the same size worked just as well: the walk beat them in 0 of 16 prompt groups. A standard gradient method (attribution patching) kept 5% of the parts and recovered 87% of the task signal, so a small faithful set exists, and the walk rule fails to find it.

## Background

Indirect object identification (IOI) is a sentence task. In "Then, Jane and Mike went to the store. Mike gave a ring to", the right next word is " Jane". The repeated name (Mike) is the subject, S. The other name (Jane) is the indirect object, IO. Wang et al. (2022) found a circuit of 26 attention heads in GPT-2 small that does this task. We use their 26 heads as the reference circuit. Their classes are name movers, backup and negative name movers (copy or suppress the name), S-inhibition heads (stop attention to S), induction heads, duplicate-token heads and previous-token heads.

The logit difference (LD) is the logit of the IO name minus the logit of the S name at the last token. A large positive LD means the model prefers the right name.

A transformer adds the outputs of all its parts into one shared vector per token, the residual stream. We call each part that adds to this stream a writer. Per token position, GPT-2 small has one embedding writer (token plus position embedding), 144 head writers (12 layers, 12 heads) and 36,864 neuron writers (12 layers, 3,072 neurons in each MLP, the feed-forward block). A writer node is one writer at one position.

A reader is a quantity that reads from the stream: the LD at the last token, the query, key or value input of one head at one position, or the input (pre-activation) of one MLP neuron. Each reader receives a sum of writer contributions. We call this sum the reader's writer split.

The earlier experiment [Exp-induction-trace](Exp-induction-trace) tested the same walk on a toy 2-layer attention-only model. On repeated-token prompts the walk kept only the induction head (layer 1, head 6), and its partner head (layer 0, head 3) ranked first on its key input. The pass criteria failed there (composition precision 0.25 against a target of 0.5), but the circuit was visible in the ranks. This experiment asks if the walk scales to a real model and a published circuit.

## Question and prediction

Hypothesis: a walk back from the LD, which keeps 90% of each sign of each reader's writer split, keeps a small set of writers. These writers recover the LD, and their heads overlap the 26 Wang heads.

Pass criteria, at share 0.9:

- Faithfulness (P1): the kept writers alone give at least 80% of the clean LD, and beat the 95th percentile of random selections in at least 12 of 16 groups, with at most 20% of writer nodes kept. This tests that the selection is small and that its choice matters, not just its size.
- Overlap (P2): the kept heads include at least 60% of the 26 Wang heads (recall), and the overlap is unlikely by chance (hypergeometric p below 0.01: the chance that a random set of the same number of heads hits this many Wang heads). This tests that the walk finds the known circuit, and not a random set of heads.

The hypothesis is supported only if both pass. Shares 0.8 and 0.95 and the attribution patching baseline have no thresholds.

## Method

1. Prompts. We filled 8 Wang-style templates with single-token names, places and objects. Each template appears in two name orders: ABBA (IO first, as in the example) and BABA (S first). This gives 16 groups of 15 clean prompts. Each prompt starts with the `<|endoftext|>` token.
2. Mean baseline. For each group we made 40 ABC prompts, where the third name differs from both first names. These prompts carry no IOI signal. Each writer's output is centered on its mean over the ABC prompts at the same position. To remove a writer ("mean ablation"), we replace its output with this mean.
3. Writer split. We froze the LayerNorm (the normalization before each block) scale at its clean value, so each reader is a linear sum of writers. The read direction of a reader is the gradient of LD with the LayerNorm scale held fixed. The edge from a writer to a reader is the mean over prompts of the centered writer output times this direction.
4. Walk. The walk starts at the LD. For each reader, it keeps the largest positive edges until they carry the share of positive mass, and the same for negative edges. The share is a setting: 0.9 means 90%. A kept head at position p adds its query reader at p and its key and value readers at every earlier position. A kept neuron adds its input as a reader. The walk repeats until no new reader appears. It runs once per group and share.
5. Faithfulness F. We run the model with only kept writers live and the rest mean-ablated. Attention patterns stay live. F is this LD divided by the clean LD. F near 1 means the kept writers reproduce the task. Size is kept writer nodes divided by all writer nodes.
6. Random control. For each walk we drew random selections with the same count per layer, writer type and position. If the walk only works because it keeps many nodes, random selections of that size also reach a high F.
7. Head overlap. A head counts as kept if it is kept at any position in at least half of the 16 groups. Precision is the share of kept heads that are Wang heads.
8. Baseline: attribution patching (AtP). AtP scores each node by the mean over prompts of (clean output minus mean output) times the full LD gradient. It is a first-order estimate of the LD change if one node is mean-ablated. We kept the top nodes by absolute score at the walk's count. As exploratory checks, added after the pre-registration, we also tested AtP at fixed node budgets and as a head ranking (sum of absolute scores over positions and groups).

Exact settings:

- Model: GPT-2 small in plain PyTorch on the Hugging Face weights. Its logits match the Hugging Face model within 1.7e-4.
- Prompts: 240 clean (16 groups of 15), 640 ABC (16 groups of 40), prompt seed 0.
- Shares: 0.8, 0.9 (primary), 0.95. 48 walks in total.
- Random control: 20 masks per group, torch seed 1000 times the group index. The embedding mask is copied, because there is one embedding per position.
- AtP budgets: 0.1%, 1%, 5% and 20% of writer nodes, 5 random seeds for each.
- Bootstrap: 10,000 resamples over the 16 groups, seed 0.

## Results

### The model and the split behave as expected

The writer split of the LD matches the residual stream within 4.8e-7. The clean LD is 3.19 logits [2.81, 3.54], 95% bootstrap CI. Mean ablation of every writer leaves F 0.046 [-0.019, 0.113], so the ABC mean removes almost all of the task signal.

### The walk keeps most of the model, and random selections do as well

At every share the walk keeps more than 80% of writer nodes and all 144 heads. Its F is no better than random selections of the same size.

| Share | Writer nodes kept (share of all) | Heads kept per group | F, walk | F, random with same counts | Groups where walk beats random 95th percentile | Top-1 agreement with clean model | F, AtP with same count |
|---|---|---|---|---|---|---|---|
| 0.8 | 0.822 [0.815, 0.828] | 144 of 144 | 0.970 [0.965, 0.976] | 0.977 [0.956, 0.995] | 0 of 16 | 0.975 | 1.000 |
| 0.9 | 0.838 [0.832, 0.844] | 144 of 144 | 0.988 [0.986, 0.990] | 0.988 [0.980, 0.996] | 0 of 16 | 0.983 | 1.000 |
| 0.95 | 0.844 [0.838, 0.850] | 144 of 144 | 0.997 [0.995, 0.998] | 0.992 [0.985, 0.998] | 0 of 16 | 0.996 | 1.000 |

Top-1 agreement is the share of prompts where the kept model and the clean model predict the same last token. Read the table by rows: a lower share does not make the walk small, and F stays equal to random at each share.

Faithfulness (P1) fails. F is 0.988, above 0.8, but size is 0.838, far above the 20% limit, and the walk beats random in 0 of 16 groups.

Overlap (P2) fails. Recall is 1.0 (26 of 26) only because the walk keeps all 144 heads. Precision is 0.181, the base rate (26 of 144). The hypergeometric p is 1.0.

### Attribution patching finds a small, faithful set

AtP reaches high F at small sizes, where random selections fail.

![Faithfulness against nodes kept for AtP, random and the walk](images/ioi_trace_size_vs_faithfulness.png)

*AtP (blue) reaches F 0.870 at 5% of writer nodes, where random selections (orange) give -0.258. The walk (green) sits at 84% of nodes, on top of its matched random control.* The x axis is the share of writer nodes kept, on a log scale. Bands are 95% bootstrap CIs over the 16 groups, as for the table below. The walk and matched-random markers show means over 16 groups without bands.

| AtP node budget (share of writer nodes) | F, AtP | F, random with same counts (5 seeds) |
|---|---|---|
| 0.1% | -0.002 [-0.109, 0.104] | -0.025 [-0.089, 0.039] |
| 1% | 0.315 [0.151, 0.478] | -0.138 [-0.267, -0.033] |
| 5% | 0.870 [0.812, 0.921] | -0.258 [-0.569, -0.023] |
| 20% | 0.975 [0.962, 0.989] | 0.758 [0.632, 0.878] |

At 5% of nodes AtP recovers 87% of the LD and random recovers -26% (derived: F 0.870 and -0.258 as percentages). Random selections reach F 0.758 only at 20%.

### Attribution patching also ranks the Wang heads first

| AtP top heads | Recall of 26 Wang heads | Precision | Hypergeometric p |
|---|---|---|---|
| 10 | 0.385 | 1.000 | 6.9e-9 |
| 26 | 0.731 | 0.731 | 1.2e-12 |
| 50 | 0.885 | 0.460 | 5.1e-10 |

All top 10 AtP heads are Wang heads: 8.6, 10.7, 8.10, 11.10, 7.9, 9.9, 7.3, 5.5, 10.0 and 6.9 (layer.head). They are S-inhibition heads, negative name movers, name movers and induction heads. At 26 heads AtP finds 19 of 26 (derived: 0.731 times 26) and misses 7: 5 backup name movers, 1 induction head (5.8) and 1 previous-token head (2.2). The run doc lists only 6 misses. We recomputed the list from the saved masks.

## Worked example

All numbers in this example come from `playground/ioi_trace/out/notebook_results.json`, not from the run doc. Group 0 uses the first template in ABBA order. Its first clean prompt is "Then, Jane and Mike went to the store. Mike gave a ring to". IO is " Jane" and S is " Mike".

1. Over the 15 clean prompts of group 0, the LD is 3.30 logits. With every writer mean-ablated, it falls to -0.075.
2. The walk at share 0.9 keeps 82.1% of writer nodes and all 144 heads.
3. With only these writers live, F is 0.986, and the kept model agrees with the clean model on every prompt (top-1 1.0).
4. The 20 random selections with the same counts give F from 0.976 to 1.038, mean 1.011. Their 95th percentile is 1.037.
5. The walk's 0.986 is below that percentile. So in this group, the walk's choice of nodes adds nothing beyond their count.

## What this means

A local cut does not find a circuit on a dense writer split. Each kept head adds query, key and value readers at every position up to its own, and each kept neuron adds one more reader. One walk visits 466,000 to 664,000 readers. Each reader keeps 90% of its own split, so the union fills the model. Even share 0.5, tried on group 0 before the run, kept 70% of nodes and all 144 heads. The rule has no term for how much a reader matters to the LD. AtP has this term. This is the likely cause, but we did not test it in isolation.

For the larger project, importance must be global: a writer should be kept when its edge times the reader's own share of the LD is large. [Exp-global-walk-ioi](Exp-global-walk-ioi) tests this global walk against AtP.

## Limits

- One model and one task.
- Faithfulness uses mean ablation over ABC prompts only. We did not run zero ablation.
- A head counts as kept at any position, not at the position of its published role.
- AtP uses the full gradient, and the walk uses a frozen LayerNorm scale, so the two do not see exactly the same split.
- We did not run a path patching baseline.
- The AtP budget and AtP head checks were added after the pre-registration and have no thresholds.
- We saw F, size and head counts for 3 groups before the full evaluation. We changed no metric or threshold after that.
- The notebook reruns only group 0 at share 0.9. Its mask equals the saved mask. The other 47 walks come from the scratch script.

## Run details

- Date: no run date is recorded. The run doc pre-registration is dated 2026-11-15 and its results 2026-11-16. The walk log timestamp (22:46) and the file times in `playground/ioi_trace/out/` agree, but the log has no year.
- Hardware: Mac. The run doc does not record the chip or memory. The code uses MPS (Apple GPU backend) when available.
- Wall time: about 3 hours for the 48 walks.
- Ledger: C21 in `docs/thesis/ledger.md`.
- Run doc: `docs/thesis/runs/ioi_trace.md`.
- Notebook: `experiments/ioi_trace/ioi_trace.ipynb`.
- Code: `playground/ioi_trace/walk.py`, `playground/ioi_trace/run_walks.py`. Masks and numbers: `playground/ioi_trace/out/`. Figure script: `playground/ioi_trace/plot_wiki.py`.
