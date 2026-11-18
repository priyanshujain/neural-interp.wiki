# Do GPT-2 attention heads have input groups with separate causal effects?

An earlier test showed that groups of inputs to one MLP neuron cannot have separate downstream effects. An attention head is different: it can write a different output direction on each input. We grouped the strongest positions of 13 GPT-2 small heads by which earlier components drive the attention score. Then we removed the drivers of each group and measured the harm to that group against the harm to the others. Within one dataset, 0 of 26 head and dataset pairs pass (Wilson 95% CI [0.000, 0.129], a standard interval for a share out of few trials). The groups write different output directions, but their drivers do not have group-specific effects. For causal effects, head groups behave like neuron groups in these 13 heads.

## Background

The parent experiment, [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation), tested 7 layer-1 MLP neurons of GPT-2 small. The test failed on 7 of 7 neurons. The explanation: a neuron writes one fixed vector times one scalar activation. So any input change acts downstream only through that scalar, and input groups cannot have separate effects.

An attention head writes a weighted sum of value vectors from the earlier tokens it attends to. Two inputs can therefore make the head write in two different directions. This experiment asks whether heads use that freedom.

Terms used on this page:

- **Residual stream**: the running sum of all component outputs at one token position.
- **Direct logit attribution (DLA)**: the part of the next-token logit that one head's output adds through the final LayerNorm and unembedding. We centre the unembedding row of the actual next token and divide by the final LayerNorm scale.
- **Hit**: one token position (not BOS, not the last position) where a head has a large |DLA|. We rank positions by |DLA| and keep the top ones.
- **Writer**: one earlier component that adds to the residual stream. These are the token plus position embedding, each earlier head, each earlier MLP layer, and one constant (means and biases).
- **Writer split**: the attention score at a hit is linear in the query and linear in the key. So it splits exactly into one share per query-side writer and one share per key-side writer. One hit gives one vector of these shares.
- **Mode**: a group of hits with similar writer-split vectors, found by clustering.
- **BOS**: the `<|endoftext|>` token that starts every input. Many heads attend to it when they have nothing to do.
- **IOI (indirect object identification)**: prompts such as "When Mary and John went to the store, John gave a drink to", where the correct next token is "Mary".
- **KL**: Kullback-Leibler divergence in nats between the clean and the changed next-token distribution.
- **Head-set**: one head on one dataset (WikiText or IOI).

## Question and prediction

Hypothesis: within one dataset, a head has at least 2 modes whose writer sets have selective causal effects. Ablation of mode m's writers must harm mode m's hits more than other hits, beyond a shuffled-label control.

A head-set passes (the run doc calls this "escapes the one-channel limit") only if all of these hold:

- **At least 2 modes.** One mode cannot show separation.
- **Distinct outputs** (metric D above the shuffled-label 95th percentile). This checks that the modes write different directions, which a neuron cannot do.
- **Selective effects** (metric S above the shuffled-label 95th percentile, and S at least 1.5). This checks that each mode's own drivers matter mostly for that mode. The 1.5 bar asks for a material effect, not only a non-random one.

A third metric, V, checks whether modes attend to different token types. It is reported and is not part of the verdict.

## Method

The run had two designs. The run doc calls them round 2 and round 3.

1. **Model.** GPT-2 small in a plain PyTorch port, within 1.7e-4 of the Hugging Face logits. The LayerNorm scale stays frozen at its clean value, so the writer split is exact.
2. **Heads (13).** Name movers 9.9, 9.6, 10.0. Backup name movers 10.10, 10.6, 11.2 (heads that take over the name-mover job when the main ones are removed). Induction heads 5.5, 6.9. Five random heads from layers 4 to 10: 8.1, 7.4, 5.9, 6.0, 9.4. Name movers copy the correct name to the output in IOI. Induction heads attend to the token after an earlier copy of the current token. The random heads test whether a result is specific to known circuit heads.
3. **Data.** 1,600 WikiText-103 windows of 127 tokens each, and 2,000 IOI prompts from 8 templates. Every input starts with BOS.
4. **Hits and writer split.** For each head we take the top hits by |DLA|. Let s* be the most attended earlier token. We split the score contrast `c = q_t · (k_{s*} - mean k) / 8` into query-side and key-side writer shares. The largest relative split error is 2.5e-07 in round 2 and below 1e-6 in round 3 (threshold 1e-3).
5. **Modes.** We collapse exact copies, compute a weighted Jaccard distance, and cluster with a density-peak forest of 5 neighbours (DPF). Each hit gets a mode by soft membership (a hit joins the mode of the density peaks it follows, with a share per mode). We keep modes with at least 0.05 of the hits, at most 6. Hits outside kept modes drop out.
6. **Metrics.**
   - D: 1 minus the mean pairwise cosine between the mean head outputs of the modes.
   - S: for each mode m, its writer set holds the entries that carry 0.9 of the positive mass of the mode's mean vector. We replace those writers by their mean in the query or key of this head only, at every position. Sel_m is the mean KL on mode m hits divided by the mean KL on other kept hits. S is the geometric mean of Sel_m over modes.
   - V: Cramér's V (0 for no association, 1 for full association) between mode and the type of s*. Types: BOS, previous token, duplicate, induction source, IOI name, other.
7. **Shuffled-label control.** We permute mode labels with sizes fixed, rebuild writer sets, and recompute D, S and V, 20 times. This removes the false explanation that any split of the hits gives the same numbers.
8. **Round 2 (pooled).** 1,000 WikiText and 1,000 IOI hits per head, clustered together. A k-means clustering is a robustness check.
9. **Round 3 (separate, primary).** WikiText and IOI hits clustered apart, 26 head-sets. Round 2 showed that pooled modes can follow the dataset, not a mechanism. Round 3 removes that confound. Primary size is 1,000 hits per set. Checks at 200 and 2,000 hits. A verdict counts as robust only if it holds at all three sizes with at least 2 modes each.

Exact settings:

- Random head draw: `numpy.random.default_rng(0)` over heads in layers 4 to 10, not in the 8 named heads. IOI prompt seed 0, ABBA and BABA name orders alternate (the repeated name comes second or first).
- WikiText: raw train, first parquet shard, file order, 203,200 text tokens.
- Shuffle seeds 0 to 19. Bootstrap: 2,000 resamples over hits, seed 0. Share CIs: Wilson 95%.
- k-means (round 2 only): k-means++, 10 restarts, seed 0, on L2-normalised vectors, k = max(2, DPF mode count).

## Results

### Pooled data: one head passes, and its split follows the dataset

1 of 13 heads passes with DPF modes (0.077, Wilson 95% CI [0.014, 0.333]): head 6.9. k-means passes 4 of 13 (0.308, [0.127, 0.576]): 6.9, 8.1, 9.4, 11.2. Heads 9.9, 11.2, 8.1 and 9.4 have only 1 DPF mode.

| head | role | DPF modes | D (p95) | S (p95) | V (p95) | DPF pass | k-means modes, S | k-means pass |
|---|---|---|---|---|---|---|---|---|
| 9.9 | name mover | 1 | | | | no | 2, 1.199 | no |
| 9.6 | name mover | 2 | 0.359 (0.012) | 1.085 (1.002) | 0.784 (0.058) | no | 2, 0.995 | no |
| 10.0 | name mover | 4 | 0.532 (0.038) | 0.930 (1.019) | 0.688 (0.062) | no | 4, 1.075 | no |
| 10.10 | backup | 4 | 0.234 (0.020) | 0.953 (1.025) | 0.638 (0.051) | no | 4, 1.253 | no |
| 10.6 | backup | 2 | 0.052 (0.009) | 1.038 (1.002) | 1.000 (0.079) | no | 2, 1.040 | no |
| 11.2 | backup | 1 | | | | no | 2, 1.776 | yes |
| 5.5 | induction | 5 | 0.298 (0.006) | 0.882 (1.079) | 0.217 (0.078) | no | 5, 1.042 | no |
| 6.9 | induction | 2 | 0.297 (0.010) | 2.698 (1.004) | 1.000 (0.043) | yes | 2, 2.698 | yes |
| 8.1 | random | 1 | | | | no | 2, 2.224 | yes |
| 7.4 | random | 4 | 0.523 (0.009) | 0.675 (1.010) | 0.683 (0.057) | no | 4, 0.699 | no |
| 5.9 | random | 4 | 0.244 (0.003) | 1.214 (1.022) | 0.000 (0.000) | no | 4, 1.237 | no |
| 6.0 | random | 5 | 0.467 (0.010) | 0.807 (1.019) | 0.635 (0.062) | no | 5, 0.831 | no |
| 9.4 | random | 1 | | | | no | 2, 1.854 | yes |

D, S and V are unitless. The value in brackets (p95) is the shuffled-label 95th percentile. The table shows that D passes everywhere and S passes only for 6.9. D passes for every head with 2 or more modes, so S decides the verdict. S for the passing runs, with 95% bootstrap CI (6.9 uses DPF modes, the others k-means modes): 6.9 2.698 [2.315, 3.175], 11.2 1.776 [1.501, 2.162], 8.1 2.224 [2.065, 2.388], 9.4 1.854 [1.704, 2.008].

In all 5 passing runs, one mode attends to BOS and the other to content (V 0.977 to 1.000). Head 6.9 has per-mode Sel_m 6.885 and 1.057 (their geometric mean is S 2.698, derived). Mode 0 has 1,526 hits, WikiText share 0.650, 0.97 induction, mean DLA 0.855. Mode 1 has 474 hits, WikiText share 0.017, all BOS, mean DLA -0.221. For 6.9 and 8.1 the BOS mode is almost all IOI, so the split also follows the dataset. Head 9.9 shows the same confound without a pass: its k-means mode 0 has 585 hits, all WikiText, and mode 1 has 1,415 hits, WikiText share 0.29. Cramér's V of that split with the dataset is 0.643 (derived from the saved labels). Its V with attended type is 0.876. Pooled data cannot tell a mechanism split from a dataset split.

### Separate data: no head-set passes

0 of 26 head-sets pass at 1,000 hits (Wilson 95% CI [0.000, 0.129]). WikiText 0 of 13, IOI 0 of 13 (each [0.000, 0.228]).

![Head selectivity per head-set](images/head_modes_gpt2_selectivity.png)

Figure: the left panel shows WikiText head-sets and the right panel shows IOI head-sets. Each coloured dot is the head selectivity S with its 95% bootstrap CI, for one head-set at 1,000 hits. The black tick is the shuffled-label 95th percentile. Grey dots are the per-mode Sel_m values. Every S sits below the 1.5 pass line, though single modes often lie above it. The 4 head-sets marked "1 mode" cannot pass.

| head | set | modes | D (p95) | S (p95) | V (p95) | S 95% CI |
|---|---|---|---|---|---|---|
| 9.9 | wiki | 3 | 0.275 (0.045) | 0.973 (1.016) | 0.884 (0.074) | [0.836, 1.118] |
| 9.9 | ioi | 6 | 0.298 (0.099) | 0.970 (1.006) | 0.000 (0.000) | [0.928, 1.004] |
| 9.6 | wiki | 4 | 0.374 (0.080) | 1.067 (1.014) | 0.656 (0.091) | [1.007, 1.121] |
| 9.6 | ioi | 6 | 0.188 (0.052) | 0.883 (1.008) | 0.401 (0.108) | [0.811, 0.935] |
| 10.0 | wiki | 1 | | | | |
| 10.0 | ioi | 6 | 0.095 (0.036) | 0.740 (1.021) | 1.000 (0.091) | [0.685, 0.793] |
| 10.10 | wiki | 5 | 0.696 (0.125) | 1.226 (1.086) | 0.669 (0.087) | [1.096, 1.323] |
| 10.10 | ioi | 3 | 0.102 (0.024) | 1.177 (1.050) | 1.000 (0.114) | [1.100, 1.251] |
| 10.6 | wiki | 3 | 0.090 (0.024) | 1.065 (1.003) | 0.735 (0.097) | [0.978, 1.147] |
| 10.6 | ioi | 3 | 0.072 (0.028) | 0.570 (1.053) | 0.707 (0.070) | [0.510, 0.627] |
| 11.2 | wiki | 3 | 0.034 (0.014) | 0.854 (1.141) | 0.661 (0.083) | [0.680, 1.051] |
| 11.2 | ioi | 1 | | | | |
| 5.5 | wiki | 4 | 0.069 (0.007) | 1.047 (1.050) | 0.126 (0.088) | [0.833, 1.084] |
| 5.5 | ioi | 6 | 0.154 (0.002) | 0.975 (1.007) | 0.000 (0.000) | [0.948, 1.001] |
| 6.9 | wiki | 5 | 0.317 (0.029) | 1.012 (1.044) | 0.263 (0.079) | [0.834, 1.119] |
| 6.9 | ioi | 3 | 0.038 (0.006) | 1.373 (1.004) | 0.707 (0.150) | [1.302, 1.444] |
| 8.1 | wiki | 4 | 0.432 (0.032) | 1.085 (1.058) | 0.476 (0.062) | [1.027, 1.138] |
| 8.1 | ioi | 1 | | | | |
| 7.4 | wiki | 5 | 0.225 (0.034) | 0.977 (1.084) | 0.505 (0.079) | [0.901, 1.049] |
| 7.4 | ioi | 3 | 0.310 (0.002) | 0.829 (1.008) | 1.000 (0.064) | [0.793, 0.862] |
| 5.9 | wiki | 6 | 0.118 (0.007) | 1.162 (1.037) | 0.144 (0.101) | [1.058, 1.238] |
| 5.9 | ioi | 6 | 0.034 (0.001) | 1.016 (1.009) | 0.510 (0.108) | [0.985, 1.045] |
| 6.0 | wiki | 2 | 0.039 (0.029) | 0.955 (1.006) | 1.000 (0.081) | [0.810, 1.166] |
| 6.0 | ioi | 5 | 0.183 (0.005) | 0.838 (1.020) | 1.000 (0.098) | [0.799, 0.876] |
| 9.4 | wiki | 1 | | | | |
| 9.4 | ioi | 3 | 0.045 (0.003) | 1.104 (1.034) | 0.484 (0.079) | [1.062, 1.141] |

D passes in all 22 head-sets with 2 or more modes. S fails in all 22. The largest S is 1.373 (6.9 IOI). 9 of 22 head-sets have S above the shuffled percentile but below 1.5. So the modes are not random, but the effect is small.

### Other hit counts: the few passes are BOS splits and do not hold

At 200 hits, 1 of 26 passes: 9.6 WikiText (2 modes, S 1.650). At 2,000 hits, 2 of 26 pass: 5.5 IOI (S 9.269 [7.018, 14.709]) and 6.9 IOI (S 3.790 [3.395, 4.242]). None of them passes at 1,000 hits, so none is robust.

The 200-hit pass (9.6 WikiText) also splits BOS from content: mode 1 has 21 hits, all BOS, and mode 0 has 179 hits that attend to induction sources (0.58) or other tokens (0.41). Both 2,000-hit passes split "attend to BOS" from "attend to an induction source". Head 5.5 IOI: mode 0 has 1,328 hits, 1,327 of them induction, mean DLA +0.330. Mode 1 has 551 hits, all BOS, mean DLA -0.136. Head 6.9 IOI: mode 0 has 1,241 hits, all BOS, mean DLA -0.184. Mode 1 has 586 hits, 514 induction, mean DLA -0.280. BOS hits enter only at 2,000 hits, where the |DLA| rank reaches small values.

11 head-sets have a robust failure (2 or more modes at all 3 sizes, no pass at any): 10.0 IOI, 10.10 IOI, 10.6 IOI, 5.5 WikiText, 5.9 WikiText, 6.0 IOI, 6.0 WikiText, 6.9 WikiText, 7.4 IOI, 9.6 IOI, 9.9 IOI. Two head-sets have 0 kept modes: 10.6 WikiText at 2,000 hits and 8.1 WikiText at 200 hits.

## Worked example

Head 6.9 on IOI at 1,000 hits has the largest S of all primary head-sets. It still fails. The cluster report shows 3 kept modes:

- Mode 0: 85 hits, all attend to BOS, mean DLA -0.249. Example: "Then, Amy and Rose were working at the market. Amy" with next token " decided".
- Mode 1: 52 hits, all attend to BOS, mean DLA -0.270. Example: "Then, Peter and Steve went to the house. Peter" with next token " gave".
- Mode 2: 50 hits, attend to an IOI name (0.72) or an induction source (0.28), mean DLA -0.362. Example: "While David and Ryan were working at the market, David" with next token " gave". The head attends to " Ryan".

Ablation of each mode's writers gives Sel_m 0.883, 0.937 and 3.129. So mode 2's drivers harm mode 2 about 3 times more than the other modes. The two BOS modes show no selectivity. The geometric mean is 1.373 (derived check: (0.883 × 0.937 × 3.129)^(1/3) = 1.373). The CI [1.302, 1.444] lies fully below 1.5.

This case is not typical in one respect. The 3 kept modes hold only 187 of the 1,000 hits (derived from the cluster report). The other 813 hits fall outside kept modes. In other head-sets one mode can also reach a high Sel_m while S stays low, for example 10.6 IOI (Sel_m 5.424, 0.211, 0.161, S 0.570). The figure shows this pattern across head-sets.

## What this means

Head modes write different output directions (D passes everywhere) and often attend to different token types (V high). But the drivers of one mode do not harm that mode 1.5 times more than the other modes. For causal effects, head modes behave like neuron modes. Every pass at any setting is a BOS mode against a content mode. Attention to BOS is the head's null attention, so this split probably mainly turns the head off. The run doc calls it a weak form of two mechanisms.

The project question is whether input modes give units separate functions. For these 13 GPT-2 small heads, under mean ablation, the answer is negative. The ledger marks the claim refuted. The ledger decision is to report head modes in the paper as a negative result only. The run doc review advice differs: drop head_modes_gpt2 from the paper. No child experiment followed. Related: [Exp-continuity-modes](Exp-continuity-modes) asks whether modes are discrete at all.

## Limits

- 13 heads in one model only. Five heads are random, eight come from known circuits.
- The DPF keep rule drops many hits in some head-sets (only 187 of 1,000 kept in 6.9 IOI, derived). The verdict covers kept hits only.
- Mode counts change with hit count. Head 9.9 WikiText has 1 mode at 200 hits and 3 at 1,000 and 2,000. So the verdict depends on the clustering rule as well as the head.
- Mean ablation is one choice. Other ablations (resample, zero) were not tested.
- S is a geometric mean, so one selective mode can hide among non-selective ones. The run doc fixed this metric before the run.
- The run doc names related prior work (Franco and Crovella 2024, Lorsa 2025, HeadVis 2026). It reports that none of them tests per-mode selective ablation against a shuffled-label control. It could not verify the HeadVis methods.

## Run details

- Dates: pre-registrations of both designs written 2026-11-16. The ledger lists a partial pooled result in round 3 (2026-11-16), the full pooled result in round 4 (2026-11-16 and 2026-11-17) and the final result in round 5 (2026-11-17).
- Hardware: Mac M3 Pro, MPS backend (PyTorch's Apple GPU backend). Memory not recorded. No Colab units used.
- Wall time: round 3 about 4 h 20 min, on a GPU shared with other agents. Round 2 not recorded.
- Ledger: C27 (status refuted).
- Code: `playground/head_modes_gpt2/` (`cells.py`, `build.py`, `run_nb.py` for round 2; `cells_r3_base.py`, `cells_r3_extra.py`, `build_r3.py` for round 3). Figure script: `plot_wiki_selectivity.py`.
- Data: `playground/head_modes_gpt2/figdata/` (round 2) and `figdata_r3/` (round 3, 78 cluster reports).
- Notebooks: `experiments/head_modes_gpt2/head_modes_gpt2.ipynb` and `head_modes_gpt2_r3.ipynb`.
- Run doc: `docs/thesis/runs/head_modes_gpt2.md`.
