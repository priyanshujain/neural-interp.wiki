# Exp: head_modes_gpt2

## Summary

What: we test if GPT-2 attention heads have hit modes with distinct, selective causal writer sets, unlike neurons (C11).
Verdict: refuted. Within one dataset, 0 of 26 head-sets escape at 1,000 hits.
Lesson: modes attend to different tokens, but their writer ablations act the same. Every "escape" is a BOS split.

Status: refuted | Ledger: C27, C27 update, C27 final | Rounds: 2 and 3 (round-3 design finished in round 5) | Date: 2026-11-16 (pre-registrations), final result logged in round 5

## What we set out to do

C11 showed that a GELU neuron's modes share one output channel, `act * W_out`. So neuron modes cannot have separate downstream functions. A head writes `sum over s of attn(t, s) * x_s W_OV`, so different hits can write different directions. Review round 1 named head modes on heads with known multiple mechanisms as "the only remaining route to a positive mode claim". Round 1 continuity work had tested one attn-only head only.

## Hypothesis

Round 2, pre-registered: "If a head has several mechanisms, its hit modes write distinct output directions and have selective downstream effects." A head escapes the one-channel limit if D is above the shuffled p95, S is above the shuffled p95, and S is at least 1.5. A head with fewer than 2 kept modes does not escape.

Round 3, pre-registered: "Within one dataset, a head has at least 2 hit modes whose writer sets have selective causal effects", beyond a shuffled-label control. Same escape rule, per head-set (head x dataset).

## Experiment design

- Model: GPT-2 small, plain-torch port of playground/ioi_trace/walk.py (within 1.7e-4 of HF logits). LN scale frozen.
- Heads (13): name movers 9.9, 9.6, 10.0. Backup name movers 10.10, 10.6, 11.2. Induction 5.5, 6.9. Random 8.1, 7.4, 5.9, 6.0, 9.4 (layers 4 to 10, seed 0).
- Data: 1,600 WikiText-103 windows of 127 tokens plus `<|endoftext|>`. 2,000 IOI prompts from 8 templates, ABBA and BABA, seed 0.
- Hits: top positions by |DLA|, `DLA(t) = o_h(t) · centre(gamma_f * W_U[:, y_{t+1}]) / sigma_f(t)`.
- Hit vector: exact split of the attention score contrast `c = q_t · (k_{s*} - mean_{s<=t} k_s) / 8` into query-side and key-side writer parts. Length `2 (2 + 13 l)`.
- Modes: collapse_copies, weighted_jaccard, DensityPeakForest(5), SoftMembership(5, 0.8). Kept: share at least 0.05, at most 6.
- Metrics: (a) D = 1 minus mean pairwise cosine of mode-mean head outputs. (b) S = geometric mean of Sel_m, where Sel_m is the KL on mode m hits over KL on other hits, after mean ablation of the writers that carry 0.9 of mode m's positive mass. (c) Cramer's V of mode by attended token type.
- Control: shuffled mode labels, 20 seeds, writer sets recomputed.
- Round 2: 1,000 WikiText and 1,000 IOI hits clustered together. k-means robustness without a threshold.
- Round 3: WikiText and IOI clustered apart, 26 head-sets. Primary 1,000 hits. Robustness 200 and 2,000 hits. No k-means.
- Wilson 95% CI on the escape share. Bootstrap CI (2,000 resamples, seed 0) for S.

## Implementation

- The attention score is bilinear in query and key, so it splits exactly over writers on both sides. Writers: embedding, each earlier head, each earlier MLP, and one constant.
- Ablation replaces mode m's query-side writers in q and key-side writers in k by their means, for head h only, at every position. Then we measure downstream KL at each hit.
- Round 2 notebook: experiments/head_modes_gpt2/head_modes_gpt2.ipynb. Code: playground/head_modes_gpt2/ (build.py, cells.py, run_nb.py). Arrays and cluster reports: playground/head_modes_gpt2/figdata/.
- Round 3 notebook: experiments/head_modes_gpt2/head_modes_gpt2_r3.ipynb. Code: playground/head_modes_gpt2/ (build_r3.py, cells_r3_base.py, cells_r3_extra.py). Arrays and 78 cluster reports: playground/head_modes_gpt2/figdata_r3/.
- Compute: Mac M3 Pro (MPS) for both rounds. The round-3 full run took about 4 h 20 min on a shared GPU. No Colab units used.

## Results

![Head modes](images/figA2_head_modes.png)

Figure: docs/draft/figures/figA2_head_modes.png. It uses round-2 head 6.9 labels and attended types, and the round-3 1,000-hit head-sets.

### Round 2

The writer split is exact: largest relative error 2.5e-07.

Primary (DPF modes): 1 of 13 heads escapes (0.077, Wilson CI 0.014 to 0.333). The head is 6.9. Heads 9.9, 11.2, 8.1 and 9.4 have only 1 kept mode.

k-means robustness: 4 of 13 pass the same rule (0.308, Wilson CI 0.127 to 0.576): 6.9, 8.1, 9.4, 11.2.

| head | role | DPF modes | D (p95) | S (p95) | V (p95) | DPF escape | k-means modes, S | k-means escape |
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

Escaping S with 95% CI: 6.9 S 2.698 (2.315 to 3.175), Sel_m 6.885 and 1.057. k-means 11.2: 1.776 (1.501 to 2.162). 8.1: 2.224 (2.065 to 2.388). 9.4: 1.854 (1.704 to 2.008).

In all 5 escaping runs, one mode attends to BOS and the other to content. V is 0.977 to 1.000. Head 6.9: mode 0 has 1,526 hits (WikiText share 0.650, induction 0.97, mean DLA 0.855). Mode 1 has 474 hits (WikiText share 0.017, BOS 1.00, mean DLA -0.221). For 6.9 and 8.1 the BOS mode is almost all IOI, so the split also follows the dataset.

### Round 3

Primary: 0 of 26 head-sets escape at 1,000 hits (Wilson CI 0.000 to 0.129). WikiText 0 of 13, IOI 0 of 13 (each 0.000 to 0.228). Robust escapes: 0.

| head | set | modes | D (p95) | S (p95) | V (p95) | S 95% CI |
|---|---|---|---|---|---|---|
| 9.9 | wiki | 3 | 0.275 (0.045) | 0.973 (1.016) | 0.884 (0.074) | 0.836 to 1.118 |
| 9.9 | ioi | 6 | 0.298 (0.099) | 0.970 (1.006) | 0.000 (0.000) | 0.928 to 1.004 |
| 9.6 | wiki | 4 | 0.374 (0.080) | 1.067 (1.014) | 0.656 (0.091) | 1.007 to 1.121 |
| 9.6 | ioi | 6 | 0.188 (0.052) | 0.883 (1.008) | 0.401 (0.108) | 0.811 to 0.935 |
| 10.0 | wiki | 1 | | | | |
| 10.0 | ioi | 6 | 0.095 (0.036) | 0.740 (1.021) | 1.000 (0.091) | 0.685 to 0.793 |
| 10.10 | wiki | 5 | 0.696 (0.125) | 1.226 (1.086) | 0.669 (0.087) | 1.096 to 1.323 |
| 10.10 | ioi | 3 | 0.102 (0.024) | 1.177 (1.050) | 1.000 (0.114) | 1.100 to 1.251 |
| 10.6 | wiki | 3 | 0.090 (0.024) | 1.065 (1.003) | 0.735 (0.097) | 0.978 to 1.147 |
| 10.6 | ioi | 3 | 0.072 (0.028) | 0.570 (1.053) | 0.707 (0.070) | 0.510 to 0.627 |
| 11.2 | wiki | 3 | 0.034 (0.014) | 0.854 (1.141) | 0.661 (0.083) | 0.680 to 1.051 |
| 11.2 | ioi | 1 | | | | |
| 5.5 | wiki | 4 | 0.069 (0.007) | 1.047 (1.050) | 0.126 (0.088) | 0.833 to 1.084 |
| 5.5 | ioi | 6 | 0.154 (0.002) | 0.975 (1.007) | 0.000 (0.000) | 0.948 to 1.001 |
| 6.9 | wiki | 5 | 0.317 (0.029) | 1.012 (1.044) | 0.263 (0.079) | 0.834 to 1.119 |
| 6.9 | ioi | 3 | 0.038 (0.006) | 1.373 (1.004) | 0.707 (0.150) | 1.302 to 1.444 |
| 8.1 | wiki | 4 | 0.432 (0.032) | 1.085 (1.058) | 0.476 (0.062) | 1.027 to 1.138 |
| 8.1 | ioi | 1 | | | | |
| 7.4 | wiki | 5 | 0.225 (0.034) | 0.977 (1.084) | 0.505 (0.079) | 0.901 to 1.049 |
| 7.4 | ioi | 3 | 0.310 (0.002) | 0.829 (1.008) | 1.000 (0.064) | 0.793 to 0.862 |
| 5.9 | wiki | 6 | 0.118 (0.007) | 1.162 (1.037) | 0.144 (0.101) | 1.058 to 1.238 |
| 5.9 | ioi | 6 | 0.034 (0.001) | 1.016 (1.009) | 0.510 (0.108) | 0.985 to 1.045 |
| 6.0 | wiki | 2 | 0.039 (0.029) | 0.955 (1.006) | 1.000 (0.081) | 0.810 to 1.166 |
| 6.0 | ioi | 5 | 0.183 (0.005) | 0.838 (1.020) | 1.000 (0.098) | 0.799 to 0.876 |
| 9.4 | wiki | 1 | | | | |
| 9.4 | ioi | 3 | 0.045 (0.003) | 1.104 (1.034) | 0.484 (0.079) | 1.062 to 1.141 |

- D passes in all 22 head-sets with 2 or more modes. S fails in every head-set. The largest S is 1.373 (6.9 IOI). 9 of 22 have S above the shuffled p95 but below 1.5.
- Robustness: at 200 hits, 1 of 26 escapes (9.6 WikiText). At 2,000 hits, 2 of 26 escape: 5.5 IOI (S 9.269, CI 7.018 to 14.709) and 6.9 IOI (S 3.790, CI 3.395 to 4.242). None escapes at 1,000 hits, so none is robust.
- Both 2,000-hit escapes split "attend to BOS" from "attend to an induction source". The BOS hits enter only at 2,000 hits, where |DLA| is small.

### Cluster report example

From playground/head_modes_gpt2/figdata_r3/cluster_report_6_9_ioi_2000.md. `[[x]]` marks the hit token. `{{x}}` marks the most attended source token. Top 3 hits per mode.

Mode 0: n = 1241, WikiText share 0.00, mean DLA -0.184. Attended types: BOS 1.00.

1. DLA -0.485: `{{<|endoftext|>}}While Lisa and Mark were working at the store,[[ Lisa]]` -> next: ' gave'
2. DLA -0.483: `{{<|endoftext|>}}After Dan and Sarah went to the garden,[[ Dan]]` -> next: ' gave'
3. DLA -0.473: `{{<|endoftext|>}}While Lisa and Mark were working at the station,[[ Lisa]]` -> next: ' gave'

Mode 1: n = 586, WikiText share 0.00, mean DLA -0.280. Attended types: BOS 0.06, induction 0.88, name 0.06.

1. DLA -0.575: `<|endoftext|>While David and{{ Ryan}} were working at the market,[[ David]]` -> next: ' gave'
2. DLA -0.553: `<|endoftext|>While David and{{ Ryan}} were working at the office,[[ David]]` -> next: ' gave'
3. DLA -0.514: `<|endoftext|>After Paul{{ and}} Mark went to the store,[[ Paul]]` -> next: ' gave'

The two modes differ only in where the head looks: the start token or the token after the earlier copy of the name. The hit tokens and next tokens are the same kind.

## Deviations and bugs

Round 2:

1. A laptop crash killed the first attempt before any results. The run restarted from the same code.
2. Fixes, not design changes: ablation computes logits only at hit positions (the full logit tensor needed 3.3 GB per group). The head loop skips finished heads. Cells were split to stay under 15 lines.
3. A smoke run (64 windows, 200 IOI prompts, 100 hits, heads 9.9 and 5.5) is in playground/head_modes_gpt2/figdata_quick/. It is not a result.
4. Engineering failure: the background run died twice when the agent exited. Review round 2 found only 1 of 13 heads (an nbclient AssertionError in full_run.log), while the summary said "running". Review round 3 found only 2 of 13 heads ("Parent appears to have exited"). The fix was to run detached with nohup.

Round 3:

1. The first notebook run failed with `NameError: split_error is not defined`. The round-3 base cells did not copy the function from round 2. We added it unchanged. Failed log: playground/head_modes_gpt2/nohup_run_failed_r3.log.
2. A smoke test on head 6.9 IOI matched the later full result. It was stopped during its 2,000-hit set, to free the shared GPU.
3. The full run used the Mac, not Colab. It took about 4 h 20 min.

## What we learned

- Head modes differ in output direction (D passes everywhere) and in attended token (V high). But ablation of one mode's writers does not hurt that mode 1.5 times more than others. This matches C11 for neurons: modes share a causal channel.
- Round 2 mixed datasets, so the easiest split was IOI against WikiText. Review round 2 found the 9.9 k-means split had Cramer V 0.876 with dataset. Round 3 removed that confound.
- Every escape in either round is a BOS (null-attention) mode against a content mode. This is the known attention-sink effect, not a second mechanism.
- The DPF keep threshold, not the head, decides the mode count. Head 9.9 had 4 modes at 200 hits and 1 at 2,000.
- Prior work (HeadVis, Franco and Crovella 2024, Lorsa 2025) does Q/K/O separation but no per-mode selective ablation against a shuffled-label null. So the negative result is new in form.
- A background job that does not survive the agent wastes rounds. Run long jobs detached and checkpoint per unit.

## Follow-ups

- Decision (C27 final, review round 5): drop head modes from the paper as a positive claim. Report it as a negative in an appendix. Do not reopen it.
- Review round 6 lists the paper line: "0 of 26 within-dataset head-sets show distinct modes."
- Related: [Exp-continuity-modes](Exp-continuity-modes).
