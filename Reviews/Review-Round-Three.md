# Review Round 3

## Summary

What: a harsh review of frozen_ln_confirm, head_modes_gpt2, lowact_rerun, privileged_basis and ioi_neurons_seeds.
Verdict: the frozen-LN headline died on held-out data; lowact_rerun is the cleanest positive; IOI neurons revealed a gender confound.
Lesson: the round-2 in-sample win did not survive a held-out split, and an accidental dataset confound became the new lead.

Status: partly supported | Ledger IDs: C31 to C35 | Round: 3 | Date: 2026-11-16 (file date)

## What we set out to do

Round 3 ran the round-2 list. The review checked if frozen LN helps attribution on held-out data. It also checked the low-activation claim at full scale and the IOI neurons over three seeds.

## Hypothesis

No own hypothesis. Run claims: AtP-LN is at least as faithful as EAP-IG; near-mean positions hold a share of neuron effect; top GW-LN IOI neurons are causal.

## Experiment design

Source: docs/thesis/runs/review_round3.md. The reviewer loaded frozen_ln_confirm/figdata/summary.json, privileged_basis/round3/figdata/summary.json, ioi_neurons_seeds/figdata/gender_split.json and lowact_rerun/summary.json. It checked the process list for head_modes_gpt2. No forward passes.

## Implementation

Read-only review with saved-array spot checks. Compute: none. It also checked colab_spend.md: one round-3 line (lowact_rerun, L4, 197.06 to 194.16), 16.1 units above the 178.06 floor.

## Results

| run | key numbers | reviewer verdict |
|---|---|---|
| frozen_ln_confirm | IOI at 5%: D = -0.005 [-0.032, 0.019]. SVA -0.420. Greater-than +0.047. D at 2% positive on all three tasks (post hoc). | negative, ready |
| head_modes_gpt2 | 2 of 13 heads. 9.9: 1 DPF mode. 9.6: S 1.085, V 0.784. | not ready, process failure |
| lowact_rerun | Near-mean positions hold 0.269 [0.206, 0.333] (L1) and 0.207 [0.166, 0.253] (L5). p97.5 sample misses 0.533 and 0.455. IG minus activation top-n 0.255 and 0.117. Per token, high positions carry 20.6 (L1) and 41.9 (L5) times the low effect. | ready, scoped |
| privileged_basis | f_check 5.7e-13 to 1.2e-12. Top-32 mean abs x dims remove 0.948, 0.940, 0.940 of the log basis effect. Random dims at most 0.068; kurtosis sets at most 0.300. S1 lower bounds 0.887, 0.872, 0.901. | ready, S1 failed by margin |
| ioi_neurons_seeds | 10 of 10 top GW-LN neurons pass A1. The 6 positive neurons remove 0.288 [0.252, 0.326] of LD; random p95 0.002. L11 n2926: 0.001 and -0.003 on same gender, 0.26 and 0.27 on mixed. 9 of 11 round-2 conclusions hold over 3 seeds; I5 and J3 fail. First-appearance bias cleared (16 of 27 heads both ways). | Part A ready; gender split post hoc |

Main criticisms:

- The IOI |1-F| CIs in frozen_ln_confirm are biased (AtP err 0.1232, CI [0.1193, 0.1602]). Only paired D CIs can be cited.
- The 2% budget effect is budget shopping unless pre-registered. RelP and GIM already contain the LN rule. AtP-LN is not a method.
- lowact_rerun: top-damage neurons only, mean ablation only, C5 is a near identity. Phrase as "activation-sampled explanations miss a fifth to a quarter of the effect".
- ioi_neurons_seeds: the IOI generator mixes name genders. L11 n2926 is a pure gender output neuron. L5 n1319 gives 0.455 on IO F / S M and -0.024 on F/F. L6 n330 (0.21 to 0.34) and L5 n794 (0.17 to 0.21) look gender independent. Same-gender cells have n = 127 to 223 and no CIs.
- Do not cite the GW-LN minus AtP F gap (+0.101 [0.031, 0.210]); F rewards overshoot.

## Deviations and bugs

- head_modes_gpt2 died a second time. The log ends with "Parent appears to have exited". The background process does not survive the agent. Fix: nohup or Colab with a checkpoint per head.
- lowact_rerun had two 17-line notebook cells to fix or log.

## What we learned

The headline of round 2 was an in-sample artefact. A dataset critique emerged instead: the standard IOI set lets GPT-2 use gender, and circuit methods pick it up. The reviewer proposed a new story: "What attribution cuts miss in GPT-2: sampled explanations, shortcuts and bases".

## Follow-ups

Ranked round-4 list and outcome:

1. ioi_gender: pre-registered same-gender rerun plus circuit discovery on a gender-balanced set. Ran.
2. head_modes_gpt2 under nohup or Colab. Finished in round 5.
3. lowact_baselines with zero and resample ablation and random neurons. Ran.
4. Second model for lowact and IOI neurons. Ran as second_model on GPT-2 medium.
5. Optional privileged_basis k = 64. Not run.
6. Drop frozen LN as a method and continuity work.

Previous: [Review-Round-Two](Review-Round-Two). Next: [Review-Round-Four](Review-Round-Four).
