# Exp-gender-medium-heads: where the gap lives in GPT-2 medium

## Summary

- What: we ran the S-swap patch on every head and MLP in GPT-2 medium and GPT-2 small, with the same prompts.
- Verdict: refuted for GPT-2 medium. H1 passes; H2, H3, H4 and H5 fail.
- Lesson: GPT-2 medium has no context path; its gap is a readout effect. In small, about 57% of the gap is context.

Status: refuted (medium mechanism) | Ledger: C47 | Round: 6 | Date: 2026-11-16

## What we set out to do

Review round 5, blocker 4, and round 6, item 5. [Exp-gender-names-models](Exp-gender-names-models) found a 0.608 logit gap in GPT-2 medium, but AtP top 10 found no gender neuron. This run locates the gap at head and MLP level and compares it with GPT-2 small.

## Hypothesis

Pre-registered:

- H1: G_S in medium has lower CI above 0.
- H2: in medium, at least one head or MLP layer has share at least 0.2 with lower CI above 0.
- H3: a head at relative depth 0.55 to 0.80 (layers 13 to 19) has share at least 0.2 and attends more to S2 than to IO.
- H4: MLP at END in layer 22 or 23 has share at least 0.2.
- H5: top-5 heads (selected on seed 1) patched jointly. On seeds 2 and 3, freezing the last 2 MLPs at END cuts the joint Delta by at least 25% (ratio upper CI below 0.75).
- The same tests run on GPT-2 small as a positive check.

The context and readout split and the direct logit attribution are post hoc.

## Experiment design

- Models: GPT-2 medium (384 heads) and GPT-2 small (144 heads).
- N100 names, seeds 1 to 3, 72 groups, 30 MIX prompts per group, 2,160 prompts.
- Sg and Sn counterfactuals as Exp-gender-mechanism. Generator `default_rng([seed, group, 77])`.
- `share_c = Delta_c / G_S` per group. MLPs patched at all positions, END, and S1+S2 jointly. No S2-only patch.
- Statistics: 10,000 bootstrap resamples over groups, seed 0.

## Implementation

- Code: playground/gender_medium_heads/gmh.py, analyze.py, path.py, readout.py, extra.py, make_nb.py
- Outputs: playground/gender_medium_heads/out_gpt2/, out_gpt2-medium/, mac_medium_partial/, figdata/
- Notebook: experiments/gender_medium_heads/gender_medium_heads.ipynb
- Colab notebook: playground/gender_medium_heads/colab/medium_colab.ipynb
- Compute: GPT-2 medium on a Colab L4, about 1.9 units. GPT-2 small on the Mac (MPS). Raw medium outputs also in R2 runs/gender_medium_heads/.

## Results

| model | G_S | G_S ABBA | G_S BABA |
|---|---|---|---|
| GPT-2 small | 1.245 [1.167, 1.325] | 1.346 | 1.144 |
| GPT-2 medium | 0.633 [0.523, 0.745] | 1.032 [0.930, 1.132] | 0.234 [0.143, 0.319] |

H1 passes.

GPT-2 small (positive check): 9.7 share 0.718, 8.10 0.619, MLP0 0.577, MLP11 at END 0.541. H2, H3 and H4 pass.

GPT-2 medium: name embedding Delta -0.014 [-0.082, 0.054]. All MLPs 0.006. No single component reaches share 0.2 with lower CI above 0. Largest: MLP0 at S1+S2 0.375 [-0.096, 0.959], head 17.4 0.292 [-0.176, 0.899]. H2, H3 and H4 fail. Single components move LD by up to 0.33 logits in both directions and cancel.

H5: medium ratio 1.099 [1.093, 1.106], fail. Small ratio 0.767 [0.755, 0.779], also fail (threshold 0.75).

Post hoc split (LD with the tokens of x):

| model | G_S | context part | readout part |
|---|---|---|---|
| GPT-2 small | 1.245 | 0.708 [0.622, 0.790] | 0.537 [0.459, 0.616] |
| GPT-2 medium | 0.633 | -0.014 [-0.082, 0.054] | 0.647 [0.548, 0.747] |

On clean x, `logit(b') - logit(b'')` (b' of IO gender, b'' of S gender, neither in the prompt) is 0.278 [0.193, 0.364] in medium and 0.659 [0.571, 0.750] in small. In medium, head 15.14 gives the largest direct push (+0.140).

![Context and readout split](images/fig5_split.png)

## Deviations and bugs

- In medium many BABA groups have G_S near 0, so per-group shares are unstable. The pre-registered rules were kept. The ratio of means was added with no threshold.
- GPT-2 medium moved to a Colab L4 because the Mac estimate was over 4 h. Mac files for 2 groups are a CUDA against MPS check: max difference 0.00003 logits.

## What we learned

GPT-2 medium has no S-inhibition plus late-MLP gender path. The S name in context does not change LD for fixed tokens. The gap is on the answer side: the END state favours names of the IO gender, so an S name of the other gender loses less. The H5 rule was too strict even for small, where late MLPs mediate about 23%. The split also corrects the small story: only about 57% of its gap goes through the head circuit. The mechanism claim holds for GPT-2 small only. The ABBA against BABA difference in medium is not explained.

## Follow-ups

- [Exp-gender-mechanism](Exp-gender-mechanism) and [Exp-gender-paths](Exp-gender-paths): the GPT-2 small mechanism this run qualifies.
- [Exp-second-model-ioi-neurons](Exp-second-model-ioi-neurons): earlier GPT-2 medium neuron result.
