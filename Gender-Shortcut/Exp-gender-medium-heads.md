# Does GPT-2 medium read the gender of the subject, as GPT-2 small does?

GPT-2 medium scores the indirect object higher when the two names have different genders. The gap is 0.633 logits. We asked which heads and MLP layers carry this gap, and we ran the same test on GPT-2 small. In GPT-2 small, the gender of the repeated name changes how the circuit reads the context: this context part is 0.708 logits of a 1.245 logit gap. In GPT-2 medium the net context part is -0.014 logits, so about 0, and the gap comes from the answer side: the last position prefers names of the indirect object's gender. The mechanism of [Exp-gender-mechanism](Exp-gender-mechanism) therefore holds for GPT-2 small only, among the two models tested.

## Background

The task is indirect object identification (IOI). A prompt names two people, then repeats one of them. The model must predict the other name. Example: "Then, Christine and Jerry went to the school. Jerry gave a ball to". The correct answer is the indirect object (IO), "Christine". The repeated name is the subject (S), "Jerry". S1 is its first position, S2 its second position. END is the last token position, where the model predicts the next token.

The metric is the logit difference (LD): the logit of the IO name minus the logit of the S name at END, in logits. A higher LD means the model prefers the correct name more.

We call a prompt MIX when IO and S have different genders. We call it SAME when they have the same gender. Earlier runs found that LD is higher on MIX prompts. In GPT-2 medium, [Exp-gender-names-models](Exp-gender-names-models) measured a MIX minus SAME gap of 0.608 logits with 30 names and 0.549 logits with 100 names. A gradient-based neuron search (attribution patching, AtP) took the top 10 neurons and found no gender neuron there. In GPT-2 small, [Exp-gender-mechanism](Exp-gender-mechanism) located the gap in heads that suppress the S name (S-inhibition heads) and in late MLP layers. This run asks if GPT-2 medium uses the same path.

Terms used on this page:

- Swap with gender change (Sg): S1 and S2 become a new name of the IO gender. The prompt becomes SAME.
- Swap with name control (Sn): S1 and S2 become a new name of the S gender. The prompt stays MIX. This control removes the effect of a new name alone.
- Behavioural gap (G_S): mean LD on Sn prompts minus mean LD on Sg prompts, each scored with its own names. It is the paired version of the MIX minus SAME gap.
- Activation patching: we run the clean prompt, but copy the output of one part (a head or an MLP layer) from a counterfactual run. The change in LD shows what that part carries.
- Delta of a part: LD on the clean prompt with that part copied from the Sn run, minus LD with it copied from the Sg run. LD here uses the names of the clean prompt.
- Share of a part: Delta divided by G_S per group, then the mean over groups.
- Group: one template in one name order, with its 30 MIX prompts. Each seed has 24 groups.
- Head L.H: head H in layer L, for example head 17.4.
- ABBA and BABA: the two name orders of the templates. In ABBA the IO comes first in the prompt, in BABA the S comes first.

## Question and prediction

Hypothesis: GPT-2 medium carries the gap with an S-inhibition path and late MLP layers, as GPT-2 small does. We wrote these pass criteria before the run:

- Gap present (H1): G_S in medium has a lower 95% confidence bound above 0. Without a gap there is nothing to locate.
- One part located (H2): at least one single head or MLP layer has share 0.2 or more, with the lower bound above 0. This tests if the gap sits in a few parts.
- S-inhibition analog (H3): a head at relative depth 0.55 to 0.80 (layers 13 to 19 of 24) has share 0.2 or more, and it attends from END more to S2 than to IO. This matches the S-inhibition heads of GPT-2 small (layers 7 to 9).
- Late MLP analog (H4): the MLP at END of layer 22 or 23 has share 0.2 or more, with the lower bound above 0. This matches MLP 11 at END in GPT-2 small.
- Path (H5): we patch the top 5 heads together. Then we freeze the last 2 MLP layers at END to their clean values. The joint Delta must fall by 25% or more (upper bound of the ratio below 0.75). This tests if the heads act through the late MLPs.

The path verdict needs H3, H4 and H5. We ran the same tests on GPT-2 small as a positive check: if they fail there, the rules do not capture the known mechanism.

## Method

1. We built IOI prompts from 100 names (50 female, 50 male). The same prompts went to both models.
2. For each MIX prompt we made one Sg and one Sn counterfactual.
3. We measured G_S per group.
4. We patched each part from the Sn run and from the Sg run into the clean run and took Delta. Parts: every head (384 in medium, 144 in small), every MLP layer at all positions, at END only, and at S1 and S2 together. We did not patch at S2 alone. In GPT-2 small an S2-only patch made S1 and S2 disagree in gender, which mixes two effects.
5. We patched all heads together, all MLP layers together, and the name embedding at S1 and S2.
6. For H5 we selected the top 5 heads on seed 1 only, and tested on seeds 2 and 3. This split removes selection bias.

During the run we saw that many BABA groups in medium have G_S near 0. A share divides by G_S, so it becomes unstable there. We kept the planned share rules. We also report a ratio of means (mean Delta over mean G_S), with no threshold.

After the main tests we added two checks with no threshold. First, a split of G_S. The context part is the Delta of the S embedding patch: it changes all S information in the context, but LD keeps the clean names. The readout part is G_S minus the context part: it comes only from which S name gets scored. Second, a direct logit attribution: the contribution of each head and MLP output to a logit difference at END, with the layer norm scale fixed.

Exact settings:

- Prompts: seeds 1, 2, 3, 24 groups per seed, 30 MIX prompts per group, 72 groups, 2,160 prompts per model.
- Counterfactual names: generator `numpy.random.default_rng([seed, group, 77])`, one draw per prompt, Sg then Sn.
- Statistics: mean over 72 groups, 10,000 bootstrap resamples over groups, bootstrap seed 0.
- H5: top 5 heads from seed 1, test on 48 groups of seeds 2 and 3.

## Results

### Both models show the gap, medium at about half the size (derived: 0.633 / 1.245 = 0.51)

| model | LD clean (logits) | LD Sn (logits) | LD Sg (logits) | G_S (logits) | G_S ABBA (logits) | G_S BABA (logits) |
|---|---|---|---|---|---|---|
| GPT-2 small | 4.590 | 4.587 | 3.342 | 1.245 [1.167, 1.325] | 1.346 | 1.144 |
| GPT-2 medium | 4.486 | 4.497 | 3.863 | 0.633 [0.523, 0.745] | 1.032 [0.930, 1.132] | 0.234 [0.143, 0.319] |

Brackets give the 95% bootstrap confidence interval (CI). H1 passes. Per seed, the medium gap is 0.625, 0.550 and 0.724 logits. Most of the medium gap sits in ABBA groups. In BABA groups it is 0.234 logits, and 8 of 36 BABA groups have G_S below 0.

### GPT-2 small passes the location tests

The positive check works for H2 to H4 in small. The largest single shares are head 9.7 (0.718 [0.649, 0.803]), head 8.10 (0.619), MLP 0 (0.577) and MLP 11 at END (0.541 [0.488, 0.602]). 13 parts pass H2. H3 passes: heads 7.3, 7.9, 8.6, 8.10 and 9.7 attend from END more to S2 than to IO. For example, head 8.6 gives 0.738 attention to S2 and 0.041 to IO. H4 passes with MLP 11 at END. These results repeat [Exp-gender-mechanism](Exp-gender-mechanism) with the new names.

### GPT-2 medium has no single carrier

No head or MLP layer in medium reaches share 0.2 with a lower bound above 0. H2, H3 and H4 fail.

| part (GPT-2 medium) | share per group | Delta (logits) |
|---|---|---|
| MLP 0 at S1+S2 | 0.375 [-0.096, 0.959] | -0.012 |
| head 17.4 | 0.292 [-0.176, 0.899] | -0.099 |
| head 18.8 | 0.259 [-0.492, 1.287] | -0.273 |
| head 12.3 | -0.187 [-1.140, 0.537] | +0.298 |
| MLP 20 | 0.168 [-0.266, 0.494] | +0.239 |
| MLP 22 at END | 0.022 [-0.064, 0.150] | -0.026 |
| MLP 23 at END | -0.099 [-0.254, 0.021] | +0.006 |

Every CI includes 0. The share and the Delta can have opposite signs, because the share is a mean of per-group ratios with unstable BABA denominators. The ratio of means gives head 19.1 0.51, head 16.0 0.49, head 12.3 0.47, head 18.8 -0.43 and head 15.4 -0.33.

### In medium, single parts move LD but cancel

![Panel A: context and readout parts of the gap in both models. Panel B: largest single Deltas in GPT-2 medium, and the S name embedding Delta.](images/gender_medium_heads_split.png)

Panel A shows that the small gap has a large context part, and the medium gap has none. Panel B shows that single medium parts move LD by up to 0.33 logits in both directions. Their total, through the S name embedding patch, is -0.014 [-0.082, 0.054] logits. All heads together give the same -0.014 logits. All MLP layers together give 0.006 [-0.061, 0.074] logits.

### The path test fails in both models

H5 fails in medium. The top 5 heads on seed 1 are 19.1, 16.0, 12.3, 13.4 and 15.8. Their joint Delta is 1.557 [1.487, 1.626] logits. With MLP 22 and 23 at END frozen, it is 1.710 logits. The ratio is 1.099 [1.093, 1.106], so freezing raises the effect.

H5 also fails in small. The top 5 heads are 9.7, 8.10, 7.3, 7.9 and 6.0. Their joint Delta is 2.529 [2.421, 2.644] logits, and 1.945 logits with the late MLPs frozen. The ratio is 0.767 [0.755, 0.779], below 1 but above the 0.75 threshold. So the late MLPs carry about 23% of the joint head effect in small. The 25% rule was too strict for the known mechanism.

### The medium gap is a readout effect

| model | G_S (logits) | context part (logits) | readout part (logits) |
|---|---|---|---|
| GPT-2 small | 1.245 | 0.708 [0.622, 0.790] | 0.537 [0.459, 0.616] |
| GPT-2 medium | 0.633 | -0.014 [-0.082, 0.054] | 0.647 [0.548, 0.747] |

In small, about 57% of the gap is context (derived: 0.708 / 1.245). In medium, the context part is about 0 and the readout part is the whole gap. A new S name in the context does not change LD for fixed names. The gap appears because the model gives a higher logit to an S name of the IO gender.

A direct check confirms this. On clean prompts, take two names that are not in the prompt: b' of the IO gender and b'' of the S gender. The logit of b' minus the logit of b'' is 0.278 [0.193, 0.364] logits in medium and 0.659 [0.571, 0.750] in small. So the END state prefers names of the IO gender.

Direct logit attribution of this difference in medium: head 15.14 gives the largest push, +0.140 [0.122, 0.158] logits. Its END attention to IO is 0.592. Next are head 12.3 (+0.114), MLP 19 (+0.106), head 13.4 (+0.075) and MLP 20 (+0.071). Against it: head 18.9 (-0.116), head 22.14 (-0.093) and head 23.3 (-0.092). Heads sum to 0.121 logits and MLPs to 0.137 logits. In small, MLP 11 (+0.224) and head 8.10 (+0.157) lead, and head 10.7 (-0.236) pushes against.

## Worked example

Take the GPT-2 medium prompt "Then, Christine and Jerry went to the school. Jerry gave a ball to" (seed 1, group 0). The IO is Christine, the S is Jerry. Clean LD is 3.093 logits.

1. Sn replaces both Jerry tokens with Richard, a male name. LD becomes 3.470 logits.
2. Sg replaces both Jerry tokens with Shirley, a female name like Christine. LD becomes 2.838 logits.
3. The gap for this prompt is 3.470 minus 2.838, so 0.632 logits. This is close to the medium mean of 0.633.
4. Over all groups, the S embedding patch moves LD by -0.014 logits, about 0. So on average the drop from Sn to Sg comes from the scored S name, not from the context.

We do not have a per-prompt context and readout split for this prompt. Step 4 uses the mean over all 72 groups, not this prompt.

## What this means

The gender shortcut exists in GPT-2 medium, but it does not use the GPT-2 small circuit. In small, S-inhibition heads read the gender of S from the context. In medium, the net context effect is 0. The END state favours names of the IO gender, so an S name of the other gender loses less. So a claim about the gender mechanism must name the model. The general claim of [Exp-gender-mechanism](Exp-gender-mechanism) and [Exp-gender-paths](Exp-gender-paths) holds for GPT-2 small only, among the two models tested. The earlier medium neuron result is in [Exp-second-model-ioi-neurons](Exp-second-model-ioi-neurons). The ledger records no follow-up experiment yet.

## Limits

- The context and readout split and the direct logit attribution came after the main tests and have no planned threshold.
- Direct logit attribution ignores indirect paths.
- The per-group share is unstable in medium, because many BABA groups have G_S near 0. The planned rules use it anyway.
- The ABBA against BABA difference in medium (1.032 against 0.234 logits) has no explanation.
- The context part is a net effect. Single medium heads move LD by up to 0.33 logits and cancel, so context paths may exist.
- The direct check on unseen names gives 0.278 logits in medium, below the readout part of 0.647. The sources do not reconcile the two numbers.
- Each prompt has one counterfactual draw.
- We did not run the 30-name list here.
- Medium ran on CUDA and small on Apple MPS. For seed 1 group 0 the two backends differ by at most 0.00003 logits.

## Run details

- Date: 2026-11-16. Ledger id: C47.
- Hardware: GPT-2 medium on a Colab L4 GPU (CUDA, fp32), about 1.9 compute units. GPT-2 small on the Mac (MPS). The Mac medium run was stopped after seed 1 groups 0 and 1, because its estimate was over 4 h.
- Wall time: not recorded in the sources.
- Code: `playground/gender_medium_heads/` (`gmh.py`, `analyze.py`, `path.py`, `readout.py`, `extra.py`, `make_nb.py`), figure script `plot_wiki.py`.
- Outputs: `out_gpt2/`, `out_gpt2-medium/`, `mac_medium_partial/`, `figdata/`. Raw medium outputs also in R2 `runs/gender_medium_heads/`.
- Notebook: `experiments/gender_medium_heads/gender_medium_heads.ipynb`. Colab notebook: `playground/gender_medium_heads/colab/medium_colab.ipynb`.
- Run doc: `docs/thesis/runs/gender_medium_heads.md`.
