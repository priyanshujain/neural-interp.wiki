# Do the IOI neurons of GPT-2 small also exist in GPT-2 medium?

In GPT-2 small, a few MLP neurons carry a large share of an indirect-object task, and some of them read name gender. We asked if this result holds in the larger GPT-2 medium when name gender cannot help. We picked 10 neurons with a gradient estimate on same-gender prompts, then ablated each one on new prompts. Together the 7 positive-score neurons remove 19.4% of the logit difference, against at most 0.3% for random neuron sets. But only 5 of 10 neurons pass the per-neuron test, so the replication rule, written before the run, fails. No neuron reads gender, and most neurons fire on a repeated name, as in GPT-2 small.

## Background

**The task.** IOI (indirect object identification) is a sentence where the model must name the right person. An example built from the first template (names chosen for illustration):

> Then, Mary and Laura went to the park. Mary gave a kiss to

This prompt is the first held-out prompt of group 1 (seed 1) in the run data. The correct next word is " Laura", the indirect object (IO). " Mary" is the subject (S), named twice. We mark four token positions: S1 (first " Mary"), S1+1 (the token after S1), S2 (second " Mary") and END (the last token, " to"). The two name orders are ABBA (IO named first, as in "Laura and Mary ... Mary gave") and BABA (S named first, as in the prompt above). A group is one template in one order: 8 templates, 2 orders, 16 groups.

**The metric.** The logit difference (LD) is logit(IO) minus logit(S) at END. A high LD means the model prefers the correct name.

**Ablation and effect.** We ablate a neuron at one position: we replace its activation with its mean over ABC prompts. An ABC prompt uses three different names, for example "Then, Mary and Laura went to the park. Kate gave a kiss to" (written for illustration, not a logged prompt). So the mean keeps the sentence shape but has no repeated name. The effect e is (LD clean minus LD ablated) divided by LD clean. An effect of 0.10 means the ablation removes 10% of the logit difference. A negative effect means the ablation raises LD.

**The earlier result.** In [Exp-ioi-neurons-seeds](Exp-ioi-neurons-seeds), all 10 selected GPT-2 small neurons changed LD in the predicted direction on held-out prompts. The 6 positive neurons together removed 0.288 [0.252, 0.326] of LD (95% bootstrap CI). Those prompts mixed genders at random. Later analysis found that one neuron (L11 n2926) acts only when IO and S differ in gender. So gender cues may have made the GPT-2 small effects larger.

**Why GPT-2 medium.** GPT-2 medium has 24 layers and 4,096 MLP neurons per layer. It uses the GPT-2 small tokenizer, so all names stay single tokens and the templates transfer without change. It shares the training data of GPT-2 small. So this run tests a larger model, not a different training run.

**Neuron names.** "L10 n1028" means neuron 1028 in the MLP of layer 10 (layers count from 0).

## Question and prediction

Hypothesis: a few MLP neurons carry a large share of IOI in GPT-2 medium too, also when IO and S share a gender.

Pass criteria, all on held-out same-gender prompts:

- **Single neuron test (B1).** The effect has the predicted sign, is at least 0.02, and is larger than the 99th percentile of |e| over 100 random neurons. This tests that each selected neuron matters more than a random neuron of the same layer.
- **Neuron set test (B2).** All positive-score neurons ablated together have e at least 0.10, a CI low end above 0, and e above the 95th percentile of 100 matched random sets. This tests that the group carries a large share of the task.
- **Replication rule.** At least 8 of 10 neurons pass the single neuron test, and the set test passes.
- **Gender neuron test.** On mixed-gender prompts, a neuron is a gender neuron if its signed effect is larger when IO and S differ in gender (CI low end above 0), and its same-gender effect is at most 0.25 times its opposite-gender effect. We expected few or no gender neurons, because we selected on same-gender prompts.

## Method

1. **Prompts.** We used the 8 templates of the GPT-2 small run, each in ABBA and BABA order (16 groups), and its 30 names (17 male, 13 female). In a same-gender prompt, all three names (IO, S and the ABC name) have one gender. This removes gender as a cue for the answer.
2. **Selection.** We scored every MLP neuron in all 24 layers at END, S2 and S1+1 with AtP (attribution patching). AtP is a first-order estimate: (activation minus ABC mean) times the gradient of LD with respect to the activation. It predicts the ablation effect without an ablation. We summed the score over the 16 groups and kept the top 10 (neuron, position) pairs by absolute score. A positive score predicts that ablation lowers LD.
3. **Held-out test.** We ablated each neuron on new same-gender prompts and measured e. New prompts remove the risk that selection fits noise in the selection prompts.
4. **Random controls.** For each neuron, we ablated 100 random neurons of the same layer at the same position. For each set, we ablated 100 random sets with the same layer and position mix. These show how large an effect a random neuron gives.
5. **Gender test.** We repeated the ablations on mixed-gender prompts and split them by whether IO and S share a gender.
6. **Reading.** We recorded each neuron's mean activation at S1, S2, IO and END, its top output tokens, and its top 10 contexts in WikiText-103 (a Wikipedia text corpus).

The GPT-2 small run used a different selection method (GW-LN, a gradient walk with frozen LayerNorm scale). Its code works only for GPT-2 small. So this run changes the model and the selection method at the same time.

Exact settings:

- Model: HF `gpt2-medium`.
- Selection set: same-gender, prompt seed 0, 30 prompts per group (480 prompts).
- Held-out test set: same-gender, prompt seeds 1, 2, 3, 15 prompts per group (48 groups, 720 prompts).
- Gender test set: mixed, seeds 1, 2, 3, 30 prompts per group (1,440 prompts).
- ABC means: 40 ABC prompts per group and seed, with the gender rule of the prompts they serve.
- Generator per group: `numpy.random.default_rng(1000 * seed + group)`, plus 500 for the mixed set.
- Random neurons: torch seed 0. Random sets: seed 1.
- Bootstrap: 10,000 resamples, seed 0, over groups (held-out test) or over prompts (gender test).

## Results

### Half of the neurons pass the single neuron test

Five of 10 neurons pass, and the rule needs 8. So the pre-registered replication rule fails.

![AtP prediction against measured effect, and the gender split](images/second_model_ioi_atp_vs_ablation.png)

*Left: for each neuron, the AtP prediction (blue) lies further from zero than the measured effect (orange). Right: six neurons have a larger same-gender effect (orange) than opposite-gender effect (blue). Four neurons with effects under 0.012 show the reverse.*

| neuron and position | AtP prediction (share of LD) | measured effect e [95% CI] | random neurons, p99 of abs(e) | single neuron test |
|---|---|---|---|---|
| L10 n1028 S2 | +0.202 | +0.097 [0.070, 0.127] | 0.0010 | pass |
| L10 n882 S2 | -0.183 | -0.091 [-0.119, -0.065] | 0.0016 | pass |
| L7 n2014 S2 | +0.122 | +0.016 [0.011, 0.021] | 0.0006 | fail (below 0.02) |
| L13 n3806 END | -0.118 | -0.096 [-0.126, -0.069] | 0.0011 | pass |
| L7 n1015 S2 | -0.110 | +0.005 [0.003, 0.008] | 0.0011 | fail (wrong sign) |
| L13 n1238 END | +0.099 | +0.092 [0.065, 0.120] | 0.0006 | pass |
| L10 n2673 S2 | +0.065 | +0.004 [0.003, 0.005] | 0.0014 | fail |
| L9 n367 S2 | +0.059 | +0.025 [0.021, 0.030] | 0.0006 | pass |
| L8 n2667 S2 | +0.058 | +0.002 [-0.002, 0.006] | 0.0013 | fail |
| L10 n3039 S2 | +0.052 | +0.006 [0.000, 0.012] | 0.0013 | fail |

Each row is one neuron ablated alone, 48 groups. All 10 effects are larger than the random p99 of at most 0.0016. The 5 failures are small effects (0.002 to 0.016), and only L8 n2667 has a CI that includes 0. L7 n1015 has the wrong sign. AtP overpredicts: the measured effect is 0.43 to 0.93 of the prediction for passing neurons, and 0.03 to 0.13 or the wrong sign for failing ones. In GPT-2 small, the predictions were within about 0.02 of the measured effects.

### The neuron sets carry a large share of the task

The 7 positive-score neurons together remove 19.4% of LD, so the set test passes.

| neuron set | measured effect e [95% CI] | 100 matched random sets: p5, p95 |
|---|---|---|
| 7 positive-score neurons | +0.194 [0.151, 0.239] | -0.002, +0.003 |
| 3 negative-score neurons | -0.236 [-0.307, -0.168] | -0.001, +0.001 |
| all 10 | +0.049 [0.036, 0.062] | -0.002, +0.002 |

All three set effects lie far outside the random p5 to p95 range. The negative set raises LD by 23.6%. So the positive and negative neurons push in opposite directions and partly cancel when all 10 are ablated.

### No neuron reads gender

No neuron passes the gender neuron test. On mixed-gender prompts, the clean LD is 3.81 logits when IO and S differ in gender, against 3.24 when they share it. The difference is 0.56 logits (derived), but these neurons do not carry it. For 6 neurons, the same-gender effect is larger in size: L10 n1028, L10 n882, L7 n2014, L13 n3806, L13 n1238 and L9 n367. For the other 4 (L7 n1015, L10 n2673, L8 n2667, L10 n3039), the opposite-gender effect is larger by at most 0.0023 (derived). L10 n1028: 0.070 [0.064, 0.076] on opposite-gender prompts, 0.102 [0.094, 0.110] on same-gender prompts. L13 n1238: 0.073 against 0.097. L13 n3806: -0.074 against -0.098. The signed difference (opposite minus same, times the sign of the score) is negative for 7 of 10 neurons. Only L10 n2673 has a positive difference with CI above 0 (0.0022 [0.0016, 0.0029]). It fails the size condition: its same-gender effect is 0.0027 against 0.0050.

The mixed set has 384 prompts with IO male and S female, 379 with IO female and S male, 435 with both male and 242 with both female.

### Most neurons fire on the repeated name

Eight of 10 neurons sit at S2. Seven of them fire there only. These are L10 n1028, L10 n882, L7 n2014, L7 n1015, L9 n367, L8 n2667 and L10 n3039. They have mean activation 1.2 to 2.2 at S2 and near 0 at S1 and IO. In WikiText, the top contexts of L10 n1028 and L10 n882 are mostly the later piece of a surname that appeared earlier in the text. For L10 n3039, only the top context fits this pattern. A duplicate-token neuron fires when the current token repeats an earlier one. L10 n1028 and L10 n882 look like duplicate-token neurons, as L6 n330 in GPT-2 small. This reading is descriptive and we did not test it. The two END neurons (L13 n3806, L13 n1238) fire at END (mean 0.80 and 0.92) and on " and" and " while" after a name in WikiText. Their output tokens show no name or gender pattern. L10 n2673 is a dense neuron: it has mean activation 2.75 on WikiText and 1.6 to 3.1 at all four IOI positions.

## Worked example

L10 n1028 at S2 has the largest AtP score (+10.25 summed over 16 groups).

1. **Where it fires.** On held-out IOI prompts, its mean activation is 1.45 at S2, and -0.07 at S1 and at IO. So it fires on the second mention of the subject name only.
2. **What it fires on in text.** Its top WikiText contexts are repeated surname pieces, for example "Moor[[craft]] and McLaughlin" (activation 5.29) and "Brund[[idge]] ranked 98th" (5.07). The marked token is the hit.
3. **Prediction.** AtP predicts that its ablation removes 20.2% of LD.
4. **Measurement.** Ablation removes 9.7% [7.0%, 12.7%] of LD, 0.48 of the prediction (derived). With a mean clean LD of 3.17 logits, this is about 0.31 logits (derived). The largest random neuron effect at the same layer and position is 0.002.
5. **One logged prompt.** Take the background prompt ("Then, Mary and Laura went to the park. Mary gave a kiss to", seed 1, group 1). Its clean LD is 2.76 logits. Ablating L10 n1028 gives 2.17 (0.59 logits lower, derived). Ablating its partner L10 n882 gives 3.23 (0.47 higher, derived).
6. **The effect depends on name order.** This prompt is in a BABA group. In all 24 ABBA groups, e of L10 n1028 is below 0.001 in size (derived). The same template in ABBA order (seed 1, group 0) gives LD 2.90 clean and 2.90 ablated. In the 24 BABA groups, e is 0.111 to 0.288, mean 0.195 (derived). So the mean of 0.097 averages 0 and about 0.2. The measured sample does not show why. L10 n882, L13 n3806 and L13 n1238 show the same split: e below 0.005 in size in ABBA groups, above 0.09 in size in BABA groups (derived).
7. **Gender.** On mixed prompts it removes 7.0% when IO and S differ in gender and 10.2% when they share it. So the effect is not larger when genders differ.
8. **Partner neuron.** L10 n882 fires on the same top contexts but has the opposite score and effect (-0.091). Its output direction is near the opposite of L10 n1028: n1028 raises " incent", " resil" and " distingu", and n882 lowers the same tokens.

## What this means

GPT-2 medium also has a few MLP neurons that carry a large share of IOI. The main type, a neuron that fires on the repeated subject name, is the same as in GPT-2 small. The per-neuron replication rule fails. The likely cause is that AtP overestimates 5 neurons, not an absence of IOI neurons, but we did not test this cause. Mixed prompts have a 0.56 logit higher clean LD when IO and S differ in gender (derived: 3.81 minus 3.24). These neurons do not carry that difference. This was the first sign that GPT-2 medium handles gender in a different way.

Next: [Exp-gender-names-models](Exp-gender-names-models) uses 100 new names in GPT-2 medium and also finds no gender neuron. [Exp-gender-medium-heads](Exp-gender-medium-heads) finds that the GPT-2 medium gender gap is a readout effect: the output state favours names of the IO gender, and the context effect is about 0 (-0.014 logits). The low-activation part of this run is on [Exp-second-model-lowact](Exp-second-model-lowact).

## Limits

- The run changes the model and the selection method at once. The single neuron failures may come from AtP alone.
- GPT-2 medium shares the training data and recipe of GPT-2 small. The run tests a larger model, not a new training run.
- The gender test pools prompts across groups and divides by the mean clean LD of each cell. Same-gender cells have a lower clean LD, which raises the relative effect there. The run doc states that absolute LD drops also show no gender pattern for the top neurons, but it does not tabulate them.
- The duplicate-token reading is descriptive. It comes from 100,000 WikiText tokens only.
- The four largest neurons act only in BABA groups (name order with S first), and the run doc does not report this. The cause is untested. The mean effects hide it.
- The held-out prompts use the same templates as selection. So they test new prompt draws, not new templates.
- The pre-registration had a sign conflict in the AtP score. The code uses (activation minus ABC mean) times gradient, which matches the stated meaning. Selection ran once, with this sign.

## Run details

- Date: 16 November 2026.
- Hardware: Mac, MPS backend. The sources do not record the chip or memory.
- Wall time: about 2 h 45 min.
- Ledger: C38 (round 4).
- Code: `playground/second_model/ioi.py` (run, per-group checkpoints in `ioi_out/`), `analyze_ioi.py` (statistics), `make_ioi_nb.py`, `plot_wiki_ioi.py` (figure).
- Output: `playground/second_model/figdata/ioi_summary.json`, `ioi_medium.npz`, `reading.json`, `contexts.json`.
- Notebook: `experiments/second_model/second_model_ioi.ipynb`. It reloads the script checkpoints and does not recompute them.
- Run doc: `docs/thesis/runs/second_model.md`.
