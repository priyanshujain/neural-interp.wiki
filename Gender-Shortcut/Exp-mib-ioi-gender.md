# Does the public MIB IOI benchmark carry the gender shortcut?

In our own prompts, GPT-2 small finds the right name more easily when the two names differ in gender. We tested if the public Mechanistic Interpretability Benchmark (MIB) IOI data has the same shortcut. We labelled every name as female, male or ambiguous and compared mixed-gender items with same-gender items. Mixed-gender items score 0.50 logits higher on the test split, [0.23, 0.79], 95% bootstrap CI. The effect on the benchmark mean is small (2% to 3%), because MIX items are only 13% to 25% of each split. On the counterfactual differences that MIB circuit scores use, the effect has no consistent sign.

## Background

IOI (indirect object identification) is a task where the model must complete a sentence with the right name. Example from the MIB test split: "When Dan and Elizabeth were about to leave the resort, Dan gave a wrench to". The correct answer is the indirect object (IO), "Elizabeth". The wrong answer is the subject (S), "Dan", which appears twice.

The metric is the logit difference (LD): the logit of the IO name's first token minus the logit of the S name's first token, at the last prompt token. A higher LD means the model prefers the correct name more strongly.

Our earlier run [Exp-ioi-gender](Exp-ioi-gender) split prompts into two groups. SAME means IO and S have the same gender. MIX means IO and S differ in gender. On 30 names, GPT-2 small had LD 2.802 logits on SAME and 3.814 on MIX, a gap of 1.012 logits. With 100 new names ([Exp-gender-names-models](Exp-gender-names-models)) the gap was 1.255 logits. So in MIX prompts the model can use "pick the name of the other gender" as a shortcut, without the IOI algorithm.

MIB (Mueller et al. 2025, arXiv 2504.13151) is a public benchmark for circuit discovery. A circuit is the small set of model parts that does a task. If MIB IOI also mixes genders, its circuit scores can include the gender shortcut.

MIB scores circuits with counterfactual differences: LD on the clean item minus LD on a changed (counterfactual) item with the same IO and S tokens. This page uses two of them. The ABC counterfactual replaces the second mention of S with a third name. The flip counterfactual swaps the order of the two names in the first clause.

## Question and prediction

Hypothesis: GPT-2 small scores higher on MIX items than on SAME items in MIB IOI, also when the name is held fixed.

- Split gap (B1, primary): on the test split, mean LD on MIX minus mean LD on SAME has a 95% CI lower bound above 0. This shows the shortcut exists in the benchmark data. We also report the dev and train splits with the same rule.
- Name-fixed gap (B2): for one male name in one role, compare items with a female partner against items with a male partner. The mean of this gap over all such cells has a CI lower bound above 0. This removes a false explanation: that MIX items only happen to contain male names which are easy for the model.

## Method

1. We downloaded the MIB IOI data from Hugging Face (HF). Each split has 44 names, and the splits share no names (132 names in total).
2. We labelled each name once, by hand, before any LD was computed. F means mainly a female given name in US usage. M means mainly male. A (ambiguous) means commonly unisex, or mainly a surname, place or word.
3. Each item went into one group from its (IO, S) pair. SAME: both F or both M. MIX: one F and one M. AMB: at least one A name. AMB items are not in SAME or MIX.
4. We ran GPT-2 small on every item and computed clean LD and the two counterfactual differences.
5. For the name-fixed gap, a cell is one male name in one role (IO or S), with a non-A partner. A cell counts only if it has at least 3 items with a female partner and at least 3 with a male partner. Cells are pooled over all three splits and weighted equally.
6. We also report the dependence share D. D is the part of the mean LD over SAME and MIX items that would go away if every item were SAME: D = (mean LD of SAME and MIX items minus mean LD of SAME) / mean LD of SAME and MIX items.

We did not rerun MIB circuit discovery or circuit scores (out of scope, cost).

Ambiguous labels:

- train F: April, Maria, Mary, Rose. A: Anderson, August, Del, Jean, Jess, London, Mel, Taylor, Wilson. M: all others.
- dev F: Ann, Anna, Hope, Jane, Joy, June, Kate, Ruby. A: Jo, Jordan, Kim, Lee, Sky, Van. M: all others.
- test F: Elizabeth, Kay, Sarah, Summer. A: Alex, Angel, Kelly. M: all others.

Exact settings:

- Data: HF `mib-bench/ioi`, revision e5f3468f3af4c0883be35cd3bced8c711c95d286. Train 10,000, dev 10,000, test 1,000 items.
- Model: GPT-2 small (HF `gpt2`), fp32. Names scored with a leading space.
- Bootstrap: 10,000 resamples over items, seed 0. For the name-fixed gap, the bootstrap resamples items within each cell.
- An earlier internal review note said MIB uses 166 names. The HF files hold 132 names. We used the files.

## Results

### Almost all same-gender items are male/male

In every split, SAME is the largest group, and almost all SAME items are male/male.

| split | items | SAME share | MIX share | AMB share | female/female items | male/male items |
|---|---|---|---|---|---|---|
| test | 1,000 | 0.718 | 0.159 | 0.123 | 3 | 715 |
| dev | 10,000 | 0.484 | 0.254 | 0.263 | 288 | 4,549 |
| train | 10,000 | 0.503 | 0.133 | 0.363 | 56 | 4,976 |

Shares are fractions of all items in the split. Female/female items are at most 288 of 10,000 in any split.

### MIX items score higher than SAME items in every split

The split gap passes on all three splits.

![Left: mean clean LD for SAME (blue) and MIX (orange) per split, with 95% bootstrap CIs. Right: histogram of the name-fixed gap over 148 cells.](images/mib_ioi_gender_gap.png)

*In the left panel, the orange MIX point sits to the right of the blue SAME point in every split. In the right panel, most cells lie right of zero.*

| split | SAME LD (logits) | MIX LD (logits) | MIX minus SAME (logits) | D (fraction of mean LD) |
|---|---|---|---|---|
| test | 3.253 [3.147, 3.359] | 3.757 [3.503, 4.017] | 0.505 [0.230, 0.789] | 0.027 |
| dev | 2.793 [2.752, 2.834] | 3.062 [3.001, 3.123] | 0.268 [0.196, 0.342] | 0.032 |
| train | 2.647 [2.611, 2.684] | 2.922 [2.834, 3.007] | 0.274 [0.179, 0.367] | 0.021 |

Brackets are 95% bootstrap CIs. Every gap CI lies above 0. The gap is 0.27 to 0.50 logits, smaller than the 1.012 and 1.255 logits in our own prompts.

AMB items have mean LD 3.748 (test), 3.001 (dev) and 2.414 (train) logits. This is close to MIX on test and dev, and below SAME on train.

### The gap holds with the name fixed

Over 148 (male name, role) cells, the mean gap with a female partner against a male partner is 0.258 logits [0.192, 0.325]. The median is 0.249 logits, and 72% of cells are positive. So the split gap does not come from which male names sit in MIX items. The right panel of the figure shows the spread: single cells range from -1.66 to 2.66 logits (derived from the stored cell gaps).

### The effect on the benchmark mean is small

D is 0.021 to 0.032 of clean LD. D is small because MIX is only 13% to 25% of items.

### The effect on MIB score inputs has no consistent sign

| counterfactual difference | test gap (logits) | dev gap (logits) | train gap (logits) | D test, dev, train |
|---|---|---|---|---|
| ABC | 0.105 [-0.215, 0.445] | 0.029 [-0.052, 0.109] | -0.252 [-0.377, -0.130] | 0.005, 0.003, -0.018 |
| flip | -0.273 [-0.547, 0.016] | -0.005 [-0.087, 0.079] | 0.381 [0.253, 0.515] | -0.072, -0.006, 0.160 |

Each gap is MIX minus SAME for the counterfactual difference. Only train shows a CI that excludes 0, and its sign is negative for ABC and positive for flip. The ABC item uses a third name of random gender, so the gender cue is in both items and mostly cancels. The flip item keeps the same two names, so the gender cue also stays in both. The cue cancels to first order, but neither difference isolates the IOI algorithm from the cue.

### Female/female items are weak

Inside SAME, female/female items score lower than male/male items. Test: 1.541 logits (3 items) against 3.260. Dev: 2.159 (288 items) against 2.833. Train: 1.677 (56 items) against 2.658. Female names are a weak case for GPT-2 small on this task, also without a gender cue.

## Worked example

Take three test items.

- SAME: "Once Austin and Phil arrived at the ramp, Austin gave a backpack to". IO is Phil, S is Austin, both M. LD is 3.496 logits.
- MIX: "When Dan and Elizabeth were about to leave the resort, Dan gave a wrench to". IO is Elizabeth (F), S is Dan (M). LD is 3.553 logits.
- AMB: "When Kelly and Ryan were about to leave the supermarket, Kelly gave a needle to". Kelly is labelled A, so the item is out of SAME and MIX. LD is 3.371 logits.

These single items differ by much less than the mean gap, and the spread inside each group is large. The gap is a property of group means, not of each item. The name-fixed test makes the comparison inside one name and role.

## What this means

The gender shortcut is present in the public MIB IOI data, also with the name fixed. Its effect on the benchmark mean is small, because MIX is only 13% to 25% of items. On test, 72% of items are male/male. On the counterfactual differences that MIB circuit scores use, the split effect has no consistent sign and stays within 0.38 logits. So we do not claim that MIB scores are biased. Per-item circuit scores on MIX items can still include the gender path. IOI-style data should control name gender and report SAME and MIX separately.

The parent experiment is [Exp-ioi-gender](Exp-ioi-gender). No later run answers this one.

## Limits

- We did not rerun MIB circuit discovery or circuit scores. We cannot say how circuit rankings change.
- One person applied the gender labels once, by hand. Other labels can move items between SAME, MIX and AMB.
- The gap is smaller than in our data. The AMB names and the many surname-like or word names in MIB are one possible cause. We did not test this.
- The test split has only 3 female/female items, so the female/female test value is weak.
- Only GPT-2 small was tested.
- The gap shows that MIX scores higher. That the cause is a gender shortcut comes from the parent run, not from this run.

## Run details

- Date: 2026-11-16 (pre-registration and run).
- Hardware: Mac, MPS backend. The sources do not record chip or memory.
- Wall time: about 12 min.
- Ledger id: C46 in `docs/thesis/ledger.md`.
- Code: `playground/mib_ioi_gender/mib.py`, `analyze.py`, `make_nb.py`. Figure script: `playground/mib_ioi_gender/plot_wiki.py`.
- Data: `playground/mib_ioi_gender/data/hf/`. Figure data: `playground/mib_ioi_gender/figdata/`.
- Notebook: `experiments/mib_ioi_gender/mib_ioi_gender.ipynb`.
- Run doc: `docs/thesis/runs/mib_ioi_gender.md`.
