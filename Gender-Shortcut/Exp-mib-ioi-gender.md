# Exp-mib-ioi-gender: the shortcut in the MIB IOI benchmark

## Summary

- What: we tested if the public MIB IOI data mixes name genders, and if GPT-2 small scores higher on mixed items there.
- Verdict: supported as a dilution note. B1 and B2 pass, but the benchmark mean moves by only 2% to 3%.
- Lesson: MIB IOI holds the shortcut, but it is 72% male/male on test, so the effect on its mean is small.

Status: supported | Ledger: C46 | Round: 6 | Date: 2026-11-16

## What we set out to do

Review round 5, item 4. If a standard benchmark also mixes genders, the shortcut matters for other circuit work. MIB is Mueller et al. 2025 (arXiv 2504.13151).

## Hypothesis

Pre-registered:

- B1 (primary): on test, MIX mean LD minus SAME mean LD has a lower CI bound above 0. Also reported for dev and train.
- B2: a name-fixed gap. For each male name and role, LD with a female partner minus LD with a male partner. The mean over cells has a lower CI bound above 0.

The note that AMB items score close to MIX came from review round 6, after the run.

## Experiment design

- Data: HF `mib-bench/ioi`, revision e5f3468f3af4c0883be35cd3bced8c711c95d286. Train 10,000, dev 10,000, test 1,000 items. 44 names per split.
- Labels by hand: F, M or A (ambiguous). Items with an A name go to AMB.
- Model: GPT-2 small (HF `gpt2`, fp32, MPS).
- Metric: clean LD = logit(IO first token) minus logit(S first token). Also the MIB counterfactual differences.
- Dependence share: `D = (mean LD all non-AMB - mean LD SAME) / mean LD all non-AMB`.
- Statistics: 10,000 bootstrap resamples over items, seed 0.

## Implementation

The name inventory was read before the pre-registration. No LD was computed before it. MIB circuit scores were not rerun (out of scope, cost).

- Code: playground/mib_ioi_gender/mib.py, analyze.py, make_nb.py
- Data: playground/mib_ioi_gender/data/hf/
- Figure data: playground/mib_ioi_gender/figdata/
- Notebook: experiments/mib_ioi_gender/mib_ioi_gender.ipynb
- Compute: Mac MPS, about 12 min.

## Results

| split | n | SAME | MIX | AMB | FF items |
|---|---|---|---|---|---|
| test | 1,000 | 0.718 | 0.159 | 0.123 | 3 |
| dev | 10,000 | 0.484 | 0.254 | 0.263 | 288 |
| train | 10,000 | 0.503 | 0.133 | 0.363 | 56 |

| split | SAME LD | MIX LD | MIX minus SAME | D |
|---|---|---|---|---|
| test | 3.253 | 3.757 | 0.505 [0.230, 0.789] | 0.027 |
| dev | 2.793 | 3.062 | 0.268 [0.196, 0.342] | 0.032 |
| train | 2.647 | 2.922 | 0.274 [0.179, 0.367] | 0.021 |

- B1 passes on all three splits.
- B2 passes: over 148 cells, 0.258 [0.192, 0.325], positive in 72% of cells.
- FF items score lower than MM items: test 1.541 (n 3) against 3.260.

Counterfactual differences (MIB score inputs):

| quantity | test gap | dev gap | train gap |
|---|---|---|---|
| abc_counterfactual | 0.105 [-0.215, 0.445] | 0.029 [-0.052, 0.109] | -0.252 [-0.377, -0.130] |
| s1_io_flip_counterfactual | -0.273 [-0.547, 0.016] | -0.005 [-0.087, 0.079] | 0.381 [0.253, 0.515] |

## Deviations and bugs

- The B2 bootstrap resamples items within each cell.
- Review round 5 said MIB uses 166 names. The HF files hold 132 names. The files were used.

## What we learned

The shortcut is present in MIB IOI, also with the name fixed. The gap is smaller than in our data (0.27 to 0.50 against 1.0 to 1.3). One possible cause is the ambiguous and surname-like names, which we did not test. The benchmark mean moves by only 2% to 3%. On the counterfactual differences that MIB scores use, the effect has no consistent sign. So we must not claim that MIB scores are biased.

## Follow-ups

- [Exp-ioi-gender](Exp-ioi-gender): the original shortcut test.
- Recommendation in the paper: control name gender in IOI-style data and report SAME and MIX separately.
