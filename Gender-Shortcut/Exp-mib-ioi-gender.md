# Exp-mib-ioi-gender: the shortcut in the MIB IOI benchmark

## Goal

If a standard benchmark also mixes genders, the shortcut matters for other circuit work. We test if the public MIB IOI data (Mueller et al. 2025, arXiv 2504.13151) mixes name genders, and if GPT-2 small scores higher on mixed items there.

## Hypothesis

- B1 (primary): on test, MIX mean LD minus SAME mean LD has a lower CI bound above 0. Also reported for dev and train.
- B2: a name-fixed gap. For each male name and role, LD with a female partner minus LD with a male partner. The mean over cells has a lower CI bound above 0.

## Setup

- Data: HF `mib-bench/ioi`, revision e5f3468f3af4c0883be35cd3bced8c711c95d286. Train 10,000, dev 10,000, test 1,000 items. 44 names per split, 132 names in total.
- Labels by hand: F, M or A (ambiguous). Items with an A name go to AMB.
- Model: GPT-2 small (HF `gpt2`, fp32, MPS).
- Metric: clean LD = logit(IO first token) minus logit(S first token). Also the MIB counterfactual differences.
- Dependence share: `D = (mean LD all non-AMB - mean LD SAME) / mean LD all non-AMB`.
- Statistics: 10,000 bootstrap resamples over items, seed 0. The B2 bootstrap resamples items within each cell.

## Implementation

MIB circuit scores were not rerun (out of scope, cost).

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
- AMB items score close to MIX.

Counterfactual differences (MIB score inputs):

| quantity | test gap | dev gap | train gap |
|---|---|---|---|
| abc_counterfactual | 0.105 [-0.215, 0.445] | 0.029 [-0.052, 0.109] | -0.252 [-0.377, -0.130] |
| s1_io_flip_counterfactual | -0.273 [-0.547, 0.016] | -0.005 [-0.087, 0.079] | 0.381 [0.253, 0.515] |

## What we learned

The shortcut is present in MIB IOI, also with the name fixed. Test is 72% male/male, so the benchmark mean moves by only 2% to 3%. The gap is smaller than in our data (0.27 to 0.50 against 1.0 to 1.3). One possible cause is the ambiguous and surname-like names, which we did not test. On the counterfactual differences that MIB scores use, the effect has no consistent sign. So we must not claim that MIB scores are biased. IOI-style data should control name gender and report SAME and MIX separately.

Related: [Exp-ioi-gender](Exp-ioi-gender) is the original shortcut test.
