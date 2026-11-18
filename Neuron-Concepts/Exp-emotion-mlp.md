# Do a few MLP neurons write the emotion directions in Gemma 2 2B?

Sofroniew et al. 2026 find one direction per emotion in the residual stream of Gemma 2 2B IT (instruction tuned). We asked if a small set of neurons in one MLP layer writes these directions. We split the layer 22 MLP (multilayer perceptron) output into one term per neuron and tested 20 emotions on 1,000 short stories. The write is dense: 90% of it needs a median of 4,001 of the 9,216 neurons. Neurons at the extreme of their own activation range carry only 0.26 of the total term size. A random direction gives 0.25. Mean ablation of the 276 largest writers passes the pre-registered ratio rule (median 5.0 times a random set). Its control is weak, and it removes only a median 4% of the emotion signal. Attention layers build about two thirds of the direction (derived: 29.6 of 44.1), so the strong claim "a few neurons write the emotion" fails for this layer.

## Background

Sofroniew et al. 2026 build an emotion vector as the mean residual stream of stories about one emotion, minus the mean over all emotions. The residual stream is the running sum of all attention and MLP outputs in a transformer. The projection of the residual on a unit vector `v` measures how much of that emotion the model holds at a token. EmotionScope is the public data and code for these vectors: 20 emotions, 50 stories each, plus neutral prompts.

One angry story from the data: "A surge of heat rose in them as they read the message that blatantly lied about what had happened in the meeting, and they had to set the phone down before they threw it across the room". One neutral prompt: "The weather today is partly cloudy with temperatures around seventy degrees Fahrenheit and winds from the southwest at ten miles per hour".

Our project asks if single neurons carry concepts, and if the neuron basis is privileged. A basis is privileged when its own axes matter more than random rotated axes of the same space. This run tests both questions on a concept direction that another group found.

Terms used on this page:

- Neuron term `c_i`: the part of the layer 22 MLP output along `v` that comes from neuron `i` at one token. It equals the neuron activation times the dot product of its output weight with `v`, times a per-token norm scale. The terms add up exactly to the MLP write along `v`.
- Writer: a neuron with a large mean `|c_i|` over the stories of one emotion. The top writer set is the 276 neurons (3% of 9,216) with the largest mean `|c_i|`.
- Tail neuron: at one token, a neuron whose activation is above its own 97th percentile (p97) or below its 3rd percentile (p3).
- Gap: mean projection on `v` over story tokens minus the mean over neutral tokens.
- Mean ablation: replace a neuron activation with its mean over all tokens, then measure the change.

## Question and prediction

Hypothesis: a few layer 22 MLP neurons write each emotion direction, and the neuron basis is privileged for it. The rules were fixed before the runs, in entry C50 of the project ledger (our log of pre-registered rules and results).

- Tail share (Q2): the tail neurons must carry at least 0.7 of the total `|c_i|`, and at least 1.5 times the share for a random direction. A pass means high activation marks the writers of the emotion.
- Basis count (Q3): the trained basis must need at most half the neurons of a randomly rotated basis to reach 90% of the write. A pass means the neuron axes are special for this direction.
- Ablation ratio (Q5): mean ablation of the top writers must drop the projection at least 3 times as much as a matched random set. A pass means the top writers have a causal role beyond their size.
- Layer build (Q1) and writer overlap (Q4) are descriptive, with no pass rule.

Each rule is scored per emotion. The headline is the median over the 20 emotions and the count that pass.

## Method

1. We rebuilt the 20 vectors with the EmotionScope recipe. The recipe uses raw text with no chat template and drops the BOS (beginning of sequence) token. It takes the mean layer 22 residual (block output) over all tokens and subtracts the grand mean. It then projects out the neutral principal components that explain 50% of the variance, and normalizes to unit length. If the cosine with EmotionScope's vectors was below 0.9, the rule said to use ours.
2. We checked the exact split. In float64 on CPU, the per-neuron sum must equal the real MLP write along `v`. The post-MLP RMSNorm scale stays frozen per token: RMSNorm rescales each token vector by its root mean square, and we treat that factor as a constant. An error above 1e-6 would stop the run. The norm gain `(1 + w)` is folded into `v`.
3. Layer build (Q1): we measured the projection on `v` at the input, after attention and at the output of all 26 layers. This shows which blocks build the direction.
4. Tail share (Q2): we summed `|c_i|` over tail neurons and divided by the sum over all neurons, pooled over the emotion's story tokens. Two controls remove false explanations. 20 random Gaussian unit directions show the share any direction gets, so a high share would not only reflect large activations. The total-write control uses each neuron's whole output size instead of its write along `v`.
5. Basis count (Q3): per token we counted the fewest neurons whose `|c_i|` reach 90% of the total, and took the median. The trained basis is the real neuron axes. The rotated basis is the same space after a random rotation drawn uniformly (Haar), so it has no privileged axes. The same count in the rotated basis is the reference.
6. Writer overlap (Q4): we computed the Jaccard overlap (size of the intersection divided by size of the union) of top writer sets for all 190 emotion pairs. We compared it with the closeness in valence (how positive or negative an emotion is, from EmotionScope).
7. Ablation (Q5): we mean-ablated the top 276 writers in the layer 22 MLP on the emotion's 50 stories. The drop is the clean projection minus the ablated projection at the layer 22 output, mean over story tokens. The layer 25 output is a second read. The random control draws neurons from outside the top set until their total mean `|c_i|` matches the top set. This control removes the explanation "any neurons with this much write would do the same".

A small run (10 stories per emotion, 20 neutral prompts) came first, for Q1 to Q3 only. The full run followed with all data and all five questions.

One deviation: the pre-registered rule used story tokens from token 50 on. The stories are 21 to 64 tokens long, so this left 1 story token. The run uses all tokens after BOS. An automated agent chose this default, and the project owner (PJ) has not confirmed it yet.

Exact settings:

- Model: Gemma 2 2B IT, float32 on MPS (Apple GPU), layer 22 MLP with 9,216 neurons.
- Full run: 1,000 stories, 100 neutral prompts, 37,876 story tokens, 2,576 neutral tokens.
- Small run: 200 stories, 20 neutral prompts, 7,094 story tokens, 489 neutral tokens.
- p97 and p3 per neuron come from all tokens of the run (stories and neutral). The small run used its own tokens.
- Q2 random directions: 20, seed 0. Q3 rotations: 3 Haar seeds, mean. Q5 random sets: 5 seeds, mean drop.
- Mean ablation value: each neuron's mean over all story and neutral tokens.

## Results

### The vectors match EmotionScope on the full data

On the full data our rebuilt vectors match EmotionScope's at cosine 1.000, with 19 neutral components. The full run uses EmotionScope's vectors. On the small run the cosine was 0.67 to 0.77 (median 0.77) with 6 neutral components, so the small run used its own vectors. The exact split holds: the largest error is 1.6e-13 against writes up to 31.6 (small run, 40 stories, 20 vectors).

### Attention builds most of the direction

![Panel A: cumulative attention and MLP contribution to the gap by layer. Panel B: ablation ratio per emotion.](images/emotion_mlp_build_and_ablation.png)

Layers count from 0, so layer 25 is the last of 26. Panel A shows that the attention curve climbs throughout, while the MLP curve stays under 2 until layer 17. Panel B shows the ablation ratio for each emotion, with 4 of 20 below the pass line.

The gap on `v` reaches 44.1 at the layer 22 output (median over emotions). Up to layer 22, attention adds 30 of it and MLPs add 14. The MLP part sits in layers 18 to 22. The table gives the median per layer.

| Layer | Gap after layer (projection units) | Added by attention | Added by MLP |
|---|---|---|---|
| 7 | 4.6 | 1.3 | 0.1 |
| 13 | 10.6 | 2.8 | 0.3 |
| 16 | 17.3 | 4.0 | 0.0 |
| 18 | 23.2 | 2.7 | 1.9 |
| 19 | 26.3 | 1.0 | 2.3 |
| 21 | 37.0 | 4.2 | 3.0 |
| 22 | 44.1 | 3.8 | 3.7 |
| 25 | 51.2 | 3.3 | -0.4 |

Each value is a median over 20 emotions, so the two increments do not add up exactly to the change in gap. Panel A uses the median of each emotion's cumulative sum, which gives 29.6 (attention) and 13.9 (MLP) at layer 22 (derived).

### High activation does not mark the writers (tail share, fail)

The tail neurons carry a median share of 0.26 (range 0.24 to 0.29) of the emotion write. Random directions give 0.25 and the total write gives 0.25. No emotion passes (0 of 20). The rule needed at least 0.7. So the tail neurons carry the emotion no more than any other direction. The small run gave the same result (0.26).

### The write is dense in both bases (basis count, fail)

90% of the write needs a median of 4,001 neurons in the trained basis and 4,790 in the rotated basis. The ratio is 0.84, against a rule of at most 0.5. No emotion passes (0 of 20). Per-emotion ratios lie between 0.82 and 0.85. The neuron basis is only slightly privileged for this direction. The small run gave 3,985 against 4,789 (ratio 0.83).

### Writer sets overlap, but not by valence (overlap, descriptive)

The top writer sets of two emotions overlap with a mean Jaccard of 0.15. Two random sets of 276 neurons would give about 0.015 (derived, approximate: 0.03 / (2 - 0.03), with 0.03 = 276 / 9,216; a simulation of 2,000 random pairs gave 0.0153). The overlap does not follow valence. The Spearman correlation with valence closeness is 0.08. Pairs of the same valence sign give 0.150, pairs of opposite sign give 0.142. Reflective has valence 0 and is left out of the sign split.

### Top writers act more than matched random neurons (ablation ratio, pass by the rule, weak control)

The top 276 writers drop the projection at layer 22 by a median 5.0 times the drop from matched random neurons. 16 of 20 emotions reach 3, with a range from 2.1 (angry) to 12.3 (brooding). The 4 that fail are angry (2.1), hopeful (2.4), hostile (2.9) and frustrated (2.9). At layer 25 the median ratio is 6.3 and 18 of 20 pass, with angry (2.8) and hostile (2.3) below 3. The matched random sets hold 1,509 to 1,982 neurons.

The absolute effect is small. The top-set ablation removes a median 4.2% of the clean projection (range 2.2% to 10.0%).

| Emotion | Clean projection at layer 22 | Drop, top 276 | Drop, random | Ratio | Drop as % of clean (derived) |
|---|---|---|---|---|---|
| brooding | 96.3 | 2.13 | 0.17 | 12.3 | 2.2 |
| happy | 20.8 | 2.07 | 0.36 | 5.7 | 10.0 |
| calm | 89.4 | 4.32 | 0.53 | 8.2 | 4.8 |
| angry | 36.2 | 1.58 | 0.75 | 2.1 | 4.4 |

The rows show the highest ratio, the largest percent drop, the largest absolute drop and the lowest ratio. A high ratio comes mostly from a small random drop, not from a large top drop.

## Worked example

Angry has the lowest ratio of the 20 emotions, so it goes against the median. Its top writer set holds 276 neurons. The 10 largest are, by mean `|c_i|`: 3328 (0.962), 7454 (0.414), 1998 (0.346), 4521 (0.326), 8268 (0.231), 7150 (0.167), 6137 (0.142), 3305 (0.137), 3425 (0.132) and 4452 (0.120). The full list for every emotion is in `playground/emotion_mlp/ck/q1234.json` (`top_set`).

1. The 276 top neurons hold 14.85 of the 92.31 total mean `|c_i|`, about 16% (derived).
2. On the 50 angry stories, the clean projection on the angry vector at layer 22 is 36.2.
3. Mean ablation of the top set lowers it by 1.58, which is 4.4% of the clean value.
4. The random sets need 1,716 to 1,757 neurons to match the top set's total `|c_i|`. They lower the projection by 0.75 (mean of 5 seeds).
5. The ratio is 1.58 / 0.75 = 2.1, below the pass line of 3.
6. At layer 25 the clean projection on the angry vector is -34.8, and the ratio is 2.8.

For most emotions the random drop is smaller than for angry, so the ratio is higher. In every emotion the top set removes at most 10% of the projection.

## What this means

The project's paper sentence was: "A concept direction in the residual stream is, or is not, written by the top 3% of a few neurons." For the emotion directions at layer 22, it is not. High activation does not mark the emotion writers, and the write needs about 4,000 neurons in both bases. The largest writers act more than matched random neurons, but the control is weak (see Limits), and they remove only about 4% of the direction. Attention builds most of the direction. The claim that the sources support today: the 276 neurons with the largest write terms remove about 4% of the projection.

An internal review of this run (docs/thesis/runs/review_day_one.md) advises no write-up of "emotion writer neurons" until the ablation control is redone. For the basis question in GPT-2, see [Exp-topk-basis](Exp-topk-basis) and [Exp-privileged-basis](Exp-privileged-basis).

## Limits

- The ablation control favours a pass. The random set matches the top set on total `|c_i|`, but the drop is signed. A first-order (linear) estimate predicts the real top drop closely in the two emotions the review checked: happy 2.08 against 2.07, calm 4.36 against 4.32. So the ablation is almost linear there. The review infers that the ratio is mostly a sign effect, but no run tested this directly. The review's explanation is that the top set's terms point the same way more often, while the 1,500 to 2,000 random neurons largely cancel. A fair test matches on neuron count (276) or on signed contribution. This test has not run.
- The tail share uses `|c_i|`, so positive and negative terms both count. Any direction gets about 0.25, so the share reflects large activations, not the emotion. This makes the test weak, but it cannot turn the fail into a pass.
- The token rule change is still not confirmed by PJ. The change was necessary. But early story tokens come before the emotion is clear, which probably lowers the projections and shares.
- The writer overlap and ablation definitions were fixed after the small-run tail share and basis count fails were known. All definitions came before the runs they govern.
- The run tests one layer (22) of one model.

## Run details

- Ledger id: C50 (plan item P8). Pre-registration written 2026-11-18. Run date: not recorded separately.
- Hardware: Mac, MPS (exact chip and memory not recorded in the run doc or ledger). The exact split check ran in float64 on CPU.
- Wall time: full run 30 min on MPS (vectors 3 min, collection 3 min, Q2 to Q4 analysis 3 min, Q5 20 min). Small run: 0.17 s per story for the forward pass, 78 s for the Q2 and Q3 analysis on CPU.
- Code: `playground/emotion_mlp/small_run.py`, `small_q123.py`, `full_run.py`. Figure: `playground/emotion_mlp/plot_wiki.py`.
- Data: full run `playground/emotion_mlp/ck/` (`vectors.npz`, `collect_<emotion>.npz`, `q1234.json`, `q5_<emotion>.json`). Small run `playground/emotion_mlp/ck_small/`.
- Notebook: none in the sources.
- Run doc: `docs/thesis/runs/emotion_mlp.md`. Review: `docs/thesis/runs/review_day_one.md`.
