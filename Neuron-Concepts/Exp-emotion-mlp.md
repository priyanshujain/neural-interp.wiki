# Exp-emotion-mlp: do a few MLP neurons write the emotion directions

## Experiment details

| field | value |
|---|---|
| plan item | P8 |
| ledger id | C50 |
| run date | 2026-11-18 |
| hardware | Mac, Apple M3 Pro (Mac15,6), 36 GB memory, MPS (float64 split check on CPU) |
| wall time | full run 30 min (vectors 3, collection 3, Q2 to Q4 3, Q5 20); small run Q2 and Q3 analysis 78 s |
| source | docs/thesis/runs/emotion_mlp.md |

## Goal

Sofroniew et al. 2026 find emotion directions in the residual stream of Gemma 2 2B IT. We ask if a few MLP neurons build these directions, and if the neuron basis is privileged for them.

## Hypothesis

Pre-registered pass rule, quoted from ledger C50:

> Q2 "the top 3% carries the emotion" if its share is at least 0.7 and at least 1.5 times the random-direction share. Q3 "the basis is privileged for emotion" if the trained basis needs at most half the neurons of the rotated basis. Q5 pass if the top neurons cause at least 3 times the drop of random neurons. Q1 and Q4 are descriptive.

Definitions fixed before the runs:

- `v` is the layer 22 vector of the story's own emotion, with the post-MLP RMSNorm gain `(1 + w)` folded in. Per token the neuron term is `c_i = s_t a_i (W_down[:, i] . ((1 + w) * v))`, with `s_t` the frozen per-token norm scale.
- Q2 share: `sum |c_i|` over neurons above p97 or below p3, divided by `sum |c_i|` over all neurons, pooled over the emotion's story tokens.
- Q3 count: the fewest neurons whose `|c_i|` reach 90% of the total, median over tokens. The rotated basis uses Haar `R`, 3 seeds.
- Q4: top writer set is the 276 neurons (3% of 9,216) with the largest mean `|c_i|`. Jaccard for all 190 pairs, against valence.
- Q5: mean-ablate the top 276 writers at the layer 22 MLP on the emotion's 50 stories. Drop is the mean projection on `v` at layer 22 output, clean minus ablated (layer 25 secondary). Random control: neurons from outside the top set, added until their total mean `|c_i|` matches the top set, 5 seeds.
- Headline per question: median over the 20 emotions and the count that pass.

Deviation: the pre-registered token rule "story tokens from token 50 on" left 1 story token, because the stories are 21 to 64 tokens long. The run uses all tokens after BOS. This was a main agent default. PJ still needs to confirm it.

## Setup

- Model: Gemma 2 2B IT, float32 on MPS, layer 22 MLP (9,216 neurons).
- Data: EmotionScope, 20 emotions. Small run: 200 stories, 20 neutral prompts (7,094 story and 489 neutral tokens). Full run: 1,000 stories, 100 neutral prompts (37,876 story and 2,576 neutral tokens).
- Vectors: the EmotionScope recipe. Raw text, BOS dropped, mean layer 22 residual minus the grand mean, neutral components for 50% of variance projected out, L2 norm. If the cosine with EmotionScope is below 0.9 we use ours.
- Controls: neutral tokens; for Q2, 20 Gaussian random directions (seed 0) and the MLP total write; for Q5, random neurons with the same total `|c_i|`.

## Implementation

The exact split holds in float64 on CPU. The largest error is 1.6e-13 against writes up to 31.6.

Vectors: the small run gave cosine 0.67 to 0.77 (6 neutral components), so it used its own vectors. The full run gave cosine 1.000 (19 neutral components), so it used EmotionScope's vectors.

Code: playground/emotion_mlp/small_run.py, small_q123.py, full_run.py. Small run arrays: playground/emotion_mlp/ck_small/ (vectors.npz, steps123.json, q123_raw.npz, q123.json). Full run: playground/emotion_mlp/ck/ (vectors.npz, collect_<emotion>.npz, q1234.json, q5_<emotion>.json).

## Results

Full run, medians over 20 emotions:

| question | result | rule | verdict |
|---|---|---|---|
| Q2 top 3% share | 0.26 (0.24 to 0.29); random directions 0.25, total write 0.25 | at least 0.7 and 1.5x random | fail, 0 of 20 |
| Q3 neurons for 90% | trained 4,001, rotated 4,790, ratio 0.84 | ratio at most 0.5 | fail, 0 of 20 |
| Q4 Jaccard | mean 0.15 (chance about 0.015); Spearman with valence closeness 0.08; same sign 0.150, opposite 0.142 | descriptive | |
| Q5 drop ratio | 5.0 at layer 22 (range 2.1 angry to 12.3 brooding); 6.3 at layer 25 | at least 3 | pass, 16 of 20 (layer 25: 18 of 20) |

The top-276 ablation removes a median 4% of the clean projection. The matched random sets hold 1,500 to 2,000 neurons.

Q1, story minus neutral projection on `v`, full run:

| layer | gap after layer | attention increment | MLP increment |
|---|---|---|---|
| 7 | 4.6 | 1.3 | 0.1 |
| 13 | 10.6 | 2.8 | 0.3 |
| 16 | 17.3 | 4.0 | 0.0 |
| 18 | 23.2 | 2.7 | 1.9 |
| 19 | 26.3 | 1.0 | 2.3 |
| 21 | 37.0 | 4.2 | 3.0 |
| 22 | 44.1 | 3.8 | 3.7 |
| 25 | 51.2 | 3.3 | -0.4 |

Up to layer 22, attention adds 30 of the gap and MLPs add 14, mostly in layers 18 to 22. The small run gave the same Q2 and Q3 fails (share 0.26, ratio 0.83).

Review findings (docs/thesis/runs/review_day_one.md):

- All Q2 to Q5 numbers were recomputed from the json files and match. The top drop is 2.2% to 10.0% of the clean projection.
- Q5 sign-cancellation caveat. The ablation is almost linear: a first-order estimate predicts the real drop closely (happy 2.08 against 2.07, calm 4.36 against 4.32). The ratio is mostly a sign effect. The top set's terms point the same way more often. The 1,500 to 2,000 random neurons with the same `|c|` total largely cancel. So a control matched on `|c|` with sets six times larger favours a pass. A fair test matches on neuron count (276) or on signed contribution. The reviewer advises no write-up of emotion writer neurons until this control is redone.
- Abs shares make Q2 a weak test: any direction gives about 0.25. This cannot turn the fail into a pass.
- Token rule change pending PJ. The change was necessary, not a choice that favours a result. But early story tokens come before the emotion is clear, which probably lowers projections and shares.
- Timing: all notes came before the runs they govern. The Q4 and Q5 definitions came after the small-run Q2 and Q3 fails were known.

## What we learned

The paper sentence fails in its strong form. High activation does not mark the emotion writers (Q2), and the write is dense in both bases (Q3). The largest writers act more strongly than random neurons with equal `|c|` total (Q5), but this is likely a sign effect, and they remove only about 4% of the direction. Attention builds most of the emotion direction. The defensible claim today: the 276 neurons with the largest write terms remove about 4% of the projection. For the basis question in GPT-2, see [Exp-topk-basis](Exp-topk-basis).
