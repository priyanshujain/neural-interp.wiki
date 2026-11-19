# Are single MLP neurons an interpretable basis for emotion in Qwen3-8B?

No. In Qwen3-8B, single MLP (multilayer perceptron) neurons are not an interpretable basis for 12 emotion concepts. We tested three predictions of the claim: few neurons predict the emotion, their strongest firings read as the emotion, and their removal takes the emotion away. All three fail. The 20 most emotion-selective neurons predict the emotion as well as the full emotion vector, but 20 random neurons reach 0.75 of that accuracy. A blind judge reads the own emotion in 4.7% of the selective neurons, against a 50% pass line. Their removal takes away a median 1.1% of the emotion signal, against a 25% pass line. Emotion in this model lives in a dense pattern over thousands of neurons.

## Background

Goodfire's post "Neurons as an interpretable basis" claims that a few MLP neurons carry a concept. It also claims that a neuron's strongest firings show what the neuron means. We test the claim on emotion, because emotion has a known direction in the residual stream.

The residual stream is the running sum of all attention and MLP outputs in a transformer. An emotion vector is a direction in it. We build it as the mean residual over stories about one emotion, minus the mean over all 12 emotions (Sofroniew et al. 2026). We then remove the directions that explain 50% of the variance of neutral stories.

A neuron here is one input to the MLP output matrix (`down_proj`). Qwen3-8B adds the MLP output straight to the residual stream, so each neuron's write is exact. A neuron value can be positive or negative. We treat the positive part and the negative part as two separate units, called poles. A neuron-pole is one neuron with one sign.

Our earlier runs on Gemma 2 2B only counted how many neurons write the emotion direction. They found that 80% of the emotion-specific write at layer 22 takes a median 786 of 9,216 neurons. They never read what the neurons fire on, so they could not test the claim.

The data are 1,440 short stories (120 to 220 words), 120 per emotion, and 240 neutral stories. The 12 emotions are happy, inspired, loving, proud, calm, desperate, angry, guilty, sad, afraid, nervous and surprised. One example, labelled happy, starts: "Marisol Ortega was still in her gardening gloves when Mr. Pruitt leaned over the hedge and asked, almost shyly, whether she'd mind a fence going in along the property line. She laughed so suddenly that a sparrow burst out of the lilac."

## Question and prediction

If neurons are an interpretable basis for emotion, a small set of selective neurons must carry each emotion. We wrote three pass rules before the run (ledger entry C53):

- Few. A probe on the top 20 neurons must reach at least 0.9 of the emotion-vector probe's balanced accuracy, in at least 7 of 12 emotions. A probe on 20 random neurons must stay below 0.6 of it. This tests that the selected neurons, not any neurons, hold the emotion.
- Readable. A blind judge must name the neuron's own emotion for at least 50% of candidates, from their top 0.1% firings on general text. Random neurons may get an emotion label in at most 10% of cases. This tests that a neuron's firings show its meaning.
- Causal. Removal of the top 20 neurons must cut the emotion signal by at least 3 times the cut from random neurons, and by at least 25% of the gap between emotion and neutral stories, in at least 7 of 12 emotions. Its damage to general next-token prediction must stay at most 2 times that of random neurons. This tests that the neurons do the work, without breaking the model.

The claim is "verified for emotions" only if all three pass.

## Method

1. Split. Stories 0 to 3 of each topic select neurons (960 emotion stories). Stories 4 and 5 test them (480). Neutral stories split in the same two to one ratio (160 and 80). We count tokens from token 50 on, so each story has context.
2. Data check. We labelled each selection story by its nearest emotion mean, with the story left out. Accuracy was 0.704. We read all 55 stories labelled with the opposite valence (for example a happy story labelled angry). All 55 carry their own label; shared topics caused the misses. We dropped none.
3. Candidates. At layers 12, 18 and 25 of 36, we scored each neuron-pole by selectivity. Selectivity is the emotion mean minus the mean over the other emotions, divided by the pooled standard deviation, on selection stories. We kept the top 5 per emotion, layer and pole: 360 candidates. We added 60 random neuron-poles as the control.
4. Few. On test stories, we trained a logistic probe per emotion against the other 11, with 5-fold cross-validation. Balanced accuracy is the mean of the hit rate on each class, so chance is 0.5. The vector probe uses the projection on the emotion vector at the three layers. The random probe uses 20 of the random neuron-poles.
5. Readable. We ran 2 million tokens of general text through the model to layer 25: half FineWeb-edu (web text for education), a quarter TinyStories, a quarter UltraChat (chat dialogues). For each neuron-pole, we drew 20 contexts above its 99.9th percentile and 20 between its 97th and 99th percentile. Each context shows 60 tokens before and 8 after the firing token. A Haiku judge saw each set with no neuron id, layer or band, in random order. It chose one of the 12 emotions or "none".
6. Causal. On test stories, we set the top 20 candidates of one emotion to their mean value (mean ablation) at their own layers. We measured the drop of the projection on that emotion's vector at layer 30. The random control removes the same number of random neurons per layer, with 5 seeds. For damage, we measured the KL (Kullback-Leibler) divergence of the next-token distribution on separate general text, with and without the removal.
7. Sparsity (secondary). We counted the neurons that make 80% of the emotion-specific MLP write, as a sum of absolute terms, in the neuron basis and in a random rotation of it.

The random neurons remove the explanation "any neurons would do". The p97 to p99 band tests Goodfire's prediction that the highest firings are the most readable. The KL check removes the explanation "the removal just breaks the model".

Exact settings:

- Qwen3-8B, bf16, 36 blocks, 12,288 neurons per MLP. Layers are 0-based block outputs.
- Probe: L2 logistic regression (penalty weight 1), standardised features, balanced class weights, 5 folds, seed 0.
- Corpus: 15,625 windows of 128 tokens; KL set 390 windows (49,920 tokens). Window order seed 0.
- Contexts: at most one per window, drawn with seed 0.
- Ablation mean: the mean over all 182,224 selection story tokens.
- Random ablation: 5 seeds per emotion; rotation: 3 Haar seeds.
- Judge: one fixed prompt, 840 items (420 neuron-poles times 2 bands), 24 Haiku subagents of 35 items.

## Results

![Three panels. A: the top 20 neurons reach the vector probe, but random neurons also pass 0.6. B: the judge reads 4.7% of candidates. C: removal takes at most 4.1% of the gap.](images/emotion_neurons_tests.png)

*All three tests fail. Panel A fails on the random bars, panels B and C fail far below their pass lines (dashed).*

### Few: selective neurons predict the emotion, but so do random neurons

The 20-neuron probe matches the vector probe, but the random control breaks the rule.

| Probe | Median balanced accuracy | Median ratio to vector probe | Emotions at ratio 0.9 or more |
|---|---|---|---|
| Emotion vector, 3 layers | 0.903 | 1 | |
| Top 1 neuron-pole | 0.824 | 0.885 | 5 of 12 |
| Top 5 neuron-poles | 0.890 | 0.967 | 11 of 12 |
| Top 20 neuron-poles | 0.867 | 0.972 | 12 of 12 |
| 20 random neuron-poles | 0.664 | 0.753 | 0 of 12 |

The top 20 reach 0.92 to 1.04 of the vector probe in every emotion. But 20 random neuron-poles reach 0.62 to 0.85 of it, above the 0.6 limit. So emotion is readable from almost any 20 neurons, and Few fails.

### Readable: the strongest firings do not read as the emotion

The judge named the own emotion for 17 of 360 candidates (4.7%) in the top band.

| Neuron-poles | Band | Items | Own emotion named | Any emotion named |
|---|---|---|---|---|
| Candidates | above p99.9 | 360 | 17 (4.7%) | 22 |
| Candidates | p97 to p99 | 360 | 0 | 0 |
| Random | above p99.9 | 60 | | 0 |
| Random | p97 to p99 | 60 | | 0 |

The top band is more readable than the middle band, as Goodfire predicts, but only at 4.7%. The pass line is 50%. The 17 readable candidates are 8 happy, 3 afraid, 2 angry, 2 sad, 1 guilty and 1 loving. The judge gave no random neuron an emotion label, so the judge does not invent emotions.

### Causal: removal of the top neurons barely moves the emotion

The top 20 beat random neurons, but remove a median 1.1% of the emotion gap.

| Emotion | Gap, emotion minus neutral (projection units) | Drop, top 20 | Drop, random (mean of 5) | Drop as % of gap |
|---|---|---|---|---|
| happy | 18.5 | 0.33 | 0.00 | 1.8 |
| inspired | 7.8 | 0.17 | 0.01 | 2.1 |
| loving | 39.1 | 0.40 | 0.00 | 1.0 |
| proud | 20.5 | 0.24 | 0.01 | 1.2 |
| calm | 2.9 | 0.12 | 0.01 | 4.0 |
| desperate | 49.8 | -0.21 | -0.07 | -0.4 |
| angry | 63.4 | 0.67 | -0.01 | 1.0 |
| guilty | 27.3 | 0.14 | 0.02 | 0.5 |
| sad | 30.9 | 0.30 | -0.01 | 1.0 |
| afraid | 57.4 | 0.12 | 0.03 | 0.2 |
| nervous | 52.2 | 0.77 | 0.02 | 1.5 |
| surprised | 31.8 | 1.31 | 0.00 | 4.1 |

The top 20 pass the 3 times rule in 11 of 12 emotions. No emotion reaches the 25% line, so Causal fails in 12 of 12. The KL is about 0.0009 nats for both top and random removals (median ratio 1.05). So the removal does not damage the model, and it also does little to the emotion.

### Sparsity: the emotion write is dense in both bases

80% of the emotion-specific MLP write takes 24% to 30% of the neurons.

| Layer | Neurons for 80%, neuron basis (median) | Neurons for 80%, random rotation | Ratio |
|---|---|---|---|
| 12 | 3,650 | 4,231 | 0.86 |
| 18 | 3,424 | 4,285 | 0.79 |
| 25 | 2,985 | 4,218 | 0.71 |

The neuron basis needs 14% to 29% fewer units than a rotation. That is a small advantage, not a sparse code.

## Worked example

Two candidates show the range.

Layer 12, neuron 8918, positive pole, has the highest selectivity of all candidates: 3.30 standard deviations for angry. Its contexts above the 99.9th percentile are anger scenes. Two of them, with the firing token in brackets: "The lion woke up and was very angry. He [caught] the mouse", and "everyone was upset and [angry] with Lily". The judge said angry. This neuron passes Readable.

Layer 25, neuron 3068, positive pole, has the second highest selectivity: 2.89 for proud. Its top contexts are expository prose: "all contributed [to] the Mudejars' distinct", "many of them [with] origins in", "Engaged [employees] are those who feel valued". The judge said none. The neuron separates proud stories from other stories, but on general text it fires on achievement and social topics, not on pride.

Most candidates look like the second case: 343 of 360 fail. The angry neuron is the exception, not the rule.

## What this means

Goodfire's claim does not hold for emotion in Qwen3-8B. A neuron that separates emotion stories well is mostly not an emotion detector on general text. Its removal leaves the emotion signal almost intact. The emotion is carried by a dense pattern, readable from any 20 neurons. This adds one sentence to the project's limits paper: "Concept selectivity on a labelled set does not make a neuron a readable or causal unit for that concept." The open follow-ups are PJ's blind check of 30 neurons and a random control matched on activation variance.

## Limits

- One model and three layers. Other layers, or a model with a different MLP, may differ.
- One judge model (Haiku) with one prompt. The judge labelled no random neuron with an emotion, so it is strict, not careless. PJ's blind check of 30 neuron-poles is still open.
- The random-probe control is strict. Random neurons carry 0.75 of the vector accuracy, so a rule at 0.6 fails any distributed code.
- The Causal test removes 20 neurons. A larger set could remove more of the signal, but it would no longer be "a few".
- The data check found 30% of selection stories closer to another emotion mean. Neighbour emotions (afraid and nervous) and shared topics cause most of this.

## Run details

- Run date: 2026-11-19. Hardware: Colab L4, about 41 minutes, 1.28 compute units. Dry run on a Mac M3 Pro with Gemma 2 2B IT (code test only).
- Ledger: C53, which supersedes C50 and C52.
- Notebook: `experiments/emotion_neurons/emotion_neurons.ipynb`, public copy `docs/implementation/emotion_neurons/emotion_neurons.ipynb`.
- Judge prompt and items: `experiments/emotion_neurons/judge/`. Figure script: `experiments/emotion_neurons/plot_wiki.py`.
- Run doc: `docs/thesis/runs/emotion_neurons.md`.
