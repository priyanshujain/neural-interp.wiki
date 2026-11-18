# Does the cat-and-car neuron in InceptionV1 fire through separate routes?

Channel 55 of layer `mixed4e` in InceptionV1 responds to cats and to cars. We asked if it fires for one shared reason or through separate routes, one per object type. We described each strong firing by the contribution of each input channel, then clustered these descriptions. Our from-scratch run on 2,000 images (Colab T4 GPU) gives 37 clusters. No cluster holds both more than 10% cat hits and more than 10% vehicle hits. The split is consistent with separate routes. The run had no control and no pass threshold, so it is not a test.

## Background

InceptionV1 (also called GoogLeNet) is an image classifier built from convolution blocks. A block outputs a stack of 2D feature maps called channels. Our neuron is channel 55 of the 1x1 convolution `mixed4e_1x1`, written mixed4e:55. We read it pre-ReLU, so negative values stay. A neuron is polysemantic when it responds to several unrelated things. mixed4e:55 is a standard example: it fires for cats and for cars.

The earlier analysis came from Hariom's blog and his in-tfm repo. It reported about 41 clusters and a map with two large regions joined by a thin bridge. Cat hits and car hits loaded on different input channels, by visual reading of the map and of DeepLift cards. DeepLift is an attribution method that shows which image region drove an output. We call that earlier run the reference.

Terms on this page:

- Activation: the neuron value for one image at one spatial position.
- Hit: one image position where the activation is above a cut. Only hits enter the analysis.
- Input channels: the 528 channels of the layer below (`mixed4d`). The neuron value is a weighted sum of these 528 values at the same position, plus a bias.
- Hit vector: for one hit, the 528 products of input activation times its weight. The sum of the vector is the activation minus the bias. Example with 3 inputs: activations [0.5, 2.0, 0.0] and weights [1.0, -0.3, 4.0] give [0.5, -0.6, 0.0].
- Cluster (also called a mode): a group of hits with similar hit vectors. Similar hit vectors mean the same input channels drove the hits in the same proportions.
- Image group: each image has an ImageNet class. We map classes to four groups with WordNet: cat (felines), dog, vehicle (wheeled vehicles) and other.
- Purity: the share of a cluster's hits that come from its largest image group. Weighted purity is the mean purity, weighted by cluster size.
- ARI (adjusted Rand index): agreement between two clusterings of the same items. 1 is identical, 0 is chance level.

## Question and prediction

The worlds hypothesis says the neuron fires through several separate routes ("worlds"). Each route is a different kind of input that reaches the neuron through different input channels. If this is true, hit vectors fall into separate groups, and cat hits and car hits do not share a group.

No metric, control or threshold was fixed before the run. The ledger records this claim as C1 with status "unverified". The run is a reproduction of the reference, not a pre-registered test.

## Method

1. Run the model on the same 2,000 images as the reference. The pool holds cats, cars, dogs and other classes. Every spatial position of every image is a candidate.
2. Select hits with the Kneedle elbow rule over the positive activations, sorted high to low. The rule draws a line from the first point to the last and cuts at the point furthest from it.
3. Compute the hit vector of each hit. `mixed4e_1x1` is a 1x1 convolution, so the hit vector is an exact split of the activation, not an estimate.
4. Measure the distance between hit vectors with a sign-split weighted Jaccard distance. The positive and negative parts are compared apart. The distance is 1 minus shared mass over total mass, so it is 0 for equal vectors.
5. Cluster with a density-peak forest. Each hit gets a density from the distance to its 5th nearest neighbour. Each hit links to its nearest neighbour of higher density. The distance to that denser hit is the delta. Hits with a large delta (above an elbow cut) become roots, and each root starts a tree.
6. Assign soft membership. Each tree has a peak: its hits with density at least 0.8 times the root density. Each hit gets a probability per cluster from graph distances to the peaks. A hit's cluster is its most probable cluster.
7. Compare with the reference: hit counts, cluster counts, purity, and ARI on the hits that both runs keep.

The reproduction checks the method itself, so it uses only code in this repo and none from in-tfm. Steps 4 to 6 were also run on the reference distance matrix. This check separates errors in our clustering from differences in hit selection.

Exact settings:

- Model: Lucid InceptionV1 (inception5h) through `torch-lucent`. Input: shorter side 256, centre crop 224, pixel value `x * 255 - 117`.
- Density: k = 5 nearest neighbours, density `-log10(d_k + c)`.
- Peak scale for soft membership: 0.8 times root density. The reference docs leave this open. Of the values we tried, 0.8 matched the reference best.
- Image list: the reference `sample_ids.txt`.

## Results

### The pipeline reproduces the reference input and clustering steps

Each step that we can compare directly matches the reference.

| Check | Result |
|---|---|
| Hit vector sum against activation minus bias | max error 0.05 (Colab T4), 4e-4 (CPU) |
| Our hit vectors against reference hit vectors | median cosine similarity 1.0 |
| Our forest on the reference distance matrix | 40 of 41 reference roots, tree ARI 0.96 |
| Delta cut (root cut) on the reference distances | 0.5217 (ours) against 0.5219 (reference) |
| Our soft membership on reference distances and trees | same most probable cluster for 90% of hits |

The model gives the same activations as the reference at the same image positions (for example 260.5, 295.2 and 377.4 in both).

### The end-to-end run gives a similar but not identical clustering

| Run | Hits | Clusters | Weighted purity | Clusters with over 10% cat and over 10% vehicle hits |
|---|---|---|---|---|
| Reference | 14,240 | 41 | 0.82 | 0 |
| This repo | 13,527 | 37 | 0.82 | 0 |

Cluster counts and purity are close, and both runs have no cluster that mixes cats and vehicles. Our elbow cut is at activation 209, the reference cut at 203. About 14,200 of our activations are at or above 203, so the reference used a rule that its docs do not describe. On the 13,341 hits that both runs keep, the ARI is 0.61. An earlier CPU run of the same notebook gives 35 clusters instead of 37 (this page uses the Colab T4 numbers everywhere else). About a dozen roots sit just above the delta cut, so small numerical differences between devices move some roots across it.

### No cluster mixes cat hits and vehicle hits in large shares

![Stacked bars, one per cluster, of hit counts by image group](images/mixed4e_55_cluster_groups.png)

Each bar is one of our 37 clusters, sorted by size, split by the image group of its hits. Blue (vehicle) and orange (cat) never appear together as large parts of one bar. Only 2 of 37 clusters hold any cat and any vehicle hit: cluster 5 (6 cat, 238 vehicle) and one small cluster (1 cat, 13 vehicle). The largest cluster is about 3,500 hits at 0.91 vehicle purity. The second is about 1,600 hits at 0.93 vehicle. The largest cat cluster is about 1,400 hits at 0.80 cat. Mixed bars combine vehicle or cat with "other" or dog, for example cluster 5 (238 vehicle, 365 other of 624 hits).

## Worked example

Take the largest cluster of the Colab run (cluster 1 in the figure).

1. The cluster has 3,547 hits.
2. Image groups: 3,234 vehicle, 302 other, 11 dog, 0 cat.
3. Purity is 3,234 / 3,547 = 0.91, so its dominant group is vehicle.
4. In the reference run, the largest cluster is also a vehicle cluster of about 3,500 hits, at 0.91 to 0.93 vehicle.
5. No cat hit falls in this cluster. The hit vectors of these vehicle hits differ from those of cat hits. We did not test which input channels cause the difference.

## What this means

The clustering pipeline reproduces from scratch, and cat and vehicle hits fall almost entirely into different clusters in both runs. This agrees with the worlds hypothesis, but it does not test it. A clean-looking split has no number against a control, so it is not evidence of separate routes. Cammarata ([Neural Networks Are Already Clean](https://already-clean.goodfire.com/), Goodfire, 2026) reads mixed4e:55 as one V-shape detector: positive on pointed shapes, negative on round ones. If he is right, the cat and car clusters share one cause and are sub-shapes of one meaning. The ledger decision is "revise". A fair test has two parts. It measures the overlap of top input channels between cat-cluster and car-cluster hits. It compares that with the overlap between two random halves of the cat hits. That test was not run.

The worlds idea moved to language models: [Exp-gemma-embedding-dims](Exp-gemma-embedding-dims), then [Exp-gpt2-mode-ablation](Exp-gpt2-mode-ablation). The per-dimension hit vector was later dropped for language models: [Exp-hadamard-residual-cut](Exp-hadamard-residual-cut). A later run found that mixed4e:55 has unusually sparse inputs compared with random mixed4e channels. It is an outlier, not a typical neuron (ledger C28).

## Limits

- No metric, control or threshold was fixed, so the run has no pass or fail.
- The image pool holds mostly cats, cars and dogs, so routes for other content may be missed.
- 37 to 41 clusters for two visible regions means the forest splits each region into sub-clusters. We did not check if these sub-clusters differ in meaning.
- The cluster count depends on the device (37 on Colab T4, 35 on CPU). Many roots sit near the delta cut.
- Our hit cut (209) differs from the reference cut (203), and ARI on shared hits is only 0.61.
- The peak scale (0.8) was tuned to match the reference, not fixed in advance.
- We did not ablate single clusters (set their contribution to zero) on this neuron.
- A run on new images from the same pool was not done.

## Run details

- Run date: 2026-10-26.
- Hardware: Colab T4 GPU. About 3 minutes of compute after the data download. Compute units used: not recorded.
- Ledger: C1 in `docs/thesis/ledger.md`, status unverified, decision revise.
- Code: `src/neural_interp/` (no in-tfm code). Figure script: `playground/mixed4e_55/plot_cluster_groups.py`.
- Notebook: `experiments/mixed4e_55/mixed4e_55.ipynb` (also `docs/implementation/mixed4e_55/mixed4e_55.ipynb`).
- Run data: `experiments/mixed4e_55/runs/colab/same_images/`.
- Docs: `docs/implementation/mixed4e_55/README.md`, `docs/implementation/mixed4e_55/in_tfm_neuron_clustering.md`, `docs/thesis/vision.md`. No run doc exists in `docs/thesis/runs/`.
- Report: <https://interp.pjay.in/public/mixed4e_55/same_images/report/index.html>.
