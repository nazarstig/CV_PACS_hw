# H5. AdaBN: BatchNorm statistics from the new domain recover part of the gap — results and conclusion

This file reports the **corrected rerun (H5.2, `h5_adabn_2/`)**. The first run (`h5_adabn/`) had a bug in the
adaptation pass (§5); its numbers are kept only for comparison.

## 1. Hypothesis (stated before the first run, unchanged for the rerun)

Replacing the BatchNorm statistics of a trained EfficientNet-B0 with statistics computed on **unlabelled** target
images (AdaBN, Li et al., 2016), without any training:

1. recovers **≥ 30% of the gap** (base → oracle) on **Sketch**, and less (**≤ 15%**) on **Art**;
2. the effect grows with the number of adaptation images and saturates around ~256; **16 images** help little or hurt;
3. **control:** re-estimating the statistics on **source** data changes almost nothing;
4. **cost:** ID accuracy on the source domains drops after adapting to the target.

**Refuted if** AdaBN with all target images recovers < 10% of the Sketch gap, or does not differ from the source control.

## 2. Setup

| | |
|---|---|
| Model | EfficientNet-B0 with the **H1 recipe** (AdamW, lr 1e-4 / 1e-3, 10 epochs); LODO on A/C/S × seeds 0, 1, 2 + oracle (seed 0). Checkpoints from the first H5 run, base re-evaluated, no retraining |
| Adaptation | Reset BN running stats, `momentum = None` (cumulative average), one no-grad pass without augmentation, **shuffled** loader (fixed generator per seed), equal-size batches of 64 |
| Variants | `adabn_16`, `adabn_64`, `adabn_256` (random subsets of target train + val), `adabn_all` (all ~1.4–3.3k target train + val images), control `adabn_source` (all source train images), and `adabn_source_sorted` (the first run's unshuffled pass, kept to show the bug) |
| Evaluation | Target **test** split (never used for the statistics) and source test (ID) |
| Metric | Recovered share = `(AdaBN − base) / (oracle − base)` on target test |

ViT models from H2–H4 use LayerNorm (no domain statistics), so AdaBN does not apply to them. In particular it
cannot be applied to the best model (CLIP ViT-B/32).

## 3. Results

Target test and ID accuracy, mean ± std over 3 seeds, in %. Raw data: `h5_adabn_2/results.csv`, `summary.csv`,
`predictions.csv`. Oracle (seed 0) on target test: Art 84.0, Cartoon 91.8, Sketch 93.5%.

| Target | Variant | OOD test | ID | Recovered share of gap |
|---|---|---|---|---|
| Art | base | 51.6 ± 1.1 | 90.0 ± 0.5 | — |
| | adabn_16 | 54.7 ± 1.5 | 46.8 ± 3.3 | +10% |
| | adabn_64 | 58.5 ± 1.5 | 51.4 ± 1.7 | +21% |
| | adabn_256 | 61.2 ± 0.9 | 49.9 ± 2.3 | +30% |
| | adabn_all | **61.7 ± 1.2** | 50.0 ± 1.5 | **+31%** |
| | adabn_source | 50.0 ± 1.8 | 91.6 ± 0.5 | −5% |
| Cartoon | base | 54.8 ± 5.0 | 89.2 ± 0.3 | — |
| | adabn_16 | 67.4 ± 2.7 | 67.0 ± 1.4 | +33% |
| | adabn_64 | 70.4 ± 2.9 | 72.7 ± 2.2 | +42% |
| | adabn_256 | 69.8 ± 2.4 | 71.7 ± 0.6 | +40% |
| | adabn_all | **71.3 ± 1.2** | 71.6 ± 0.5 | **+44%** |
| | adabn_source | 55.2 ± 2.7 | 90.0 ± 1.3 | 0% |
| Sketch | base | **50.9 ± 6.5** | 88.8 ± 0.8 | — |
| | adabn_16 | 43.2 ± 2.3 | 16.2 ± 0.9 | −20% |
| | adabn_64 | 45.8 ± 2.4 | 15.9 ± 1.9 | −13% |
| | adabn_256 | 46.0 ± 0.8 | 16.4 ± 1.7 | −13% |
| | adabn_all | 44.8 ± 0.8 | 17.0 ± 1.3 | −16% |
| | adabn_source | 51.3 ± 3.1 | 89.1 ± 0.2 | 0% |

![Target accuracy vs. number of adaptation images](../h5_adabn_2/h5_adabn.png)

Paired change of target test accuracy with `adabn_all` vs. base, per seed (0 / 1 / 2), p.p.:
Art +9.8 / +9.8 / +10.7; Cartoon +12.2 / +17.9 / +19.3; Sketch −13.4 / −2.5 / −2.4.
On Sketch **all 12** paired differences (4 sizes × 3 seeds) are negative. Their size depends mostly on the base
model: seed 0 had an unusually good base (58.4% vs. 46.5 and 47.9%), and AdaBN brings all three seeds to about the
same 44–46%.

| Prediction | Outcome |
|---|---|
| ≥ 30% recovered on Sketch | **Refuted**: AdaBN **hurts** Sketch (−6.1 p.p. with all images, −13 to −20% of the gap). The refutation criterion (< 10% on Sketch) is met |
| ≤ 15% recovered on Art | **Refuted in the opposite direction**: Art +10.1 p.p. (31%); Cartoon +16.5 p.p. (44%) |
| Grows with size, saturates ~256; 16 images help little | **Partly**: Art grows up to 256 and then flattens (61.2 → 61.7), as predicted. Cartoon saturates already at 64, and 16 images already give +12.6 p.p. |
| Source control ≈ no change | **Confirmed**: ID +0.9 p.p. on average (Art +1.6, Cartoon +0.8, Sketch +0.3), target accuracy −1.6 / +0.4 / +0.3 p.p., all within seed noise |
| ID drops after target AdaBN | **Confirmed, and drastic**: −40 (Art), −18 (Cartoon), −72 p.p. (Sketch; ID 17%, close to chance 14%) |

## 4. Error analysis

Pooled over 3 seeds, target test split, `base` → `adabn_all`.

* **AdaBN removes the "default class" bias on every domain.** The base model over-predicts a few classes: *dog* on
  Cartoon (26% of predictions vs. 16% true share), *elephant* and *dog* on Sketch (30% and 28% vs. 19% and 20%).
  After AdaBN every class gets 12–18% of predictions on Art and Cartoon. The decision rule becomes "spread
  predictions across classes", which helps where the features still carry the right signal and hurts where they do not.
* **Cartoon gains the most:** recall of *elephant* 40 → 66%, *horse* 44 → 72%, *person* 30 → 57%. Total errors drop
  477 → 303, and confusions between the four animals (dog, elephant, giraffe, horse) drop 197 → 131. The top error is
  still *elephant → dog*, but it falls from 60 to 24 images.
* **Art:** *person* recall rises 36 → 53% (*person → horse* 43 → 30 errors), and most other classes gain 5–15 p.p.
* **Sketch: the errors change type, and there are more of them.** Animal-to-animal confusions actually decrease
  (602 → 462; *horse* recall 34 → 46%, *giraffe* 32 → 39%). But a new bias towards *person* appears: 15% of
  predictions vs. a 4% true share. *Dog → person* becomes the top error (81 images), and recall of *dog*, *elephant*,
  *guitar* and *house* drops by 12–24 p.p. Total errors rise 867 → 975.
* **Sketch statistics are incompatible with the trained features.** With Sketch statistics the model classifies the
  source domains at 17%, near chance. Sketch statistics do not just re-centre the features; they move them into a
  region the classifier never learned.
* **Seed variance shrinks:** OOD std on Cartoon drops 5.0 → 1.2 p.p., on Sketch 6.5 → 0.8 p.p. Part of the
  seed-to-seed variation of H1-style models sits in the BN statistics.

## 5. Sanity checks

* **The fix worked.** In the first run the adaptation loader did not shuffle, while the data are stored sorted by
  domain and class. With `momentum = None` the running variance is the average of **within-batch** variances, so
  single-class batches lose the between-class and between-domain variance. The rerun keeps that pass as
  `adabn_source_sorted`. It reproduces the failure (ID −2 to −28 p.p., target −0.3 to −19 p.p.), while the shuffled
  `adabn_source` leaves the model unchanged.
* **Control threshold:** the notebook requires |ΔID| ≤ 2 p.p. for every seed. One seed misses it slightly
  (Cartoon seed 0: +2.4 p.p.), in the harmless direction (source statistics recomputed without augmentation
  improve ID a little).
* **Changes from the first run:** random subsets (16 / 64 / 256) move by ≤ 0.6 p.p. (only the batch order changed).
  `adabn_all` changes most: Art 63.0 → 61.7, Cartoon 68.8 → 71.3, Sketch 44.8 → 44.8. The first run's oddity
  "`adabn_all` worse than `adabn_256` on Cartoon" is gone. None of the conclusions change.
* **Base reproduces H1:** OOD test 51.6 / 54.8 / 50.9% vs. 52.0 / 57.0 / 52.5% in H1 (A / C / S).

## 6. Conclusion

**The hypothesis is refuted as stated, with a reversed domain pattern.** Swapping in target BN statistics recovers
a substantial part of the H1 gap without any labels on **Art (+10 p.p., 31% of the gap)** and **Cartoon (+16.5 p.p.,
44%)**, and 64–256 unlabelled images are enough. On **Sketch**, where the largest gain was expected, AdaBN makes
accuracy **worse** for every seed and every adaptation size (−6 p.p. on average). The reasoning "Sketch is the most
different, so it gains the most from correct statistics" was wrong. AdaBN assumes that the shift is mostly a change
of the mean and variance of the features. Art and Cartoon, which keep colour and texture, fit that assumption.
Sketch is so different that its statistics push the features into a region the classifier never learned. The
corrected source control confirms that the effect comes from target statistics, not from re-estimation itself. The
price is high: the adapted model loses 18–72 p.p. on the source domains, so AdaBN requires knowing which domain an
input comes from.

## 7. Limitations

* One architecture, and a baseline trained with the H1 recipe, which itself under-performs (see H1). On a
  better-trained BN model the gains may be smaller. The result says nothing about the best model (CLIP ViT), which
  has no BatchNorm.
* Oracle for one seed only, so the "recovered share" denominator has no variance estimate.
* 3 seeds. On Sketch the size of the loss depends strongly on the seed (−2.4 to −13.4 p.p.); only its sign is stable.
* AdaBN needs unlabelled target images in advance; on-the-fly (test-time, per-batch) adaptation was not tested.
