# H4. Colour-removing augmentation helps on Sketch but not on Art — results and conclusion

## 1. Hypothesis (stated before the run)

Three augmentations under the same recipe:
* `standard`: crop, flip, light ColorJitter (as in H1/H2);
* `no_color`: strong ColorJitter (incl. hue) + **grayscale with p = 0.5**;
* `randaug`: RandAugment (2 ops, magnitude 9).

Predictions for **ViT-B/32 ImageNet-21k**:

1. `no_color` raises OOD on **Sketch by 3–8 p.p.** and changes **Art by ≤ ±1 p.p.**
2. `randaug` gives a small, **roughly equal** gain on both domains (0–3 p.p.): it is generic regularisation, not targeted at a shift.
3. `no_color` costs at most 1–2 p.p. of ID accuracy.
4. For **CLIP ViT-B/32** all effects are smaller (≤ 2 p.p.).

**Refuted if** `no_color` gives a Sketch gain within noise, or the same gain on Sketch and Art.

## 2. Setup

| | |
|---|---|
| Models | Same as H2 (ViT IN21k, CLIP ViT-B/32) |
| Targets | **Sketch** (effect expected) and **Art** (control); Cartoon skipped for budget |
| Seeds | 0, 1, 2; 2 models × 3 augmentations × 2 targets × 3 seeds = 36 runs, 83 min on T4 |
| Recipe | Identical to H2 (AdamW, lr 1e-5 / 1e-3, warmup + cosine, 8 epochs, label smoothing 0.1) |
| Comparison | **Paired by seed**: `OOD(aug) − OOD(standard)` per seed, then mean ± std |

`standard` was **retrained** here (H2 results were not found on Drive), which gives a free reproducibility check.

## 3. Results

OOD accuracy on the whole target domain, mean ± std over 3 seeds, in %. Raw data: `results.csv`, `summary.csv`,
`delta_vs_standard.csv`, `predictions.csv`.

| Target | Model | standard | no_color | randaug |
|---|---|---|---|---|
| Sketch | ViT IN21k | 78.8 ± 0.7 | **82.0 ± 0.6** | 78.4 ± 2.3 |
| Sketch | CLIP | 85.7 ± 0.8 | 86.8 ± 1.0 | 86.8 ± 2.7 |
| Art | ViT IN21k | 92.0 ± 0.1 | 91.8 ± 0.8 | 91.7 ± 0.5 |
| Art | CLIP | 94.7 ± 0.6 | 95.2 ± 0.3 | 95.1 ± 0.1 |

Paired change vs. `standard`, p.p.:

| Model | Augmentation | Δ OOD Sketch | Δ OOD Art | Δ ID (Sketch run / Art run) |
|---|---|---|---|---|
| ViT IN21k | no_color | **+3.2 ± 1.2** | −0.1 ± 0.8 | −0.2 / −0.3 |
| ViT IN21k | randaug | −0.4 ± 1.6 | −0.3 ± 0.4 | −0.1 / −0.4 |
| CLIP | no_color | +1.1 ± 1.0 | +0.5 ± 0.3 | −0.0 / −0.1 |
| CLIP | randaug | +1.1 ± 2.2 | +0.4 ± 0.5 | +0.0 / −0.3 |

![Change in OOD accuracy vs. standard](h4_delta_ood.png)

| Prediction | Outcome |
|---|---|
| ViT: `no_color` +3–8 p.p. on Sketch, ±1 on Art | **Confirmed**: +3.2 ± 1.2 on Sketch (positive for every seed: +3.6 / +1.9 / +4.2), −0.1 on Art. At the lower end of the predicted range |
| ViT: `randaug` small equal gain on both | **Half right**: equal on both domains, but no gain at all (−0.4, −0.3, within noise) |
| `no_color` ID cost ≤ 1–2 p.p. | **Confirmed**: 0.2–0.3 p.p. |
| CLIP: effects ≤ 2 p.p. | **Confirmed**: all changes ≤ 1.1 p.p.; `randaug` on Sketch is noisy (std 2.2–2.7) |

## 4. Error analysis

Per-class recall on Sketch, pooled over 3 seeds (`standard` → `no_color`):

| Model | giraffe | house | person | elephant | dog |
|---|---|---|---|---|---|
| ViT IN21k | 53 → 64 | 63 → 80 | 88 → 95 | 83 → 90 | **79 → 71** |
| CLIP | 63 → 73 | 100 → 100 | 98 → 98 | 93 → 96 | **77 → 67** |

* `no_color` mostly fixes the classes that the colour-reliant model confused: *giraffe* (likely identified by its coat pattern and colour in photos) and *house*. *giraffe → horse* drops from 25% to 21% of giraffes for ViT.
* The gain is partly a **trade-off**: *dog* recall falls by ~8–10 p.p. for both models, and *dog → horse* becomes the top error (16% ViT, 22% CLIP). Shape-only cues separate dogs from horses less well.
* `randaug` leaves the ViT confusion pattern almost unchanged (*giraffe → horse*, *giraffe → dog*, *elephant → dog* at similar rates).

## 5. Sanity checks

* **Reproducibility:** retrained `standard` matches H2 within 0.1–0.8 p.p. (Sketch ViT 78.8 vs. 78.0, CLIP 85.7 vs. 85.6; Art ViT 92.0 vs. 91.8, CLIP 94.7 vs. 94.8).
* **All augmentations train properly:** source val 96–99% for every run, ID accuracy unchanged within 0.4 p.p.
* **Targeted, not generic:** the `no_color` effect for ViT appears only where colour is missing in the target (Sketch) and is zero on the colourful control (Art), while a generic regulariser (`randaug`) does nothing on either. This is the pattern that separates the hypothesis from the "just regularisation" alternative.

## 6. Conclusion

**The hypothesis is supported.** Removing colour information during training is a targeted fix for the Sketch
shift: for the photo-pretrained ViT it gains +3.2 p.p. on Sketch (consistent across seeds), nothing on Art, and
costs almost no ID accuracy. RandAugment, a generic augmentation of similar strength, has no effect, so the gain is
due to the colour invariance, not to more augmentation. For CLIP the effects are small (≤ 1.1 p.p.), as predicted:
it already copes with grayscale drawings. Still, colour invariance closes only a small part of the Sketch gap
(ViT: 18.4 → 15.0 p.p.); the remaining errors are shape confusions between similar animals.

## 7. Limitations

* One strength per augmentation (no sweep); 8 epochs may be too short for strong augmentations.
* Cartoon not tested; Art is the only control domain.
* 3 seeds; the "mean > std of paired differences" rule is a heuristic, not a formal test. The `randaug` results on Sketch are especially noisy.
