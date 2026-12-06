# H2. Pretraining data vs. architecture: ViT-B/32 (ImageNet-21k) vs. CLIP ViT-B/32 — results and conclusion

## 1. Hypothesis (stated before the run)

Two models with the **same architecture** (ViT-B/32, 224 px, 87.5M parameters) differ only in their pretraining data.
CLIP, pretrained on ~400M web image–text pairs, will lose **less** accuracy on unseen PACS domains than ViT pretrained
on ImageNet-21k (mostly photos). Predictions:

1. On Art, Cartoon and Sketch the CLIP domain gap is **at most half** of the ImageNet gap.
2. CLIP gains the most on Sketch and the least on Art.
3. In-domain (ID) accuracy of the two models differs by less than the OOD accuracy (≤ 3 p.p.).

**Refuted if** the gap difference is within seed noise on all three domains, or CLIP loses more.

## 2. Setup

| | |
|---|---|
| Models | `vit_base_patch32_224.augreg_in21k_ft_in1k` vs. `vit_base_patch32_clip_224.openai` (timm), each with its own input normalization |
| Protocol | Leave-one-domain-out (LODO) with targets Art, Cartoon, Sketch; Photo skipped (H1 gap on Photo was 1–7 p.p.) |
| Seeds | 3 for LODO (0, 1, 2); oracle (all 4 domains in training) for seed 0 only |
| Recipe (identical for both) | AdamW, lr backbone 1e-5 / head 1e-3, wd 0.05, 1-epoch warmup + cosine, grad clip 1.0, label smoothing 0.1, 8 epochs, batch 64, AMP |
| Splits | Same 70/15/15 split as H1 (`SPLIT_SEED = 0`, verified row by row against `results/splits.csv`) |
| Model selection | Best epoch by accuracy on the **source** validation set |
| Compute | 20 runs, 48.8 min on a Colab T4 |

Metrics: `gap_lodo = ID test acc − OOD acc (whole target domain)`;
`gap_oracle = oracle acc on target test split − LODO acc on the same split`.

## 3. Results

Mean ± std over 3 seeds, in %. Raw data: `results.csv`, `summary.csv`, `predictions.csv` (with logits).

| Target | Model | ID acc | OOD acc | OOD bal. acc | Oracle acc | gap_lodo | gap_oracle |
|---|---|---|---|---|---|---|---|
| Art | ViT IN21k | 97.7 ± 0.2 | 91.8 ± 0.5 | 92.4 ± 0.6 | 96.1 | 5.9 ± 0.5 | 4.7 ± 1.5 |
| Art | CLIP | 98.2 ± 0.1 | **94.8 ± 0.7** | 95.2 ± 0.5 | 96.7 | **3.4 ± 0.8** | 3.3 ± 0.9 |
| Cartoon | ViT IN21k | 97.0 ± 0.2 | 82.5 ± 1.0 | 85.3 ± 0.8 | 96.6 | 14.6 ± 0.9 | 12.4 ± 1.1 |
| Cartoon | CLIP | 97.3 ± 0.4 | **95.3 ± 0.4** | 95.8 ± 0.4 | 99.4 | **2.0 ± 0.4** | 2.7 ± 1.0 |
| Sketch | ViT IN21k | 97.2 ± 0.2 | 78.0 ± 1.3 | 77.5 ± 2.1 | 96.6 | 19.2 ± 1.2 | 16.4 ± 1.3 |
| Sketch | CLIP | 98.5 ± 0.1 | **85.6 ± 0.8** | 89.2 ± 0.8 | 97.1 | **12.9 ± 0.8** | 11.1 ± 0.4 |

![OOD accuracy and domain gap per model](h2_gap_by_model.png)

### Gap comparison against the predictions

"Noise" is the combined seed std of the two gaps, √(std₁² + std₂²).

| Target | Gap ViT IN21k | Gap CLIP | Difference | Noise | CLIP / ImageNet gap (predicted ≤ 0.5) | ID diff (CLIP − ViT) |
|---|---|---|---|---|---|---|
| Art | 5.9 | 3.4 | +2.5 | ±0.9 | 0.58 ✗ | +0.5 |
| Cartoon | 14.6 | 2.0 | +12.6 | ±1.0 | 0.14 ✓ | +0.2 |
| Sketch | 19.2 | 12.9 | +6.3 | ±1.4 | 0.67 ✗ | +1.4 |

| Prediction | Outcome |
|---|---|
| CLIP loses less than ViT IN21k | **Confirmed** on all three targets; each difference is 2.8–12.6× the seed noise |
| CLIP gap ≤ ½ of ImageNet gap | **Only on Cartoon** (0.14); Art 0.58 and Sketch 0.67 miss the threshold |
| Largest CLIP gain on Sketch, smallest on Art | **Partly wrong**: the largest gain is on **Cartoon** (−12.6 p.p.), Sketch is second (−6.3), Art is the smallest (−2.5) as predicted |
| ID accuracy differs by ≤ 3 p.p. | **Confirmed**: 0.2–1.4 p.p., so the OOD advantage is not just a stronger model overall |

## 4. Error analysis

**Where the ImageNet model fails.** On Cartoon, ViT IN21k over-predicts *dog* (25% of predictions vs. 17% true share).
The main error is *elephant → dog*: about a third of cartoon elephants (~156 of 457 per seed), so elephant recall
drops to 57% (CLIP: 91%). The same dog bias appeared in H1 with EfficientNet-B0, so this looks like a property of
photo-pretrained features rather than of one architecture. CLIP almost does not show it (19% *dog* predictions).

**Sketch is hard for both.** The dominant confusion for both models is *giraffe → horse* (~170 images per seed for
CLIP, ~216 for ViT, out of 753 giraffes): without texture and colour, a long-necked quadruped outline is
ambiguous. Both models over-predict *horse* (27% of predictions vs. 21% true share). Giraffe recall is 65% (CLIP)
and 51% (ViT). CLIP closes part of the Sketch gap but not most of it. Without colour and texture the remaining
cue is shape, and CLIP's web data apparently does not fully teach shape-based recognition.

**Errors are systematic, not random.** Share of target images that every seed gets right / wrong / that depends on the seed:

| Target | Model | right in all 3 | wrong in all 3 | depends on seed |
|---|---|---|---|---|
| Art | CLIP | 91.2 | 2.2 | 6.6 |
| Art | ViT IN21k | 88.0 | 4.9 | 7.0 |
| Cartoon | CLIP | 92.8 | 2.9 | 4.3 |
| Cartoon | ViT IN21k | 77.9 | 13.6 | 8.5 |
| Sketch | CLIP | 78.3 | 8.0 | 13.6 |
| Sketch | ViT IN21k | 70.1 | 14.9 | 15.0 |

Most ViT failures on Cartoon (13.6%) and Sketch (14.9%) happen for every seed. They come from the pretrained
representation, not from training noise.

**Balanced vs. plain accuracy on Sketch.** For CLIP, balanced accuracy (89.2%) exceeds plain accuracy (85.6%).
*House* and *person* make up only 2% and 4% of Sketch and are recognised almost perfectly, while the frequent
classes (*giraffe*, *dog*) carry the errors.

## 5. Sanity checks

* **Both models trained properly:** ID accuracy is 97–98.5% and oracle accuracy is 96–100%, so the OOD differences
  are not caused by one model under-fitting.
* **Low variance:** seed std is 0.1–2.1 p.p., far below the between-model differences on Cartoon and Sketch.
* **Two gap definitions agree:** `gap_lodo` and `gap_oracle` rank targets and models the same way.
* **Plausible levels:** the domain ordering (Sketch hardest, Art easiest among A/C/S) matches the PACS literature.
  ViT IN21k numbers are in the range of DomainBed ERM baselines (ResNet-50: roughly A 85, C 81, S 79), and CLIP is
  known to be strong on PACS even zero-shot (measured directly in H3).
* **Context, not a controlled comparison:** EfficientNet-B0 in H1 reached only 52–56% OOD on A/C/S on the same
  splits. Two ViT-B/32 models reach 78–95% with a low-lr recipe, which points to H1's training recipe, not the data
  or splits, as the reason for its low numbers.

## 6. Conclusion

**The hypothesis is supported in direction, but its quantitative predictions were too strong.** With the
architecture and training recipe held fixed, CLIP pretraining reduces the domain gap on every unseen domain, by
2.5 p.p. (Art), 6.3 p.p. (Sketch) and 12.6 p.p. (Cartoon), each well beyond seed noise, while ID accuracy stays
within 1.4 p.p. So the advantage is specific to distribution shift, not general model strength. The
"at most half the gap" prediction held only on Cartoon. The largest benefit came on Cartoon, not on Sketch as
predicted. Sketch remains the hardest domain for both models (CLIP gap 12.9 p.p.), driven mainly by
*giraffe → horse* confusions. Pretraining data diversity mostly helps where the target domain still keeps colour
and texture (cartoons, paintings), and helps less when only line shape remains.

## 7. Limitations

* **Pretraining differs in more than diversity.** The two checkpoints also differ in dataset size (~14M vs. ~400M
  images), supervision (class labels vs. text), and the ImageNet model's extra ImageNet-1k fine-tuning with AugReg.
  H2 shows that the pretraining as a whole matters, not which of these factors does.
* **Possible data overlap.** CLIP's web data may contain artworks or cartoon images similar to, or identical with,
  PACS images. Part of CLIP's advantage may therefore be "the domain is not new" rather than better generalization.
  This is in line with the hypothesis's own reasoning, but it limits how far the result generalizes to truly new domains.
* **One recipe for both models.** The low backbone lr (1e-5) was chosen to protect CLIP's features. ViT IN21k might
  do somewhat better with its own tuned lr, but a 12.6 p.p. difference on Cartoon is unlikely to be explained by that.
* **Single architecture and resolution** (ViT-B/32, 224 px); oracle for one seed only; Photo not used as a target.
