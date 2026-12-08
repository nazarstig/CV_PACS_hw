# H1. Size of the domain gap depends on the domain: EfficientNet-B0, LODO — results and conclusion

## 1. Hypothesis (stated before the run)

An ImageNet-pretrained EfficientNet-B0 tested on a PACS domain it has not seen (leave-one-domain-out, LODO) loses
accuracy relative to in-domain (ID). Predictions:

1. Gap order: **Sketch > Cartoon > Art > Photo**.
2. Photo gap is small (~1–3 p.p.), Sketch gap is the largest (~10–20 p.p.).

Reasoning: ImageNet CNNs rely on texture and colour (Geirhos et al., 2019). Photo is closest to ImageNet, Sketch keeps only contours.

**Refuted if** the largest gap is on Art or Cartoon and its difference from Sketch exceeds the seed spread.

## 2. Setup

| | |
|---|---|
| Model | `efficientnet_b0.ra_in1k` (timm), full fine-tuning |
| Protocol | 4 × LODO (targets Art, Cartoon, Photo, Sketch) + oracle (train on all 4 domains) |
| Seeds | 0, 1, 2 for every run (15 runs) |
| Recipe | AdamW, lr backbone 1e-4 / head 1e-3, cosine, 10 epochs, 224 px, mild augmentation (crop, flip, light ColorJitter, no grayscale) |
| Splits | Per (domain, class) 70/15/15, `SPLIT_SEED = 0`, saved to `results/splits.csv` and reused by H2–H5 |
| Model selection | Best epoch by **source** validation accuracy |

Metrics: `gap_lodo = ID test acc − OOD acc (whole target domain)`;
`gap_oracle = oracle acc on target test split − LODO acc on the same split`.

## 3. Results

Mean ± std over 3 seeds, in %. Raw data: `results.csv`, `summary.csv`, `predictions.csv`, `history.csv`.

| Target | ID acc | OOD acc | OOD bal. acc | Oracle acc | gap_lodo | gap_oracle |
|---|---|---|---|---|---|---|
| Sketch | 89.9 ± 0.9 | 51.7 ± 5.5 | 53.6 ± 6.9 | 92.5 ± 0.9 | **38.2 ± 4.6** | **40.0 ± 4.1** |
| Art | 92.0 ± 0.8 | 54.9 ± 0.6 | 55.9 ± 0.5 | 85.2 ± 1.0 | 37.1 ± 0.1 | 33.2 ± 3.1 |
| Cartoon | 91.2 ± 0.7 | 56.2 ± 2.9 | 61.3 ± 2.4 | 91.6 ± 0.6 | 35.0 ± 2.3 | 34.6 ± 2.9 |
| Photo | 89.7 ± 1.1 | 88.3 ± 1.2 | 87.3 ± 0.8 | 95.9 ± 0.2 | 1.4 ± 1.1 | 7.1 ± 0.5 |

![Gap by domain](gap_by_domain.png)

| Prediction | Outcome |
|---|---|
| Photo has a small gap, all others much larger | **Confirmed**: 1.4 p.p. (`gap_lodo`) vs. 35–38 p.p. on A/C/S |
| Sketch has the largest gap | **Weakly confirmed**: Sketch is first by both metrics. By `gap_oracle` it leads by 5.4–6.8 p.p., just above the combined seed noise (~5 p.p.); by `gap_lodo` only by 1.1–3.2 p.p., within noise |
| Order Sketch > Cartoon > Art | **Not resolved**: `gap_oracle` gives S > C > A, `gap_lodo` gives S > A > C; differences are within noise |
| Magnitudes: Photo 1–3, Sketch 10–20 p.p. | Photo **confirmed** for `gap_lodo` (oracle gap 7.1); Sketch **far underestimated**: 38–40 p.p. |

The refutation criterion (largest gap on Art or Cartoon, beyond noise) is not met.

## 4. Error analysis

**The model collapses to a few "default" classes.** On every unseen non-photo domain it over-predicts *dog*:
26.6% of Sketch predictions (true share 19.6%), 25.6% on Cartoon (16.6%), 22.1% on Art (18.5%).

* **Cartoon:** *elephant → dog* is the top error (35% of cartoon elephants), then *person → dog* and *horse → dog*. Elephant and horse recall are ~40%. The same *elephant → dog* bias appears with ViT IN21k in H2, so it comes from photo pretraining, not from one architecture.
* **Sketch:** *horse → dog* (30%), *dog → elephant* (27%), *giraffe → dog* (25%). Animal outlines are interchangeable for the model; giraffe recall is 34%, horse 38%.
* **Art:** *person* is the main failure: recall 32%, with paintings of people predicted as dog, horse or elephant (18%, 17%, 13%).
* **Photo:** errors are few and spread out (top: *person → house*, 5.5%).

**Errors are partly systematic.** Share of target images wrong for all 3 seeds: 25% (Art), 23% (Cartoon), 21% (Sketch), 3% (Photo).
Share right for all 3 seeds is only 24–35% on A/C/S, so a large part of the predictions also flips between seeds.

## 5. Sanity checks

* **Training worked in-domain:** ID accuracy 90–92%, oracle 85–96%. The model can learn every domain when it sees it.
* **Two gap definitions agree** on the main picture (Photo ≈ small, A/C/S ≈ 33–40 p.p.).
* **Reproducible:** H5 retrained the same recipe from scratch and got OOD test accuracy 51.6 / 54.8 / 50.9% (A / C / S) vs. 52.0 / 57.0 / 52.5% here.
* **But the levels are implausibly low.** 52–56% OOD on A/C/S is ~25–30 p.p. below DomainBed ERM baselines (ResNet-50: roughly A 85, C 81, S 79). On the **same splits** ViT-B/32 models in H2 reach 78–95% OOD with a low-lr recipe (backbone lr 1e-5, warmup, label smoothing). This points to the H1 recipe (full fine-tuning at lr 1e-4), not the data or splits, as the main reason for the size of the gap.

## 6. Conclusion

**The qualitative hypothesis holds, the quantitative one does not.** Photo is almost free of the domain gap,
while Art, Cartoon and Sketch all lose 35–40 p.p. Sketch is the worst domain by both metrics, but with 3 seeds its
lead over Art and Cartoon is only marginally above noise, and the order of Art vs. Cartoon is not established.
The gaps are 2–4× larger than predicted. Later experiments indicate that most of this extra loss comes from the
aggressive fine-tuning recipe: H1 measures "gap of EfficientNet-B0 under this recipe", not the intrinsic difficulty of the domains.

## 7. Limitations

* **Recipe is probably sub-optimal.** The planned recipe check (`h1_recipe_check/`: linear probe, frozen BN, low lr, ResNet-50 on LODO-Art) was prepared but **not run**; the evidence against the recipe is indirect (H2, literature).
* **Sketch has high seed variance** (OOD std 5.5 p.p.), so 3 seeds are not enough to order A/C/S.
* `gap_lodo` compares different images (source test vs. whole target), so it mixes domain shift with class-mix differences; `gap_oracle` is cleaner but uses a smaller test split.
* One architecture, one resolution, no hyper-parameter search.
