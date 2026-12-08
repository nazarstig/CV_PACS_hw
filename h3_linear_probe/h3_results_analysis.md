# H3. Does training on labels hurt OOD? Zero-shot vs. linear probe vs. fine-tune vs. LP-FT — results and conclusion

## 1. Hypothesis (stated before the run)

Following Kumar et al. (2022), full fine-tuning with a randomly initialised head distorts pretrained features.
Predictions for **CLIP ViT-B/32**:

1. **Full fine-tune (FT)** gives the highest ID accuracy, but its OOD accuracy is **not better** than a **linear probe (LP)**.
2. **LP-FT** (LP head as initialisation, then FT with small lr) gives the best OOD of LP / FT / LP-FT.
3. **Zero-shot** CLIP reaches ≥ 85% on Art and Cartoon and ≥ 75% on Sketch, above fine-tuned ViT IN21k from H2.
4. Style prompts ("a sketch of a …") add 2–5 p.p. on Sketch and Cartoon over a single "a photo of a …" prompt.

Control for **ViT-B/32 ImageNet-21k**: FT ≥ LP also on OOD.

**Refuted if** for CLIP FT beats LP on OOD by more than seed noise on all three domains.

## 2. Setup

| | |
|---|---|
| Models | Same as H2: `vit_base_patch32_clip_224.openai`, `vit_base_patch32_224.augreg_in21k_ft_in1k`; zero-shot via `open_clip` with the same OpenAI weights |
| Protocol | LODO on Art, Cartoon, Sketch; same splits as H1/H2 |
| FT | 18 runs imported from H2 (recipe verified identical); 3 seeds |
| LP | Frozen features without augmentation + logistic regression, `C` chosen on source val; deterministic (one result) |
| LP-FT | CLIP only, head initialised from LP, then H2 recipe with lr head = lr backbone = 1e-5, 8 epochs; 3 seeds (9 new runs, 22 min on T4) |
| Model selection | Best epoch / `C` on **source** validation; prompts fixed in advance |

## 3. Results

OOD accuracy on the whole held-out domain, in %. FT and LP-FT: mean ± std over 3 seeds; LP and zero-shot: one result.
Raw data: `results.csv`, `summary.csv`, `predictions.csv`, `history.csv`.

| Model | Method | ID (A / C / S) | Art | Cartoon | Sketch |
|---|---|---|---|---|---|
| CLIP | Zero-shot, photo prompt | 90.4 / 89.9 / 96.9 | 94.6 | 96.8 | 82.7 |
| CLIP | Zero-shot, style prompts | 91.1 / 90.2 / 97.4 | 95.0 | **97.0** | 84.4 |
| CLIP | LP | 95.9 / 95.5 / 98.5 | 94.0 | 93.9 | 83.7 |
| CLIP | FT (from H2) | 98.2 / 97.3 / 98.5 | 94.8 ± 0.7 | 95.3 ± 0.4 | **85.6 ± 0.8** |
| CLIP | LP-FT | 98.2 / 97.8 / 98.2 | **95.4 ± 0.4** | 95.8 ± 0.3 | 83.6 ± 5.2 |
| ViT IN21k | LP | 93.4 / 91.9 / 95.9 | 86.4 | 75.1 | 49.5 |
| ViT IN21k | FT (from H2) | 97.7 / 97.0 / 97.2 | 91.8 ± 0.5 | 82.5 ± 1.0 | 78.0 ± 1.3 |

![ID and OOD by adaptation method](h3_methods.png)

| Prediction | Outcome |
|---|---|
| CLIP: FT not better than LP on OOD | **Refuted.** FT − LP = +0.7 / +1.4 / +1.9 p.p. (A / C / S); beyond FT std on Cartoon and Sketch, borderline on Art (+0.7 vs. 0.7). No ID-up / OOD-down trade-off |
| CLIP: LP-FT best OOD | **Not shown.** Paired LP-FT − FT: Art +0.7 ± 1.1, Cartoon +0.5 ± 0.7, Sketch **−2.0 ± 4.8** p.p.; all within noise. On Sketch LP-FT is unstable: 88.7 / 83.6 / 78.4% for seeds 0 / 1 / 2 |
| Zero-shot ≥ 85 / 85 / 75% and above ViT IN21k FT | **Confirmed**: 95.0 / 97.0 / 84.4%, +3.2 / +14.6 / +6.4 p.p. over ViT IN21k FT |
| Style prompts +2–5 p.p. on Sketch, Cartoon | **Direction right, size wrong**: +0.2 (C), +1.6 (S), +0.4 (A) p.p. |
| ViT IN21k: FT ≥ LP on OOD | **Confirmed**, strongly: +5.4 / +7.4 / **+28.5** p.p. (Sketch 49.5 → 78.0%) |

## 4. Error analysis

* **Sketch confusions are the same as in H2:** *giraffe → horse* and *dog → horse*. Going from CLIP LP to FT (seed 0) raises dog recall ~74 → 85% and giraffe ~57 → 67%, but lowers horse 98 → 92%. Training shifts the trade-off between similar animal outlines rather than fixing it.
* **LP-FT instability on Sketch comes from the same classes:** between seeds 0 and 2 dog recall drops 88.7 → 50.5% and giraffe 72.0 → 48.1%, while source ID stays 98.1–98.8%. Source accuracy does not predict transfer to Sketch.
* **Zero-shot gap is negative on Art and Cartoon** (−4 to −7 p.p.): these domains are simply easier for CLIP than the source test mix. Zero-shot never trained on the sources, so this "gap" is not a training effect.

## 5. Sanity checks

* All 39 model × method × target × seed combinations are present; FT metrics match H2 exactly.
* Before every LP-FT run, the transferred LP head reproduced the LP source-val accuracy to three decimals, so the initialisation was correct.
* ID ordering is as expected: zero-shot < LP < FT ≈ LP-FT for both models.

## 6. Conclusion

**The main hypothesis is refuted for this recipe.** With a small backbone lr (1e-5), FT does not distort CLIP's
features enough to hurt OOD: it beats LP on all three domains (clearly on Cartoon and Sketch). LP-FT gives no stable
gain over FT and on Sketch makes results strongly seed-dependent. The most striking result is that **zero-shot
CLIP, with no PACS labels at all, is already as good as any trained variant** (best of all on Cartoon, 97.0%),
so most of CLIP's robustness comes from pretraining, not from adaptation. For the photo-pretrained ViT, training on
the source domains is essential (+28.5 p.p. on Sketch): its frozen features do not transfer.

## 7. Limitations

* FT uses a low lr chosen to protect CLIP; the feature-distortion effect may appear at higher lr. Feature distortion itself was not measured.
* LP is trained without augmentation, FT/LP-FT with it; FT and LP-FT also differ in head lr (1e-3 vs. 1e-5), so the FT/LP-FT difference is not only "LP initialisation".
* LP and zero-shot have one result each, no variance estimate; the "difference > std" rule is a heuristic, not a statistical test.
* One architecture (ViT-B/32), three target domains; possible overlap of CLIP's web data with PACS is unknown.
