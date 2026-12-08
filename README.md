# Domain shift on PACS

Computer Vision, Module 2 home assignment. Group 4, dataset **PACS**, research track **(b): distribution shift**.

The question: how much accuracy does an image classifier lose on an art style it never saw in training, and what
reduces that loss? Five hypotheses (H1–H5) are tested with leave-one-domain-out experiments. The full write-up is in
[report/CV_PACS_report.pdf](report/CV_PACS_report.pdf).

## Dataset and protocol

* **PACS** ([`flwrlabs/pacs`](https://huggingface.co/datasets/flwrlabs/pacs) on Hugging Face): 9,991 images,
  7 classes (dog, elephant, giraffe, guitar, horse, house, person), 4 domains: **P**hoto, **A**rt painting,
  **C**artoon, **S**ketch. The notebooks download it automatically.
* **Leave-one-domain-out (LODO):** train on three domains, test on the fourth (out-of-distribution, OOD).
  An **oracle** model trained on all four domains gives the upper bound.
* **Splits:** 70 / 15 / 15 per (domain, class), `SPLIT_SEED = 0`. They are made once in H1 and reused by every
  later experiment.
* **Model selection** uses only the validation set of the source domains. The target domain is never looked at.
* **Seeds:** 3 per configuration (0, 1, 2). Results are reported as mean ± std.
* **Metrics:** `gap_lodo = ID test acc − OOD acc`, `gap_oracle = oracle acc − LODO acc` on the same target test split.

## Hypotheses and findings

| | Question | Models | Verdict |
|---|---|---|---|
| [H1](h1_domain_gap/h1_results_analysis.md) | How big is the gap, and which domain is hardest? | EfficientNet-B0 | Partly supported. Photo loses ~1 p.p., Art/Cartoon/Sketch lose 35–40 p.p.; the training recipe likely inflates the gap |
| [H2](h2_pretraining/h2_results_analysis.md) | Does pretraining data matter more than architecture? | ViT-B/32 IN-21k vs. CLIP ViT-B/32 | Supported in direction. CLIP has a smaller gap on every domain (−2.5 to −12.6 p.p.) with the same ID accuracy |
| [H3](h3_linear_probe/h3_results_analysis.md) | Does fine-tuning distort pretrained features (LP vs. FT vs. LP-FT)? | same as H2 + zero-shot CLIP | Refuted for this recipe. FT ≥ LP; zero-shot CLIP is already as good as any trained variant |
| [H4](h4_augmentations/h4_results_analysis.md) | Does colour-removing augmentation help on Sketch only? | same as H2 | Supported. +3.2 p.p. on Sketch for ViT, 0 on Art; RandAugment does nothing |
| [H5](h5_adabn/h5_results_analysis.md) | Does AdaBN (target BN statistics) recover the gap? | EfficientNet-B0 | Refuted as stated. Helps Art (+10 p.p.) and Cartoon (+16.5 p.p.), hurts Sketch (−6 p.p.) |

Each `hX_results_analysis.md` follows the same structure: hypothesis stated before the run, setup, results,
error analysis, sanity checks, conclusion, limitations.

## Repository layout

```
assignment.pdf              assignment text
eurosat_student.ipynb       course hands-on notebook (EuroSAT), used as the pipeline template
h1_domain_gap/              H1: EfficientNet-B0, LODO on all 4 domains + oracle
h1_recipe_check/            planned check of the H1 training recipe (prepared, not run)
h2_pretraining/             H2: ViT IN-21k vs. CLIP, same architecture and recipe
h3_linear_probe/            H3: zero-shot / linear probe / fine-tune / LP-FT
  parts/                    per-run result files, merged into the CSVs one level up
h4_augmentations/           H4: standard vs. no_color vs. RandAugment on Sketch and Art
h5_adabn/                   H5 first run (buggy adaptation pass) + the analysis of both runs
h5_adabn_2/                 H5 corrected rerun, the numbers reported in the analysis
error_analysis/             error taxonomy and attention maps for the best model (CLIP)
report/                     final PDF report and the script that builds it
```

A typical experiment folder contains:

| File | Contents |
|---|---|
| `hX_*.ipynb` | the notebook as written (clean) |
| `hX_*_after_run.ipynb` | the same notebook with outputs from the Colab run |
| `config_*.json` | hyper-parameters and versions of the run |
| `results.csv` | one row per run (model × target × seed × variant) |
| `summary.csv` | mean and std over seeds |
| `predictions.csv` | per-image predictions (with logits where saved) |
| `history.csv` | per-epoch training curves |
| `runs/` | TensorBoard logs |
| `*.png` | figures used in the analysis and the report |
| `hX_results_analysis.md` | results and conclusion |

Model checkpoints (`*.pt`, `*.pth`, `checkpoints/`) are not in git; they were kept on Google Drive.

## Reproducing

### Experiments (Google Colab)

All experiments were run on a Colab **T4** GPU; each notebook fits in about 2 hours.

1. Open a notebook (e.g. `h2_pretraining/h2_pretraining.ipynb`) in Colab and select a GPU runtime.
2. Keep `USE_DRIVE = True` (the default). Google Drive is mounted and results go to
   `MyDrive/CV_PACS_hw/`, so finished runs survive a disconnect and the notebook resumes from where it stopped.
3. Run all cells. The notebook installs what it needs (`timm`, `open_clip_torch` for H3), downloads PACS and writes
   the CSVs and figures listed above.
4. Copy the result folder from Drive into the repository.

H1 must run first: it creates `results/splits.csv`, which H2–H5 load and check. H3 and H4 reuse H2 runs, and H5
reuses the H1 recipe.

### Error analysis (local)

```bash
python error_analysis/typical_errors.py <path to flwrlabs/pacs train parquet>
python error_analysis/attention_maps.py <path to flwrlabs/pacs train parquet> error_analysis/attention_sketch.png
```

`typical_errors.py` needs `pandas`, `numpy`, `pillow`, `matplotlib`; `attention_maps.py` also needs `torch` and
`open_clip_torch`. The error categories in `taxonomy.csv` were assigned by hand.

### Report

```bash
pip install reportlab pillow
python report/build_report.py
```

Run from the repository root. The script uses Liberation fonts from `C:/Windows/Fonts/` (change `FONTS` on another
system) and writes `report/PACS_distribution_shift_report.pdf`; the submitted copy is `report/CV_PACS_report.pdf`.
All numbers in the script are copied from the `summary.csv` / `results.csv` files.

## Known limitations

* The H1 recipe (full fine-tuning, lr 1e-4) gives OOD accuracy far below published baselines; the recipe check in
  `h1_recipe_check/` was not run.
* 3 seeds per configuration; "difference larger than std" is used as a heuristic, not a statistical test.
* The first H5 run had an unshuffled adaptation loader; `h5_adabn_2/` is the corrected rerun.

See the limitations section of each analysis file and of the report for details.
