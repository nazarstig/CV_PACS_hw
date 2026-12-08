"""Error sample + taxonomy figure for the best model (CLIP ViT-B/32 FT, H2, seed 0, LODO, whole target domain).

usage: python error_analysis/typical_errors.py <path to flwrlabs/pacs train parquet>
Samples 20 Art + 20 Cartoon + 30 Sketch errors (random_state=0), writes error_analysis/taxonomy.csv
(categories were assigned by hand by looking at the images) and error_analysis/typical_errors.png.
"""
import io, sys
import numpy as np, pandas as pd
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

C = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]
LOOK, ANTH, PART, MULTI, ABSTR, POOR, LABEL, UNEXP = ("look-alike animal", "anthropomorphic caricature",
    "partial object / crop", "several objects / context", "heavy abstraction", "poor or illegible drawing",
    "questionable label", "unexplained")
CAT = {**{k: LOOK for k in [2, 3, 4, 7, 8, 12, 13, 15, 16, 23, 25, 26, 28, 30, 31, 32, 33, 34, 35, 37, 39,
                             44, 45, 46, 47, 50, 54, 55, 56, 58, 59, 60, 62, 63, 64, 66, 67, 68]},
       **{k: ANTH for k in [21, 22, 24, 29, 36, 38, 40]},
       **{k: PART for k in [41, 42, 48, 49, 51, 69]},
       **{k: MULTI for k in [5, 9, 10, 18, 20]},
       **{k: ABSTR for k in [1, 6, 14, 17, 27]},
       **{k: POOR for k in [43, 52, 53, 57, 61, 65, 70]},
       11: LABEL, 19: UNEXP}
SHOW = [8, 25, 44, 24, 18, 6, 49, 70, 11, 19]

raw = pd.read_parquet(sys.argv[1])
p = pd.read_csv("h2_pretraining/predictions.csv")
p = p[(p.model == "clip") & (p.seed == 0) & (p.eval_set == "ood_all")]
assert (raw.label.values[p.row_id.values] == p.label.values).all()
lg = p[[f"logit_{i}" for i in range(7)]].values
e = np.exp(lg - lg.max(1, keepdims=True)); p = p.assign(conf=(e / e.sum(1, keepdims=True)).max(1))
err = p[p.label != p.pred]
s = pd.concat([err[err.domain == d].sample(n, random_state=0)
               for d, n in [("art_painting", 20), ("cartoon", 20), ("sketch", 30)]]).reset_index(drop=True)
s.insert(0, "k", range(1, len(s) + 1))
s["true"], s["predicted"] = s.label.map(dict(enumerate(C))), s.pred.map(dict(enumerate(C)))
s["category"] = s.k.map(CAT)
assert s.category.notna().all()
s[["k", "domain", "row_id", "true", "predicted", "conf", "category"]].round(3).to_csv("error_analysis/taxonomy.csv", index=False)
print(pd.crosstab(s.category, s.domain, margins=True))

fig, ax = plt.subplots(2, 5, figsize=(13, 6.2))
for a, k in zip(ax.flat, SHOW):
    r = s[s.k == k].iloc[0]
    a.imshow(Image.open(io.BytesIO(raw.image[r.row_id]["bytes"])).convert("RGB").resize((224, 224)))
    a.set_title(f"{r.domain.split('_')[0]}: {r.true} \u2192 {r.predicted} ({r.conf:.2f})\n[{r.category}]", fontsize=9)
    a.axis("off")
plt.tight_layout(); plt.savefig("error_analysis/typical_errors.png", dpi=130)
