"""Gradient-weighted attention rollout (Chefer et al., 2021) for zero-shot CLIP ViT-B/32 (H3 prompts) on Sketch.

usage: python error_analysis/attention_maps.py <path to flwrlabs/pacs train parquet> error_analysis/attention_sketch.png
Picks 4 correct and 4 wrong zero-shot predictions from h3_linear_probe/predictions.csv and checks the local
prediction matches the stored one. Fine-tuned checkpoints are not in the repository, so the maps are for zero-shot CLIP.
"""
import sys, io, numpy as np, pandas as pd, torch, open_clip
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S, OUT = sys.argv[1], sys.argv[2]
C=['dog','elephant','giraffe','guitar','horse','house','person']
T=["a photo of a {}.","a painting of a {}.","a cartoon of a {}.","a sketch of a {}.","a drawing of a {}.","an image of a {}."]
raw=pd.read_parquet(S)
m,_,_=open_clip.create_model_and_transforms('ViT-B-32',pretrained='openai'); m.eval()
tok=open_clip.get_tokenizer('ViT-B-32')
with torch.no_grad():
    E=[]
    for c in C:
        e=m.encode_text(tok([t.format(c) for t in T])).float(); e=e/e.norm(dim=-1,keepdim=True); e=e.mean(0); E.append(e/e.norm())
    E=torch.stack(E)
store=[]
class Cap(torch.nn.Module):
    def forward(self,w):
        w.retain_grad(); store.append(w); return w
for blk in m.visual.transformer.resblocks:
    blk.attn.use_sdpa=False; blk.attn.attn_drop=Cap()
mean=torch.tensor(open_clip.OPENAI_DATASET_MEAN).view(1,3,1,1); std=torch.tensor(open_clip.OPENAI_DATASET_STD).view(1,3,1,1)
def load(rid):
    im=Image.open(io.BytesIO(raw.image[rid]['bytes'])).convert('RGB').resize((224,224),Image.BILINEAR)
    return im, (torch.from_numpy(np.asarray(im).copy()).permute(2,0,1)[None].float()/255-mean)/std
def explain(x,cls=None):
    store.clear()
    f=m.encode_image(x).float(); f=f/f.norm(dim=-1,keepdim=True); lg=100*f@E.T
    p=lg.softmax(-1)[0]; c=int(lg.argmax()) if cls is None else cls
    m.zero_grad(); lg[0,c].backward()
    n=store[0].shape[-1]; R=torch.eye(n)
    for w in store:
        cam=(w.grad*w)[0].clamp(min=0).mean(0)
        R=R+cam@R
    h=R[0,1:].reshape(7,7).detach().numpy(); return int(lg.argmax()), p.detach().numpy(), h/h.max()
z=pd.read_csv('h3_linear_probe/predictions.csv')
z=z[(z.variant=='zero_shot_styles')&(z.run=='LODO-S')&(z.eval_set=='ood_all')]
rng=np.random.default_rng(1)
pick=[]
for lab in [2,4,1,0]:
    pick.append(z[(z.label==lab)&(z.pred==lab)].sample(1,random_state=3).iloc[0])
for lab,pr in [(2,4),(0,4),(1,0),(2,6)]:
    pick.append(z[(z.label==lab)&(z.pred==pr)].sample(1,random_state=3).iloc[0])
fig,ax=plt.subplots(2,8,figsize=(16,4.6))
for j,r in enumerate(pick):
    im,x=load(int(r.row_id)); pred,p,h=explain(x)
    assert pred==int(r.pred),(pred,r.pred)
    ax[0,j].imshow(im); ax[0,j].set_title(f"true {C[r.label]}\npred {C[pred]} ({p[pred]:.2f})",fontsize=9,color='green' if pred==r.label else 'red')
    ax[1,j].imshow(im); ax[1,j].imshow(np.array(Image.fromarray((h*255).astype(np.uint8)).resize((224,224),Image.BILINEAR)),cmap='jet',alpha=0.5)
    for a in ax[:,j]: a.axis('off')
plt.suptitle('Zero-shot CLIP ViT-B/32 on Sketch: relevance maps for the predicted class (left 4 correct, right 4 wrong)',fontsize=11)
plt.tight_layout(); plt.savefig(OUT,dpi=130)
print('ok')
