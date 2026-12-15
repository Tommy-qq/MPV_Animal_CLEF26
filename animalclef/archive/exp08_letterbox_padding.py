"""Experiment 8: aspect-preserving letterbox. NEGATIVE: worse in 5 of 6 comparisons.

Verbatim cells 70-72 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 70 [markdown] ========
# # Improvement 7 - ascpect ratio

# ======== original cell 71 [code] ========
import torch, numpy as np, os
from PIL import Image
import torchvision.transforms as T

MEAN = {'megadescriptor': (0.5, 0.5, 0.5), 'miewid': (0.485, 0.456, 0.406)}
STD  = {'megadescriptor': (0.5, 0.5, 0.5), 'miewid': (0.229, 0.224, 0.225)}



class Letterbox:
    def __init__(self, size, mean, std):
        self.size = size
        self.norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    def __call__(self, img):
        img = img.convert('RGB'); w, h = img.size; s = self.size / max(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        x = self.norm(img)                                    # zeros = mean colour after normalising
        out = torch.zeros(3, self.size, self.size)
        _, nh, nw = x.shape; top, left = (self.size - nh) // 2, (self.size - nw) // 2
        out[:, top:top + nh, left:left + nw] = x
        return out

@torch.no_grad()
def extract_pad(model_key, species, tag, ds):
    if len(ds) == 0:
        print(f'  skip {model_key}/{species}/{tag}: empty dataset'); return None
    path = f'{CACHE}/{model_key}_{species}_{tag}_pad.npy'
    if os.path.exists(path): return np.load(path)
    model = get_model(model_key).to(DEVICE).eval()
    tf = Letterbox(MODELS[model_key], MEAN[model_key], STD[model_key])
    old = getattr(ds, 'transform', None)
    ds.transform = None                                   # we need raw PIL images
    try:
        feats = []
        for i in range(0, len(ds), BATCH):
            x = torch.stack([tf(ds[j][0]) for j in range(i, min(i + BATCH, len(ds)))]).to(DEVICE)
            f = model(x); f = f.pooler_output if hasattr(f, 'pooler_output') else f
            feats.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy())
    finally:
        ds.transform = old
    F = np.concatenate(feats); np.save(path, F); return F

# validation sets first (same tags as Experiment 2), then test
for mk in MODELS:
    for s in SPECIES:
        sub_ds, tag = train_subset(s)
        for name, d, t in [('train-subset', sub_ds, tag), ('test', test_ds[s], 'test')]:
            print(mk, s, name, len(d), flush=True)
            extract_pad(mk, s, t, d)
print('all done')

# ======== original cell 72 [code] ========
import optuna, numpy as np
from sklearn.metrics import adjusted_rand_score
optuna.logging.set_verbosity(optuna.logging.WARNING)

def load_pad(model_key, species, tag, ds):
    return np.load(f'{CACHE}/{model_key}_{species}_{tag}_pad.npy')

def run_study(model_key, s, use_pad, n_trials=60):
    sub_ds, tag = train_subset(s)
    labels = sub_ds.metadata['identity'].values
    F = load_pad(model_key, s, tag, sub_ds) if use_pad else get_features(model_key, s, tag, sub_ds)
    D0 = cosine_dist(F)
    g = orient_groups(sub_ds, s) if ORIENT_GROUP.get(s) else None
    def obj(trial):
        p = suggest_params(trial, s)
        D = apply_constraint(D0, g) if (g is not None and p.get('orient')) else D0
        return adjusted_rand_score(labels, cluster2(D, p))
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=n_trials)
    return st.best_value, st.best_params

rows = []
for mk in MODELS:
    for s in VAL_SPECIES:
        old = run_study(mk, s, False)[0]
        new = run_study(mk, s, True)[0]
        rows.append((mk, s, old, new, new - old))
        print(f'{mk:15s} {s:20s} old {old:.3f}  pad {new:.3f}  diff {new-old:+.3f}', flush=True)
