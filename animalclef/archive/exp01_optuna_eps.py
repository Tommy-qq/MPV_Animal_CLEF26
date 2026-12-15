"""Experiment 1: cached embeddings + Optuna over eps. Score 0.207. Replaced by the package (features/cache/cluster).

Verbatim cells 30-39 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 30 [markdown] ========
# # improvement 1

# ======== original cell 31 [code] ========
# !pip install optuna

# ======== original cell 32 [markdown] ========
# model setup

# ======== original cell 33 [code] ========
import os, warnings
import numpy as np, pandas as pd, torch, timm, optuna
import torchvision.transforms as T
from transformers import AutoModel
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score
from wildlife_datasets.datasets import AnimalCLEF2026
from wildlife_tools.features import DeepFeatures
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


ROOT   = '/content/animal-clef-2026'          # folder with images/, metadata.csv, sample_submission.csv
CACHE  = '/content/drive/MyDrive/MPV/animalclef_cache'    # embeddings are cached here
os.makedirs(CACHE, exist_ok=True)
DEVICE, BATCH, SEED = 'cuda', 32, 42

# validation subsets built from TRAIN (max images, max images per identity)
VAL_MAX_IMGS   = {'LynxID2025': 1500, 'SalamanderID2025': 1400, 'SeaTurtleID2022': 1500}
VAL_MAX_PER_ID = {'LynxID2025': 15,   'SalamanderID2025': 12,   'SeaTurtleID2022': 10}
LIZARD_MODEL, LIZARD_EPS = 'miewid', 0.24             # no train labels -> cannot be tuned

MODELS = {'megadescriptor': 384, 'miewid': 512}       # name -> input size
_models = {}
def get_model(key):
    if key not in _models:
        if key == 'megadescriptor':
            _models[key] = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", pretrained=True).eval()
        else:
            _models[key] = AutoModel.from_pretrained('conservationxlabs/miewid-msv3', trust_remote_code=True)
    return _models[key]

full = AnimalCLEF2026(
    ROOT,
    transform=None,
    load_label=True,
    factorize_label=True,
    check_files=False
)

meta = full.metadata
SPECIES = list(meta['dataset'].unique())
VAL_SPECIES = [s for s in SPECIES if ((meta.dataset == s) & (meta.split == 'train')).any()]

def val_mask(species):
    rng = np.random.default_rng(SEED)
    m = meta[(meta.dataset == species) & (meta.split == 'train')].sample(frac=1, random_state=SEED)
    keep = m.groupby('identity').head(VAL_MAX_PER_ID[species])
    counts = keep.identity.value_counts()
    chosen, n = [], 0
    for i in rng.permutation(np.asarray(keep.identity.unique())):
        if n + counts[i] <= VAL_MAX_IMGS[species]:
            chosen.append(i); n += counts[i]
    return pd.Series(meta.index.isin(keep[keep.identity.isin(chosen)].index), index=meta.index)

test_ds = {s: full.get_subset((meta.dataset == s) & (meta.split == 'test')) for s in SPECIES}
val_ds  = {s: full.get_subset(val_mask(s)) for s in VAL_SPECIES}
for s in VAL_SPECIES:
    v = val_ds[s].metadata
    print(f'{s}: val {len(v)} imgs, {v.identity.nunique()} ids | test {len(test_ds[s])} imgs')
print('no train labels:', [s for s in SPECIES if s not in VAL_SPECIES])

# ======== original cell 34 [markdown] ========
# Embeddings caching

# ======== original cell 35 [code] ========
def get_features(model_key, species, tag, ds):
    path = f'{CACHE}/{model_key}_{species}_{tag}.npy'
    if os.path.exists(path):
        return np.load(path)
    size = MODELS[model_key]
    ds.set_transform(T.Compose([T.Resize((size, size)), T.ToTensor(),
                                T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]))
    F = DeepFeatures(model=get_model(model_key), device=DEVICE, batch_size=BATCH)(ds).features
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    np.save(path, F)
    return F

VAL_TAG = {s: f'val{VAL_MAX_IMGS[s]}_{VAL_MAX_PER_ID[s]}_s{SEED}' for s in VAL_SPECIES}  # tag changes if the subset changes

def cosine_dist(F):  # same as the starter's conversion
    return np.clip(1 - np.maximum(F @ F.T, 0), 0, 1).astype(np.float64)

def relabel_negatives(labels):
    labels = np.array(labels); neg = np.where(labels == -1)[0]
    labels[neg] = np.arange(labels.max() + 1, labels.max() + 1 + len(neg))
    return labels

def cluster(D, eps):
    return relabel_negatives(DBSCAN(eps=eps, metric='precomputed', min_samples=2).fit(D).labels_)

# ======== original cell 36 [markdown] ========
# optuna studies

# ======== original cell 37 [code] ========
N_TRIALS = 60
results = {}   # model_key -> {species: (best_eps, best_ari)}

for model_key in MODELS:
    D, y = {}, {}
    for s in VAL_SPECIES:
        D[s] = cosine_dist(get_features(model_key, s, VAL_TAG[s], val_ds[s]))
        y[s] = val_ds[s].metadata['identity'].values

    def objective(trial):
        aris = []
        for s in VAL_SPECIES:
            eps = trial.suggest_float(f'eps_{s}', 0.02, 0.8)
            a = adjusted_rand_score(y[s], cluster(D[s], eps))
            trial.set_user_attr(f'ari_{s}', a); aris.append(a)
        return float(np.mean(aris))

    study = optuna.create_study(direction='maximize', study_name=model_key,
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    # eps per species is independent, so take each species' best trial (not only the overall best)
    results[model_key] = {}
    for s in VAL_SPECIES:
        t = max(study.trials, key=lambda t: t.user_attrs[f'ari_{s}'])
        results[model_key][s] = (t.params[f'eps_{s}'], t.user_attrs[f'ari_{s}'])
    print(model_key, 'mean ARI (best trial):', round(study.best_value, 4))

print(pd.DataFrame({m: {s: f'{e:.3f} / {a:.3f}' for s, (e, a) in r.items()} for m, r in results.items()}).rename_axis('eps / ARI'))

# ======== original cell 38 [markdown] ========
# eval

# ======== original cell 39 [code] ========
sample = pd.read_csv(f'{ROOT}/sample_submission.csv')
parts = []
for s in SPECIES:
    if s in VAL_SPECIES:
        model_key = max(results, key=lambda m: results[m][s][1]); eps = results[model_key][s][0]
    else:
        model_key, eps = LIZARD_MODEL, LIZARD_EPS
    print(f'{s}: {model_key}, eps={eps:.3f}')
    D = cosine_dist(get_features(model_key, s, 'test', test_ds[s]))
    labels = cluster(D, eps)
    parts.append(pd.DataFrame({'image_id': test_ds[s].metadata['image_id'].values,
                               'cluster': [f'cluster_{s}_{c}' for c in labels]}))

sub = pd.concat(parts).set_index('image_id').loc[sample['image_id']].reset_index()
assert len(sub) == len(sample)
assert (sub.cluster.str.rsplit('_', n=1).str[0] == sample.cluster.str.rsplit('_', n=1).str[0]).all()
sub.to_csv('/content/submission.csv', index=False)
print(sub.groupby(sub.cluster.str.rsplit('_', n=1).str[0]).cluster.nunique())
