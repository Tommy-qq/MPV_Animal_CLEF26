"""Experiments 9-10: LightGlue fusion for lynx (0.352) and salamander (0.371). Now notebooks/exp09_*.ipynb + matching.py/cluster.py. NOTE: lines calling orient_groups(sub_ds, s) had swapped arguments (constraint silently off).

Verbatim cells 73-87 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 73 [markdown] ========
# # Improvement 8 - LightGlue on Lynx

# ======== original cell 74 [code] ========
# !pip -q install git+https://github.com/cvg/LightGlue.git opencv-python-headless

# ======== original cell 75 [code] ========
import torch, numpy as np, cv2, pickle, os, torchvision.transforms as T
from lightglue import LightGlue, ALIKED
from lightglue.utils import rbd

extractor = ALIKED(max_num_keypoints=1024).eval().to(DEVICE)
matcher   = LightGlue(features='aliked').eval().to(DEVICE)
to_t = T.ToTensor()

@torch.no_grad()
def extract_kp(ds, max_side=1024):
    old = getattr(ds, 'transform', None); ds.transform = None
    out = []
    try:
        for j in range(len(ds)):
            img = ds[j][0].convert('RGB'); w, h = img.size; s = max_side / max(w, h)
            if s < 1: img = img.resize((round(w * s), round(h * s)))
            out.append(extractor.extract(to_t(img).to(DEVICE)))
    finally:
        ds.transform = old
    return out

@torch.no_grad()
def score_pairs(kps, pairs):
    res = {}
    for i, j in pairs:
        m = matcher({'image0': kps[i], 'image1': kps[j]})
        f0, f1, m = [rbd(x) for x in (kps[i], kps[j], m)]
        idx = m['matches']; n = len(idx); ninl = 0
        if n >= 8:
            p0 = f0['keypoints'][idx[:, 0]].cpu().numpy(); p1 = f1['keypoints'][idx[:, 1]].cpu().numpy()
            for method, kw in [(cv2.USAC_MAGSAC, dict(ransacReprojThreshold=3.0, confidence=0.999, maxIters=10000)),
                               (cv2.FM_RANSAC,   dict(ransacReprojThreshold=3.0, confidence=0.999))]:
                try:
                    _, mask = cv2.findFundamentalMat(p0, p1, method, **kw)
                    if mask is not None:
                        ninl = int(mask.sum()); break
                except cv2.error:
                    continue
        res[(i, j)] = (n, ninl)
    return res

def candidate_pairs(D, K=15):
    nn = np.argsort(D, axis=1)[:, 1:K + 1]
    return sorted({(min(i, j), max(i, j)) for i in range(len(D)) for j in nn[i]})

# ======== original cell 76 [code] ========

# ---- lynx validation subset ----
s = 'LynxID2025'
sub_ds, tag = train_subset(s)
D = get_D('miewid', s, tag, sub_ds)
D = apply_constraint(D, orient_groups(sub_ds, s)) if ORIENT_GROUP.get(s) else D
pairs = candidate_pairs(D, K=15)
print(len(sub_ds), 'images,', len(pairs), 'candidate pairs')

kps = extract_kp(sub_ds)
res = score_pairs(kps, pairs)
pickle.dump(res, open(f'{CACHE}/lg_{s}_{tag}.pkl', 'wb'))

ids = sub_ds.metadata['identity'].values
same = np.array([ids[i] == ids[j] for i, j in pairs])
ninl = np.array([res[p][1] for p in pairs])
for name, m in [('same identity', same), ('different identity', ~same)]:
    print(f'{name:20s} n={m.sum():6d}  inliers median {np.median(ninl[m]):.0f}  '
          f'p75 {np.percentile(ninl[m], 75):.0f}  p90 {np.percentile(ninl[m], 90):.0f}')
for t in [10, 15, 20, 30, 50]:
    print(f'inliers >= {t:2d}: precision {same[ninl >= t].mean():.3f}  recall of candidate same-pairs {(ninl[same] >= t).mean():.3f}')

# ======== original cell 77 [code] ========
import optuna
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
optuna.logging.set_verbosity(optuna.logging.WARNING)

def lg_matrix(n, res, key=1):                       # key 1 = inliers, 0 = raw matches
    M = np.zeros((n, n), dtype=np.float32)
    for (i, j), v in res.items():
        M[i, j] = M[j, i] = v[key]
    return M

INL = lg_matrix(len(sub_ds), res)

def fused(alpha, cap):
    Df = D - alpha * np.clip(INL / cap, 0, 1)
    Df = np.clip(Df, 0, None); np.fill_diagonal(Df, 0)
    return Df

def obj(trial, fixed_alpha=None):
    alpha = fixed_alpha if fixed_alpha is not None else trial.suggest_float('alpha', 0.0, 1.0)
    cap   = trial.suggest_float('cap', 20, 150)
    link  = trial.suggest_categorical('linkage', ['average', 'complete'])
    thr   = trial.suggest_float('thr', 0.1, 0.9)
    lab = AgglomerativeClustering(n_clusters=None, metric='precomputed', linkage=link,
                                  distance_threshold=thr).fit_predict(fused(alpha, cap))
    return adjusted_rand_score(ids, lab)


for name, fa in [('baseline (alpha=0, MiewID only)', 0.0), ('fused (alpha tuned)', None)]:
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(lambda t: obj(t, fa), n_trials=80)
    print(f'{name:34s} ARI {st.best_value:.3f}  {st.best_params}')

# ======== original cell 78 [code] ========
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

# 1) LightGlue alone: connected components over strong edges
for T_ in [30, 50, 80, 120, 160]:
    ncomp, lab = connected_components(csr_matrix(INL >= T_), directed=False)
    sz = np.bincount(lab)
    print(f'components @ >= {T_:3d} inliers: ARI {adjusted_rand_score(ids, lab):.3f}  '
          f'clusters {ncomp}  singletons {(sz==1).sum()}  largest {sz.max()}')

# 2) fused distance grid; alpha=0 is the MiewID baseline
best = []
for method in ['average', 'complete']:
    for cap in [30, 60, 120]:
        for alpha in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]:
            Z = linkage(squareform(fused(alpha, cap), checks=False), method=method)
            for thr in np.arange(0.15, 0.95, 0.025):
                a = adjusted_rand_score(ids, fcluster(Z, thr, criterion='distance'))
                best.append((a, method, cap, alpha, round(float(thr), 3)))
best.sort(reverse=True)
print('top 8 overall:'); [print('  ', f'{b[0]:.3f}', b[1:]) for b in best[:8]]
base = [b for b in best if b[3] == 0.0][0]
print('best with alpha=0 (baseline):', f'{base[0]:.3f}', base[1:])

# ======== original cell 79 [code] ========
s = 'LynxID2025'
ds_t = test_ds[s]
Dt = get_D('miewid', s, 'test', ds_t)
Dt = apply_constraint(Dt, orient_groups(ds_t, s)) if ORIENT_GROUP.get(s) else Dt

pairs_t = candidate_pairs(Dt, K=15)
print(len(ds_t), 'test images,', len(pairs_t), 'pairs')
kps_t = extract_kp(ds_t)
res_t = score_pairs(kps_t, pairs_t)
pickle.dump(res_t, open(f'{CACHE}/lg_{s}_test.pkl', 'wb'))
INLt = lg_matrix(len(ds_t), res_t)

def fused_t(alpha, cap):
    Df = np.clip(Dt - alpha * np.clip(INLt / cap, 0, 1), 0, None); np.fill_diagonal(Df, 0); return Df

Z = linkage(squareform(fused_t(0.8, 120), checks=False), method='average')
old = pd.read_csv('/content/submission5.csv')
mask = old['cluster'].str.startswith(f'cluster_{s}').values
assert (old.loc[mask, 'image_id'].values == ds_t.metadata['image_id'].values).all()
print('current lynx submission:', old.loc[mask, 'cluster'].nunique(), 'clusters')
for thr in [0.50, 0.55, 0.60]:
    sz = np.bincount(fcluster(Z, thr, criterion='distance'))[1:]
    print(f'thr {thr:.2f}: clusters {len(sz)}, singletons {(sz==1).sum()}, largest {sz.max()}')

# ======== original cell 80 [code] ========
for tr in [0.525 , 0.55]:
  lab = fcluster(Z,tr, criterion='distance')
  sub = old.copy()
  sub.loc[mask, 'cluster'] = [f'cluster_{s}_{c}' for c in lab]
  sample = pd.read_csv(f'{ROOT}/sample_submission.csv')
  assert (sub['image_id'].values == sample['image_id'].values).all()
  sub.to_csv('/content/submission6_' + str(tr) +'.csv', index=False)
  print('other species unchanged:', (sub.loc[~mask, 'cluster'] == old.loc[~mask, 'cluster']).all())

# ======== original cell 81 [markdown] ========
# # improvement 9 - apply lightglue to salamanders too

# ======== original cell 82 [code] ========
s = 'SalamanderID2025'
USE_ORIENT = False
sub_ds, tag = train_subset(s)
ids = sub_ds.metadata['identity'].values

D = get_D('miewid', s, tag, sub_ds)
if USE_ORIENT and ORIENT_GROUP.get(s):
    D = apply_constraint(D, orient_groups(sub_ds, s))

pairs = candidate_pairs(D, K=15)
print(len(sub_ds), 'images,', len(pairs), 'candidate pairs')

kps = extract_kp(sub_ds)
res = score_pairs(kps, pairs)
pickle.dump(res, open(f'{CACHE}/lg_{s}_{tag}.pkl', 'wb'))

# 1) signal quality
same = np.array([ids[i] == ids[j] for i, j in pairs])
ninl = np.array([res[p][1] for p in pairs])
for name, m in [('same identity', same), ('different identity', ~same)]:
    print(f'{name:20s} n={m.sum():6d}  inliers median {np.median(ninl[m]):.0f}  '
          f'p75 {np.percentile(ninl[m], 75):.0f}  p90 {np.percentile(ninl[m], 90):.0f}')
for t in [10, 15, 20, 30, 50, 80]:
    sel = ninl >= t
    prec = same[sel].mean() if sel.any() else float('nan')
    print(f'inliers >= {t:2d}: precision {prec:.3f}  recall of candidate same-pairs {(ninl[same] >= t).mean():.3f}')

# 2) fused grid (alpha = 0 is the MiewID-only baseline)
INL = lg_matrix(len(sub_ds), res)
def fused(alpha, cap):
    Df = np.clip(D - alpha * np.clip(INL / cap, 0, 1), 0, None); np.fill_diagonal(Df, 0); return Df

rows = []
for method in ['average', 'complete']:
    for cap in [30, 60, 120]:
        for alpha in [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]:
            Z = linkage(squareform(fused(alpha, cap), checks=False), method=method)
            for thr in np.arange(0.10, 0.95, 0.025):
                lab = fcluster(Z, thr, criterion='distance')
                rows.append((adjusted_rand_score(ids, lab), method, cap, alpha, round(float(thr), 3), len(set(lab))))
rows.sort(reverse=True)
print('truth:', len(set(ids)), 'identities')
print('top 8 overall (ARI, linkage, cap, alpha, thr, clusters):')
for r in rows[:8]: print('  ', f'{r[0]:.3f}', r[1:])
b = [r for r in rows if r[3] == 0.0][0]
print('best with alpha=0 (MiewID only):', f'{b[0]:.3f}', b[1:])

# ======== original cell 83 [code] ========
s = 'SalamanderID2025'
ds_t = test_ds[s]
Dt = get_D('miewid', s, 'test', ds_t)                       # no orientation constraint, as in validation

pairs_t = candidate_pairs(Dt, K=15)
print(len(ds_t), 'test images,', len(pairs_t), 'pairs')
kps_t = extract_kp(ds_t)
res_t = score_pairs(kps_t, pairs_t)
pickle.dump(res_t, open(f'{CACHE}/lg_{s}_test.pkl', 'wb'))
INLt = lg_matrix(len(ds_t), res_t)

def fused_t(alpha, cap):
    Df = np.clip(Dt - alpha * np.clip(INLt / cap, 0, 1), 0, None); np.fill_diagonal(Df, 0); return Df

# ======== original cell 84 [code] ========
Z = linkage(squareform(fused_t(0.3, 120), checks=False), method='average')

# ======== original cell 85 [code] ========
old = pd.read_csv('/content/submission6_0.55.csv')
mask = old['cluster'].str.startswith(f'cluster_{s}').values
assert (old.loc[mask, 'image_id'].values == ds_t.metadata['image_id'].values).all()
cur = old.loc[mask, 'cluster'].value_counts()
print('current salamander submission: clusters', len(cur), ' singletons', (cur == 1).sum(), ' largest', cur.max())
for thr in [0.15, 0.175, 0.20, 0.225, 0.25, 0.30 , 0.35 , 0.40, 0.45 , 0.50, 0.55 , 0.60]:
    sz = np.bincount(fcluster(Z, thr, criterion='distance'))[1:]
    print(f'thr {thr:.3f}: clusters {len(sz)}, singletons {(sz==1).sum()}, largest {sz.max()}')

# ======== original cell 86 [code] ========
from sklearn.linear_model import LogisticRegression

n = len(ids); iu = np.triu_indices(n, 1)
y = (ids[iu[0]] == ids[iu[1]]).astype(int)

def pair_feats(D_, INL_, cap=120):
    inl = np.clip(INL_[iu] / cap, 0, 1)
    return np.c_[D_[iu], inl, (INL_[iu] > 0).astype(float)]

X = pair_feats(D, INL)
clf = LogisticRegression(max_iter=500).fit(X, y)
p = clf.predict_proba(X)[:, 1]
print('same-pair base rate:', y.mean().round(5), ' sum p:', p.sum().round(0), ' actual same pairs:', y.sum())

def expected_ari(lab, p):
    same = lab[iu[0]] == lab[iu[1]]
    a = p[same].sum(); b = (1 - p)[same].sum(); c = p[~same].sum(); d = (1 - p)[~same].sum()
    return 2 * (a * d - b * c) / ((a + c) * (c + d) + (a + b) * (b + d))

Zv = linkage(squareform(fused(0.3, 120), checks=False), method='average')
print('thr    true ARI   predicted ARI   clusters')
for thr in np.arange(0.10, 0.60, 0.05):
    lab = fcluster(Zv, thr, criterion='distance')
    print(f'{thr:.2f}   {adjusted_rand_score(ids, lab):.3f}      {expected_ari(lab, p):.3f}        {len(set(lab))}')

# ======== original cell 87 [code] ========
THR = 0.225
lab = fcluster(Z, THR, criterion='distance')
sub = old.copy()
sub.loc[mask, 'cluster'] = [f'cluster_{s}_{c}' for c in lab]
sample = pd.read_csv(f'{ROOT}/sample_submission.csv')
assert (sub['image_id'].values == sample['image_id'].values).all()
assert (sub.loc[~mask, 'cluster'] == old.loc[~mask, 'cluster']).all()
sub.to_csv('/content/submission8.csv', index=False)
print('written, salamander clusters:', len(set(lab)))
