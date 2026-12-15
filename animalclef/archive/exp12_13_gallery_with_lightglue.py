"""Experiments 12-13: gallery assignment with LightGlue (validation and test side). Now notebooks/exp12_*.ipynb.

Verbatim cells 94-98 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 94 [code] ========
from sklearn.model_selection import KFold

Fused = fused(0.3, 120)                                   # fused distance among all val images

def run_fold(q, g, T, M, thr=0.2):
    uid, inv = np.unique(ids[g], return_inverse=True)
    order = np.argsort(inv, kind='stable'); starts = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
    idmax = np.maximum.reduceat(INL[np.ix_(q, g)][:, order], starts, axis=1)
    best = idmax.argmax(1); s1 = idmax[np.arange(len(q)), best]
    s2 = np.partition(idmax, -2, axis=1)[:, -2]
    assign = (s1 >= T) & ((s1 - s2) >= M)
    labels = np.empty(len(q), dtype=object)
    labels[assign] = [f'k{uid[b]}' for b in best[assign]]
    rest = np.where(~assign)[0]
    if len(rest) < 3:
        labels[rest] = [f'n{i}' for i in rest]
    else:
        Z = linkage(squareform(Fused[np.ix_(q[rest], q[rest])], checks=False), method='average')
        labels[rest] = [f'n{c}' for c in fcluster(Z, thr, criterion='distance')]
    ari = adjusted_rand_score(ids[q], labels)
    prec = (ids[q][assign] == uid[best][assign]).mean() if assign.any() else np.nan
    return ari, assign.mean(), prec

splits = [sp for seed in (0, 1, 2) for sp in KFold(3, shuffle=True, random_state=seed).split(np.arange(n))]
base = np.array([run_fold(q, g, 1e9, 0)[0] for g, q in splits])      # no gallery: T unreachable
print(f'baseline (no gallery): ARI {base.mean():.3f}  range {base.min():.3f}-{base.max():.3f}')
print('  T    M | ARI mean | delta mean  min    max  | assigned  precision')
for T in [40, 60, 80, 120]:
    for M in [0, 20, 40]:
        r = np.array([run_fold(q, g, T, M) for g, q in splits])
        d = r[:, 0] - base
        print(f'{T:4d} {M:4d} | {r[:,0].mean():.3f}    | {d.mean():+.3f}  {d.min():+.3f} {d.max():+.3f} | '
              f'{r[:,1].mean():.2f}      {np.nanmean(r[:,2]):.2f}')

# ======== original cell 95 [code] ========
n_train = ((meta.dataset == s) & (meta.split == 'train')).sum()
assert len(sub_ds) == n_train, f'sub_ds has {len(sub_ds)} images but train has {n_train}; tell me'

s = 'SalamanderID2025'
ds_t = test_ds[s]; nt = len(ds_t)
Ft = get_features('miewid', s, 'test', ds_t); Fg = get_features('miewid', s, tag, sub_ds)
Dtg = np.clip(1 - np.maximum(Ft @ Fg.T, 0), 0, 1)

K = 15
nn = np.argsort(Dtg, axis=1)[:, :K]
pairs_g = [(q, nt + g) for q in range(nt) for g in nn[q]]          # gallery nodes are offset by nt


kps_t = extract_kp(ds_t)

allk = kps_t + kps                                                  # test keypoints, then train keypoints
print(len(pairs_g), 'test-gallery pairs')
res_g = score_pairs(allk, pairs_g)
pickle.dump(res_g, open(f'{CACHE}/lg_{s}_testgallery.pkl', 'wb'))

INLg = np.zeros((nt, len(sub_ds)), dtype=np.float32)
for (q, gj), v in res_g.items(): INLg[q, gj - nt] = v[1]

gid = sub_ds.metadata['identity'].values
uid, inv = np.unique(gid, return_inverse=True)
order = np.argsort(inv, kind='stable'); starts = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
idmax = np.maximum.reduceat(INLg[:, order], starts, axis=1)
best = idmax.argmax(1); s1 = idmax[np.arange(nt), best]; s2 = np.partition(idmax, -2, axis=1)[:, -2]


# ======== original cell 96 [code] ========
res_t = pickle.load(open(f'{CACHE}/lg_{s}_test.pkl', 'rb'))

INLt = lg_matrix(len(ds_t), res_t)

Dt = get_D('miewid', s, 'test', ds_t)

def fused_t(alpha, cap):
    Df = np.clip(Dt - alpha * np.clip(INLt / cap, 0, 1), 0, None); np.fill_diagonal(Df, 0); return Df

Ft_fused = fused_t(0.3, 120)
sample = pd.read_csv(f'{ROOT}/sample_submission.csv')
old = pd.read_csv('/content/submission8.csv')
mask = old['cluster'].str.startswith(f'cluster_{s}').values
assert (old.loc[mask, 'image_id'].values == ds_t.metadata['image_id'].values).all()

for T, M, name in [(40, 20, 'submission9'), (60, 40, 'submission10')]:
    assign = (s1 >= T) & ((s1 - s2) >= M)
    labels = np.empty(nt, dtype=object)
    labels[assign] = [f'k{uid[b]}' for b in best[assign]]
    rest = np.where(~assign)[0]
    Z = linkage(squareform(Ft_fused[np.ix_(rest, rest)], checks=False), method='average')
    labels[rest] = [f'n{c}' for c in fcluster(Z, 0.225, criterion='distance')]
    sub = old.copy()
    sub.loc[mask, 'cluster'] = [f'cluster_{s}_{l}' for l in labels]
    assert (sub['image_id'].values == sample['image_id'].values).all()
    assert (sub.loc[~mask, 'cluster'] == old.loc[~mask, 'cluster']).all()
    sub.to_csv(f'/content/{name}.csv', index=False)
    cnt = pd.Series(labels).value_counts()
    print(f'{name}: T={T} M={M}  assigned {assign.mean():.2f} ({assign.sum()} imgs)  clusters {len(cnt)}  '
          f'singletons {(cnt==1).sum()}  largest {cnt.max()}')

# ======== original cell 97 [code] ========
def s1_stats(S, gal_ids):
    uid, inv = np.unique(gal_ids, return_inverse=True)
    order = np.argsort(inv, kind='stable'); starts = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
    idmax = np.maximum.reduceat(S[:, order], starts, axis=1)
    return idmax.max(1)

s1_val = np.concatenate([s1_stats(INL[np.ix_(q, g)], ids[g]) for g, q in splits])
s1_test = s1_stats(INLg, gid)
print('fraction of images whose best gallery identity has >= T inliers')
for T in [20, 40, 60, 80, 120]:
    print(f'T={T:3d}:  validation queries {np.mean(s1_val >= T):.3f}   test images {np.mean(s1_test >= T):.3f}')

# ======== original cell 98 [markdown] ========
# Result: inconclusive
