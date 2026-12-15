"""Experiment 3: retrieval diagnostic (top-1/top-5, cross-date, same-orientation). Now evaluate.retrieval_diag.

Verbatim cells 47-50 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 47 [markdown] ========
# # improvement 3 (prep)

# ======== original cell 48 [markdown] ========
# diagnostic function

# ======== original cell 49 [code] ========
from sklearn.metrics import roc_auc_score

def retrieval_diag(S, ids, dates=None, groups=None, n_neg_per_pos=20, seed=SEED):
    """S: (n,n) cosine similarity. For each image: is its nearest OTHER image the same animal?"""
    n = len(ids); ids = np.asarray(ids)
    same = ids[:, None] == ids[None, :]
    base = ~np.eye(n, dtype=bool)
    variants = {'plain': base}
    if dates is not None:    # exclude neighbours photographed on the same day (burst-photo leakage)
        d = np.array([x if isinstance(x, str) and x else f'_u{i}' for i, x in enumerate(dates)])
        variants['cross-date'] = base & (d[:, None] != d[None, :])
    if groups is not None:   # exclude neighbours with a conflicting orientation
        g = np.asarray(groups)
        bad = (g[:, None] >= 0) & (g[None, :] >= 0) & (g[:, None] != g[None, :])
        variants['same-orientation'] = base & ~bad
    sizes = pd.Series(ids).map(pd.Series(ids).value_counts()).values
    rows = []
    for name, C in variants.items():
        valid = (C & same).any(1)                       # queries that have a correct match available
        Sm = np.where(C, S, -np.inf)
        order = np.argsort(-Sm, axis=1)[:, :5]
        hit = np.take_along_axis(C & same, order, axis=1)
        small = valid & (sizes <= 5)                    # animals with few photos
        rows.append(dict(variant=name, queries=int(valid.sum()),
                         top1=hit[valid, :1].any(1).mean(), top5=hit[valid, :5].any(1).mean(),
                         top1_small_ids=hit[small, :1].any(1).mean() if small.any() else np.nan))
    pos = np.argwhere(np.triu(same, 1)); rng = np.random.default_rng(seed)
    neg = rng.integers(0, n, size=(len(pos) * n_neg_per_pos, 2))
    neg = neg[~same[neg[:, 0], neg[:, 1]] & (neg[:, 0] != neg[:, 1])]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    sc = np.r_[S[pos[:, 0], pos[:, 1]], S[neg[:, 0], neg[:, 1]]]
    auc = roc_auc_score(y, sc) if len(pos) else np.nan  # 0.5 = random, 1.0 = perfectly separable
    maj = pd.Series(ids).value_counts().iloc[0] / n     # accuracy of always guessing the biggest identity
    return pd.DataFrame(rows).assign(pair_auc=auc, majority_share=maj)

# ======== original cell 50 [code] ========
DIAG_SPECIES = ['LynxID2025', 'SalamanderID2025']   # add 'SeaTurtleID2022' if wanted (capped below)
DIAG_CAP_PER_ID = {'SeaTurtleID2022': 15}           # images per identity cap; species not listed use all

def train_subset(s):
    m = meta[(meta.dataset == s) & (meta.split == 'train')]
    cap = DIAG_CAP_PER_ID.get(s)
    if cap: m = m.sample(frac=1, random_state=SEED).groupby('identity').head(cap)
    mask = pd.Series(meta.index.isin(m.index), index=meta.index)
    return full.get_subset(mask), (f'train_cap{cap}' if cap else 'train')

res = []
for s in DIAG_SPECIES:
    ds, tag = train_subset(s)
    md = ds.metadata
    ids = md['identity'].values
    dates = md['date'].values if md['date'].notna().any() else None
    groups = orient_groups(s, md['orientation'].values)
    Fs = {m: get_features(m, s, tag, ds) for m in ['megadescriptor', 'miewid']}
    Ss = {m: Fs[m] @ Fs[m].T for m in Fs}
    Ss['fusion'] = (Ss['megadescriptor'] + Ss['miewid']) / 2
    for m, S in Ss.items():
        res.append(retrieval_diag(S, ids, dates, groups).assign(species=s, model=m))
    print(f'{s}: {len(ids)} images, {len(set(ids))} identities')

out = pd.concat(res)[['species', 'model', 'variant', 'queries', 'top1', 'top5', 'top1_small_ids', 'pair_auc', 'majority_share']]
print(out.round(3).to_string(index=False))
