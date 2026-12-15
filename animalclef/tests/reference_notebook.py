"""Verbatim copies (only globals turned into arguments) of the ORIGINAL notebook code.
The refactored package must reproduce their outputs exactly."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def val_mask(meta, species, SEED, VAL_MAX_IMGS, VAL_MAX_PER_ID):            # cell 33
    rng = np.random.default_rng(SEED)
    m = meta[(meta.dataset == species) & (meta.split == 'train')].sample(frac=1, random_state=SEED)
    keep = m.groupby('identity').head(VAL_MAX_PER_ID[species])
    counts = keep.identity.value_counts()
    chosen, n = [], 0
    for i in rng.permutation(np.asarray(keep.identity.unique())):
        if n + counts[i] <= VAL_MAX_IMGS[species]:
            chosen.append(i); n += counts[i]
    return pd.Series(meta.index.isin(keep[keep.identity.isin(chosen)].index), index=meta.index)


def train_subset_mask(meta, s, SEED, DIAG_CAP_PER_ID):                       # cell 50
    m = meta[(meta.dataset == s) & (meta.split == 'train')]
    cap = DIAG_CAP_PER_ID.get(s)
    if cap: m = m.sample(frac=1, random_state=SEED).groupby('identity').head(cap)
    return pd.Series(meta.index.isin(m.index), index=meta.index)


def turtle_blocks(meta, TURTLE, TQ, NB):                                     # cell 53
    tm = meta[(meta.dataset == TURTLE) & (meta.split == 'train')].copy()
    tm['d'] = pd.to_datetime(tm['date'])
    per_day = tm.groupby('d').size().sort_index(ascending=False)
    block_of_day, b, cnt = {}, 0, 0
    for d, c in per_day.items():
        block_of_day[d] = b; cnt += c
        if cnt >= TQ:
            b += 1; cnt = 0
            if b == NB: break
    tm = tm[tm['d'].isin(block_of_day)]
    tm['block'] = tm['d'].map(block_of_day)
    return pd.Series(meta.index.isin(tm.index), index=meta.index), tm['block']


def cosine_dist(F):                                                          # cell 35
    return np.clip(1 - np.maximum(F @ F.T, 0), 0, 1).astype(np.float64)


def fused(D, INL, alpha, cap):                                               # cell 82
    Df = np.clip(D - alpha * np.clip(INL / cap, 0, 1), 0, None); np.fill_diagonal(Df, 0); return Df


def run_fold(INL, Fused, ids, q, g, T, M, thr=0.2):                          # cell 94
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
    return labels, assign


def candidate_pairs(D, K=15):                                                # cell 75
    nn = np.argsort(D, axis=1)[:, 1:K + 1]
    return sorted({(min(i, j), max(i, j)) for i in range(len(D)) for j in nn[i]})


def lg_matrix(n, res, key=1):                                                # cell 77
    M = np.zeros((n, n), dtype=np.float32)
    for (i, j), v in res.items():
        M[i, j] = M[j, i] = v[key]
    return M
