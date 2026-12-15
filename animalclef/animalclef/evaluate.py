"""Validation tools: ARI, pair errors, sweeps, retrieval diagnostic, candidate recall,
expected ARI. CPU only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from . import cluster as K


def ari(y, labels) -> float:
    return float(adjusted_rand_score(y, labels))


def pair_errors(y_true, labels) -> dict:
    """True pairs merged / false merges / false splits, over all image pairs."""
    y_true = np.asarray(y_true)
    iu = np.triu_indices(len(y_true), 1)
    same_t = y_true[iu[0]] == y_true[iu[1]]
    labels = np.asarray(labels)
    same_p = labels[iu[0]] == labels[iu[1]]
    tp, fp, fn = int((same_p & same_t).sum()), int((same_p & ~same_t).sum()), int((~same_p & same_t).sum())
    return dict(TP=tp, false_merges=fp, false_splits=fn,
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


def sweep(Df, y, methods=("average", "complete"), thresholds=None):
    """ARI for every (method, threshold) of one distance matrix; one dendrogram per method."""
    thresholds = np.arange(0.05, 0.95, 0.025) if thresholds is None else thresholds
    rows = []
    for m in methods:
        Z = K.dendrogram(Df, m)
        for t in thresholds:
            lab = K.cut(Z, t)
            rows.append(dict(method=m, thr=round(float(t), 4), ari=ari(y, lab), clusters=len(set(lab))))
    return pd.DataFrame(rows)


def fusion_grid(D, INL, y, alphas=(0, .1, .2, .3, .5, .8, 1.0), caps=(30, 60, 120),
                methods=("average", "complete"), thresholds=None):
    """The grid of Experiments 9-10. Returns a DataFrame sorted by ARI (best first)."""
    out = []
    for cap in caps:
        for a in alphas:
            df = sweep(K.fused_distance(D, INL, a, cap), y, methods, thresholds)
            out.append(df.assign(alpha=a, cap=cap))
    return pd.concat(out).sort_values("ari", ascending=False).reset_index(drop=True)


def signal_quality(pairs, INL_values, y_true, thresholds=(10, 15, 20, 30, 50, 80)):
    """Same/different identity inlier distributions and precision/recall by threshold."""
    y_true = np.asarray(y_true)
    same = np.array([y_true[i] == y_true[j] for i, j in pairs])
    ninl = np.asarray(INL_values)
    rows = []
    for t in thresholds:
        sel = ninl >= t
        rows.append(dict(T=t, precision=float(same[sel].mean()) if sel.any() else np.nan,
                         recall=float((ninl[same] >= t).mean())))
    return dict(same_median=float(np.median(ninl[same])), diff_median=float(np.median(ninl[~same])),
                table=pd.DataFrame(rows))


def candidate_recall(D, y, ks=(15, 30, 60, 120, 250)):
    """Share of all true pairs that appear in the union of top-K neighbour lists."""
    y = np.asarray(y)
    n = len(y)
    iu = np.triu_indices(n, 1)
    total = int((y[iu[0]] == y[iu[1]]).sum())
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    order = np.argsort(Dm, axis=1)
    rows = []
    for k in ks:
        cand = {(min(i, j), max(i, j)) for i in range(n) for j in order[i, :k]}
        hit = sum(1 for i, j in cand if y[i] == y[j])
        rows.append(dict(K=k, pairs=len(cand), recall=hit / total))
    return pd.DataFrame(rows)


def expected_ari(labels, p, iu) -> float:
    """ARI predicted from calibrated pair probabilities p (Experiment 10 follow-up idea)."""
    labels = np.asarray(labels)
    same = labels[iu[0]] == labels[iu[1]]
    a, b = p[same].sum(), (1 - p)[same].sum()
    c, d = p[~same].sum(), (1 - p)[~same].sum()
    return float(2 * (a * d - b * c) / ((a + c) * (c + d) + (a + b) * (b + d)))


def retrieval_diag(S, ids, dates=None, groups=None, n_neg_per_pos=20, seed=42):
    """Top-1/top-5 of the nearest OTHER image, plain / cross-date / same-orientation, and pair AUC."""
    n = len(ids)
    ids = np.asarray(ids)
    same = ids[:, None] == ids[None, :]
    base = ~np.eye(n, dtype=bool)
    variants = {"plain": base}
    if dates is not None:
        d = np.array([x if isinstance(x, str) and x else f"_u{i}" for i, x in enumerate(dates)])
        variants["cross-date"] = base & (d[:, None] != d[None, :])
    if groups is not None:
        g = np.asarray(groups)
        bad = (g[:, None] >= 0) & (g[None, :] >= 0) & (g[:, None] != g[None, :])
        variants["same-orientation"] = base & ~bad
    sizes = pd.Series(ids).map(pd.Series(ids).value_counts()).values
    rows = []
    for name, Cmask in variants.items():
        valid = (Cmask & same).any(1)
        Sm = np.where(Cmask, S, -np.inf)
        order = np.argsort(-Sm, axis=1)[:, :5]
        hit = np.take_along_axis(Cmask & same, order, axis=1)
        small = valid & (sizes <= 5)
        rows.append(dict(variant=name, queries=int(valid.sum()),
                         top1=hit[valid, :1].any(1).mean(), top5=hit[valid, :5].any(1).mean(),
                         top1_small_ids=hit[small, :1].any(1).mean() if small.any() else np.nan))
    pos = np.argwhere(np.triu(same, 1))
    rng = np.random.default_rng(seed)
    neg = rng.integers(0, n, size=(len(pos) * n_neg_per_pos, 2))
    neg = neg[~same[neg[:, 0], neg[:, 1]] & (neg[:, 0] != neg[:, 1])]
    yy = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    sc = np.r_[S[pos[:, 0], pos[:, 1]], S[neg[:, 0], neg[:, 1]]]
    auc = roc_auc_score(yy, sc) if len(pos) else np.nan
    return pd.DataFrame(rows).assign(pair_auc=auc, majority_share=pd.Series(ids).value_counts().iloc[0] / n)


def three_fold_splits(n, seeds=(0, 1, 2), k=3):
    """(gallery idx, query idx) pairs: k random folds x several seeds (Experiment 12)."""
    from sklearn.model_selection import KFold
    return [sp for s in seeds for sp in KFold(k, shuffle=True, random_state=s).split(np.arange(n))]


def gallery_validation(INL, D, y, splits, T, M, alpha=0.3, cap=120, thr=0.2, method="average"):
    """ARI, assigned share and assignment precision for one (T, M) over the given splits."""
    y = np.asarray(y)
    Df = K.fused_distance(D, INL, alpha, cap)
    out = []
    for g, q in splits:
        lab, assign = K.gallery_labels(INL[np.ix_(q, g)], y[g], Df[np.ix_(q, q)], T, M, method, thr)
        uid, best, _, _ = K.gallery_best(INL[np.ix_(q, g)], y[g])
        prec = float((y[q][assign] == uid[best][assign]).mean()) if assign.any() else np.nan
        out.append((ari(y[q], lab), float(assign.mean()), prec))
    return np.array(out)
