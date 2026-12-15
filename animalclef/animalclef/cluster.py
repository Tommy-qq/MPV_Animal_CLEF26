"""Distances, orientation constraint, clustering rules, LightGlue fusion, gallery assignment.

Pure numpy/scipy/sklearn. Every function takes its inputs as arguments (no globals).
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform

from . import config as C


# ------------------------------------------------------------------ distances
def cosine_dist(F: np.ndarray) -> np.ndarray:
    """1 - max(cos, 0), clipped to [0, 1] (same conversion as the starter notebook)."""
    return np.clip(1 - np.maximum(F @ F.T, 0), 0, 1).astype(np.float64)


def fusion_dist(*Ds: np.ndarray) -> np.ndarray:
    """Mean of several distance matrices ('fusion' of MegaDescriptor and MiewID)."""
    return sum(Ds) / len(Ds)


# ------------------------------------------------------------------ orientation
def orient_groups(species: str, orient) -> np.ndarray | None:
    """Group id per image (-1 = unconstrained); None if the species has no constraint.

    `species` MUST be the species name. A dataset object here used to silently return
    None (the constraint was off in the lynx LightGlue runs), so we raise instead.
    """
    if not isinstance(species, str):
        raise TypeError(f"orient_groups(species, orient): species must be a str, got {type(species).__name__}")
    m = C.ORIENT_MAP.get(species)
    if m is None:
        return None
    return np.array([m.get(o, -1) for o in orient])


def apply_constraint(D: np.ndarray, g: np.ndarray | None, penalty: float = C.PENALTY) -> np.ndarray:
    """Push pairs with conflicting orientation out of reach (distance += penalty)."""
    if g is None:
        return D
    bad = (g[:, None] >= 0) & (g[None, :] >= 0) & (g[:, None] != g[None, :])
    D = D.copy()
    D[bad] = penalty
    return D


def constrain(D, species, meta_rows):
    """Convenience: constraint from a metadata frame (rows aligned with D)."""
    return apply_constraint(D, orient_groups(species, meta_rows["orientation"].values))


# ------------------------------------------------------------------ clustering
def relabel_negatives(labels) -> np.ndarray:
    """DBSCAN/HDBSCAN noise (-1) becomes one singleton cluster per image."""
    labels = np.array(labels)
    neg = np.where(labels == -1)[0]
    labels[neg] = np.arange(labels.max() + 1, labels.max() + 1 + len(neg))
    return labels


def cluster2(D: np.ndarray, p: dict) -> np.ndarray:
    """Cluster a precomputed distance matrix. p['method'] in dbscan | hdbscan | average | complete."""
    from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering
    m = p["method"]
    if m == "dbscan":
        return relabel_negatives(DBSCAN(eps=p["eps"], metric="precomputed", min_samples=2).fit(D).labels_)
    if m == "hdbscan":
        lab = HDBSCAN(metric="precomputed", min_cluster_size=2, min_samples=p["min_samples"],
                      cluster_selection_method=p["select"], copy=True).fit(D).labels_
        return relabel_negatives(lab)
    return AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage=m,
                                   distance_threshold=p["thr"]).fit(D).labels_


def suggest_params(trial, species: str) -> dict:
    """Optuna search space of Experiment 2 (method, orientation flag, threshold)."""
    s = species
    p = {"method": trial.suggest_categorical(f"method_{s}", ["average", "complete", "hdbscan"])}
    p["orient"] = (trial.suggest_categorical(f"orient_{s}", [True, False])
                   if s in C.ORIENT_MAP else False)
    if p["method"] == "hdbscan":
        p["min_samples"] = trial.suggest_int(f"ms_{s}", 1, 3)
        p["select"] = trial.suggest_categorical(f"sel_{s}", ["eom", "leaf"])
    else:
        p["thr"] = trial.suggest_float(f"thr_{s}", 0.05, 1.0)
    return p


# ------------------------------------------------------------------ LightGlue fusion
def fused_distance(D: np.ndarray, INL: np.ndarray, alpha: float, cap: float) -> np.ndarray:
    """D' = clip(D - alpha * min(inliers / cap, 1), 0), zero diagonal.

    (Experiments 9-10.) alpha = 0 is the plain global-descriptor baseline.
    """
    Df = np.clip(D - alpha * np.clip(INL / cap, 0, 1), 0, None)
    np.fill_diagonal(Df, 0)
    return Df


def dendrogram(Df: np.ndarray, method: str = "average"):
    """Scipy linkage of a square distance matrix; cut it many times with cut()."""
    return linkage(squareform(Df, checks=False), method=method)


def cut(Z, thr: float) -> np.ndarray:
    return fcluster(Z, thr, criterion="distance")


def cut_k(Z, k: int) -> np.ndarray:
    """Cut a dendrogram to exactly k clusters (scipy maxclust)."""
    return fcluster(Z, k, criterion="maxclust")


def fused_cluster(D, INL, alpha, cap, method, thr) -> np.ndarray:
    return cut(dendrogram(fused_distance(D, INL, alpha, cap), method), thr)


def components_from_inliers(INL: np.ndarray, T: float) -> np.ndarray:
    """Connected components of the graph 'pair has >= T inliers' (no embedding needed)."""
    return connected_components(csr_matrix(INL >= T), directed=False)[1]


# ------------------------------------------------------------------ gallery assignment
def gallery_best(INLqg: np.ndarray, gallery_ids: np.ndarray):
    """Best and runner-up inlier count per known identity.

    INLqg: (queries, gallery images) inlier counts. Returns (uid, best index into uid, s1, s2).
    """
    uid, inv = np.unique(gallery_ids, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
    idmax = np.maximum.reduceat(INLqg[:, order], starts, axis=1)
    best = idmax.argmax(1)
    s1 = idmax[np.arange(len(INLqg)), best]
    s2 = np.partition(idmax, -2, axis=1)[:, -2] if idmax.shape[1] > 1 else np.full(len(INLqg), -1.0)
    return uid, best, s1, s2


def gallery_labels(INLqg, gallery_ids, Dq_fused, T, M, method="average", thr=0.2):
    """Assign queries to a known identity if best inliers >= T and ahead of runner-up by >= M;
    cluster the rest with the fused distance among queries (Experiments 12-13).

    Returns (labels as object array, assigned mask).
    """
    uid, best, s1, s2 = gallery_best(INLqg, gallery_ids)
    assign = (s1 >= T) & ((s1 - s2) >= M)
    labels = np.empty(len(INLqg), dtype=object)
    labels[assign] = [f"k{uid[b]}" for b in best[assign]]
    rest = np.where(~assign)[0]
    if len(rest) < 3:
        labels[rest] = [f"n{i}" for i in rest]
    else:
        Z = dendrogram(Dq_fused[np.ix_(rest, rest)], method)
        labels[rest] = [f"n{c}" for c in cut(Z, thr)]
    return labels, assign


# ------------------------------------------------------------------ summaries
def cluster_stats(labels) -> dict:
    sz = np.bincount(np.unique(np.asarray(labels), return_inverse=True)[1])
    return dict(images=int(sz.sum()), clusters=int(len(sz)), singletons=int((sz == 1).sum()), largest=int(sz.max()))
