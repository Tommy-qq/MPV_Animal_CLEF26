"""Config-driven labelling: configs/best_config.json -> cluster labels -> submission.

One species entry looks like

    {"model": "miewid",                         # megadescriptor | miewid | fusion
     "orient": false,                           # apply the orientation constraint
     "lightglue": {"alpha": 0.8, "cap": 120},   # optional: fuse LightGlue inliers into the distance
     "cluster": {"method": "average", "thr": 0.55},
     "gallery": {"T": 60, "M": 40}}             # optional (salamander)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import cluster as K
from . import data, matching, submission


def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def test_distance(ctx, species: str, spec: dict):
    """Distance matrix among the test images of a species as the config describes it."""
    if spec["model"] == "lightglue":                       # inlier-only distance, no global embedding (lizard)
        n = len(ctx.rows(species, "test"))
        lg = spec.get("lightglue") or {}
        cap, cache_tag = lg.get("cap", 120), lg.get("cache_tag", "test")
        INL = (ctx.inl(species, "test") if cache_tag == "test"
               else matching.lg_matrix(n, ctx.cache.load_lg(species, cache_tag)))
        return K.fused_distance(np.ones((n, n)), INL, 1.0, cap)
    D = ctx.dist(spec["model"], species, "test")
    if spec.get("orient"):
        D = K.constrain(D, species, ctx.rows(species, "test"))
    lg = spec.get("lightglue")
    if lg:
        D = K.fused_distance(D, ctx.inl(species, "test"), lg["alpha"], lg["cap"])
    return D


def label_species(ctx, species: str, spec: dict) -> np.ndarray:
    D = test_distance(ctx, species, spec)
    cl = dict(spec["cluster"])
    gal = spec.get("gallery")
    if gal:
        train_tag = data.default_train_tag(species)
        labels, _ = K.gallery_labels(ctx.inl_gallery(species, train_tag), ctx.ids(species, train_tag),
                                     D, gal["T"], gal["M"], cl["method"], cl["thr"])
        return labels
    if "k" in cl:                                          # cut to a target number of clusters (lizard)
        return K.cut_k(K.dendrogram(D, cl["method"]), cl["k"])
    if spec.get("lightglue"):
        return K.cut(K.dendrogram(D, cl["method"]), cl["thr"])
    return K.cluster2(D, cl)


def build_submission(ctx, config: dict, species_list=None) -> pd.DataFrame:
    species_list = species_list or [s for s in config if not s.startswith("_")]
    parts = {}
    for s in species_list:
        parts[s] = (ctx.rows(s, "test").image_id.values, label_species(ctx, s, config[s]))
    return submission.assemble(parts, ctx.sample)
