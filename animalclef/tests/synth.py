"""Synthetic competition folder: metadata.csv, sample_submission.csv, caches."""
import os

import numpy as np
import pandas as pd

from animalclef import config as C
from animalclef import matching


def make_meta(seed=0):
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    spec = {"LynxID2025": (30, 6, "left right front".split()),
            "SalamanderID2025": (60, 3, "top right".split()),
            "SeaTurtleID2022": (40, 8, [None]),
            "TexasHornedLizards": (0, 0, [None])}
    for s, (n_id, per, ors) in spec.items():
        for i in range(n_id):
            for _ in range(rng.integers(1, per + 1) + 1):
                rows.append((f"img{k}", f"{s}_{i}", s, "train", f"2020-{rng.integers(1, 12):02d}-{rng.integers(1, 28):02d}", rng.choice(ors)))
                k += 1
        n_test = {"LynxID2025": 50, "SalamanderID2025": 40, "SeaTurtleID2022": 30, "TexasHornedLizards": 25}[s]
        for _ in range(n_test):
            rows.append((f"img{k}", None, s, "test", f"2021-0{rng.integers(1, 9)}-{rng.integers(1, 28):02d}", rng.choice(ors)))
            k += 1
    m = pd.DataFrame(rows, columns=["image_id", "identity", "dataset", "split", "date", "orientation"])
    m["species"] = m.dataset
    m["path"] = "x.jpg"
    return m.sample(frac=1, random_state=seed).reset_index(drop=True)   # shuffled: order must not matter


def make_folder(tmp, seed=0):
    root, cache = f"{tmp}/data", f"{tmp}/cache"
    os.makedirs(root, exist_ok=True)
    meta = make_meta(seed)
    meta.to_csv(f"{root}/metadata.csv", index=False)
    sample = pd.DataFrame({"image_id": meta[meta.split == "test"].image_id.values})
    sample["cluster"] = ("cluster_" + meta[meta.split == "test"].dataset + "_0").values
    sample.to_csv(f"{root}/sample_submission.csv", index=False)
    return root, cache, meta


def fill_cache(ctx, tags_by_species, seed=1, dim=16):
    """Random features (clustered by identity where known) and random LightGlue results."""
    rng = np.random.default_rng(seed)
    for s, tags in tags_by_species.items():
        for tag in tags:
            rows = ctx.rows(s, tag)
            ident = rows.identity.fillna("t").values if tag != "test" else np.arange(len(rows)) % 7
            codes = pd.factorize(ident)[0]
            centers = rng.normal(size=(codes.max() + 1, dim))
            for m in C.MODELS:
                F = centers[codes] + 0.8 * rng.normal(size=(len(rows), dim))
                ctx.cache.save_features(m, s, tag, F / np.linalg.norm(F, axis=1, keepdims=True))
