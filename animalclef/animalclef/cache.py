"""One cache folder on Drive. File names are the legacy ones from the notebook, so
all existing caches keep working:

    <model>_<species>_<tag>.npy        L2-normalised global features (squashed square input)
    <model>_<species>_<tag>_pad.npy    letterboxed variant (Experiment 8, not used)
    lg_<species>_<tag>.pkl             {(i, j): (matches, inliers)} for candidate pairs inside one set
    lg_<species>_testgallery.pkl       {(q, nt + g): (matches, inliers)} test image q vs train image g
    lg_<species>_test_all.pkl          all pairs (lizard)
    manifests/<species>_<tag>.csv      image_id order of the set (written on Colab, read on CPU)

Row i of every array/matrix refers to row i of the manifest.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

from . import data


class Cache:
    def __init__(self, folder: str):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        os.makedirs(f"{folder}/manifests", exist_ok=True)

    # ---- global features
    def feat_path(self, model, species, tag, suffix=""):
        return f"{self.folder}/{model}_{species}_{tag}{suffix}.npy"

    def has_features(self, model, species, tag):
        return os.path.exists(self.feat_path(model, species, tag))

    def load_features(self, model, species, tag):
        p = self.feat_path(model, species, tag)
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} missing. Create it on the GPU with scripts/export_features.py")
        return np.load(p)

    def save_features(self, model, species, tag, F):
        np.save(self.feat_path(model, species, tag), F)

    # ---- LightGlue results
    def lg_path(self, species, tag):
        return f"{self.folder}/lg_{species}_{tag}.pkl"

    def load_lg(self, species, tag):
        p = self.lg_path(species, tag)
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} missing. Create it with scripts/export_lightglue.py")
        with open(p, "rb") as f:
            return pickle.load(f)

    def save_lg(self, species, tag, res):
        with open(self.lg_path(species, tag), "wb") as f:
            pickle.dump(res, f)

    # ---- manifests
    def manifest_path(self, species, tag):
        return f"{self.folder}/manifests/{species}_{tag}.csv"

    def write_manifest(self, species, tag, image_ids):
        pd.DataFrame({"image_id": list(image_ids)}).to_csv(self.manifest_path(species, tag), index=False)

    def read_manifest(self, species, tag):
        p = self.manifest_path(species, tag)
        return pd.read_csv(p)["image_id"].tolist() if os.path.exists(p) else None


def subset_meta(meta: pd.DataFrame, species: str, tag: str, cache: Cache | None = None) -> pd.DataFrame:
    """Metadata rows of an image set, in embedding order.

    Derived from the tag; if a manifest exists it is used to check (and, if the order
    differs, to re-order) the rows, so a silent mismatch cannot happen.
    """
    sub = meta[data.tag_mask(meta, species, tag)]
    if cache is not None:
        ids = cache.read_manifest(species, tag)
        if ids is not None:
            if sorted(ids) != sorted(sub.image_id.tolist()):
                raise ValueError(f"manifest and tag disagree for {species}/{tag}: "
                                 f"{len(ids)} vs {len(sub)} images")
            sub = sub.set_index("image_id").loc[ids].reset_index()
    return sub.reset_index(drop=True)
