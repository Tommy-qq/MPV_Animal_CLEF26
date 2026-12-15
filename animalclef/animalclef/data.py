"""Subset definitions as pure pandas (no torch, no wildlife_datasets).

Every image set we ever embed or match is named by a (species, tag) pair. The tag
says how the rows were chosen:

    test                      all test images of the species
    train                     all train images
    train_cap15               train, at most 15 images per identity (turtle)
    val1500_15_s42            random validation subset of train (Experiment 1-2)
    tv_Q600_B3                turtle temporal blocks, newest first (Experiment 4)

`tag_mask(meta, species, tag)` returns a boolean Series over `meta`; on Colab the
real dataset is `full.get_subset(mask)`, on CPU `meta[mask]` is the same rows in the
same order (checked by the manifests, see cache.py).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C


def load_meta(root: str) -> pd.DataFrame:
    """metadata.csv of the competition (same rows/order as dataset.metadata)."""
    return pd.read_csv(f"{root}/metadata.csv")


def test_mask(meta, species):
    return pd.Series((meta.dataset == species) & (meta.split == "test"), index=meta.index)


def train_mask(meta, species, cap=None, seed=C.SEED):
    m = meta[(meta.dataset == species) & (meta.split == "train")]
    if cap:
        m = m.sample(frac=1, random_state=seed).groupby("identity").head(cap)
    return pd.Series(meta.index.isin(m.index), index=meta.index)


def val_mask(meta, species, max_imgs=None, max_per_id=None, seed=C.SEED):
    """Random validation subset of train: capped images per identity, capped total."""
    max_imgs = max_imgs or C.VAL_MAX_IMGS[species]
    max_per_id = max_per_id or C.VAL_MAX_PER_ID[species]
    rng = np.random.default_rng(seed)
    m = meta[(meta.dataset == species) & (meta.split == "train")].sample(frac=1, random_state=seed)
    keep = m.groupby("identity").head(max_per_id)
    counts = keep.identity.value_counts()
    chosen, n = [], 0
    for i in rng.permutation(np.asarray(keep.identity.unique())):
        if n + counts[i] <= max_imgs:
            chosen.append(i)
            n += counts[i]
    return pd.Series(meta.index.isin(keep[keep.identity.isin(chosen)].index), index=meta.index)


def val_tag(species, seed=C.SEED):
    return f"val{C.VAL_MAX_IMGS[species]}_{C.VAL_MAX_PER_ID[species]}_s{seed}"


def turtle_temporal(meta, species="SeaTurtleID2022", tq=600, nb=3):
    """Newest-first temporal blocks of >= tq images from train. Returns (mask, block_of_row)."""
    tm = meta[(meta.dataset == species) & (meta.split == "train")].copy()
    tm["d"] = pd.to_datetime(tm["date"])
    per_day = tm.groupby("d").size().sort_index(ascending=False)
    block_of_day, b, cnt = {}, 0, 0
    for d, c in per_day.items():
        block_of_day[d] = b
        cnt += c
        if cnt >= tq:
            b += 1
            cnt = 0
            if b == nb:
                break
    tm = tm[tm["d"].isin(block_of_day)]
    blocks = tm["d"].map(block_of_day)
    mask = pd.Series(meta.index.isin(tm.index), index=meta.index)
    return mask, blocks.reindex(meta.index)


def tag_mask(meta, species, tag):
    """Boolean Series over meta for an image set named by (species, tag)."""
    if tag == "test":
        return test_mask(meta, species)
    if tag == "train":
        return train_mask(meta, species)
    m = re.fullmatch(r"train_cap(\d+)", tag)
    if m:
        return train_mask(meta, species, cap=int(m.group(1)))
    m = re.fullmatch(r"val(\d+)_(\d+)_s(\d+)", tag)
    if m:
        return val_mask(meta, species, int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.fullmatch(r"tv_Q(\d+)_B(\d+)", tag)
    if m:
        return turtle_temporal(meta, species, int(m.group(1)), int(m.group(2)))[0]
    raise ValueError(f"unknown tag {tag!r}")


def default_train_tag(species):
    """The 'train set' tag used from Experiment 3 on (turtle is capped, others are complete)."""
    return f"train_cap{C.TRAIN_CAP_PER_ID[species]}" if species in C.TRAIN_CAP_PER_ID else "train"
