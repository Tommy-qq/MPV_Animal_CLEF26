#!/usr/bin/env python
"""GPU step 2: LightGlue inlier counts, cached as pickles.

    within   candidate pairs (top-K MiewID neighbours) inside one image set   -> lg_<species>_<tag>.pkl
    gallery  test images against the train set (top-K train neighbours)       -> lg_<species>_testgallery.pkl
    all      every pair of one set (lizard, 274 images = 37,401 pairs)        -> lg_<species>_<tag>.pkl

    python scripts/export_lightglue.py within  --species LynxID2025 --tag test
    python scripts/export_lightglue.py gallery --species SalamanderID2025
    python scripts/export_lightglue.py all     --species TexasHornedLizards --tag test --crop
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, so `animalclef` imports without pip/PYTHONPATH

from animalclef import config as C
from animalclef import data, matching
from animalclef import cluster as K
from animalclef.context import Ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["within", "gallery", "all"])
    ap.add_argument("--root", default="/content/animal-clef-2026")
    ap.add_argument("--cache", default="/content/drive/MyDrive/MPV/animalclef_cache")
    ap.add_argument("--species", required=True)
    ap.add_argument("--tag", default="test")
    ap.add_argument("--model", default="miewid", help="descriptor that proposes candidates")
    ap.add_argument("--k", type=int, default=C.LG_TOPK)
    ap.add_argument("--orient", action="store_true", help="apply the orientation constraint before choosing candidates")
    ap.add_argument("--crop", action="store_true", help="central crop of C.LG_LIZARD_CROP (lizards)")
    ap.add_argument("--force", action="store_true", help="recompute even if the pickle already exists")
    ap.add_argument("--max-keypoints", type=int, default=C.LG_MAX_KEYPOINTS, help="ALIKED keypoint budget")
    ap.add_argument("--max-side", type=int, default=C.LG_MAX_SIDE, help="resize longest side to this before matching")
    ap.add_argument("--cache-tag", default=None,
                    help="write under this cache name instead of --tag, so an existing export stays intact")
    a = ap.parse_args()

    ctx = Ctx(a.root, a.cache)
    cache_tag = a.cache_tag or ("testgallery" if a.mode == "gallery" else a.tag)
    target = ctx.cache.lg_path(a.species, cache_tag)
    if os.path.exists(target) and not a.force:
        print(f"skip: {target} already exists (use --force to recompute)")
        return
    s, M = a.species, matching.Matcher(ctx.device, a.max_keypoints)
    crop = C.LG_LIZARD_CROP if a.crop else None
    ds = ctx.dataset(s, a.tag)
    kps = M.extract(ds, max_side=a.max_side, crop=crop)

    if a.mode == "all":
        pairs, out_tag = matching.all_pairs(len(ds)), cache_tag
        res = M.score_pairs(kps, pairs)
    elif a.mode == "within":
        D = ctx.dist(a.model, s, a.tag)
        if a.orient:
            D = K.constrain(D, s, ctx.rows(s, a.tag))
        pairs, out_tag = matching.candidate_pairs(D, a.k), cache_tag
        res = M.score_pairs(kps, pairs)
    else:
        train_tag = data.default_train_tag(s)
        ds_g = ctx.dataset(s, train_tag)
        n_train = int(((ctx.meta.dataset == s) & (ctx.meta.split == "train")).sum())
        assert len(ds_g) == n_train or train_tag != "train", "gallery must be the complete train set"
        Ft, Fg = ctx.features(a.model, s, "test"), ctx.features(a.model, s, train_tag)
        Dqg = 1 - (Ft @ Fg.T).clip(0, 1)
        pairs = matching.gallery_pairs(Dqg, len(ds), a.k)
        res = M.score_pairs(kps + M.extract(ds_g, max_side=a.max_side), pairs)
        out_tag = cache_tag
    print(f"{s}/{a.tag}: {len(pairs)} pairs, {a.max_keypoints} keypoints, side {a.max_side} -> {cache_tag}")
    ctx.cache.save_lg(s, out_tag, res)
    print("saved", ctx.cache.lg_path(s, out_tag))


if __name__ == "__main__":
    main()
