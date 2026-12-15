#!/usr/bin/env python
"""GPU step 1: global features for every image set we use. Cached, so safe to re-run.

    python scripts/export_features.py --root /content/animal-clef-2026 --cache /content/drive/MyDrive/MPV/animalclef_cache
    python scripts/export_features.py ... --manifests-only      # no GPU: only (re)write manifests + check cached row counts
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, so `animalclef` imports without pip/PYTHONPATH

from animalclef import config as C
from animalclef import data
from animalclef.context import Ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--species", nargs="*", default=C.SPECIES)
    ap.add_argument("--models", nargs="*", default=list(C.MODELS))
    ap.add_argument("--tags", nargs="*", default=None,
                    help="default: test, the train tag and the Experiment-2 validation tag")
    ap.add_argument("--manifests-only", action="store_true")
    a = ap.parse_args()
    ctx = Ctx(a.root, a.cache)
    for s in a.species:
        tags = a.tags or (["test"] if s not in C.VAL_SPECIES else
                          ["test", data.default_train_tag(s), data.val_tag(s)])
        for tag in tags:
            if a.manifests_only:       # pure pandas: no wildlife_datasets / torch needed
                ds = ctx.meta[data.tag_mask(ctx.meta, s, tag)]
                image_ids = ds["image_id"].values
            else:
                ds = ctx.dataset(s, tag)
                image_ids = ds.metadata["image_id"].values
            if len(ds) == 0:
                print(f"skip {s}/{tag}: empty")
                continue
            ctx.cache.write_manifest(s, tag, image_ids)
            for m in a.models:
                if a.manifests_only:
                    if ctx.cache.has_features(m, s, tag):
                        n = len(ctx.cache.load_features(m, s, tag))
                        assert n == len(ds), f"{m}/{s}/{tag}: cached {n} rows but the set has {len(ds)} images"
                else:
                    ctx.features(m, s, tag, compute=True)
                print(f"ok {m:15s} {s:20s} {tag:18s} {len(ds)} images", flush=True)


if __name__ == "__main__":
    main()
