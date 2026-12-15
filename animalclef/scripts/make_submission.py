#!/usr/bin/env python
"""CPU: rebuild a submission from configs/best_config.json and the cached features/inlier matrices.

    python scripts/make_submission.py --root DATA --cache CACHE --name best_config --compare submission8

The file is written to <submissions>/<name>.csv (default: a `submissions/` folder next to the cache,
MyDrive/MPV/submissions) and logged in submissions.csv. `--compare` takes a name from that folder
(or a path) and prints the per-species ARI between the two clusterings (1.0000 = identical).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, so `animalclef` imports without pip/PYTHONPATH

from animalclef import pipeline, submission
from animalclef.context import Ctx
from animalclef.evaluate import ari


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--submissions", default=None, help="folder for submission CSVs (default: ../submissions next to the cache)")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "best_config.json"))
    ap.add_argument("--name", default="best_config")
    ap.add_argument("--compare", help="name (or path) of an existing submission")
    a = ap.parse_args()

    ctx = Ctx(a.root, a.cache, submissions_dir=a.submissions)
    sub = pipeline.build_submission(ctx, pipeline.load_config(a.config))
    path = ctx.save_submission(sub, a.name, f"rebuilt from {os.path.basename(a.config)}")
    print(submission.diagnostics(sub))
    if a.compare:
        old = ctx.read_submission(a.compare).set_index("image_id").loc[sub.image_id].reset_index()
        sp = submission.species_of(sub.cluster)
        for s in sp.unique():
            m = (sp == s).values
            print(f"{s:20s} ARI(new, {a.compare}) = {ari(sub.cluster[m], old.cluster[m]):.4f}")
    print("written", path)


if __name__ == "__main__":
    main()
