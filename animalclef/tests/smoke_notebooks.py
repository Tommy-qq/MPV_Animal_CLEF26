"""Run the code cells of the CPU notebooks on synthetic data (setup cell skipped)."""
import os, sys, tempfile
import nbformat
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import synth
from animalclef import config as C, data, matching, pipeline, submission
from animalclef.context import Ctx

tmp = tempfile.mkdtemp()
root, cache, meta = synth.make_folder(tmp)
ctx = Ctx(root, cache)
need = {s: ["test", "train", data.val_tag(s)] for s in C.VAL_SPECIES}
need["TexasHornedLizards"] = ["test"]
synth.fill_cache(ctx, need)
rng = np.random.default_rng(0)
for s in ["LynxID2025", "SalamanderID2025"]:
    for tag in ["test", "train"]:
        D = ctx.dist("miewid", s, tag)
        ctx.cache.save_lg(s, tag, {p: (20, int(rng.integers(0, 150))) for p in matching.candidate_pairs(D, 8)})
nq, ng = len(ctx.rows("SalamanderID2025", "test")), len(ctx.rows("SalamanderID2025", "train"))
Dqg = 1 - (ctx.features("miewid", "SalamanderID2025", "test") @ ctx.features("miewid", "SalamanderID2025", "train").T).clip(0, 1)
ctx.cache.save_lg("SalamanderID2025", "testgallery", {p: (20, int(rng.integers(0, 150))) for p in matching.gallery_pairs(Dqg, nq, 6)})
for lg_tag in ("test", "test_hires"):          # test_hires = the Exp 19 dense export named by best_config
    ctx.cache.save_lg("TexasHornedLizards", lg_tag,
                      {p: (20, int(rng.integers(0, 300))) for p in matching.all_pairs(25)})
base = pipeline.build_submission(ctx, pipeline.load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "best_config.json")))
ctx.save_submission(base, "submission8", "synthetic base")

for nbname in ["exp02_clustering_orientation", "exp09_lightglue_fusion", "exp12_gallery_assignment",
               "exp15_orientation_in_fusion", "exp16_lizard_lightglue"]:
    nb = nbformat.read(os.path.join(os.path.dirname(__file__), "..", "notebooks", nbname + ".ipynb"), as_version=4)
    ns = {"ctx": ctx}
    code = [c.source for c in nb.cells if c.cell_type == "code"][1:]
    for i, src in enumerate(code):
        src = src.replace("/content/", tmp + "/")
        try:
            exec(compile(src, f"{nbname}[{i}]", "exec"), ns)
        except Exception as e:
            print("FAIL", nbname, i, type(e).__name__, e); raise
    print("ok", nbname)
