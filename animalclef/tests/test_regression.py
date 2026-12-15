"""The package must reproduce the original notebook code exactly."""
import os

import numpy as np
import pandas as pd
import pytest

from animalclef import cluster as K
from animalclef import config as C
from animalclef import data, evaluate, matching, pipeline, submission
from animalclef.context import Ctx

CONFIG = os.path.join(os.path.dirname(__file__), "..", "configs", "best_config.json")

import reference_notebook as R
import synth


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    tmp = str(tmp_path_factory.mktemp("clef"))
    root, cache, meta = synth.make_folder(tmp)
    return root, cache, meta


def test_val_mask_equals_notebook(folder):
    meta = folder[2]
    for s in ["LynxID2025", "SalamanderID2025", "SeaTurtleID2022"]:
        small = dict(VAL_MAX_IMGS={s: 60}, VAL_MAX_PER_ID={s: 4})
        ref = R.val_mask(meta, s, C.SEED, small["VAL_MAX_IMGS"], small["VAL_MAX_PER_ID"])
        new = data.val_mask(meta, s, 60, 4, C.SEED)
        assert (ref.values == new.values).all() and ref.sum() > 0


def test_train_cap_equals_notebook(folder):
    meta = folder[2]
    for s in C.VAL_SPECIES:
        ref = R.train_subset_mask(meta, s, C.SEED, C.TRAIN_CAP_PER_ID)
        tag = data.default_train_tag(s)
        assert (ref.values == data.tag_mask(meta, s, tag).values).all()


def test_turtle_temporal_equals_notebook(folder):
    meta = folder[2]
    ref_mask, ref_blocks = R.turtle_blocks(meta, "SeaTurtleID2022", 40, 3)
    mask, blocks = data.turtle_temporal(meta, "SeaTurtleID2022", 40, 3)
    assert (ref_mask.values == mask.values).all()
    assert (ref_blocks.sort_index().values == blocks.dropna().sort_index().values).all()
    assert (data.tag_mask(meta, "SeaTurtleID2022", "tv_Q40_B3").values == ref_mask.values).all()


def test_tags_are_roundtrippable():
    assert data.val_tag("LynxID2025") == "val1500_15_s42"
    with pytest.raises(ValueError):
        data.tag_mask(pd.DataFrame({"dataset": [], "split": []}), "x", "weird")


def test_distances_and_fusion_equal_notebook():
    rng = np.random.default_rng(0)
    F = rng.normal(size=(40, 8)); F /= np.linalg.norm(F, axis=1, keepdims=True)
    assert np.allclose(K.cosine_dist(F), R.cosine_dist(F))
    D = K.cosine_dist(F)
    INL = rng.integers(0, 150, size=(40, 40)).astype(np.float32); INL = np.triu(INL, 1); INL = INL + INL.T
    for a, cap in [(0.3, 120), (0.8, 120), (0, 30)]:
        assert np.allclose(K.fused_distance(D, INL, a, cap), R.fused(D, INL, a, cap))


def test_gallery_equals_notebook():
    rng = np.random.default_rng(1)
    n = 90
    ids = rng.integers(0, 25, size=n)
    INL = rng.integers(0, 120, size=(n, n)).astype(np.float32); INL = np.triu(INL, 1); INL = INL + INL.T
    F = rng.normal(size=(n, 8)); F /= np.linalg.norm(F, axis=1, keepdims=True)
    Df = K.fused_distance(K.cosine_dist(F), INL, 0.3, 120)
    for g, q in evaluate.three_fold_splits(n)[:4]:
        for T, M in [(40, 20), (60, 40), (1e9, 0)]:
            ref, ref_assign = R.run_fold(INL, Df, ids, q, g, T, M)
            lab, assign = K.gallery_labels(INL[np.ix_(q, g)], ids[g], Df[np.ix_(q, q)], T, M)
            assert (ref_assign == assign).all()
            assert (ref == lab).all()


def test_candidates_and_matrix_equal_notebook():
    rng = np.random.default_rng(2)
    F = rng.normal(size=(30, 6)); D = K.cosine_dist(F / np.linalg.norm(F, axis=1, keepdims=True))
    pairs = matching.candidate_pairs(D, 5)
    assert pairs == R.candidate_pairs(D, 5)
    res = {p: (10, int(rng.integers(0, 100))) for p in pairs}
    assert (matching.lg_matrix(30, res) == R.lg_matrix(30, res)).all()


def test_orient_groups_refuses_the_swapped_call():
    """The bug that silently switched the lynx constraint off."""
    class FakeDataset: ...
    with pytest.raises(TypeError):
        K.orient_groups(FakeDataset(), "LynxID2025")
    g = K.orient_groups("LynxID2025", ["left", "right", "front", None])
    assert list(g) == [0, 1, -1, -1]
    assert K.orient_groups("TexasHornedLizards", ["x"]) is None
    D = np.zeros((3, 3))
    out = K.apply_constraint(D, np.array([0, 1, -1]))
    assert out[0, 1] == C.PENALTY and out[0, 2] == 0 and out[1, 2] == 0


def test_cluster2_methods():
    rng = np.random.default_rng(3)
    F = np.r_[rng.normal(size=(10, 5)) * 0.05 + 1, rng.normal(size=(10, 5)) * 0.05 - 1]
    D = K.cosine_dist(F / np.linalg.norm(F, axis=1, keepdims=True))
    for p in [dict(method="average", thr=0.5), dict(method="complete", thr=0.5),
              dict(method="dbscan", eps=0.3), dict(method="hdbscan", min_samples=1, select="eom")]:
        lab = K.cluster2(D, p)
        assert len(lab) == 20 and (lab >= 0).all()


def test_evaluate_helpers():
    y = np.array([0, 0, 1, 1, 2])
    assert evaluate.ari(y, y) == 1.0
    e = evaluate.pair_errors(y, [0, 0, 0, 1, 1])
    assert e["TP"] == 1 and e["false_merges"] == 3 and e["false_splits"] == 1
    p = np.array([0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.8, 0.1])
    iu = np.triu_indices(5, 1)
    assert -1 <= evaluate.expected_ari([0, 0, 1, 1, 2], p, iu) <= 1


def test_pipeline_end_to_end_and_submission_checks(folder, tmp_path):
    root, cache, meta = folder
    ctx = Ctx(root, cache)
    need = {"LynxID2025": ["test"], "SalamanderID2025": ["test", "train"],
            "SeaTurtleID2022": ["test"], "TexasHornedLizards": ["test"]}
    synth.fill_cache(ctx, need)
    rng = np.random.default_rng(5)
    for s in ["LynxID2025", "SalamanderID2025"]:                       # within-test LightGlue results
        D = ctx.dist("miewid", s, "test")
        ctx.cache.save_lg(s, "test", {p: (20, int(rng.integers(0, 150))) for p in matching.candidate_pairs(D, 8)})
    Dl = ctx.dist("miewid", "TexasHornedLizards", "test")          # lizard: inlier-only distance config
    for lg_tag in ("test", "test_hires"):                          # whichever cache_tag best_config names
        ctx.cache.save_lg("TexasHornedLizards", lg_tag,
                          {p: (20, int(rng.integers(0, 300))) for p in matching.all_pairs(len(Dl))})
    nq, ng = len(ctx.rows("SalamanderID2025", "test")), len(ctx.rows("SalamanderID2025", "train"))
    Dqg = 1 - (ctx.features("miewid", "SalamanderID2025", "test") @ ctx.features("miewid", "SalamanderID2025", "train").T).clip(0, 1)
    ctx.cache.save_lg("SalamanderID2025", "testgallery",
                      {p: (20, int(rng.integers(0, 150))) for p in matching.gallery_pairs(Dqg, nq, 5)})

    cfg = pipeline.load_config(CONFIG)
    sub = pipeline.build_submission(ctx, cfg)
    submission.check(sub, ctx.sample)

    # same as doing it by hand with the notebook functions
    s = "LynxID2025"
    D = R.cosine_dist(ctx.features("miewid", s, "test"))
    INL = R.lg_matrix(len(D), ctx.lg(s, "test"))
    ref = K.cut(K.dendrogram(R.fused(D, INL, 0.8, 120), "average"), 0.55)
    got = sub[submission.species_of(sub.cluster) == s].set_index("image_id").loc[ctx.rows(s, "test").image_id].cluster
    assert evaluate.ari(ref, got.values) == 1.0

    # gallery variant runs and changes only salamander
    cfg2 = pipeline.load_config(CONFIG)
    cfg2["SalamanderID2025"]["gallery"] = {"T": 60, "M": 40}
    sub2 = pipeline.build_submission(ctx, cfg2)
    submission.check(sub2, ctx.sample)
    sp = submission.species_of(sub.cluster)
    assert (sub.cluster[sp != "SalamanderID2025"] == sub2.cluster[sp != "SalamanderID2025"]).all()

    # replace_species keeps everything else byte-identical
    new = submission.replace_species(sub, "TexasHornedLizards", ctx.rows("TexasHornedLizards", "test").image_id.values,
                                     np.arange(25) // 2, ctx.sample)
    assert (new.cluster[sp != "TexasHornedLizards"] == sub.cluster[sp != "TexasHornedLizards"]).all()
    assert new.cluster[sp == "TexasHornedLizards"].nunique() == 13


def test_manifest_reorders_and_detects_mismatch(folder):
    root, cache, meta = folder
    ctx = Ctx(root, cache)
    rows = ctx.rows("LynxID2025", "test")
    ids = rows.image_id.tolist()[::-1]
    ctx.cache.write_manifest("LynxID2025", "test", ids)
    ctx2 = Ctx(root, cache)
    assert ctx2.rows("LynxID2025", "test").image_id.tolist() == ids
    ctx.cache.write_manifest("LynxID2025", "test", ids[:-1])
    with pytest.raises(ValueError):
        Ctx(root, cache).rows("LynxID2025", "test")
    ctx.cache.write_manifest("LynxID2025", "test", rows.image_id.tolist())


def test_submissions_folder_and_log(folder, tmp_path):
    root, cache, meta = folder
    ctx = Ctx(root, cache, submissions_dir=str(tmp_path / "subs"))
    sample = ctx.sample
    sub = sample.copy()                                   # sample_submission itself is a valid file
    p = ctx.save_submission(sub, "demo", "first")
    assert p.endswith("subs/demo.csv") and (tmp_path / "subs" / "demo.csv").exists()
    assert ctx.read_submission("demo").equals(sub)
    ctx.save_submission(sub, "demo", "again")             # same name: still one log row
    assert list(ctx.read_log().name) == ["demo"]
    ctx.set_score("demo", 0.4)
    assert ctx.read_log().public_score.iloc[0] == 0.4
    with pytest.raises(FileNotFoundError):
        ctx.read_submission("missing")
    bad = sub.iloc[::-1].reset_index(drop=True)           # wrong order must be refused
    with pytest.raises(AssertionError):
        ctx.save_submission(bad, "bad")
    # default folder is next to the cache
    assert Ctx(root, cache).submissions_dir.endswith("submissions")


def test_ensure_deps_installs_only_missing(monkeypatch):
    from animalclef import colab
    calls = []
    monkeypatch.setattr(colab.subprocess, "run", lambda cmd, check: calls.append(cmd))
    monkeypatch.setattr(colab.importlib.util, "find_spec", lambda m: None if m in ("optuna", "lightglue") else object())
    monkeypatch.setattr(colab.importlib.metadata, "version", lambda m: "4.49.0")
    assert colab.missing_deps("cpu") == ["optuna"]
    assert sorted(colab.ensure_deps("gpu")) == sorted(["optuna", "git+https://github.com/cvg/LightGlue.git"])
    assert calls and calls[0][1:5] == ["-m", "pip", "-q", "install"]
    # warm runtime: nothing to do, no pip call
    monkeypatch.setattr(colab.importlib.util, "find_spec", lambda m: object())
    calls.clear()
    assert colab.ensure_deps("gpu") == [] and calls == []
    # wrong pinned transformers version is reinstalled
    monkeypatch.setattr(colab.importlib.metadata, "version", lambda m: "4.99.0")
    assert colab.missing_deps("gpu") == ["transformers==4.49.0"]


def test_cut_k_exact_count():
    import numpy as np
    from animalclef import cluster as K
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 0.05, (6, 4)), rng.normal(5, 0.05, (6, 4)), rng.normal(-5, 0.05, (6, 4))]
    D = K.cosine_dist(X / np.linalg.norm(X, axis=1, keepdims=True))
    for k in (2, 3, 5, 10):
        assert len(np.unique(K.cut_k(K.dendrogram(D), k))) == k


def test_pipeline_lizard_lightglue_kcut(tmp_path):
    """model 'lightglue' builds an inlier-only distance and cuts to k clusters, with no global features."""
    import numpy as np
    from animalclef import pipeline
    from animalclef.context import Ctx
    import synth
    root, cache, _ = synth.make_folder(str(tmp_path))
    ctx = Ctx(root, cache)
    ids = ctx.rows("TexasHornedLizards", "test").image_id.values
    n = len(ids)
    # three tight groups via high inliers inside each block, zero across
    INL = np.zeros((n, n), int)
    for a, b in [(0, 8), (8, 16), (16, n)]:
        INL[a:b, a:b] = 150
    np.fill_diagonal(INL, 0)
    pairs = {(i, j): (0, int(INL[i, j])) for i in range(n) for j in range(i + 1, n) if INL[i, j]}
    ctx.cache.save_lg("TexasHornedLizards", "test", pairs)
    spec = {"model": "lightglue", "orient": False, "lightglue": {"cap": 120},
            "cluster": {"method": "average", "k": 3}}
    lab = pipeline.label_species(ctx, "TexasHornedLizards", spec)
    assert len(lab) == n and len(np.unique(lab)) == 3


def test_pipeline_lightglue_cache_tag(tmp_path):
    """spec lightglue.cache_tag reads an alternative export (the hires lizard cache)."""
    import numpy as np
    from animalclef import pipeline
    from animalclef.context import Ctx
    import synth
    root, cache, _ = synth.make_folder(str(tmp_path))
    ctx = Ctx(root, cache)
    n = len(ctx.rows("TexasHornedLizards", "test"))
    lo = {(i, j): (0, 10) for i in range(n) for j in range(i + 1, n)}          # tag "test": weak, one blob
    hi = {(i, j): (0, 300 if (i < 10) == (j < 10) else 0)                      # tag "test_hires": two clean groups
          for i in range(n) for j in range(i + 1, n)}
    ctx.cache.save_lg("TexasHornedLizards", "test", lo)
    ctx.cache.save_lg("TexasHornedLizards", "test_hires", hi)
    spec = {"model": "lightglue", "orient": False,
            "lightglue": {"cap": 240, "cache_tag": "test_hires"},
            "cluster": {"method": "average", "k": 2}}
    assert len(np.unique(pipeline.label_species(ctx, "TexasHornedLizards", spec))) == 2
    D = pipeline.test_distance(ctx, "TexasHornedLizards", spec)
    assert D.max() == 1.0 and D[0, 1] == 0.0                                   # 300 inliers >= cap -> distance 0
