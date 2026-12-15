"""Ctx: the one object that replaces the notebook globals (ROOT, CACHE, meta, test_ds, ...).

    ctx = Ctx(root, cache_dir)
    rows = ctx.rows('LynxID2025', 'test')              # metadata of that image set, embedding order
    D    = ctx.dist('miewid', 'LynxID2025', 'test')    # cosine distance matrix from the cache
    INL  = ctx.inl('LynxID2025', 'test')               # LightGlue inlier matrix from the cache
    ds   = ctx.dataset('LynxID2025', 'test')           # real dataset (Colab only)

Submissions live in ctx.submissions_dir (default: a `submissions/` folder next to the cache,
i.e. MyDrive/MPV/submissions). Use ctx.save_submission / ctx.read_submission with plain names.
"""
from __future__ import annotations

import os

import pandas as pd

from . import cache as _cache
from . import cluster as K
from . import data, matching


class Ctx:
    def __init__(self, root: str, cache_dir: str, device: str = "cuda", submissions_dir: str | None = None):
        self.root = root
        self.cache = _cache.Cache(cache_dir)
        self.submissions_dir = submissions_dir or os.path.join(os.path.dirname(os.path.abspath(cache_dir)), "submissions")
        os.makedirs(self.submissions_dir, exist_ok=True)
        self.device = device
        self.meta = data.load_meta(root)
        self._full = None
        self._rows: dict = {}

    # ---- image sets
    def rows(self, species: str, tag: str) -> pd.DataFrame:
        key = (species, tag)
        if key not in self._rows:
            self._rows[key] = _cache.subset_meta(self.meta, species, tag, self.cache)
        return self._rows[key]

    def ids(self, species: str, tag: str):
        """Identity labels (train sets only)."""
        return self.rows(species, tag)["identity"].values

    @property
    def sample(self) -> pd.DataFrame:
        return pd.read_csv(f"{self.root}/sample_submission.csv")

    # ---- real dataset objects (Colab, needs wildlife_datasets)
    @property
    def full(self):
        if self._full is None:
            from wildlife_datasets.datasets import AnimalCLEF2026
            self._full = AnimalCLEF2026(self.root, transform=None, load_label=True,
                                        factorize_label=True, check_files=False)
        return self._full

    def dataset(self, species: str, tag: str):
        return self.full.get_subset(data.tag_mask(self.full.metadata, species, tag))

    # ---- cached signals
    def features(self, model: str, species: str, tag: str, compute: bool = False):
        if compute and not self.cache.has_features(model, species, tag):
            from . import features
            return features.get_features(self.cache, model, species, tag, self.dataset(species, tag), self.device)
        return self.cache.load_features(model, species, tag)

    def dist(self, model: str, species: str, tag: str, compute: bool = False):
        """model in megadescriptor | miewid | fusion (mean of both)."""
        if model == "fusion":
            return K.fusion_dist(self.dist("megadescriptor", species, tag, compute),
                                 self.dist("miewid", species, tag, compute))
        return K.cosine_dist(self.features(model, species, tag, compute))

    def lg(self, species: str, tag: str):
        return self.cache.load_lg(species, tag)

    def inl(self, species: str, tag: str):
        n = len(self.rows(species, tag))
        return matching.lg_matrix(n, self.lg(species, tag))

    def inl_gallery(self, species: str, train_tag: str):
        nq, ng = len(self.rows(species, "test")), len(self.rows(species, train_tag))
        return matching.lg_gallery_matrix(nq, ng, self.cache.load_lg(species, "testgallery"))

    # ---- submissions (CSV files + a score log, all in one folder)
    LOG_COLUMNS = ["name", "description", "public_score"]

    def submission_path(self, name: str) -> str:
        """`name` is a plain name ('submission8'); a path or a name ending in .csv is also accepted."""
        if os.path.sep in name or name.endswith(".csv"):
            return name
        return os.path.join(self.submissions_dir, f"{name}.csv")

    def read_submission(self, name: str) -> pd.DataFrame:
        p = self.submission_path(name)
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found. Copy the file into {self.submissions_dir}")
        return pd.read_csv(p)

    def save_submission(self, sub: pd.DataFrame, name: str, description: str = "") -> str:
        """Check against sample_submission, write <name>.csv, add a row to submissions.csv (score empty)."""
        from . import submission
        submission.check(sub, self.sample)
        p = self.submission_path(name)
        sub.to_csv(p, index=False)
        log = self.read_log()
        if name not in set(log.name):
            log.loc[len(log)] = [name, description, float("nan")]
            self._write_log(log)
        return p

    def read_log(self) -> pd.DataFrame:
        p = os.path.join(self.submissions_dir, "submissions.csv")
        return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=self.LOG_COLUMNS)

    def _write_log(self, log: pd.DataFrame):
        log.to_csv(os.path.join(self.submissions_dir, "submissions.csv"), index=False)

    def set_score(self, name: str, public_score: float):
        """Record the leaderboard score of a saved submission."""
        log = self.read_log()
        assert name in set(log.name), f"{name} is not in the log"
        log.loc[log.name == name, "public_score"] = public_score
        self._write_log(log)
