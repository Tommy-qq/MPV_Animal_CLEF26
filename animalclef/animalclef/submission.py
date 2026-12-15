"""Build, check and write submission files. CPU only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import cluster as K


def species_of(cluster_col: pd.Series) -> pd.Series:
    return cluster_col.str.rsplit("_", n=1).str[0].str.replace("^cluster_", "", regex=True)


def label_strings(species: str, labels) -> list[str]:
    codes, _ = pd.factorize(np.asarray(labels))
    return [f"cluster_{species}_{c}" for c in codes]


def check(sub: pd.DataFrame, sample: pd.DataFrame):
    """Same rows, same order, same dataset prefixes as the sample submission."""
    assert list(sub.columns) == ["image_id", "cluster"], sub.columns
    assert len(sub) == len(sample), (len(sub), len(sample))
    assert (sub.image_id.values == sample.image_id.values).all(), "image order differs"
    assert (sub.cluster.str.rsplit("_", n=1).str[0] == sample.cluster.str.rsplit("_", n=1).str[0]).all(), "prefix differs"


def replace_species(base: pd.DataFrame, species: str, image_ids, labels, sample) -> pd.DataFrame:
    """Copy of `base` with only the rows of `species` replaced (checked)."""
    mask = base.cluster.str.startswith(f"cluster_{species}_").values
    assert (base.loc[mask, "image_id"].values == np.asarray(image_ids)).all(), "species rows in another order"
    out = base.copy()
    out.loc[mask, "cluster"] = label_strings(species, labels)
    assert (out.loc[~mask, "cluster"] == base.loc[~mask, "cluster"]).all()
    check(out, sample)
    return out


def assemble(parts: dict[str, tuple], sample: pd.DataFrame) -> pd.DataFrame:
    """parts: species -> (image_ids, labels). Returns the full submission in sample order."""
    frames = [pd.DataFrame({"image_id": np.asarray(ids), "cluster": label_strings(s, lab)})
              for s, (ids, lab) in parts.items()]
    sub = pd.concat(frames).set_index("image_id").loc[sample.image_id].reset_index()
    check(sub, sample)
    return sub


def diagnostics(sub: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for name, g in sub.groupby(species_of(sub.cluster)):
        vc = g.cluster.value_counts()
        out[name] = dict(images=len(g), clusters=len(vc), singletons=int((vc == 1).sum()), largest=vc.head(3).tolist())
    return pd.DataFrame(out).T
