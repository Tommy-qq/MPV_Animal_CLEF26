# AnimalCLEF 2026 - semestral work

Clustering test images into individual animals (lynx, salamander, sea turtle, Texas horned lizard); metric: mean of per-dataset ARI.
Best public score so far: **0.37119** (`configs/best_config.json`). The story of every experiment is in the journal (Claude Doc "AnimalCLEF26 Project Journal").

## The rules (why the repo looks like this)

1. **Reusable code lives in `animalclef/`, never in a notebook.** A function is defined once. Notebooks only call it.
2. **No notebook globals.** Functions take their inputs as arguments; the one shared object is `ctx` (paths, metadata, cached signals).
3. **Expensive things are cached under fixed names, GPU steps are scripts.** Features, keypoints and inlier matrices are computed once on a GPU (`scripts/`), everything after that (grids, thresholds, gallery, submissions) runs on CPU from the cache - in Colab or anywhere else.
4. **The best configuration is data, not code**: `configs/best_config.json`. `scripts/make_submission.py` turns it into a CSV. Change a number there, not in a cell.
5. **One notebook per journal experiment** (`notebooks/expNN_*.ipynb`), 10-30 lines, same first cell. Outputs are stripped before saving.
6. **Dead ends are archived with their verdict** (`archive/`), not deleted and not mixed with live code.
7. **Make mistakes loud.** Argument types are checked (`orient_groups` refuses a dataset object), and every submission goes through `submission.check` (order, prefixes, other species unchanged).
8. **Tests tie the refactor to the past**: `tests/` compare the package with verbatim copies of the original notebook code and run every CPU notebook on synthetic data.

## Layout

```
animalclef/
  animalclef/
    config.py      constants (species, models, validation caps, orientation map, LightGlue settings)
    data.py        image sets as pure pandas masks: test | train | train_capN | valXXXX_YY_sSS | tv_QQ_BB
    cache.py       cache file names (legacy-compatible) + manifests (image_id order of every set)
    context.py     Ctx: ctx.rows / ctx.dist / ctx.inl / ctx.inl_gallery / ctx.dataset
    features.py    MegaDescriptor / MiewID embeddings            (GPU, lazy imports)
    matching.py    ALIKED + LightGlue + RANSAC; pair lists, inlier matrices (GPU part lazy)
    cluster.py     distances, orientation constraint, clustering rules, fusion, gallery assignment
    evaluate.py    ARI, pair errors, sweeps, fusion grid, signal quality, candidate recall, expected ARI
    submission.py  assemble / replace_species / check / diagnostics
    pipeline.py    best_config.json -> labels -> submission
    colab.py       start(): mount Drive, unzip data, return ctx
  scripts/         export_features.py, export_lightglue.py (GPU)   make_submission.py (CPU)
  configs/         best_config.json
  notebooks/       00_setup_and_gpu_export, exp02, exp09 (lynx + salamander), exp12, exp15, exp16
  archive/         original notebook (outputs stripped) + dead ends and superseded cells, one file per experiment
  tests/           regression tests against the old code, synthetic data, notebook smoke test
  submissions.csv  seed score log; copy it into MPV/submissions/ (see Submissions)
```

## Using it

First cell of every notebook (Colab):

```python
from google.colab import drive; drive.mount('/content/drive')
import sys; sys.path.insert(0, '/content/drive/MyDrive/MPV/animalclef')   # no pip install needed
from animalclef.colab import start
ctx = start()
```

Put the `animalclef/` folder in `MyDrive/MPV/` (so that `MyDrive/MPV/animalclef/animalclef/__init__.py` exists). No `pip install` is needed: the first cell puts the folder on the import path (an editable install is not picked up by an already-running Colab kernel). GPU dependencies (transformers==4.49.0, wildlife-datasets, wildlife-tools, LightGlue, opencv) are installed once per fresh runtime by notebook 00.

## Submissions

All submission CSVs live in one folder on Drive, **`MyDrive/MPV/submissions/`** (`ctx.submissions_dir`), together with the score log `submissions.csv` (name, description, public_score). Files are addressed by plain names:

```python
base = ctx.read_submission('submission8')                   # reads MPV/submissions/submission8.csv
ctx.save_submission(new, 'exp16_lizard_T40', 'lizard LightGlue T=40')   # checks order/prefixes, writes the CSV, adds a log row
ctx.set_score('exp16_lizard_T40', 0.391)                    # after you see the leaderboard
```

`save_submission` refuses a file whose rows differ from `sample_submission.csv`. One-time move: copy your old CSVs (`submission8.csv`, ...) and the repo's `submissions.csv` into that folder; `submission8` is the current best (0.37119). Nothing under `/content` is needed any more.

Reproduce the best submission on CPU and check it against the file that scored 0.37119:

```
python scripts/make_submission.py --root /content/animal-clef-2026 --cache /content/drive/MyDrive/MPV/animalclef_cache \
       --name best_config --compare submission8
```
`ARI(new, old) = 1.0000` for a species means the clustering is identical to the old file. Anything below 1 points to a config value that must be corrected (the turtle threshold 0.764 is approximate).

## Cache (Drive: `MPV/animalclef_cache`)

| File | Content |
|---|---|
| `<model>_<species>_<tag>.npy` | L2-normalised global features, squashed square input |
| `lg_<species>_<tag>.pkl` | `{(i, j): (matches, inliers)}` for candidate pairs inside the set (top-15 MiewID neighbours) |
| `lg_<species>_testgallery.pkl` | `{(q, nq + g): (matches, inliers)}` test image q vs train image g |
| `manifests/<species>_<tag>.csv` | image_id order of that set; written by `export_features.py` |

(The cache and the submissions are sibling folders: `MPV/animalclef_cache/` and `MPV/submissions/`.)

Row i of an array is row i of its manifest. `ctx.rows()` checks the manifest against the tag and fails if they disagree.

## Experiment map

| Journal | Notebook / module | Status |
|---|---|---|
| 0 starter baseline (0.194) | `archive/exp00_*` | superseded |
| 1 Optuna eps (0.207) | `archive/exp01_*` | superseded |
| 2 clustering + orientation + fusion (0.303) | `notebooks/exp02_*`, `cluster.py` | live |
| 3 retrieval diagnostic | `evaluate.retrieval_diag`, `archive/exp03_*` | done |
| 4 turtle temporal validation | `data.turtle_temporal`, `archive/exp04_*` | done |
| 5 similarity quantiles | `archive/exp05_*` | done |
| 6 gallery with global embeddings (0.28) | `archive/exp06_*` | rejected |
| 7 lizard complete linkage (0.304) | `archive/exp07_*`, config | placeholder |
| 8 letterbox padding | `archive/exp08_*` | negative |
| 9-10 LightGlue fusion lynx (0.352), salamander (0.371) | `notebooks/exp09_*`, `matching.py`, `cluster.fused_distance` | live |
| 11-12 diagnostics, candidate recall, hard pairs | `evaluate.py`, `archive/exp11_12_*` | done |
| 12-13 gallery with LightGlue (0.3699 / 0.37122) | `notebooks/exp12_*`, `cluster.gallery_labels` | optional |
| 14 spot constellation | `archive/exp14_*` | negative |
| 15 orientation inside the fusion (open) | `notebooks/exp15_*` | to run |
| 16 lizard LightGlue on all pairs (open) | `notebooks/exp16_*` | to run |

## Known issue found by the refactor

In the original notebook `orient_groups(sub_ds, s)` was called with swapped arguments in the lynx LightGlue cells (and the letterbox study). It silently returned `None`, so the orientation constraint was **not** applied there. The 0.35161 lynx result is therefore an unconstrained one. `orient_groups` now raises a `TypeError`; Experiment 15 tests the constraint properly.
