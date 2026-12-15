"""Colab start (identical first cell in every notebook):

    from google.colab import drive; drive.mount('/content/drive')
    import sys; sys.path.insert(0, '/content/drive/MyDrive/MPV/animalclef')
    from animalclef.colab import start
    ctx = start()              # CPU notebooks
    ctx = start(deps="gpu")    # notebook 00 / anything that computes features or LightGlue

A Colab runtime forgets pip installs when it is recycled, so start() checks for the packages the
notebook needs and installs only the missing ones (nothing to do on a warm runtime).
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import subprocess
import sys

from .context import Ctx

DRIVE = "/content/drive/MyDrive/MPV"

# import name -> (pip requirement, optional pinned version). Colab already ships numpy/pandas/scipy/sklearn/torch/timm.
DEPS = {
    "cpu": {
        "optuna": ("optuna", None),
    },
    "gpu": {
        "optuna": ("optuna", None),
        "cv2": ("opencv-python-headless", None),
        "transformers": ("transformers==4.49.0", "4.49.0"),
        "wildlife_datasets": ("wildlife-datasets", None),
        "wildlife_tools": ("git+https://github.com/WildlifeDatasets/wildlife-tools", None),
        "lightglue": ("git+https://github.com/cvg/LightGlue.git", None),
    },
}


def missing_deps(deps: str = "cpu") -> list[str]:
    """pip requirements that are not importable (or have the wrong pinned version)."""
    need = []
    for mod, (req, pin) in DEPS.get(deps, {}).items():
        if importlib.util.find_spec(mod) is None:
            need.append(req)
        elif pin:
            try:
                if importlib.metadata.version(mod) != pin:
                    need.append(req)
            except importlib.metadata.PackageNotFoundError:
                pass
    return need


def ensure_deps(deps: str = "cpu") -> list[str]:
    """pip install whatever is missing; returns what was installed. Safe to call every time."""
    need = missing_deps(deps)
    if not need:
        return []
    print("installing:", ", ".join(need), flush=True)
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", *need], check=True)
    loaded = [m for m, (r, _) in DEPS[deps].items() if r in need and m in sys.modules]
    if loaded:
        print(f"NOTE: {loaded} were already imported in this runtime - restart it (Runtime > Restart session) and rerun this cell.")
    else:
        print("done. If Colab shows a 'restart session' warning about numpy, restart and rerun this cell (second run is instant).")
    return need


def start(root="/content/animal-clef-2026", cache=f"{DRIVE}/animalclef_cache",
          zip_path=f"{DRIVE}/animal-clef-26-zcu-fav.zip", device="cuda",
          submissions=f"{DRIVE}/submissions", deps: str | None = "cpu") -> Ctx:
    """Mount Drive, install missing packages (deps = "cpu" | "gpu" | None), unzip the data once per session, return a Ctx."""
    if deps:
        ensure_deps(deps)
    if not os.path.exists("/content/drive/MyDrive"):
        from google.colab import drive
        drive.mount("/content/drive")
    if not os.path.exists(f"{root}/metadata.csv"):
        os.makedirs(root, exist_ok=True)
        subprocess.run(["unzip", "-q", zip_path, "-d", root], check=True)
    return Ctx(root, cache, device, submissions)
