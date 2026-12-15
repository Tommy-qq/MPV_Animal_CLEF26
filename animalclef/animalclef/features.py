"""Global descriptors (GPU, Colab). Heavy imports happen inside the functions, so
`import animalclef.features` works on a CPU machine without torch."""
from __future__ import annotations

import numpy as np

from . import config as C

_models: dict = {}


def get_model(key: str):
    """MegaDescriptor-L-384 (timm) or MiewID-msv3 (transformers), loaded once."""
    if key not in _models:
        if key == "megadescriptor":
            import timm
            _models[key] = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", pretrained=True).eval()
        elif key == "miewid":
            from transformers import AutoModel
            _models[key] = AutoModel.from_pretrained("conservationxlabs/miewid-msv3", trust_remote_code=True)
        else:
            raise KeyError(key)
    return _models[key]


def embed(ds, model_key: str, device: str = "cuda", batch: int = 32) -> np.ndarray:
    """L2-normalised features of a wildlife_datasets dataset. Images are squashed to a
    square (Experiment 8 showed that letterboxing is worse) and ImageNet-normalised."""
    import torchvision.transforms as T
    from wildlife_tools.features import DeepFeatures
    size = C.MODELS[model_key]
    ds.set_transform(T.Compose([T.Resize((size, size)), T.ToTensor(),
                                T.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD)]))
    F = DeepFeatures(model=get_model(model_key), device=device, batch_size=batch)(ds).features
    return F / np.linalg.norm(F, axis=1, keepdims=True)


def get_features(cache, model_key: str, species: str, tag: str, ds, device="cuda", batch=32):
    """Cached features; computes (and stores, with a manifest) when missing."""
    if cache.has_features(model_key, species, tag):
        return cache.load_features(model_key, species, tag)
    F = embed(ds, model_key, device, batch)
    cache.save_features(model_key, species, tag, F)
    cache.write_manifest(species, tag, ds.metadata["image_id"].values)
    return F
