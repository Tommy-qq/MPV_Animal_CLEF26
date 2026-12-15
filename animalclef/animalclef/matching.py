"""Local feature matching with ALIKED + LightGlue (GPU, Colab) and the CPU helpers
around it (candidate lists, inlier matrices)."""
from __future__ import annotations

import numpy as np

from . import config as C


# ------------------------------------------------------------------ CPU helpers
def candidate_pairs(D: np.ndarray, k: int = C.LG_TOPK):
    """Union of every image's k nearest neighbours (i < j)."""
    nn = np.argsort(D, axis=1)[:, 1:k + 1]
    return sorted({(min(i, j), max(i, j)) for i in range(len(D)) for j in nn[i]})


def all_pairs(n: int):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def gallery_pairs(Dqg: np.ndarray, nq: int, k: int = C.LG_TOPK):
    """(query i, nq + gallery j) for the k nearest gallery images of every query."""
    nn = np.argsort(Dqg, axis=1)[:, :k]
    return [(q, nq + g) for q in range(len(Dqg)) for g in nn[q]]


def lg_matrix(n: int, res: dict, key: int = 1) -> np.ndarray:
    """Symmetric (n, n) matrix from {(i, j): (matches, inliers)}; key 1 = inliers."""
    M = np.zeros((n, n), dtype=np.float32)
    for (i, j), v in res.items():
        M[i, j] = M[j, i] = v[key]
    return M


def lg_gallery_matrix(nq: int, ng: int, res: dict, key: int = 1) -> np.ndarray:
    """(nq, ng) matrix from a test-vs-gallery result (gallery nodes are offset by nq)."""
    M = np.zeros((nq, ng), dtype=np.float32)
    for (q, gj), v in res.items():
        M[q, gj - nq] = v[key]
    return M


# ------------------------------------------------------------------ GPU matcher
class Matcher:
    """ALIKED keypoints + LightGlue matches + RANSAC inliers (Experiments 9-13)."""

    def __init__(self, device="cuda", max_keypoints=C.LG_MAX_KEYPOINTS):
        from lightglue import ALIKED, LightGlue
        self.device = device
        self.extractor = ALIKED(max_num_keypoints=max_keypoints).eval().to(device)
        self.matcher = LightGlue(features="aliked").eval().to(device)

    def extract(self, ds, max_side=C.LG_MAX_SIDE, crop=None):
        """Keypoints for every image of a dataset. crop=(h, w) keeps the central fraction
        (lizards: LG_LIZARD_CROP)."""
        import torch
        import torchvision.transforms as T
        to_t = T.ToTensor()
        old = getattr(ds, "transform", None)
        ds.transform = None
        out = []
        try:
            with torch.no_grad():
                for j in range(len(ds)):
                    img = ds[j][0].convert("RGB")
                    w, h = img.size
                    if crop:
                        l, t = round(w * (1 - crop[1]) / 2), round(h * (1 - crop[0]) / 2)
                        img = img.crop((l, t, w - l, h - t))
                        w, h = img.size
                    s = max_side / max(w, h)
                    if s < 1:
                        img = img.resize((round(w * s), round(h * s)))
                    out.append(self.extractor.extract(to_t(img).to(self.device)))
        finally:
            ds.transform = old
        return out

    def score_pairs(self, kps, pairs, ransac_px=C.LG_RANSAC_PX):
        """{(i, j): (matches, inliers)}; inliers from MAGSAC, falling back to RANSAC.
        Degenerate match sets count as 0 inliers."""
        import cv2
        import torch
        from lightglue.utils import rbd
        res = {}
        with torch.no_grad():
            for i, j in pairs:
                m = self.matcher({"image0": kps[i], "image1": kps[j]})
                f0, f1, m = [rbd(x) for x in (kps[i], kps[j], m)]
                idx = m["matches"]
                n, ninl = len(idx), 0
                if n >= 8:
                    p0 = f0["keypoints"][idx[:, 0]].cpu().numpy()
                    p1 = f1["keypoints"][idx[:, 1]].cpu().numpy()
                    for method, kw in [(cv2.USAC_MAGSAC, dict(ransacReprojThreshold=ransac_px, confidence=0.999, maxIters=10000)),
                                       (cv2.FM_RANSAC, dict(ransacReprojThreshold=ransac_px, confidence=0.999))]:
                        try:
                            _, mask = cv2.findFundamentalMat(p0, p1, method, **kw)
                            if mask is not None:
                                ninl = int(mask.sum())
                                break
                        except cv2.error:
                            continue
                res[(i, j)] = (n, ninl)
        return res
