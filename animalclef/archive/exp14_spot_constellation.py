"""Experiment 14: yellow-spot constellation matching. NEGATIVE (dead end).

Verbatim cells 99-101 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 99 [markdown] ========
# # Focus - salamanders' yellow spots

# ======== original cell 100 [code] ========
import cv2
from sklearn.metrics import roc_auc_score

def spot_features(img_pil, max_side=512):
    img = np.array(img_pil.convert('RGB')); h, w = img.shape[:2]; sc = max_side / max(h, w)
    if sc < 1: img = cv2.resize(img, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] >= 12) & (hsv[..., 0] <= 40) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 110)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nl, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    dark = hsv[..., 2] < 70; H, W = img.shape[:2]; spots = []
    for k in range(1, nl):
        a = stats[k, cv2.CC_STAT_AREA]
        if a < 0.0004 * H * W: continue
        comp = (lab == k).astype(np.uint8)
        ring = (cv2.dilate(comp, np.ones((9, 9), np.uint8)) - comp).astype(bool)
        if dark[ring].mean() < 0.4: continue                 # yellow must sit on dark skin
        spots.append((a / (H * W), cent[k][0] / W, cent[k][1] / H))
    return np.array(spots).reshape(-1, 3), img

old = getattr(sub_ds, 'transform', None); sub_ds.transform = None
SP = [spot_features(sub_ds[j][0])[0] for j in range(len(sub_ds))]
sub_ds.transform = old

cnt = np.array([len(s_) for s_ in SP]); fr = np.array([s_[:, 0].sum() if len(s_) else 0 for s_ in SP])
print('spot count: mean', cnt.mean().round(1), ' median', np.median(cnt), ' 10-90%', np.percentile(cnt, [10, 90]))

eval_pairs = list(sample_h) + list(sample_f)
yy = np.r_[np.ones(len(sample_h)), np.zeros(len(sample_f))]
def auc(f): return roc_auc_score(yy, [f(i, j) for i, j in eval_pairs])
print('AUC hard-true vs random-false | count difference :', round(auc(lambda i, j: -abs(cnt[i] - cnt[j])), 3))
print('AUC hard-true vs random-false | yellow area ratio:',
      round(auc(lambda i, j: -abs(np.log((fr[i] + 1e-4) / (fr[j] + 1e-4)))), 3))

fig, axs = plt.subplots(2, 3, figsize=(15, 9)); sub_ds.transform = None
for ax, j in zip(axs.flat, np.random.RandomState(0).choice(len(sub_ds), 6, replace=False)):
    sp, im = spot_features(sub_ds[j][0]); ax.imshow(im)
    ax.scatter(sp[:, 1] * im.shape[1], sp[:, 2] * im.shape[0], s=120, facecolors='none', edgecolors='cyan')
    ax.set_title(f'{len(sp)} spots', fontsize=9); ax.axis('off')
sub_ds.transform = old; plt.tight_layout(); plt.show()

# ======== original cell 101 [code] ========
def spot_table(img_pil):
    sp, im = spot_features(img_pil)
    H, W = im.shape[:2]
    return sp[:, 1] * W + 1j * sp[:, 2] * H, np.sqrt(sp[:, 0] * H * W), max(H, W)

old = getattr(sub_ds, 'transform', None); sub_ds.transform = None
TAB = [spot_table(sub_ds[j][0]) for j in range(len(sub_ds))]
sub_ds.transform = old

def match_score(A, B, top=10, tol=0.04, smin=0.4, smax=2.5, rot_lim=None):
    zA, sA, _ = A; zB, sB, LB = B
    if len(zA) < 3 or len(zB) < 3: return 0
    ia = np.argsort(-sA)[:top]; ib = np.argsort(-sB)[:top]
    ai, aj = np.triu_indices(len(ia), 1)
    bk, bl = np.meshgrid(np.arange(len(ib)), np.arange(len(ib)), indexing='ij')
    keep = bk != bl; bk, bl = bk[keep], bl[keep]

    A1 = zA[ia][ai][:, None]; A2 = zA[ia][aj][:, None]            # (nAp, 1)
    B1 = zB[ib][bk][None, :]; B2 = zB[ib][bl][None, :]            # (1, nBp)
    sA1 = sA[ia][ai][:, None]; sA2 = sA[ia][aj][:, None]
    sB1 = sB[ib][bk][None, :]; sB2 = sB[ib][bl][None, :]

    with np.errstate(all='ignore'):
        sc = (B2 - B1) / (A2 - A1)                                # (nAp, nBp) rotation+scale
        t = B1 - sc * A1
        r1 = np.abs(sc) * sA1 / sB1                               # size consistency, first spot
        r2 = np.abs(sc) * sA2 / sB2                               # size consistency, second spot
        ok = (np.isfinite(sc) & (np.abs(sc) > smin) & (np.abs(sc) < smax)
              & (r1 > .55) & (r1 < 1.8) & (r2 > .55) & (r2 < 1.8))
        if rot_lim is not None:
            ang = np.angle(sc)
            ok &= (np.abs(ang) < rot_lim) | (np.abs(np.abs(ang) - np.pi) < rot_lim)
    if not ok.any(): return 0
    sc, t = sc[ok], t[ok]                                         # now 1-D hypotheses

    zt = zA[None, :] * sc[:, None] + t[:, None]                   # (H, nA)
    d = np.abs(zt[:, :, None] - zB[None, None, :])                # (H, nA, nB)
    ratio = (np.abs(sc)[:, None, None] * sA[None, :, None]) / sB[None, None, :]
    good = (d < tol * LB) & (ratio > .5) & (ratio < 2)
    return int(good.any(2).sum(1).max())

def sym_score(i, j, **kw): return max(match_score(TAB[i], TAB[j], **kw), match_score(TAB[j], TAB[i], **kw))

rs = np.random.RandomState(0)
sub_h = [sample_h[k] for k in rs.choice(len(sample_h), 150, replace=False)]
sub_f = [sample_f[k] for k in rs.choice(len(sample_f), 1500, replace=False)]
lab_ = np.r_[np.ones(len(sub_h)), np.zeros(len(sub_f))]

for tol, rot in [(0.04, None), (0.025, None), (0.015, None), (0.025, np.deg2rad(40)), (0.015, np.deg2rad(40))]:
    sh = np.array([sym_score(i, j, tol=tol, rot_lim=rot) for i, j in sub_h])
    sf = np.array([sym_score(i, j, tol=tol, rot_lim=rot) for i, j in sub_f])
    auc_ = roc_auc_score(lab_, np.r_[sh, sf])
    print(f'tol {tol:.3f} rot {"none" if rot is None else "+-40deg"}: AUC {auc_:.3f}')
    for t in [6, 8, 10, 12]:
        fh, ff = (sh >= t).mean(), (sf >= t).mean()
        print(f'    >= {t:2d}: hard true {fh:.3f}  random false {ff:.4f}  lift {fh/max(ff,1e-4):.1f}')
