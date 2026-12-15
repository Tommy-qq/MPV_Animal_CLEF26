"""Experiments 11-12: false-pair diagnostic, candidate recall, hard pairs.

Verbatim cells 88-93 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 88 [markdown] ========
# # 10 lightglue without salamander background

# ======== original cell 89 [code] ========
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

s = 'SalamanderID2025'
USE_ORIENT = False
sub_ds, tag = train_subset(s)
ids = sub_ds.metadata['identity'].values

kps = extract_kp(sub_ds)

res = pickle.load(open(f'{CACHE}/lg_{s}_{tag}.pkl', 'rb'))

D = get_D('miewid', s, tag, sub_ds)
if USE_ORIENT and ORIENT_GROUP.get(s):
    D = apply_constraint(D, orient_groups(sub_ds, s))

pairs = candidate_pairs(D, K=15)
print(len(sub_ds), 'images,', len(pairs), 'candidate pairs')

same = np.array([ids[i] == ids[j] for i, j in pairs])
ninl = np.array([res[p][1] for p in pairs])

INL = lg_matrix(len(sub_ds), res)
def fused(alpha, cap):
    Df = np.clip(D - alpha * np.clip(INL / cap, 0, 1), 0, None); np.fill_diagonal(Df, 0); return Df


n = len(ids); iu = np.triu_indices(n, 1)
y = (ids[iu[0]] == ids[iu[1]]).astype(int)

# ======== original cell 90 [code] ========


def lab_for(method, cap, alpha, thr):
    Z = linkage(squareform(fused(alpha, cap), checks=False), method=method)
    return fcluster(Z, thr, criterion='distance')

# ---- A) pair-level errors: baseline (MiewID only) vs fused best ----
lab_b = lab_for('complete', 120, 0.0, 0.35)
lab_f = lab_for('average', 120, 0.3, 0.20)
sb = lab_b[iu[0]] == lab_b[iu[1]]; sf = lab_f[iu[0]] == lab_f[iu[1]]
for name, sm in [('baseline', sb), ('fused', sf)]:
    TP = (sm & (y == 1)).sum(); FP = (sm & (y == 0)).sum(); FN = (~sm & (y == 1)).sum()
    print(f'{name:9s} TP {TP:5d}  false merges {FP:5d}  false splits {FN:5d}  '
          f'precision {TP/(TP+FP):.3f}  recall {TP/(TP+FN):.3f}')
new = sf & ~sb
print('pairs newly merged by LightGlue fusion:  true', (new & (y == 1)).sum(), ' false', (new & (y == 0)).sum())

# ---- B) do the false high-inlier pairs come from shared scenes? ----
md = sub_ds.metadata
col = next((c for c in ['date', 'timestamp', 'session'] if c in md.columns), None)
print('metadata columns:', list(md.columns), '-> using', col)
if col:
    v = md[col].astype(str).values
    sd = np.array([v[i] == v[j] for i, j in pairs])
    hi = ninl >= 80
    print(f'same {col} among candidate pairs:  all {sd.mean():.2f} | high-inlier TRUE {sd[hi & same].mean():.2f} '
          f'| high-inlier FALSE {sd[hi & ~same].mean():.2f}')

# ---- C) look at the matches ----
def load_resized(ds, j, max_side=1024):
    old = getattr(ds, 'transform', None); ds.transform = None
    img = ds[j][0].convert('RGB'); ds.transform = old
    w, h = img.size; s = max_side / max(w, h)
    return img.resize((round(w * s), round(h * s))) if s < 1 else img

@torch.no_grad()
def show_pair(ax, i, j, title):
    m = matcher({'image0': kps[i], 'image1': kps[j]})
    f0, f1, m = [rbd(x) for x in (kps[i], kps[j], m)]
    idx = m['matches']
    p0 = f0['keypoints'][idx[:, 0]].cpu().numpy(); p1 = f1['keypoints'][idx[:, 1]].cpu().numpy()
    a, b = load_resized(sub_ds, i), load_resized(sub_ds, j)
    canvas = np.zeros((max(a.height, b.height), a.width + b.width, 3), dtype=np.uint8)
    canvas[:a.height, :a.width] = np.array(a); canvas[:b.height, a.width:] = np.array(b)
    ax.imshow(canvas)
    for k in np.random.RandomState(0).choice(len(p0), min(60, len(p0)), replace=False):
        ax.plot([p0[k, 0], p1[k, 0] + a.width], [p0[k, 1], p1[k, 1]], lw=.6)
    ax.set_title(title, fontsize=8); ax.axis('off')

P = np.array(pairs)
false_idx = np.where(~same & (ninl >= 80))[0]
true_idx = np.where(same & (ninl >= 80))[0]
rng = np.random.RandomState(1)
pick_f = rng.choice(false_idx, min(6, len(false_idx)), replace=False)
pick_t = rng.choice(true_idx, min(6, len(true_idx)), replace=False)
fig, axs = plt.subplots(4, 3, figsize=(18, 20))
for ax, k in zip(axs.flat[:6], pick_f): show_pair(ax, *P[k], f'FALSE pair, {ninl[k]} inliers')
for ax, k in zip(axs.flat[6:], pick_t): show_pair(ax, *P[k], f'TRUE pair, {ninl[k]} inliers')
plt.tight_layout(); plt.show()

# ======== original cell 91 [code] ========
D_all = D.copy(); np.fill_diagonal(D_all, np.inf)
order = np.argsort(D_all, axis=1)
true_total = y.sum()
for K in [15, 30, 60, 120, 250 , 300 , 350, 400 , 500 , 600 , 800]:
    cand = {(min(i, j), max(i, j)) for i in range(n) for j in order[i, :K]}
    hit = sum(1 for (i, j) in cand if ids[i] == ids[j])
    print(f'K={K:4d}: candidate pairs {len(cand):7d}  recall of true pairs {hit / true_total:.3f}')

# ======== original cell 92 [code] ========
Dm = get_D('megadescriptor', s, tag, sub_ds)          # cached features
dates = sub_ds.metadata['date'].astype(str).values
dates_ok = sub_ds.metadata['date'].notna().values
same_date = (dates[:, None] == dates[None, :]) & dates_ok[:, None] & dates_ok[None, :]
np.fill_diagonal(same_date, False)

def topk_pairs(Dx, K):
    Dx = Dx.copy(); np.fill_diagonal(Dx, np.inf)
    o = np.argsort(Dx, axis=1)[:, :K]
    return {(min(i, j), max(i, j)) for i in range(n) for j in o[i]}

true_pairs = {(i, j) for i, j in zip(iu[0][y == 1], iu[1][y == 1])}
sd_pairs = {(i, j) for i, j in zip(*np.where(np.triu(same_date, 1)))}

sets = {
    'MiewID top-15': topk_pairs(D, 15),
    'MegaDescriptor top-15': topk_pairs(Dm, 15),
    'same date': sd_pairs,
}
sets['MiewID15 + Mega15'] = sets['MiewID top-15'] | sets['MegaDescriptor top-15']
sets['MiewID15 + same date'] = sets['MiewID top-15'] | sd_pairs
sets['all three'] = sets['MiewID15 + Mega15'] | sd_pairs

print('true pairs:', len(true_pairs), '| share of true pairs on the same date:',
      round(len(true_pairs & sd_pairs) / len(true_pairs), 3))
for name, st in sets.items():
    print(f'{name:24s} pairs {len(st):7d}  recall {len(st & true_pairs) / len(true_pairs):.3f}')

# ======== original cell 93 [code] ========
rng = np.random.RandomState(0)
cand_all = sets['all three']
hard_true = sorted(true_pairs - cand_all)
sample_h = [hard_true[k] for k in rng.choice(len(hard_true), 300, replace=False)]

sample_f = []
while len(sample_f) < 3000:
    i, j = sorted(rng.choice(n, 2, replace=False))
    if ids[i] != ids[j] and (i, j) not in cand_all:
        sample_f.append((i, j))

res_h = score_pairs(kps, sample_h); res_f = score_pairs(kps, sample_f)
inl_h = np.array([v[1] for v in res_h.values()]); inl_f = np.array([v[1] for v in res_f.values()])

n_noncand_false = n * (n - 1) // 2 - len(cand_all) - len(hard_true)
print('hard true pairs:', len(hard_true), '| random non-candidate false pairs available:', n_noncand_false)
for t in [30, 50, 80, 120]:
    fh, ff = (inl_h >= t).mean(), (inl_f >= t).mean()
    tp, fp = fh * len(hard_true), ff * n_noncand_false
    print(f'>= {t:3d} inliers: hard true found {fh:.3f} | random false {ff:.4f} | '
          f'expected exhaustive-match gain: +{tp:.0f} true pairs, +{fp:.0f} false pairs  (precision {tp/(tp+fp+1e-9):.2f})')
