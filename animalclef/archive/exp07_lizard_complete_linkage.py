"""Experiment 7: lizard complete linkage on MiewID (0.36). Score +0.002, kept as placeholder.

Verbatim cells 67-69 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 67 [markdown] ========
# # Improvement 6

# ======== original cell 68 [code] ========
from sklearn.cluster import AgglomerativeClustering
import numpy as np, pandas as pd

SP = 'TexasHornedLizards'
base = pd.read_csv('/content/submission3.csv')          # best so far (0.30297)
sample = pd.read_csv(f'{ROOT}/sample_submission.csv')



# lizard test distances, MiewID. Use the same tag/ds as in the final-submission cell
D = get_D('miewid', SP, 'test', test_ds[SP])               # adjust the tag if your final cell uses another
iu = np.triu_indices_from(D, k=1)
print('pair distance quantiles:', np.round(np.quantile(D[iu], [.001, .01, .05, .25, .5]), 3))

def lizard_clusters(thr, linkage='complete'):
    return AgglomerativeClustering(n_clusters=None, metric='precomputed', linkage=linkage,
                                   distance_threshold=thr).fit_predict(D)

for thr in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
    lab = lizard_clusters(thr)
    sz = np.bincount(lab)
    print(f'thr {thr:.2f}: clusters {len(sz)}, singletons {(sz==1).sum()}, largest {sz.max()}')

THR = 0.45   # pick from the table above (aim for roughly 120-170 clusters out of 274 images)
THR = 0.36
lab = lizard_clusters(THR)

# lizard rows in submission 3 are in the same order as the lizard rows of test_ds
mask = base['cluster'].str.startswith(f'cluster_{SP}').values
assert mask.sum() == len(lab), (mask.sum(), len(lab))
sub = base.copy()
sub.loc[mask, 'cluster'] = [f'cluster_{SP}_{c}' for c in lab]

ids_ds = test_ds[SP].metadata['image_id'].values
assert (base.loc[mask, 'image_id'].values == ids_ds).all(), 'order mismatch'

assert (sub['image_id'].values == sample['image_id'].values).all()
sub.to_csv('/content/submission5.csv', index=False)
print(sub.loc[mask, 'cluster'].nunique(), 'lizard clusters; other species unchanged:',
      (sub.loc[~mask, 'cluster'] == base.loc[~mask, 'cluster']).all())

# ======== original cell 69 [markdown] ========
# Result: tiny improvement (+0.002)
