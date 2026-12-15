"""Experiment 5: test-to-train vs train-to-train similarity quantiles.

Verbatim cells 57-58 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 57 [code] ========
def nn_sim(Fq, Fg, exclude_self=False):
    S = Fq @ Fg.T
    if exclude_self: np.fill_diagonal(S, -np.inf)
    return S.max(1)

qs = [0.1, 0.25, 0.5, 0.75, 0.9]
rows = []
for s in ['LynxID2025', 'SalamanderID2025']:
    ds_tr, tag = train_subset(s)                                  # from Cell 10
    Ftr = get_features('miewid', s, tag, ds_tr)                   # cached
    Fte = get_features('miewid', s, 'test', test_ds[s])           # cached
    for name, v in [('train -> other train', nn_sim(Ftr, Ftr, True)),
                    ('test -> train',        nn_sim(Fte, Ftr)),
                    ('test -> other test',   nn_sim(Fte, Fte, True))]:
        rows.append(dict(species=s, comparison=name, **{f'q{int(q*100)}': round(float(np.quantile(v, q)), 3) for q in qs}))
print(pd.DataFrame(rows).to_string(index=False))

# ======== original cell 58 [markdown] ========
# **Result : declined, no improvement**
