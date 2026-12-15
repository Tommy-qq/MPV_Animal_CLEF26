"""Experiment 6: gallery assignment with global embeddings. REJECTED (0.28).

Verbatim cells 59-66 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 59 [markdown] ========
# # improvement 5
# (gallery assisted method, focus on salamanders)

# ======== original cell 60 [markdown] ========
# folds and the gallery-assisted method

# ======== original cell 61 [code] ========
S_NAME, K_FOLDS = 'SalamanderID2025', 3

DIAG_CAP_PER_ID = {'SeaTurtleID2022': 15}           # images per identity cap; species not listed use all

def train_subset(s):
    m = meta[(meta.dataset == s) & (meta.split == 'train')]
    cap = DIAG_CAP_PER_ID.get(s)
    if cap: m = m.sample(frac=1, random_state=SEED).groupby('identity').head(cap)
    mask = pd.Series(meta.index.isin(m.index), index=meta.index)
    return full.get_subset(mask), (f'train_cap{cap}' if cap else 'train')

sal_ds, sal_tag = train_subset(S_NAME)                  # all 1,388 train images
sal_meta = sal_ds.metadata
sal_ids  = sal_meta['identity'].values
sal_grp  = orient_groups(S_NAME, sal_meta['orientation'].values)
Fsal     = get_features('miewid', S_NAME, sal_tag, sal_ds)      # cached

# random 3-fold split: queries = 1/3, gallery = 2/3 -> same 1:2 ratio as test (689) vs train (1,388)
fold_of = np.random.default_rng(SEED).permutation(len(sal_ids)) % K_FOLDS
folds = [(np.where(fold_of != k)[0], np.where(fold_of == k)[0]) for k in range(K_FOLDS)]   # (gallery, query)
for gi, qi in folds:
    print(f'queries {len(qi)}, gallery {len(gi)}, share of queries whose identity is in the gallery: {np.isin(sal_ids[qi], sal_ids[gi]).mean():.2f}')

def gallery_cluster(Fq, gq, Fg, ids_g, gg, p, params):
    """Assign each query to its best known identity if close enough, then cluster the rest."""
    nq = len(Fq)
    S = Fq @ Fg.T
    if params['orient']:
        bad = (gq[:, None] >= 0) & (gg[None, :] >= 0) & (gq[:, None] != gg[None, :])
        S = np.where(bad, -1.0, S)
    uid, inv = np.unique(ids_g, return_inverse=True)
    order = np.argsort(inv, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
    idmax = np.maximum.reduceat(S[:, order], starts, axis=1)            # best match per known identity
    best = idmax.argmax(1); s1 = idmax[np.arange(nq), best]
    s2 = np.partition(idmax, -2, axis=1)[:, -2] if idmax.shape[1] > 1 else np.full(nq, -1.0)
    assign = ((1 - s1) <= params['tau']) & ((s1 - s2) >= params['margin'])   # close enough and clearly ahead of runner-up
    labels = np.empty(nq, dtype=object)
    labels[assign] = [f'k{uid[b]}' for b in best[assign]]
    rest = np.where(~assign)[0]
    if len(rest) < 4:
        labels[rest] = [f'n{i}' for i in rest]
    else:
        Dq = cosine_dist(Fq[rest])
        if params['orient']: Dq = apply_constraint(Dq, gq[rest])
        labels[rest] = [f'n{c}' for c in cluster2(Dq, p)]
    return labels

# ======== original cell 62 [markdown] ========
# three-way comparison on the same folds

# ======== original cell 63 [code] ========
N_TRIALS = 100

def unsup_folds(p):
    out = []
    for gi, qi in folds:
        D = cosine_dist(Fsal[qi])
        if p['orient']: D = apply_constraint(D, sal_grp[qi])
        out.append(adjusted_rand_score(sal_ids[qi], cluster2(D, p)))
    return out

def unsup_obj(trial):
    p = suggest_params(trial, S_NAME); a = unsup_folds(p)
    trial.set_user_attr('p', p); trial.set_user_attr('per_fold', a)
    return float(np.mean(a))

def gal_obj(trial):
    p = suggest_params(trial, S_NAME)
    prm = dict(orient=p['orient'], tau=trial.suggest_float('tau', 0.0, 0.6), margin=trial.suggest_float('margin', 0.0, 0.1))
    a = [adjusted_rand_score(sal_ids[qi], gallery_cluster(Fsal[qi], sal_grp[qi], Fsal[gi], sal_ids[gi], sal_grp[gi], p, prm))
         for gi, qi in folds]
    trial.set_user_attr('p', p); trial.set_user_attr('params', prm); trial.set_user_attr('per_fold', a)
    return float(np.mean(a))

def run(obj):
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_TRIALS, show_progress_bar=True); return st

old_p = results2['miewid'][S_NAME][1]
old_a = unsup_folds(old_p)
unsup_study, gal_study = run(unsup_obj), run(gal_obj)

print('Exp. 2 configuration, unsupervised   :', np.round(old_a, 3), 'mean', round(float(np.mean(old_a)), 3))
print('retuned, unsupervised                :', np.round(unsup_study.best_trial.user_attrs['per_fold'], 3), 'mean', round(unsup_study.best_value, 3), unsup_study.best_trial.user_attrs['p'])
print('gallery-assisted                     :', np.round(gal_study.best_trial.user_attrs['per_fold'], 3), 'mean', round(gal_study.best_value, 3))
print('   clustering', gal_study.best_trial.user_attrs['p'], '| matching', gal_study.best_trial.user_attrs['params'])

# how does the matching behave?
bp, bprm = gal_study.best_trial.user_attrs['p'], gal_study.best_trial.user_attrs['params']
for gi, qi in folds:
    lab = gallery_cluster(Fsal[qi], sal_grp[qi], Fsal[gi], sal_ids[gi], sal_grp[gi], bp, bprm)
    a = np.array([str(l).startswith('k') for l in lab])
    prec = np.mean([l == f'k{t}' for l, t in zip(lab[a], sal_ids[qi][a])]) if a.any() else float('nan')
    print(f'assigned to a known identity: {a.mean():.2f} of queries, correct for {prec:.2f} of those')

# ======== original cell 64 [markdown] ========
# apply to the test set (only salamander changes)

# ======== original cell 65 [code] ========
use_gallery = gal_study.best_value >= unsup_study.best_value
print('using gallery assistance:', use_gallery)

Fte  = get_features('miewid', S_NAME, 'test', test_ds[S_NAME])             # cached
te_m = test_ds[S_NAME].metadata
gte  = orient_groups(S_NAME, te_m['orientation'].values)
if use_gallery:
    lab = gallery_cluster(Fte, gte, Fsal, sal_ids, sal_grp, bp, bprm)      # real gallery = all train images
else:
    p = unsup_study.best_trial.user_attrs['p']
    D = cosine_dist(Fte); D = apply_constraint(D, gte) if p['orient'] else D
    lab = cluster2(D, p)

codes, _ = pd.factorize(lab)
new_lab = pd.Series([f'cluster_{S_NAME}_{c}' for c in codes], index=te_m['image_id'].values)

base = pd.read_csv('/content/submission3.csv').set_index('image_id')        # all other species stay as they were
base.loc[new_lab.index, 'cluster'] = new_lab.values
sub4 = base.reset_index()

sample = pd.read_csv(f'{ROOT}/sample_submission.csv')
assert len(sub4) == len(sample) and (sub4.image_id.values == sample.image_id.values).all()
assert (sub4.cluster.str.rsplit('_', n=1).str[0] == sample.cluster.str.rsplit('_', n=1).str[0]).all()
sub4.to_csv('/content/submission4.csv', index=False)
vc = new_lab.value_counts()
print('salamander test clusters:', len(vc), 'singletons:', int((vc == 1).sum()), 'largest:', vc.head(3).tolist())

# ======== original cell 66 [markdown] ========
# **Result: rejected, score fell**
