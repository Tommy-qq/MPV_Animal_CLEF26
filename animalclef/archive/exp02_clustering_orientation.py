"""Experiment 2: average/complete/HDBSCAN + orientation + fusion. Score 0.303. Now notebooks/exp02_*.ipynb + cluster.py.

Verbatim cells 40-46 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 40 [markdown] ========
# # improvement 2 (reuse embeddings)

# ======== original cell 41 [markdown] ========
# clustering methods and orientation constraints

# ======== original cell 42 [code] ========
from sklearn.cluster import AgglomerativeClustering, HDBSCAN   # needs scikit-learn >= 1.3

PENALTY = 2.0   # above any threshold, so such pairs are never merged
ORIENT_GROUP = {   # orientation -> group id; -1 = unconstrained
    'LynxID2025':       lambda o: {'left': 0, 'right': 1}.get(o, -1),
    'SalamanderID2025': lambda o: {'top': 0, 'right': 1}.get(o, -1),
}

def orient_groups(species, orient):
    f = ORIENT_GROUP.get(species)
    return None if f is None else np.array([f(o) for o in orient])

def apply_constraint(D, g):
    if g is None: return D
    bad = (g[:, None] >= 0) & (g[None, :] >= 0) & (g[:, None] != g[None, :])
    D = D.copy(); D[bad] = PENALTY
    return D

def cluster2(D, p):
    m = p['method']
    if m == 'dbscan':
        return relabel_negatives(DBSCAN(eps=p['eps'], metric='precomputed', min_samples=2).fit(D).labels_)
    if m == 'hdbscan':
        lab = HDBSCAN(metric='precomputed', min_cluster_size=2, min_samples=p['min_samples'],
                      cluster_selection_method=p['select'], copy=True).fit(D).labels_
        return relabel_negatives(lab)
    return AgglomerativeClustering(n_clusters=None, metric='precomputed', linkage=m,
                                   distance_threshold=p['thr']).fit(D).labels_

def suggest_params(trial, s):
    p = {'method': trial.suggest_categorical(f'method_{s}', ['average', 'complete', 'hdbscan'])}
    p['orient'] = trial.suggest_categorical(f'orient_{s}', [True, False]) if s in ORIENT_GROUP else False
    if p['method'] == 'hdbscan':
        p['min_samples'] = trial.suggest_int(f'ms_{s}', 1, 3)
        p['select'] = trial.suggest_categorical(f'sel_{s}', ['eom', 'leaf'])
    else:
        p['thr'] = trial.suggest_float(f'thr_{s}', 0.05, 1.0)
    return p

def get_D(model_key, species, tag, ds):   # 'fusion' = mean of both models' distances
    if model_key == 'fusion':
        return (cosine_dist(get_features('megadescriptor', species, tag, ds)) +
                cosine_dist(get_features('miewid', species, tag, ds))) / 2
    return cosine_dist(get_features(model_key, species, tag, ds))

# ======== original cell 43 [markdown] ========
# three studies (MegaDescriptor, MiewID, fusion)

# ======== original cell 44 [code] ========
N_TRIALS = 80
results2 = {}   # model_key -> {species: (val ARI, params)}

for model_key in ['megadescriptor', 'miewid', 'fusion']:
    D, Dc, y = {}, {}, {}
    for s in VAL_SPECIES:
        D[s] = get_D(model_key, s, VAL_TAG[s], val_ds[s])
        Dc[s] = apply_constraint(D[s], orient_groups(s, val_ds[s].metadata['orientation'].values))
        y[s] = val_ds[s].metadata['identity'].values

    def objective(trial):
        aris = []
        for s in VAL_SPECIES:
            p = suggest_params(trial, s)
            a = adjusted_rand_score(y[s], cluster2(Dc[s] if p['orient'] else D[s], p))
            trial.set_user_attr(f'ari_{s}', a); trial.set_user_attr(f'p_{s}', p); aris.append(a)
        return float(np.mean(aris))

    study = optuna.create_study(direction='maximize', study_name=model_key,
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    results2[model_key] = {}
    for s in VAL_SPECIES:   # species are independent, so take each species' best trial
        t = max(study.trials, key=lambda t: t.user_attrs[f'ari_{s}'])
        results2[model_key][s] = (t.user_attrs[f'ari_{s}'], t.user_attrs[f'p_{s}'])

for s in VAL_SPECIES:
    print(s)
    for m in results2:
        a, p = results2[m][s]; print(f'  {m:15s} ARI {a:.3f}  {p}')

# ======== original cell 45 [markdown] ========
# submission with diagnostics

# ======== original cell 46 [code] ========
LIZARD = ('miewid', {'method': 'dbscan', 'eps': 0.24, 'orient': False})   # no train labels: keep the starter setting
sample = pd.read_csv(f'{ROOT}/sample_submission.csv')
parts = []
for s in SPECIES:
    if s in VAL_SPECIES:
        mk = max(results2, key=lambda m: results2[m][s][0]); p = results2[mk][s][1]
    else:
        mk, p = LIZARD
    print(f'{s}: {mk} {p}')
    D = get_D(mk, s, 'test', test_ds[s])
    if p['orient']:
        D = apply_constraint(D, orient_groups(s, test_ds[s].metadata['orientation'].values))
    labels = cluster2(D, p)
    parts.append(pd.DataFrame({'image_id': test_ds[s].metadata['image_id'].values,
                               'cluster': [f'cluster_{s}_{c}' for c in labels]}))

sub = pd.concat(parts).set_index('image_id').loc[sample['image_id']].reset_index()
assert len(sub) == len(sample)
assert (sub.cluster.str.rsplit('_', n=1).str[0] == sample.cluster.str.rsplit('_', n=1).str[0]).all()
sub.to_csv('/content/submission2.csv', index=False)

sp = sub.cluster.str.rsplit('_', n=1).str[0]
diag = {}
for name, g in sub.groupby(sp):
    vc = g.cluster.value_counts()
    diag[name] = dict(images=len(g), clusters=len(vc), singletons=int((vc == 1).sum()), largest=vc.head(3).tolist())
print(pd.DataFrame(diag).T)
