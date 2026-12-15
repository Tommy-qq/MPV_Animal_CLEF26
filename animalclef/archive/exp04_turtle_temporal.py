"""Experiment 4: temporal validation for turtles. Now data.turtle_temporal.

Verbatim cells 51-56 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 51 [markdown] ========
# # improvement 4 (turtle focus)

# ======== original cell 52 [markdown] ========
# temporal folds

# ======== original cell 53 [code] ========
TURTLE, TQ, NB = 'SeaTurtleID2022', 600, 3      # NB blocks of >= TQ images, newest first

tm = meta[(meta.dataset == TURTLE) & (meta.split == 'train')].copy()
tm['d'] = pd.to_datetime(tm['date'])
per_day = tm.groupby('d').size().sort_index(ascending=False)
block_of_day, b, cnt = {}, 0, 0
for d, c in per_day.items():                      # walk back in time, closing a block at >= TQ images
    block_of_day[d] = b; cnt += c
    if cnt >= TQ:
        b += 1; cnt = 0
        if b == NB: break
tm = tm[tm['d'].isin(block_of_day)]
tm['block'] = tm['d'].map(block_of_day)

tv_ds   = full.get_subset(pd.Series(meta.index.isin(tm.index), index=meta.index))
tv_meta = tv_ds.metadata
tv_ids  = tv_meta['identity'].values
tv_blk  = pd.to_datetime(tv_meta['date']).map(block_of_day).values
tv_idx  = [np.where(tv_blk == b)[0] for b in range(NB)]
TV_TAG  = f'tv_Q{TQ}_B{NB}'

all_t = meta[(meta.dataset == TURTLE) & (meta.split == 'train')]
rows = []
for b in range(NB):
    q = tm[tm.block == b]
    older = set(all_t.loc[pd.to_datetime(all_t['date']) < q['d'].min(), 'identity'])
    rows.append(dict(block=b, images=len(q), dates=q.d.nunique(), start=q.d.min().date(), end=q.d.max().date(),
                     identities=q.identity.nunique(), share_of_known_ids=round(q.identity.isin(older).mean(), 3)))
print(pd.DataFrame(rows))

# ======== original cell 54 [markdown] ========
# retune and compare with the old configuration

# ======== original cell 55 [code] ========
N_TRIALS = 80
tv_D = {m: get_D(m, TURTLE, TV_TAG, tv_ds) for m in ['megadescriptor', 'miewid', 'fusion']}   # embeds ~1,800 images per model, cached

def block_ari(mk, p):
    return [adjusted_rand_score(tv_ids[i], cluster2(tv_D[mk][np.ix_(i, i)], p)) for i in tv_idx]

tv_results = {}   # model -> (mean ARI, params, per-block ARI)
for mk in tv_D:
    def objective(trial):
        p = suggest_params(trial, TURTLE)
        a = block_ari(mk, p)
        trial.set_user_attr('p', p); trial.set_user_attr('per_block', a)
        return float(np.mean(a))
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    tv_results[mk] = (study.best_value, study.best_trial.user_attrs['p'], study.best_trial.user_attrs['per_block'])

rows = []
for mk in tv_D:
    old_ari, old_p = results2[mk][TURTLE]
    new_ari, new_p, per_b = tv_results[mk]
    rows.append(dict(model=mk, old_random_val=round(old_ari, 3),
                     old_config_on_temporal=round(float(np.mean(block_ari(mk, old_p))), 3),
                     retuned_temporal=round(new_ari, 3), per_block=[round(x, 3) for x in per_b],
                     old_config=old_p, new_config=new_p))
print(pd.DataFrame(rows).to_string(index=False))

# ======== original cell 56 [code] ========
tv_best = max(tv_results, key=lambda m: tv_results[m][0])
OVERRIDE = {TURTLE: (tv_best, tv_results[tv_best][1])}
LIZARD = ('miewid', {'method': 'dbscan', 'eps': 0.24, 'orient': False})

sample = pd.read_csv(f'{ROOT}/sample_submission.csv')
parts = []
for s in SPECIES:
    if s in OVERRIDE:
        mk, p = OVERRIDE[s]
    elif s in VAL_SPECIES:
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
sub.to_csv('/content/submission3.csv', index=False)
vc = sub[sub.cluster.str.contains('SeaTurtle')].cluster.value_counts()
print('turtle clusters:', len(vc), 'singletons:', int((vc == 1).sum()), 'largest:', vc.head(3).tolist())
