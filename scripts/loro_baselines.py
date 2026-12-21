"""
Metadata-only baselines for the leave-one-region-out folds (same test vessels and length-matched subsets as train_loro.py).
Features: AIS length; AIS length + beam (+ L/B) from data/ais_dims_2024.csv. Random forest, class-balanced.
Note: these use exact AIS dimensions, an upper bound on what image-measured size could give.

Usage:
    venv/bin/python scripts/loro_baselines.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

CLASSES = ['Tanker', 'Cargo']
SEED = 42
meta = pd.read_csv('/Volumes/Machine Learning/chip_cache/meta.csv', dtype={'mmsi': str})
meta = meta[meta.label.isin(CLASSES)].copy()
meta['y'] = meta.label.map(CLASSES.index)
meta['lbin'] = (meta.length_m // 5).astype(int)   # 5 m bins for train balancing
meta['mbin'] = meta.length_m.round().astype(int)   # exact metre for test matching (AIS lengths cluster, e.g. 183 m)
dims = pd.read_csv('data/ais_dims_2024.csv', dtype={'mmsi': str}).set_index('mmsi')
meta['beam'] = meta.mmsi.map(dims['width'])
meta['LB'] = meta.length_m / meta.beam


def balance(df, keys):
    parts = []
    for _, g in df.groupby(keys):
        n = g.y.value_counts().reindex(range(2), fill_value=0).min()
        if n: parts += [g[g.y == c].sample(n, random_state=SEED) for c in range(2)]
    return pd.concat(parts)


print(f"{'holdout':11s} {'n_test':>6s} {'feat':14s} {'natural balAcc':>14s} {'matched balAcc':>14s}")
for ho in ['gulf', 'chesapeake', 'la', 'ny', 'puget']:
    tr = meta[meta.region != ho]
    te = meta[(meta.region == ho) & ~meta.mmsi.isin(set(tr.mmsi))]
    tm = balance(te, ['mbin'])
    for feats in (['length_m'], ['length_m', 'beam', 'LB']):
        a, b, c = tr.dropna(subset=feats), te.dropna(subset=feats), tm.dropna(subset=feats)
        rf = RandomForestClassifier(300, min_samples_leaf=20, class_weight='balanced', random_state=SEED, n_jobs=4)
        rf.fit(a[feats].values, a.y.values)
        print(f"{ho:11s} {len(b):6d} {'+'.join(f[:3] for f in feats):14s} "
              f"{balanced_accuracy_score(b.y, rf.predict(b[feats].values))*100:14.1f} "
              f"{balanced_accuracy_score(c.y, rf.predict(c[feats].values))*100:14.1f}")
