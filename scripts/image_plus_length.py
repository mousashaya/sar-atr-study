"""
Does the SAR image add type information beyond the ship's true (AIS) length?
Development regions only (never reads nych). Vessel level, 5 classes, balanced accuracy.

For each held-out region R, a small combiner is trained on the other 4 regions' vessel tables and tested on R.
Each region's image features come from models that never saw that region (its own LORO test outputs).
Feature sets:
  length        : AIS length (median over the vessel's chips)
  image         : full-crop ViT vote fractions (seeds 0-2 pooled) + cutout CNN mean probs (5-seed ensemble)
                  + median image length + has-cutout flag
  length+image  : both
Combiners: class-balanced logistic regression (on standardized features) and random forest.
Usage: venv/bin/python scripts/image_plus_length.py
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']
REG = ['gulfeast', 'newengland', 'gulf', 'la', 'puget']
L = 'logs/ship_clip/'
df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False)
meta = pd.read_csv('data/clip_ships/cutout_meta.csv')
y = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in df.label])


def bal(t, p):
    return 100 * np.mean([np.mean(p[t == c] == c) for c in range(5) if (t == c).any()])


def table(r):
    frac = []
    for s in range(3):
        d = json.load(open(f'{L}label_{r}_ViT-B-16_s{s}.json')); ti = np.array(d['test_idx'])
        oh = np.eye(5)[np.array(d['test']['linear_probe']['pred'])]
        frac.append(pd.DataFrame(oh, index=df.mmsi.values[ti]).groupby(level=0).mean())
    vf = sum(frac) / 3; vf.columns = [f'vit{c}' for c in range(5)]
    base = pd.DataFrame({'m': df.mmsi.values[ti], 't': y[ti], 'len': df.length_m.values[ti]}).groupby('m').agg(
        t=('t', 'first'), len=('len', 'median'))
    runs = [np.load(f'{L}cutout_ship_{r}_s{s}_probs.npz') for s in range(5)]
    te = runs[0]['test_idx']; pr = np.mean([x['probs'] for x in runs], 0)
    cp = pd.DataFrame(pr, index=df.mmsi.values[te]).groupby(level=0).mean(); cp.columns = [f'cut{c}' for c in range(5)]
    li = pd.Series(meta.L_img.values[te], index=df.mmsi.values[te]).groupby(level=0).median().rename('Limg')
    T = base.join(vf).join(cp).join(li)
    T['has_cut'] = T.cut0.notna().astype(float)
    T[[f'cut{c}' for c in range(5)]] = T[[f'cut{c}' for c in range(5)]].fillna(0.2)
    T['Limg'] = T.Limg.fillna(0.0)
    T['region'] = r
    return T[(T.t >= 0) & T.len.notna() & (T.len > 0)]


TAB = pd.concat([table(r) for r in REG])
F = {'length': ['len'],
     'image': [f'vit{c}' for c in range(5)] + [f'cut{c}' for c in range(5)] + ['Limg', 'has_cut'],
     }
F['length+image'] = F['length'] + F['image']
models = {'logreg': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced')),
          'rf': lambda: RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', n_jobs=-1, random_state=0)}
rows = []
for mname, mk in models.items():
    for fname, cols in F.items():
        res = {}
        for r in REG:
            tr, te = TAB[TAB.region != r], TAB[TAB.region == r]
            clf = mk().fit(tr[cols].values, tr.t.values)
            res[r] = bal(te.t.values, clf.predict(te[cols].values))
        rows.append(dict(combiner=mname, features=fname, mean=np.mean(list(res.values())), **res))
R = pd.DataFrame(rows)
print('vessels per region:', TAB.groupby('region').size().to_dict())
print(R.round(1).to_string(index=False))
R.to_csv(L + 'image_plus_length_dev.csv', index=False)
print('saved', L + 'image_plus_length_dev.csv')
