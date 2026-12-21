"""
Accuracy vs coverage (abstention) on the 5 DEVELOPMENT regions (never reads nych).
The item-17 image-only RF stacker (trained on the other 4 regions) gives each held-out vessel class probabilities;
vessels are ranked by confidence (max prob) and accuracy is computed on the most confident q% of each region.
Also: the frozen T=160 hybrid ranked by vote agreement (share of chips agreeing with the vessel's vote).
Reports balanced accuracy (5 classes) and plain accuracy at coverage 100/80/60/40/20 %, mean of the 5 regions.
Usage: venv/bin/python scripts/coverage_dev.py
"""
import sys, numpy as np, pandas as pd
sys.argv = ['x']
src = open('scripts/image_plus_length.py').read().split('TAB = pd.concat')[0]
exec(src)                                   # bal(), table(), CLASSES, REG, df, meta (dev regions only)
from sklearn.ensemble import RandomForestClassifier
assert 'nych' not in REG
TAB = pd.concat([table(r) for r in REG])
IMG = [f'vit{c}' for c in range(5)] + [f'cut{c}' for c in range(5)] + ['Limg', 'has_cut']
COV = [1.0, .8, .6, .4, .2]
rows = []
for feats, name in [(IMG, 'image stacker'), (IMG + ['len'], 'image + AIS length stacker'), (['len'], 'AIS length only')]:
    for r in REG:
        tr, te = TAB[TAB.region != r], TAB[TAB.region == r]
        clf = RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', n_jobs=-1, random_state=0)
        P = clf.fit(tr[feats].values, tr.t.values).predict_proba(te[feats].values)
        pred, conf, t = P.argmax(1), P.max(1), te.t.values
        o = np.argsort(-conf)
        for q in COV:
            k = o[:max(1, int(round(q * len(o))))]
            rows.append(dict(model=name, region=r, coverage=q, bal=bal(t[k], pred[k]), acc=100 * np.mean(t[k] == pred[k]),
                             n=len(k), classes_present=len(set(t[k]))))
R = pd.DataFrame(rows)
S = R.groupby(['model', 'coverage'], sort=False)[['bal', 'acc', 'n', 'classes_present']].mean().round(1)
print(S.to_string())
# which classes survive at low coverage? (image stacker)
R.to_csv('logs/ship_clip/coverage_dev.csv', index=False)
