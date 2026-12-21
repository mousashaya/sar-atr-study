"""
Error budget on the 5 DEVELOPMENT regions (never reads nych): where do the item-17 stacker's errors come from?
 - by label-confidence tier (HIGH vs MEDIUM): if label noise drove errors, HIGH-label vessels would score far higher
 - by class and by AIS length bin, and whether the vessel had a usable cutout
Out-of-region predictions (image-only and image + AIS length stackers, RF as frozen).
Usage: venv/bin/python scripts/error_budget_dev.py
"""
import numpy as np, pandas as pd
src = open('scripts/image_plus_length.py').read().split('TAB = pd.concat')[0]
exec(src)
from sklearn.ensemble import RandomForestClassifier
assert 'nych' not in REG
TAB = pd.concat([table(r) for r in REG])
TAB['conf'] = df.groupby('mmsi').confidence.first().reindex(TAB.index).values
IMG = [f'vit{c}' for c in range(5)] + [f'cut{c}' for c in range(5)] + ['Limg', 'has_cut']
for feats, name in [(IMG, 'image'), (IMG + ['len'], 'image+len')]:
    pr = pd.Series(index=TAB.index, dtype=float)
    out = []
    for r in REG:
        tr, te = TAB[TAB.region != r], TAB[TAB.region == r]
        clf = RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', n_jobs=-1, random_state=0)
        out.append(pd.DataFrame({'pred': clf.fit(tr[feats].values, tr.t.values).predict(te[feats].values)}, index=te.index))
    TAB['pred_' + name] = pd.concat(out).pred.values if False else np.concatenate([o.pred.values for o in out])
T = TAB.copy(); T['cls'] = [CLASSES[i] for i in T.t]
T['lbin'] = pd.cut(T.len, [0, 30, 60, 100, 160, 250, 500], labels=['<30', '30-60', '60-100', '100-160', '160-250', '>250'])
for name in ['image', 'image+len']:
    T['ok'] = T['pred_' + name] == T.t
    print(f'\n=== {name}: per-class recall by label tier (vessels) ===')
    print(T.pivot_table(index='cls', columns='conf', values='ok', aggfunc=['mean', 'size']).round(3).to_string())
    print('balanced acc HIGH-only:', round(bal(T[T.conf == 'HIGH'].t.values, T[T.conf == 'HIGH']['pred_' + name].values), 1),
          ' MEDIUM-only:', round(bal(T[T.conf == 'MEDIUM'].t.values, T[T.conf == 'MEDIUM']['pred_' + name].values), 1))
    print('median AIS length by class x tier:'); print(T.pivot_table(index='cls', columns='conf', values='len', aggfunc='median').to_string())
    print('recall by AIS length bin:'); print(T.groupby('lbin', observed=True).ok.agg(['mean', 'size']).round(3).T.to_string())
    print('recall by has_cut:'); print(T.groupby('has_cut').ok.agg(['mean', 'size']).round(3).T.to_string())
    cm = pd.crosstab(T.cls.values, np.array([CLASSES[i] for i in T['pred_' + name]]), rownames=['true'], colnames=['pred'], normalize='index')
    print('row-normalised confusion:'); print((100 * cm).round(0).to_string())
T.to_csv('logs/ship_clip/error_budget_dev.csv')
