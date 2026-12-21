"""
Paper 2, item 1 + 2 (2026-12-09): does the image add to AIS length on OPEN WATER, and why does the length rule
degrade more than the CNN under the US -> Denmark shift?

Reads the vessel-level predictions written by scripts/eval_open_water.py (logs/open_water/preds.csv); no new
CNN training. The CNN probabilities used here are already out-of-fold (internal) or from US-only nets (transfer).

 (1) Combined = second-level model on [CNN prob, AIS length]:
     - internal (US, DK): 5-fold stratified CV over vessels on the out-of-fold CNN probabilities;
     - transfer: combiner fit on US internal out-of-fold rows, applied to the Denmark transfer rows.
     Two combiners: logistic regression on [logit p, L, L^2] (scaled) and RF (min_samples_leaf=5, balanced).
     Paired AUC bootstrap vs the AIS-length RF and vs the CNN alone.
     Caveat (transfer): the US combiner sees single-net out-of-fold probabilities, the Denmark rows come from a
     3-net ensemble trained on all US vessels, so calibration may differ slightly.
 (2) Length distributions per class and region; per-class accuracy of the US-trained length RF on Denmark.
Output: logs/open_water/combined_results.csv, combined_paired.csv, length_shift.txt
Usage: venv/bin/python scripts/eval_open_water_combined.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from eval_umbra_metric_lib import sc, paired

D = 'logs/open_water/'
P = pd.read_csv(D + 'preds.csv', dtype={'mmsi': str})
P['mmsi'] = P.mmsi.str.replace(r'\.0$', '', regex=True)


def lengths():
    I = pd.read_csv('data/clip_ships/index.csv', low_memory=False, dtype={'mmsi': str}, usecols=['mmsi', 'length_m'])
    K = pd.read_csv('data/denmark_s1_index.csv', dtype={'mmsi': str}, usecols=['mmsi', 'length_m'])
    return I.groupby('mmsi').length_m.first(), K.groupby('mmsi').length_m.first()


Lus, Ldk = lengths()


def table(part, test, Lsrc):
    g = P[(P.part == part) & (P.test == test)]
    W = g.pivot_table(index='mmsi', columns='method', values='p')
    W['y'] = g.groupby('mmsi').y.first().reindex(W.index)
    W['L'] = Lsrc.reindex(W.index).values
    assert W.L.notna().all(), 'missing length'
    return W


def feats(W):
    p = W['CNN'].clip(1e-4, 1 - 1e-4).values
    return np.c_[np.log(p / (1 - p)), W.L.values, W.L.values ** 2]


def combiners():
    return {'Combined LR': make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000)),
            'Combined RF': RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', random_state=0, n_jobs=2)}


R, Q = [], []


def report(part, test, name, W, q):
    R.append(dict(part=part, test=test, method=name, vessels=len(W), tankers=int(W.y.sum()), **sc(W.y.values, q)))
    for b in ['CNN', 'AIS length RF']:
        Q.append(dict(part=part, test=test, method=name, vs=b, **paired(W.y.values, q, W[b].values)))


for test, Lsrc in [('us', Lus), ('denmark', Ldk)]:
    W = table('internal', test, Lsrc); X = feats(W); y = W.y.values.astype(int)
    for name, mdl in combiners().items():
        q = np.zeros(len(W))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            q[te] = mdl.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        report('internal', test, name, W, q)

Wu = table('internal', 'us', Lus); Wt = table('transfer', 'us->denmark', Ldk)
for name, mdl in combiners().items():
    mdl.fit(feats(Wu), Wu.y.values.astype(int))
    report('transfer', 'us->denmark', name, Wt, mdl.predict_proba(feats(Wt))[:, 1])

R = pd.DataFrame(R); Q = pd.DataFrame(Q)
R.to_csv(D + 'combined_results.csv', index=False); Q.to_csv(D + 'combined_paired.csv', index=False)
base = pd.read_csv(D + 'results.csv')
print(pd.concat([base, R]).sort_values(['part', 'test']).round(1).to_string(index=False))
print(Q.round(1).to_string(index=False))

# (2) length shift
out = []
for nm, W in [('US internal', Wu), ('DK internal', table('internal', 'denmark', Ldk)), ('DK transfer', Wt)]:
    for c, g in W.groupby('y'):
        out.append(dict(set=nm, cls='Tanker' if c else 'Cargo', n=len(g), q10=g.L.quantile(.1), q25=g.L.quantile(.25),
                        median=g.L.median(), q75=g.L.quantile(.75), q90=g.L.quantile(.9),
                        under100=100 * (g.L < 100).mean(), over180=100 * (g.L > 180).mean()))
S = pd.DataFrame(out)
pr = Wt['AIS length RF'] > .5
acc = pd.DataFrame({'cls': np.where(Wt.y == 1, 'Tanker', 'Cargo'), 'ok': pr.values == (Wt.y.values == 1),
                    'bin': pd.cut(Wt.L, [0, 80, 100, 120, 140, 160, 180, 200, 250, 400])})
by = acc.groupby(['bin', 'cls'], observed=True).ok.agg(['size', 'mean']).unstack('cls')
# where does the US length rule switch? (probability of tanker vs length)
grid = pd.DataFrame({'L': np.arange(40, 341, 10)})
from eval_umbra_metric_lib import length_models
rf, _ = length_models(Wu[['L', 'y']])
grid['p_tanker_US_rule'] = rf.predict_proba(grid[['L']])[:, 1]
txt = ['LENGTH DISTRIBUTIONS (m, vessel level)', S.round(1).to_string(index=False), '',
       'US-trained length RF on Denmark transfer vessels: accuracy by length bin and class (size, share correct)',
       by.round(2).to_string(), '', 'US length rule: P(tanker) vs length', grid.round(2).to_string(index=False)]
open(D + 'length_shift.txt', 'w').write('\n'.join(txt)); print('\n'.join(txt))
