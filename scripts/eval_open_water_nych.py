"""
Paper 2 — ONE-TIME untouched test on NY + Chesapeake (loro_nych == 'test'), open water, Cargo vs Tanker.
Protocol frozen and approved by the user 2026-12-09 BEFORE running. Run once; do not tune or rerun after seeing results.

Open water = same definition as eval_open_water.py: OSM distance to land > 300 m AND bright-spot 'found'.
Training data = US open-water vessels with loro_nych == 'train' only (identical to eval_open_water.py).
Test vessels that also appear in the training set (same MMSI) are dropped.
Models (all fit on training regions only):
  - CNN: ResNet-18, same recipe as eval_open_water.py, 3 seeds (200-202), mean of the 3; vessel prob = mean over chips.
  - AIS length RF and 5-NN (eval_umbra_metric_lib.length_models).
  - Combined RF on [CNN prob, AIS length] (min_samples_leaf 5, balanced), fit on the US internal out-of-fold CNN
    probabilities in logs/open_water/preds.csv (same as the US->Denmark transfer in eval_open_water_combined.py).
  - The same length RF and combined RF with lengths rounded to 10 m.
Report: AUC + balanced accuracy with vessel bootstrap 95 % CIs; paired AUC (combined - length, CNN - length).
Output: logs/open_water_nych/{results,paired,preds}.csv, run.log.  A DONE file guards against a second run.
Usage: nice -n 10 venv/bin/python scripts/eval_open_water_nych.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0, os.path.dirname(__file__))
from eval_umbra_metric_lib import sc, paired, length_models
from eval_open_water import load_us, train, predict, C

OUT = 'logs/open_water_nych/'; os.makedirs(OUT, exist_ok=True)
if os.path.exists(OUT + 'DONE'):
    sys.exit('One-time test already run (logs/open_water_nych/DONE exists). Do not rerun.')


def load_nych():
    I = pd.read_csv('data/clip_ships/index.csv', low_memory=False, dtype={'mmsi': str}, usecols=['mmsi', 'label', 'length_m', 'loro_nych'])
    H = pd.read_csv('data/harbour_labels/us_s1.csv', usecols=['dist_land_m']); S = pd.read_csv('data/clip_ships/spots.csv')
    m = (I.loro_nych == 'test') & (H.dist_land_m > 300) & S.found & I.label.isin(['Cargo', 'Tanker'])
    r = np.where(m)[0]; X = np.load(C + 'clip_crop96.npy', mmap_mode='r')[r]
    M = I.iloc[r].reset_index(drop=True); return X, pd.DataFrame(dict(mmsi=M.mmsi, y=(M.label == 'Tanker').astype(int), L=M.length_m))


def crf():
    return RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', random_state=0, n_jobs=2)


if __name__ == '__main__':
    Xu, Mu = load_us(); Xn, Mn = load_nych()
    keep = ~Mn.mmsi.isin(set(Mu.mmsi)).values; Xn, Mn = np.ascontiguousarray(Xn[keep]), Mn[keep].reset_index(drop=True)
    Xu = np.ascontiguousarray(Xu)
    Vu = Mu.groupby('mmsi').agg(y=('y', 'first'), L=('L', 'first')); Vn = Mn.groupby('mmsi').agg(y=('y', 'first'), L=('L', 'first'))
    print('train', len(Vu), 'vessels | test', len(Vn), 'vessels,', int(Vn.y.sum()), 'tankers; dropped shared MMSI chips:', int((~keep).sum()), flush=True)

    # combiner training rows: US internal out-of-fold CNN probabilities
    P = pd.read_csv('logs/open_water/preds.csv', dtype={'mmsi': str}); P['mmsi'] = P.mmsi.str.replace(r'\.0$', '', regex=True)
    oof = P[(P.part == 'internal') & (P.test == 'us') & (P.method == 'CNN')].set_index('mmsi').p.reindex(Vu.index)
    assert oof.notna().all()

    nets = [train(Xu, Mu, 200 + s) for s in range(3)]
    pc = (sum(predict(n, Xn, Mn.mmsi.values).reindex(Vn.index) for n in nets) / 3).values
    rnd = lambda L: np.round(np.asarray(L) / 10) * 10
    rf, kn = length_models(Vu)
    rf10 = RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', random_state=0, n_jobs=2).fit(rnd(Vu.L)[:, None], Vu.y)
    cb = crf().fit(np.c_[oof.values, Vu.L.values], Vu.y); cb10 = crf().fit(np.c_[oof.values, rnd(Vu.L)], Vu.y)
    Q = {'CNN': pc,
         'AIS length RF': rf.predict_proba(Vn[['L']])[:, 1],
         'AIS length 5-NN': kn.predict_proba(Vn[['L']])[:, 1],
         'Combined RF': cb.predict_proba(np.c_[pc, Vn.L.values])[:, 1],
         'AIS length RF (10 m)': rf10.predict_proba(rnd(Vn.L)[:, None])[:, 1],
         'Combined RF (10 m)': cb10.predict_proba(np.c_[pc, rnd(Vn.L)])[:, 1]}
    y = Vn.y.values
    R = pd.DataFrame([dict(method=k, vessels=len(y), tankers=int(y.sum()), **sc(y, q)) for k, q in Q.items()])
    D = pd.DataFrame([dict(a=a, b=b, **paired(y, Q[a], Q[b])) for a, b in
                      [('CNN', 'AIS length RF'), ('Combined RF', 'AIS length RF'), ('Combined RF', 'CNN'),
                       ('Combined RF (10 m)', 'AIS length RF (10 m)'), ('CNN', 'AIS length RF (10 m)')]])
    R.to_csv(OUT + 'results.csv', index=False); D.to_csv(OUT + 'paired.csv', index=False)
    pd.DataFrame({'mmsi': Vn.index, 'y': y, **Q}).to_csv(OUT + 'preds.csv', index=False)
    open(OUT + 'DONE', 'w').write('run once\n')
    print(R.round(1).to_string(index=False)); print(D.round(1).to_string(index=False))
