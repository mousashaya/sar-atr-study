"""
Scattering-centre ("brightest points") features on the paired Umbra ladder: Cargo vs Tanker from the SHIP ONLY.

Per chip and resolution view (umbra_1m ... umbra_20m, 512 px over 512 m):
  ship band  : the same oriented band as build_umbra_masks.py (AIS heading + 90 deg, slid sideways to the brightest
               position, half-length = AIS length, half-width 50 m) -> nothing outside the band is used
  peaks      : local maxima in the band (window ~ 1.5 x resolution), the K=15 brightest
  coordinates: along-hull position a (relative to the brightness-weighted centre of the band, / AIS length) and
               across-hull offset b (/ 50 m); amplitude relative to the band median
  features   : per-rank (a, |a|, b, amp) for the top 15, plus amplitude-weighted histograms of a and |a| (6 bins),
               peak spread, number of peaks > 3 dB above the band median, and the bright extent along the hull / L
Classifier: random forest (class-balanced) on the SAME vessel folds as train_umbra_ladder.py (StratifiedGroupKFold,
reps 0-2), chip probabilities averaged per vessel. Rows: peaks only, peaks + AIS length; AIS length alone for reference.
Usage: venv/bin/python scripts/umbra_peaks.py
"""
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

C = '/Volumes/Machine Learning/chip_cache/umbra_ladder/'
VIEWS = {'umbra_1m': 1, 'umbra_2m': 2, 'umbra_5m': 5, 'umbra_10m': 10, 'umbra_20m': 20}
K = 15
mu = pd.read_csv(C + 'meta_umbra.csv', dtype={'mmsi': str})
S = 512; yy, xx = np.mgrid[:S, :S] - (S - 1) / 2
X2 = np.load(C + 'umbra_2m.npy', mmap_mode='r')


def band(k):
    f = np.load(mu.path[k], allow_pickle=True)
    L, h = float(mu.length_m[k]), float(f['heading'])
    if h >= 360: return None
    h += 90
    u = np.array([np.sin(np.radians(h)), -np.cos(np.radians(h))])
    a = xx * u[0] + yy * u[1]; b = -xx * u[1] + yy * u[0]
    img = np.asarray(X2[k], np.float32)
    best = max(range(-120, 121, 4), key=lambda s: img[(np.abs(a) <= L) & (np.abs(b - s) <= 25)].mean())
    return a, b - best, (np.abs(a) <= L) & (np.abs(b - best) <= 50), L


def feats(img, a, b, m, L, res):
    img = img.astype(np.float32)
    med = np.median(img[m])
    w = np.where(m, np.maximum(img - med, 0), 0); a0 = (w * a).sum() / max(w.sum(), 1e-6)
    win = max(3, int(round(1.5 * res)) | 1)
    pk = m & (img == ndi.maximum_filter(np.where(m, img, -1), win)) & (img > med)
    ys, xs = np.nonzero(pk); amp = img[ys, xs] - med
    o = np.argsort(-amp)[:K]; ys, xs, amp = ys[o], xs[o], amp[o]
    pa = (a[ys, xs] - a0) / L; pb = b[ys, xs] / 50; ar = amp / max(amp.max() if len(amp) else 1, 1e-6)
    v = np.zeros((K, 4)); n = len(o)
    v[:n] = np.c_[pa, np.abs(pa), pb, ar]
    ha = np.histogram(pa, bins=6, range=(-.6, .6), weights=ar)[0] if n else np.zeros(6)
    hb = np.histogram(np.abs(pa), bins=6, range=(0, .6), weights=ar)[0] if n else np.zeros(6)
    bright = m & (img > med + 0.5 * (img[m].max() - med))
    ext = (a[bright].max() - a[bright].min()) / L if bright.any() else 0
    return np.r_[v.ravel(), ha / max(ha.sum(), 1e-6), hb / max(hb.sum(), 1e-6),
                 np.std(pa) if n else 0, (amp > 0.1 * 255).sum(), ext, n]


B = [band(k) for k in range(len(mu))]
ok = np.array([x is not None for x in B])
print('chips with heading', ok.sum(), 'of', len(mu))
ves = mu[ok].groupby('mmsi').agg(label=('label', 'first'), L=('length_m', 'first'))
ves['y'] = (ves.label == 'Tanker').astype(int)
mm = mu.mmsi.values[ok]; Lc = mu.length_m.values[ok]
rows = []
for view, res in VIEWS.items():
    X = np.load(C + view + '.npy', mmap_mode='r')
    F = np.array([feats(np.asarray(X[k]), *B[k], res) for k in np.where(ok)[0]])
    for name, Z in [('peaks only', F), ('peaks + AIS length', np.c_[F, Lc]), ('AIS length', Lc[:, None])]:
        if name == 'AIS length' and view != 'umbra_1m': continue
        for rep in range(3):
            p = pd.Series(0.0, index=ves.index)
            for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(ves.index, ves.y, ves.index):
                tm = set(ves.index[te]); tr = ~np.isin(mm, list(tm)); tt = ~tr
                clf = RandomForestClassifier(500, min_samples_leaf=3, class_weight='balanced', n_jobs=-1, random_state=rep)
                clf.fit(Z[tr], ves.y.reindex(mm[tr]).values)
                pc = pd.Series(clf.predict_proba(Z[tt])[:, 1], index=mm[tt]).groupby(level=0).mean()
                p[pc.index] = pc
            rows.append(dict(view=view if name != 'AIS length' else '-', features=name, rep=rep,
                             bal=100 * balanced_accuracy_score(ves.y, p > .5), auc=100 * roc_auc_score(ves.y, p)))
    print(view, 'done', flush=True)
R = pd.DataFrame(rows); R.to_csv('logs/umbra_ladder/peaks_summary.csv', index=False)
print(R.groupby(['features', 'view'], sort=False)[['bal', 'auc']].agg(['mean', 'std']).round(1).to_string())
print('vessels', len(ves), ves.label.value_counts().to_dict())
