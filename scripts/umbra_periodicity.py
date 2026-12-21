"""
Container-bay periodicity test (user idea 2026-12-04): container stacks sit in bays ~6.1 m (20 ft) / ~12.2 m (40 ft) apart,
so a container ship should show a repeating pattern ALONG its length in 1 m SAR; tankers (smooth deck, lengthwise pipes)
should not. No training.
Per chip (umbra_metric US 1 m, 512 m north-up, AIS position at centre):
  strip along the AIS heading, length = AIS length, width 30 m, best of across-ship shifts -40..+40 m (AIS antenna /
  position offset); profile = mean over the width; detrend (subtract 25 m running mean); power spectrum;
  score = share of 3-40 m-period power in the bay bands 5.4-7.0 m and 11.0-13.5 m.
Control: the same strip turned 90 deg (across the ship: shore/yard texture, no bay structure along it).
Vessel score = mean over chips. Groups: named container lines (data/umbra_us_container_byname.csv), other cargo, tanker.
Output: data/umbra_periodicity.csv (per chip), printed AUCs; figures/checks/periodicity_profiles.png
Usage: nice -n 10 venv/bin/python scripts/umbra_periodicity.py
"""
import numpy as np, pandas as pd
from scipy.ndimage import map_coordinates, uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold, cross_val_predict

C = '/Volumes/Machine Learning/chip_cache/umbra_metric/'
m = pd.read_csv(C + 'us_meta.csv', dtype={'mmsi': str}); X = np.load(C + 'us_1m.npy', mmap_mode='r')
K = pd.read_csv('data/umbra_us_container_byname.csv', dtype={'mmsi': str}).set_index('mmsi')
BANDS = [(5.4, 7.0), (11.0, 13.5)]


def profile(img, hd, L, shift, turn=0):
    a = np.radians(hd + turn); u = np.array([np.sin(a), -np.cos(a)]); v = np.array([-u[1], u[0]])   # (x right, y down)
    s = np.arange(-L / 2, L / 2, 1.0); w = np.arange(-15, 15.5, 1.0) + shift
    x = 256 + s[:, None] * u[0] + w[None, :] * v[0]; y = 256 + s[:, None] * u[1] + w[None, :] * v[1]
    return map_coordinates(img, [y, x], order=1, mode='constant', cval=np.nan).mean(1)


def score(p):
    p = p[np.isfinite(p)]
    if len(p) < 60: return np.nan, np.nan
    d = p - uniform_filter1d(p, 25, mode='nearest'); d = d * np.hanning(len(d))
    P = np.abs(np.fft.rfft(d, n=4096)) ** 2; per = 1 / np.maximum(np.fft.rfftfreq(4096, 1.0), 1e-9)
    tot = P[(per >= 3) & (per <= 40)].sum(); bay = sum(P[(per >= lo) & (per <= hi)].sum() for lo, hi in BANDS)
    return bay / (tot + 1e-12), p.mean()


rows, keep = [], {}
for i in range(len(m)):
    f = np.load(m.path[i], allow_pickle=True); hd = float(f['heading']); L = float(m.length_m[i])
    if not np.isfinite(hd) or hd >= 360 or not np.isfinite(L): continue
    img = np.asarray(X[i], dtype=np.float32)
    best = max(((profile(img, hd, L, sh), sh) for sh in range(-40, 41, 10)), key=lambda t: np.nanmean(t[0]))   # brightest strip = ship
    sc, br = score(best[0]); scc, _ = score(profile(img, hd, L, best[1], 90))
    rows.append(dict(row=i, mmsi=m.mmsi[i], label=m.label[i], L=L, heading=hd, shift=best[1], bay=sc, bay_ctrl=scc, bright=br))
    if i % 100 == 0: print(i, flush=True)
    keep[i] = best[0]
R = pd.DataFrame(rows); R.to_csv('data/umbra_periodicity.csv', index=False)
V = R.groupby('mmsi').agg(label=('label', 'first'), L=('L', 'first'), bay=('bay', 'mean'), ctrl=('bay_ctrl', 'mean')).join(K[['container']])
V = V.dropna(subset=['bay', 'ctrl']); V['grp'] = np.where(V.label == 'Tanker', 'tanker', np.where(V.container == True, 'container (named)', 'other cargo'))
print('\nvessels per group', V.grp.value_counts().to_dict())
print(V.groupby('grp')[['L', 'bay', 'ctrl']].median().round(3))


def A(a, b, col):
    s = V[V.grp.isin([a, b])]; return 100 * auc((s.grp == a).astype(int), s[col])


for a, b in [('container (named)', 'tanker'), ('other cargo', 'tanker'), ('container (named)', 'other cargo')]:
    print(f'{a} vs {b}: AUC bay {A(a, b, "bay"):.1f} | control (across ship) {A(a, b, "ctrl"):.1f} | length {A(a, b, "L"):.1f}')
# does the bay score add to length? Cargo vs Tanker, 5-fold CV logistic regression
y = (V.label == 'Tanker').astype(int).values; cv = StratifiedKFold(5, shuffle=True, random_state=0)
for nm, cols in [('length', ['L']), ('bay', ['bay']), ('length + bay', ['L', 'bay']), ('length + control', ['L', 'ctrl'])]:
    Z = V[cols].values; Z = (Z - Z.mean(0)) / Z.std(0)
    print(f'Cargo vs Tanker, {nm:16s} AUC {100 * auc(y, cross_val_predict(LogisticRegression(), Z, y, cv=cv, method="predict_proba")[:, 1]):.1f}')
mid = V[(V.L >= 150) & (V.L <= 250)]   # length overlap zone, where length cannot decide
print(f'L 150-250 m: {len(mid)} vessels ({int((mid.label == "Tanker").sum())} tankers): cargo-vs-tanker AUC bay {100 * auc((mid.label == "Cargo").astype(int), mid.bay):.1f}, '
      f'control {100 * auc((mid.label == "Cargo").astype(int), mid.ctrl):.1f}, length {100 * auc((mid.label == "Cargo").astype(int), mid.L):.1f}')

# figure: 4 profiles per group
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 4, figsize=(16, 8), sharey=False)
for r, g in enumerate(['container (named)', 'other cargo', 'tanker']):
    ms = V[V.grp == g].sample(4, random_state=1).index
    for c, mm in enumerate(ms):
        i = R[R.mmsi == mm].row.iloc[0]; p = keep[i]; d = R[R.row == i].iloc[0]
        ax[r, c].plot(np.arange(len(p)) - len(p) / 2, p, lw=1, color='#2a6fb0')
        ax[r, c].set_title(f'{g} | {d.L:.0f} m | bay score {d.bay:.2f}', fontsize=9); ax[r, c].set_xlabel('metres along ship', fontsize=8)
fig.suptitle('Brightness along the ship (AIS heading, 30 m wide strip, Umbra 1 m). Container bays repeat every ~6 / 12 m.', fontsize=11)
fig.tight_layout(); fig.savefig('figures/checks/periodicity_profiles.png', dpi=110); print('figure saved')
