"""
Background-shortcut control for the paired Umbra ladder (2 m view).
Mask = oriented rectangle centred on the AIS position along the AIS heading: half-length = ship length (the AIS
antenna can be anywhere along the hull), half-width = 50 m, slid sideways to the brightest band position within +-120 m; if heading is unavailable (>= 360), a disc of radius
0.6 x ship length. Pixel scale ~1 m (512 m field at 512 px), north-up (Umbra GEC is geocoded).
  umbra_2m_shiponly : everything outside the mask set to the chip's median (ship + immediate berth kept)
  umbra_2m_bgonly   : the mask set to the chip's median (terminal / surroundings kept, ship removed)
Usage: venv/bin/python scripts/build_umbra_masks.py
"""
import numpy as np, pandas as pd
C = '/Volumes/Machine Learning/chip_cache/umbra_ladder/'
mu = pd.read_csv(C + 'meta_umbra.csv', dtype={'mmsi': str})
X = np.load(C + 'umbra_2m.npy')
S = X.shape[1]; yy, xx = np.mgrid[:S, :S] - (S - 1) / 2
ship, bg, frac = np.empty_like(X), np.empty_like(X), []
for k, p in enumerate(mu.path):
    f = np.load(p, allow_pickle=True)
    L, h = float(mu.length_m[k]), float(f["heading"])
    h = h + 90 if h < 360 else h          # chips are a quarter turn from north-up (checked: image blob axis vs AIS heading, peak at 90 deg)
    if h < 360:
        u = np.array([np.sin(np.radians(h)), -np.cos(np.radians(h))])            # (col, row)
        a = xx * u[0] + yy * u[1]; b = -xx * u[1] + yy * u[0]
        # AIS/geolocation offsets of tens of metres: slide the band sideways (+-120 m) to its brightest position
        best = max(range(-120, 121, 4), key=lambda s: X[k][(np.abs(a) <= L) & (np.abs(b - s) <= 25)].mean())
        m = (np.abs(a) <= L) & (np.abs(b - best) <= 50)
    else:
        m = np.hypot(xx, yy) <= 0.6 * L
    med = np.median(X[k])
    ship[k] = np.where(m, X[k], med); bg[k] = np.where(m, med, X[k]); frac.append(m.mean())
np.save(C + 'umbra_2m_shiponly.npy', ship); np.save(C + 'umbra_2m_bgonly.npy', bg)
print('mask area share: median', np.median(frac).round(3), 'heading valid', np.mean([h < 360 for h in [0]]))
