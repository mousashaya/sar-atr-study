"""
Ship-only / background-only Capella 2 m views, built exactly as build_umbra_masks.py, except that Capella chips are
north-up (UTM), so the band follows the AIS heading directly (no quarter-turn correction). Visual check: montage below.
  capella_2m_shiponly : outside the mask -> chip median;  capella_2m_bgonly : mask -> chip median
Usage: venv/bin/python scripts/build_capella_masks.py
"""
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
C = '/Volumes/Machine Learning/chip_cache/capella_ladder/'
mc = pd.read_csv(C + 'meta.csv', dtype={'mmsi': str})
X = np.load(C + 'capella_2m.npy')
S = X.shape[1]; yy, xx = np.mgrid[:S, :S] - (S - 1) / 2
ship, bg, frac, M = np.empty_like(X), np.empty_like(X), [], []
for k in range(len(mc)):
    L, h = float(mc.length_m[k]), float(mc.heading[k])
    if h < 360:
        u = np.array([np.sin(np.radians(h)), -np.cos(np.radians(h))])
        a = xx * u[0] + yy * u[1]; b = -xx * u[1] + yy * u[0]
        best = max(range(-120, 121, 4), key=lambda s: X[k][(np.abs(a) <= L) & (np.abs(b - s) <= 25)].mean())
        m = (np.abs(a) <= L) & (np.abs(b - best) <= 50)
    else:
        m = np.hypot(xx, yy) <= 0.6 * L
    med = np.median(X[k]); M.append(m)
    ship[k] = np.where(m, X[k], med); bg[k] = np.where(m, med, X[k]); frac.append(m.mean())
np.save(C + 'capella_2m_shiponly.npy', ship); np.save(C + 'capella_2m_bgonly.npy', bg)
print('mask area share median', round(float(np.median(frac)), 3), '| heading valid', round(float((mc.heading < 360).mean()), 3))
W = Image.new('L', (1600, 800))
for i, k in enumerate(np.random.default_rng(0).choice(len(mc), 8, replace=False)):
    im = Image.fromarray(X[k]).convert('L').resize((400, 400)); e = Image.fromarray((M[k] * 255).astype(np.uint8)).resize((400, 400))
    edge = np.array(e.filter(__import__('PIL.ImageFilter', fromlist=['x']).FIND_EDGES)) > 0
    a = np.array(im); a[edge] = 255; t = Image.fromarray(a); ImageDraw.Draw(t).text((4, 4), f'{mc.label[k]} {mc.length_m[k]:.0f}m h{mc.heading[k]:.0f}', fill=255)
    W.paste(t, ((i % 4) * 400, (i // 4) * 400))
W.save('scratch/capella_masks.png')
