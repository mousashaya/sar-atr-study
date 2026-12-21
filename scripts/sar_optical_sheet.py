"""
Teaching sheet: Umbra SAR (1 m, 512 m north-up, metric ladder) next to NAIP aerial optical (public domain, Planetary
Computer, newest NAIP item over the point) for the SAME 512 m square, with the AIS ship footprint drawn on both
(rectangle: AIS length x length/7, AIS heading; cyan + = AIS position). Optical is from a different date, so the ship
is usually NOT in the optical image - it shows the port (quays, cranes, tanks, container yards).
Picks a mix by OSM distance to land (data/harbour_labels/umbra_us.csv): berth (<50 m), near (50-300 m), open (>300 m).
Output: figures/checks/sar_vs_optical_<seed>.png
Usage: venv/bin/python scripts/sar_optical_sheet.py [seed] [mix|harbour]
"""
import sys
import numpy as np, pandas as pd, requests, rasterio
from rasterio.warp import transform as wtransform
from rasterio.windows import from_bounds
from PIL import Image, ImageDraw

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
MODE = sys.argv[2] if len(sys.argv) > 2 else 'mix'   # 'mix' (4 berth/2 near/2 open) or 'harbour' (8 berth)
C = '/Volumes/Machine Learning/chip_cache/umbra_metric/'
m = pd.read_csv(C + 'us_meta.csv'); H = pd.read_csv('data/harbour_labels/umbra_us.csv'); X = np.load(C + 'us_1m.npy', mmap_mode='r')
STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1/search'
TOK = requests.get('https://planetarycomputer.microsoft.com/api/sas/v1/token/naip', timeout=30).json()['token']
S = 330


def naip(lat, lon):
    r = requests.post(STAC, json={'collections': ['naip'], 'intersects': {'type': 'Point', 'coordinates': [lon, lat]}, 'limit': 20}, timeout=60).json()
    if not r['features']: return None, ''
    f = max(r['features'], key=lambda f: f['properties']['datetime'])
    with rasterio.open(f['assets']['image']['href'] + '?' + TOK) as s:
        (x,), (y,) = wtransform('EPSG:4326', s.crs, [lon], [lat])
        a = s.read([1, 2, 3], window=from_bounds(x - 256, y - 256, x + 256, y + 256, s.transform), out_shape=(3, S, S), boundless=True, fill_value=0)
    return np.moveaxis(a, 0, -1), f['properties']['datetime'][:4]


def footprint(d, L, hd, col):
    c = S / 2; k = S / 512
    if not np.isfinite(hd) or hd >= 360:
        d.ellipse([c - L / 2 * k, c - L / 2 * k, c + L / 2 * k, c + L / 2 * k], outline=col, width=2); return
    u = np.array([np.sin(np.radians(hd)), -np.cos(np.radians(hd))]); v = np.array([-u[1], u[0]]); W = L / 7
    pts = [tuple(c + k * (sa * L / 2 * u + sb * W / 2 * v)) for sa, sb in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]
    d.polygon(pts, outline=col, width=2)


H['grp'] = pd.cut(H.dist_land_m, [-1, 50, 300, 1e9], labels=['berth (<50 m from land)', 'near shore (50-300 m)', 'open water (>300 m)'])
MIX = [('berth (<50 m from land)', 8)] if MODE == 'harbour' else [('berth (<50 m from land)', 4), ('near shore (50-300 m)', 2), ('open water (>300 m)', 2)]
pick = pd.concat([H[H.grp == g].sample(n, random_state=SEED) for g, n in MIX])
rows = []
for _, h in pick.iterrows():
    k = int(h.row); f = np.load(m.path[k], allow_pickle=True); hd = float(f['heading']); L = float(m.length_m[k])
    opt, yr = naip(h.lat, h.lon)
    if opt is None: continue
    sar = Image.fromarray(np.asarray(X[k])).resize((S, S)).convert('RGB'); op = Image.fromarray(opt.astype(np.uint8))
    for im, nm in [(sar, 'SAR Umbra ' + str(m.scene[k])[:10]), (op, 'Optical NAIP ' + yr)]:
        d = ImageDraw.Draw(im); footprint(d, L, hd, (255, 40, 40)); c = S / 2
        d.line([(c - 7, c), (c + 7, c)], fill=(0, 255, 255), width=2); d.line([(c, c - 7), (c, c + 7)], fill=(0, 255, 255), width=2)
        d.rectangle([0, 0, S, 30], fill=(0, 0, 0)); d.text((4, 2), nm, fill=(255, 255, 0))
        d.text((4, 15), f'{m.label[k]} {L:.0f} m | {h.grp} | {h.dist_land_m:.0f} m', fill=(255, 255, 255))
    rows.append((sar, op)); print(k, m.region[k], h.grp, yr, flush=True)
W = Image.new('RGB', (4 * S + 30, ((len(rows) + 1) // 2) * (S + 10)), (40, 40, 40))
for i, (a, b) in enumerate(rows):
    x0 = (i % 2) * (2 * S + 30); y0 = (i // 2) * (S + 10); W.paste(a, (x0, y0)); W.paste(b, (x0 + S, y0))
W.save(f'figures/checks/sar_vs_optical_{MODE + "_" if MODE != "mix" else ""}{SEED}.png'); print('saved')
