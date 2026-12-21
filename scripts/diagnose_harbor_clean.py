"""
Why did static-harbour removal not help? (development regions only)
For a random sample of location cells with a background (>= 8 aligned dates), recompute the background exactly as
build_cutout_clean.py does and, for each STATIONARY target ship that the raw detector found ('ship' status), measure
the suppression factor f = sea / max(background, sea) over the raw ship mask:
  frac_supp = share of ship pixels with f < 0.5 (the berth was bright on >= 90 % of dates, so the ship was treated
              as harbour structure and dimmed at least 2x)
Also the same for moving ships (should be ~0) as a control.
Usage: venv/bin/python scripts/diagnose_harbor_clean.py [n_cells]
"""
import sys
import numpy as np, pandas as pd
from scipy import ndimage as ndi
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from app.routes import _ais_geometry
from ship_detect import detect
from harbor_background import phase_shift, window
from build_cutout_clean import jobs, load, PCT, MIN_DATES, PEAK, C

DEV = ['gulfeast', 'newengland', 'gulf', 'la', 'puget']
df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False, usecols=['region', 'sog', 'label', 'length_m'])
raw = pd.read_csv('data/clip_ships/cutout_meta.csv')
n, J = jobs()
J = [j for j in J if j[2] and df.region[j[0][0][0]] in DEV]
rng = np.random.default_rng(0)
J = [J[k] for k in rng.choice(len(J), min(int(sys.argv[1]) if len(sys.argv) > 1 else 300, len(J)), replace=False)]
rows = []
for targets, ref_path, nbr in J:
    _, rv, rh = load(ref_path); R = rv + rh; stack = []
    for p in nbr:
        _, nv, nh = load(p); dr, dc, pk = phase_shift(R, nv + nh, maxs=200)
        if pk < PEAK: continue
        W = window(nv + nh, 256 - dr, 256 - dc, 512); W[W == 0] = np.nan; stack.append(W)
    if len(stack) < MIN_DATES: continue
    bg = np.nanpercentile(np.stack(stack), PCT, axis=0)
    for i, p in targets[:5]:
        if raw.status[i] != 'ship': continue
        d, vv, vh = load(p); I = vv + vh
        dr, dc, pk = phase_shift(R, I, maxs=200) if p != ref_path else (0, 0, 99.0)
        if pk < PEAK: continue
        Tv, Th = window(vv, 256, 256, 256), window(vh, 256, 256, 256)
        B = np.nan_to_num(window(bg, 256 - dr, 256 - dc, 256))
        sea = np.median(B[B > 0]) if (B > 0).any() else np.median(Tv + Th)
        f = sea / ndi.uniform_filter(np.maximum(B, sea), 3)
        r = detect(Tv, Th, center=(C, C), r_px=_ais_geometry(d)['search_m'] / 10)
        if r is None or r['status'] != 'ship': continue
        fm = f[r['mask']]
        rows.append(dict(i=i, region=df.region[i], label=df.label[i], L=df.length_m[i], moving=df.sog[i] >= 0.5,
                         frac_supp=np.mean(fm < 0.5), med_f=np.median(fm), n_dates=len(stack)))
T = pd.DataFrame(rows)
T.to_csv('logs/ship_clip/harbor_clean_diag_dev.csv', index=False)
print('ships measured', len(T))
print(T.groupby('moving')[['frac_supp', 'med_f']].describe().round(2).T.to_string())
print('share of ships with >50% of pixels dimmed >=2x:', T.groupby('moving').apply(lambda g: (g.frac_supp > .5).mean()).round(3).to_dict())
print(T[~T.moving].groupby('label').apply(lambda g: pd.Series({'n': len(g), 'share_mostly_erased': (g.frac_supp > .5).mean()})).round(2))
