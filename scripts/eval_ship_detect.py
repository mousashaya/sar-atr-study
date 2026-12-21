"""
Score image-only ship finding/measurement (scripts/ship_detect.py) against AIS on Sentinel-1 chips.
AIS position (+ drift/Doppler allowance) only picks which blob is the vessel; length/orientation come from the image.
Usage: venv/bin/python scripts/eval_ship_detect.py [n_chips]
"""
import sys, glob, random
import numpy as np
import pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from app.routes import _ais_geometry
from ship_detect import detect, axis_error_deg

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
random.seed(0)
files = sorted(glob.glob('/Volumes/Machine Learning/sar_ship_chips*/*/*.npz')); random.shuffle(files)
rows = []
for p in files:
    if len(rows) >= N: break
    d = np.load(p, allow_pickle=True)
    hdg, L = float(d['heading']), float(d['length_m'])
    if not (0 < hdg < 360) or L <= 0: continue
    if float(d['sog']) * 0.5144 * float(d['dt_sec']) > 500: continue
    vv = d['chip_vv'].astype(np.float32)
    if (vv == 0).mean() > 0.2: continue
    g = _ais_geometry(d)
    r = detect(vv, d['chip_vh'] if 'chip_vh' in d.files else None, r_px=g['search_m'] / 10)
    off = bool(d['lat'] < 28.5 and d['lon'] > -94.0)
    row = dict(L_ais=L, moving=float(d['sog']) >= 1, offshore=off, found=r is not None)
    if r is not None:
        row.update(L_img=r['length_m'], W_img=r['width_m'], L_corr=r['length_corr_m'], L_ext=r['length_ext_m'],
                   W_ext=r['width_ext_m'], ang_err=axis_error_deg(r['u'], g['u']), elong=r['elong'],
                   elong_mom=r['elong_mom'], status=r['status'], peak_db=r['peak_db'])
    rows.append(row)
df = pd.DataFrame(rows)
df['L_ratio'] = df['L_img'] / df['L_ais']
df['size'] = pd.cut(df['L_ais'], [0, 60, 100, 150, 200, 500], labels=['<60 m', '60-100', '100-150', '150-200', '>200 m'])
df.to_csv('logs/ship_detect_eval.csv', index=False)

df['Lc_ratio'] = df['L_corr'] / df['L_ais']
df['Le_ratio'] = df['L_ext'] / df['L_ais']


def summ(s):
    f = s[s.found]
    sh = f[f.status == 'ship']               # passed the shape/size gates
    w25 = lambda r: 100 * ((r - 1).abs() <= .25).mean()
    return pd.Series({'n': len(s), 'found %': 100 * s.found.mean(), 'accepted %': 100 * len(sh) / len(s),
                      'old len w25 (all found)': w25(f.Le_ratio),
                      'len ratio (acc)': sh.L_ratio.median(), 'len w25 (acc)': w25(sh.L_ratio),
                      'corr len ratio (acc)': sh.Lc_ratio.median(), 'corr len w25 (acc)': w25(sh.Lc_ratio),
                      'angle med (acc)': sh.ang_err.median(), 'angle<15 % (acc)': 100 * (sh.ang_err < 15).mean()})
pd.set_option('display.width', 200); pd.set_option('display.precision', 2)
print('chips', len(df))
print('\nstatus of found blobs\n', df[df.found].status.value_counts())
acc = df[df.status == 'ship']
print('\ncorr(L_img, L_ais) accepted: %.2f  corrected: %.2f  old extent, all found: %.2f' % (
    np.corrcoef(acc.L_img, acc.L_ais)[0, 1], np.corrcoef(acc.L_corr, acc.L_ais)[0, 1],
    np.corrcoef(df[df.found].L_ext, df[df.found].L_ais)[0, 1]))
print('\nby size\n', df.groupby('size', observed=True).apply(summ, include_groups=False))
print('\nby place\n', df.groupby('offshore').apply(summ, include_groups=False))
print('\nby motion\n', df.groupby('moving').apply(summ, include_groups=False))
