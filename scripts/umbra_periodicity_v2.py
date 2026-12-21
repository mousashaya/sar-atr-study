"""
Container-bay periodicity, FAIR retry (v2, 2026-12-04). v1 (umbra_periodicity.py) used the cached 8-bit 1 m chips,
where the ship is saturated, and put the strip at the AIS antenna position (often off the ship).
v2:
  - full-range power from the original GEC tif, warped north-up onto a 0.5 m grid (900 m x 900 m around the AIS point), dB
  - ship fit: L x B rectangle (L = AIS length, B = clip(L/7, 20, 60) m), heading = AIS heading + {-5, 0, +5} deg,
    centre searched over along-ship -L/2..+L/2 and across-ship -40..+40 m; score = mean dB inside minus mean dB of the
    DARKER of the two flanking strips (a berthed ship has water on at least one side - user's observation 2026-12-04)
  - profile = median dB across the central 60 % of the beam, every 0.5 m along the fitted ship; detrend (25 m running mean)
  - bay score = share of 3-40 m-period power in the PRE-SET bands 5.5-7.5 m (20 ft bays) and 11.5-15 m (40 ft bays + lashing)
  - control = the same profile measured ACROSS (rotated 90 deg, same centre)
Output: data/umbra_periodicity_v2.csv, figures/checks/periodicity_v2_examples.png
Usage: nice -n 10 venv/bin/python scripts/umbra_periodicity_v2.py
"""
import glob, os
from multiprocessing import Pool
import numpy as np, pandas as pd, rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from rasterio.windows import Window
from scipy.ndimage import rotate, uniform_filter, uniform_filter1d

ML = '/Volumes/Machine Learning/'; C = ML + 'chip_cache/umbra_metric/'
TIF = {os.path.basename(p).replace('_GEC.tif', ''): p for p in glob.glob(ML + 'umbra*/**/*_GEC.tif', recursive=True)}
RES, N = 0.5, 1800; CTR = N // 2
BANDS = [(5.5, 7.5), (11.5, 15.0)]


def warp(path):
    f = np.load(path, allow_pickle=True); sc = str(f['scene_id']); c, r = int(f['pixel_col']), int(f['pixel_row'])
    with rasterio.open(TIF[sc]) as s:
        A = s.transform; lon, lat = s.xy(r, c); k = 111320 * np.cos(np.radians(lat)); pix = float(np.hypot(A.a * k, A.d * 110540))
        h = int(np.ceil(700 / pix)) + 8; r0, r1, c0, c1 = max(0, r - h), min(s.height, r + h), max(0, c - h), min(s.width, c + h)
        w = Window(c0, r0, c1 - c0, r1 - r0); a = s.read(1, window=w).astype(np.float32); st = s.window_transform(w); crs = s.crs
    pw = np.zeros((N, N), np.float32)
    reproject(a ** 2, pw, src_transform=st, src_crs=crs, src_nodata=0, dst_transform=from_origin(-N / 2 * RES, N / 2 * RES, RES, RES),
              dst_crs=CRS.from_proj4(f'+proj=aeqd +lat_0={lat} +lon_0={lon} +units=m +datum=WGS84'), dst_nodata=0, resampling=Resampling.average)
    return pw, float(f['heading'])


def score(p):
    p = p[np.isfinite(p)]
    if len(p) < 120: return np.nan
    d = p - uniform_filter1d(p, 50, mode='nearest'); d = d * np.hanning(len(d))
    P = np.abs(np.fft.rfft(d, n=8192)) ** 2; per = 1 / np.maximum(np.fft.rfftfreq(8192, RES), 1e-9)
    return sum(P[(per >= lo) & (per <= hi)].sum() for lo, hi in BANDS) / (P[(per >= 3) & (per <= 40)].sum() + 1e-12)


def one(args):
    i, path, L = args
    try:
        pw, hd = warp(path)
        if not np.isfinite(hd) or hd >= 360 or (pw == 0).mean() > 0.3: return None
        db = 10 * np.log10(pw + 1e-3); db[pw == 0] = np.nan; fill = np.nanmedian(db); db = np.where(np.isfinite(db), db, fill)
        nl, B = int(L / RES), int(np.clip(L / 7, 20, 60) / RES); best = None
        for dh in (-5, 0, 5):
            R = rotate(db, hd + dh, reshape=False, order=1, mode='nearest')          # ship axis -> vertical (bow up)
            M = uniform_filter(R, (nl, B), mode='nearest')
            for ay in range(-nl // 2, nl // 2 + 1, 10):
                for ax in range(-80, 81, 10):
                    y, x = CTR + ay, CTR + ax; ins = M[y, x]; fl = min(M[y, x - B], M[y, x + B])
                    if best is None or ins - fl > best[0]: best = (ins - fl, dh, y, x)
        _, dh, y, x = best; R = rotate(db, hd + dh, reshape=False, order=1, mode='nearest')
        b0, b1 = x - int(0.3 * B), x + int(0.3 * B) + 1; prof = np.median(R[y - nl // 2:y + nl // 2, b0:b1], 1)
        across = np.median(R[y - B // 2:y + B // 2, x - nl // 2:x + nl // 2].T[:, int(0.2 * B):int(0.8 * B)], 1)
        crop = R[max(0, y - nl // 2 - 60):y + nl // 2 + 60, max(0, x - B * 2):x + B * 2]
        return dict(row=i, fit=best[0], dh=dh, dy=(y - CTR) * RES, dx=(x - CTR) * RES, bay=score(prof), bay_ctrl=score(across)), prof, crop
    except Exception as e:
        print('err', i, str(e)[:80], flush=True); return None


if __name__ == '__main__':
    m = pd.read_csv(C + 'us_meta.csv', dtype={'mmsi': str}); K = pd.read_csv('data/umbra_us_container_byname.csv', dtype={'mmsi': str}).set_index('mmsi')
    with Pool(3) as p: res = p.map(one, list(zip(range(len(m)), m.path, m.length_m)), chunksize=4)
    ok = [r for r in res if r is not None]; R = pd.DataFrame([r[0] for r in ok]).merge(m[['mmsi', 'label', 'length_m']], left_on='row', right_index=True)
    R.to_csv('data/umbra_periodicity_v2.csv', index=False); print(len(R), 'chips scored', flush=True)
    from sklearn.metrics import roc_auc_score as auc
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    V = R.groupby('mmsi').agg(label=('label', 'first'), L=('length_m', 'first'), bay=('bay', 'mean'), ctrl=('bay_ctrl', 'mean')).join(K[['container']]).dropna(subset=['bay', 'ctrl'])
    V['grp'] = np.where(V.label == 'Tanker', 'tanker', np.where(V.container == True, 'container (named)', 'other cargo'))
    print(V.grp.value_counts().to_dict()); print(V.groupby('grp')[['L', 'bay', 'ctrl']].median().round(3))
    for a, b in [('container (named)', 'tanker'), ('other cargo', 'tanker'), ('container (named)', 'other cargo')]:
        s = V[V.grp.isin([a, b])]; y = (s.grp == a).astype(int)
        print(f'{a} vs {b}: AUC bay {100 * auc(y, s.bay):.1f} | control {100 * auc(y, s.ctrl):.1f} | length {100 * auc(y, s.L):.1f}')
    y = (V.label == 'Tanker').astype(int).values; cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for nm, cols in [('length', ['L']), ('bay', ['bay']), ('length + bay', ['L', 'bay']), ('length + control', ['L', 'ctrl'])]:
        Z = V[cols].values; Z = (Z - Z.mean(0)) / Z.std(0)
        print(f'Cargo vs Tanker {nm:16s} AUC {100 * auc(y, cross_val_predict(LogisticRegression(), Z, y, cv=cv, method="predict_proba")[:, 1]):.1f}')
    mid = V[(V.L >= 150) & (V.L <= 250)]; yc = (mid.label == 'Cargo').astype(int)
    print(f'L 150-250 m ({len(mid)} vessels, {int((1 - yc).sum())} tankers): AUC bay {100 * auc(yc, mid.bay):.1f} control {100 * auc(yc, mid.ctrl):.1f} length {100 * auc(yc, mid.L):.1f}')
    # figure: fitted ship crop (rotated, bow up) + profile, 3 per group
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    byrow = {r[0]['row']: r for r in ok}; fig, ax = plt.subplots(3, 6, figsize=(18, 11))
    for g_i, g in enumerate(['container (named)', 'other cargo', 'tanker']):
        for j, mm in enumerate(V[V.grp == g].sample(3, random_state=2).index):
            i = int(R[R.mmsi == mm].row.iloc[0]); d, prof, crop = byrow[i]
            ax[g_i, 2 * j].imshow(crop, cmap='gray', vmin=np.percentile(crop, 5), vmax=np.percentile(crop, 99.5), aspect='equal'); ax[g_i, 2 * j].axis('off')
            ax[g_i, 2 * j].set_title(f'{g}\n{m.length_m[i]:.0f} m', fontsize=9)
            ax[g_i, 2 * j + 1].plot(np.arange(len(prof)) * RES, prof, lw=.8, color='#2a6fb0'); ax[g_i, 2 * j + 1].set_title(f'bay score {d["bay"]:.2f}', fontsize=9)
            ax[g_i, 2 * j + 1].set_xlabel('metres along fitted ship (from bow)', fontsize=8); ax[g_i, 2 * j + 1].set_ylabel('dB', fontsize=8)
    fig.suptitle('v2: fitted ship (full-range Umbra, 0.5 m, ship axis vertical) and brightness along it', fontsize=12)
    fig.tight_layout(); fig.savefig('figures/checks/periodicity_v2_examples.png', dpi=100); print('figure saved')
