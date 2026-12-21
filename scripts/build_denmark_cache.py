"""
crop96 cache for the Denmark S1 chips (same view as build_clip_cache.py: 96 px / 960 m window, VV+VH dB, 2-98 % stretch,
224 px uint8), row i = row i of data/denmark_s1_index.csv.

Ship location differs from build_clip_cache.py: there the search radius grows with sog*dt (AIS age). Denmark AIS is only
seconds old, but a moving ship is displaced ALONG AZIMUTH (image rows in GRD) by ~ (R/V) * v_radial, R/V ~ 110 s for S1 IW
(measured here: moving ships spread +-27 px in rows, +-3 px in columns). So the search window is a box:
  rows  +- clip(15 + sog[m/s] * (110 + dt) / 10, 15, 100) px,  cols +- clip(15 + sog[m/s] * dt / 10, 15, 40) px
and the ship = max LOCAL contrast (3x3 mean / 41x41 mean) in that box (default; LOCATE=global uses brightest 5x5 mean, which can jump onto land). contrast = peak / chip median (low = no visible ship, e.g. berthed in port).
Output: /Volumes/Machine Learning/chip_cache/denmark_crop96.npy (N,2,224,224), data/denmark_s1_locate.csv
Also used for the US S1 set (Doppler-aware rebuild of clip_crop96, 2026-12-03):
  nice -n 10 venv/bin/python scripts/build_denmark_cache.py --index data/clip_ships/index.csv --out '/Volumes/Machine Learning/chip_cache/clip_crop96_doppler.npy' --locate data/clip_ships/locate_doppler.csv
Usage: nice -n 10 venv/bin/python scripts/build_denmark_cache.py [--workers 6]
"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.ndimage import uniform_filter
sys.path.insert(0, os.path.dirname(__file__))
from build_clip_cache import view, S, CROP

OUT = '/Volumes/Machine Learning/chip_cache/denmark_crop96.npy'; INDEX = 'data/denmark_s1_index.csv'
LOCAL = os.environ.get('LOCATE', 'local') == 'local'  # 'local' (default): pick the max LOCAL contrast in the box; 'global': max 5x5 brightness


def work(args):
    i, p, sog, dt = args
    try:
        f = np.load(p, allow_pickle=True); vv = np.nan_to_num(f['chip_vv'].astype(np.float32)); vh = np.nan_to_num(f['chip_vh'].astype(np.float32)) if 'chip_vh' in f.files else vv
        v = 0.0 if not np.isfinite(sog) or sog > 50 else sog * 0.5144; dt = 0.0 if not np.isfinite(dt) else abs(dt)
        rr, rc = int(np.clip(15 + v * (110 + dt) / 10, 15, 100)), int(np.clip(15 + v * dt / 10, 15, 40))
        h, w = vv.shape; cy, cx = h // 2, w // 2
        sm = uniform_filter(vv, 5)
        lc = uniform_filter(vv, 3) / (uniform_filter(vv, 41) + 1e-6)   # local (CFAR-like) contrast: bright vs its own 410 m surroundings
        box = (lc if LOCAL else sm)[cy - rr:cy + rr + 1, cx - rc:cx + rc + 1]
        k = np.unravel_index(np.argmax(box), box.shape); py, px = cy - rr + k[0], cx - rc + k[1]
        pad = CROP // 2
        cvv = np.pad(vv, pad, mode='reflect')[py:py + CROP, px:px + CROP]; cvh = np.pad(vh, pad, mode='reflect')[py:py + CROP, px:px + CROP]
        return i, view(cvv, cvh), dict(off_r=int(py - cy), off_c=int(px - cx), search_rows=rr, search_cols=rc,
                                       contrast=float(sm[py, px] / (np.median(vv) + 1e-6)), local_contrast=float(lc[py, px]), ok=True)
    except Exception as e:
        return i, None, dict(off_r=0, off_c=0, search_rows=0, search_cols=0, contrast=np.nan, ok=False, err=str(e)[:80])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--index', default=INDEX); ap.add_argument('--out', default=OUT)
    ap.add_argument('--locate', default='data/denmark_s1_locate.csv'); a = ap.parse_args(); INDEX, OUT = a.index, a.out
    df = pd.read_csv(INDEX, usecols=['path', 'sog', 'dt_sec'], low_memory=False); N = len(df)
    X = np.lib.format.open_memmap(OUT, mode='w+', dtype=np.uint8, shape=(N, 2, S, S)); meta = [None] * N
    print(N, 'chips ->', OUT, flush=True)
    with Pool(a.workers) as pool:
        for k, (i, v, m) in enumerate(pool.imap_unordered(work, list(zip(range(N), df.path, df.sog, df.dt_sec)), chunksize=32)):
            if v is not None: X[i] = v
            meta[i] = m
            if k % 20000 == 0: print(k, flush=True)
    X.flush(); L = pd.DataFrame(meta); L.to_csv(a.locate, index=False)
    print('done', int(L.ok.sum()), 'ok', int((~L.ok).sum()), 'failed | contrast quartiles', L.contrast.quantile([.1, .25, .5, .75]).round(1).to_dict())
