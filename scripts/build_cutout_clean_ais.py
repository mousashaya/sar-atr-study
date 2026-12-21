"""
Static-harbour removal with an AIS "empty berth" background (fix for the diagnosis in diagnose_harbor_clean.py:
the original 10th-percentile background treated a berth that is occupied on >= 90 % of dates as static structure
and dimmed the ship moored there; ~17 % of berthed ships were mostly erased).

Same as build_cutout_clean.py, except that on every neighbour date the footprint of EVERY AIS-matched ship present in
that scene (all chips in index.csv of that scene: disc of radius 0.6 x AIS length + 30 m around its AIS pixel) is set
to missing before the per-pixel percentile. Each pixel's background therefore comes only from dates when AIS shows no
ship there. Pixels with fewer than MIN_FREE free dates get no cleaning (factor 1).
Limits: ships without AIS or < 25 m (not in the index) are not masked; AIS positions are not hull centres (hence the margin).

  --diag N : on the same random development cells as diagnose_harbor_clean.py, compare target-ship dimming (old vs AIS
             background) and how much static structure is still removed; writes logs/ship_clip/harbor_clean_ais_diag_dev.csv
  default  : full rebuild -> /Volumes/Machine Learning/chip_cache/cutout48x16_cleanais.npy, data/clip_ships/cutout_cleanais_meta.csv
Usage: nice -n 10 venv/bin/python scripts/build_cutout_clean_ais.py [--diag 300] [--workers 6]
"""
import argparse, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import ndimage as ndi
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from app.routes import _ais_geometry
from ship_detect import detect
from harbor_background import phase_shift, window
from build_cutout_clean import jobs, load, make_cutout, PCT, MIN_DATES, PEAK, C, H_OUT, W_OUT

MIN_FREE = 5
OUT = '/Volumes/Machine Learning/chip_cache/cutout48x16_cleanais.npy'
IX = pd.read_csv('data/clip_ships/index.csv', usecols=['path', 'scene', 'pixel_row', 'pixel_col', 'length_m'], low_memory=False)
P2I = dict(zip(IX.path, IX.index))
SC = {s: g[['pixel_row', 'pixel_col', 'length_m']].values for s, g in IX.groupby('scene')}
yy, xx = np.mgrid[:512, :512]


def ship_mask(path, shape):
    """Footprints of all AIS ships in this chip's scene, in this chip's pixel coordinates (10 m px)."""
    i = P2I[path]; pr, pc, sc = IX.pixel_row[i], IX.pixel_col[i], IX.scene[i]
    m = np.zeros(shape, bool)
    for r, c, L in SC[sc]:
        y, x = r - pr + shape[0] // 2, c - pc + shape[1] // 2
        rad = (0.6 * (L if np.isfinite(L) and L > 0 else 100) + 30) / 10
        if -rad <= y < shape[0] + rad and -rad <= x < shape[1] + rad:
            y0, y1, x0, x1 = int(max(y - rad, 0)), int(min(y + rad + 1, shape[0])), int(max(x - rad, 0)), int(min(x + rad + 1, shape[1]))
            m[y0:y1, x0:x1] |= (yy[y0:y1, x0:x1] - y) ** 2 + (xx[y0:y1, x0:x1] - x) ** 2 <= rad * rad
    return m


def backgrounds(ref_path, nbr):
    """(old 10th-percentile background, AIS empty-berth background, R, n_dates) in reference-chip coordinates."""
    _, rv, rh = load(ref_path); R = rv + rh; old, new = [], []
    for p in nbr:
        try:
            _, nv, nh = load(p); N = nv + nh
        except Exception:
            continue
        dr, dc, pk = phase_shift(R, N, maxs=200)
        if pk < PEAK: continue
        W = window(N, 256 - dr, 256 - dc, 512); W[W == 0] = np.nan; old.append(W.copy())
        Mw = window(ship_mask(p, N.shape).astype(np.float32), 256 - dr, 256 - dc, 512) > 0.5
        W[Mw] = np.nan; new.append(W)
    if len(old) < MIN_DATES: return None
    old, new = np.stack(old), np.stack(new)
    Bn = np.nanpercentile(new, PCT, axis=0); Bn[np.isfinite(new).sum(0) < MIN_FREE] = np.nan
    return np.nanpercentile(old, PCT, axis=0), Bn, R, len(old)


def factor(B, Tv, Th):
    sea_src = B[np.isfinite(B) & (B > 0)]
    sea = np.median(sea_src) if len(sea_src) else np.median(Tv + Th)
    Bf = np.where(np.isfinite(B), B, sea)               # no free dates -> treat as sea (no cleaning)
    return sea / ndi.uniform_filter(np.maximum(Bf, sea), 3)


def do_cell(job):
    targets, ref_path, nbr = job
    bgs = backgrounds(ref_path, nbr) if len(nbr) >= MIN_DATES else None
    out = []
    for i, p in targets:
        try:
            d, vv, vh = load(p); nb = 0
            Tv, Th = window(vv, 256, 256, 256), window(vh, 256, 256, 256)
            if bgs is not None:
                _, Bn, R, n_bg = bgs
                dr, dc, pk = phase_shift(R, vv + vh, maxs=200) if p != ref_path else (0, 0, 99.0)
                if pk >= PEAK:
                    f = factor(window(Bn, 256 - dr, 256 - dc, 256), Tv, Th)   # NaN (no free dates) and padding -> sea
                    Tv, Th = Tv * f, Th * f; nb = n_bg
            r = detect(Tv, Th, center=(C, C), r_px=_ais_geometry(d)['search_m'] / 10)
            if r is None:
                out.append((i, np.zeros((3, H_OUT, W_OUT), np.float16), ('none', np.nan, np.nan, nb)))
            else:
                out.append((i, make_cutout(Tv, Th, r), (r['status'], r['length_m'], r['width_m'], nb)))
        except Exception:
            out.append((i, np.zeros((3, H_OUT, W_OUT), np.float16), ('error', np.nan, np.nan, 0)))
    return out


def window_nan(B, r, c, n):
    """window() keeping NaN (missing background) instead of zero padding."""
    Z = window(np.nan_to_num(B, nan=-1.0), r, c, n); Z[Z < 0] = np.nan; Z[Z == 0] = np.nan
    return Z


def diag(n_cells):
    DEV = ['gulfeast', 'newengland', 'gulf', 'la', 'puget']
    df = pd.read_csv('data/clip_ships/index.csv', low_memory=False, usecols=['region', 'sog', 'label', 'length_m'])
    raw = pd.read_csv('data/clip_ships/cutout_meta.csv')
    n, J = jobs()
    J = [j for j in J if j[2] and df.region[j[0][0][0]] in DEV]
    rng = np.random.default_rng(0)
    J = [J[k] for k in rng.choice(len(J), min(n_cells, len(J)), replace=False)]
    rows = []
    for targets, ref_path, nbr in J:
        bgs = backgrounds(ref_path, nbr)
        if bgs is None: continue
        Bo, Bn, R, nd = bgs
        for i, p in targets[:5]:
            if raw.status[i] != 'ship': continue
            d, vv, vh = load(p)
            dr, dc, pk = phase_shift(R, vv + vh, maxs=200) if p != ref_path else (0, 0, 99.0)
            if pk < PEAK: continue
            Tv, Th = window(vv, 256, 256, 256), window(vh, 256, 256, 256)
            fo = factor(np.nan_to_num(window(Bo, 256 - dr, 256 - dc, 256)), Tv, Th)
            fn = factor(window_nan(Bn, 256 - dr, 256 - dc, 256), Tv, Th)
            r = detect(Tv, Th, center=(C, C), r_px=_ais_geometry(d)['search_m'] / 10)
            if r is None or r['status'] != 'ship': continue
            m = r['mask']; ring = ndi.binary_dilation(m, iterations=15) & ~ndi.binary_dilation(m, iterations=3)
            rows.append(dict(i=i, label=df.label[i], moving=df.sog[i] >= 0.5,
                             supp_old=np.mean(fo[m] < .5), supp_new=np.mean(fn[m] < .5),
                             # static structure still removed: share of the image dimmed >= 2x away from the ship
                             struct_old=np.mean(fo[~ring & ~m] < .5), struct_new=np.mean(fn[~ring & ~m] < .5)))
    T = pd.DataFrame(rows); T.to_csv('logs/ship_clip/harbor_clean_ais_diag_dev.csv', index=False)
    print('ships', len(T))
    for mv, g in T.groupby('moving'):
        print('moving' if mv else 'berthed', len(g), 'mostly erased old %.3f new %.3f' % ((g.supp_old > .5).mean(), (g.supp_new > .5).mean()),
              '| mean ship px dimmed old %.3f new %.3f' % (g.supp_old.mean(), g.supp_new.mean()),
              '| background dimmed old %.3f new %.3f' % (g.struct_old.mean(), g.struct_new.mean()))
    print(T[~T.moving].groupby('label')[['supp_old', 'supp_new']].apply(lambda g: (g > .5).mean()).round(2))


def main(workers):
    n, J = jobs()
    J.sort(key=lambda j: -(len(j[0]) + len(j[2])))
    X = np.lib.format.open_memmap(OUT, mode='w+', dtype=np.float16, shape=(n, 3, H_OUT, W_OUT))
    meta = pd.DataFrame({'status': [None] * n, 'L_img': np.nan, 'W_img': np.nan, 'bg_dates': 0})
    done = 0
    with Pool(workers) as pool:
        for k, res in enumerate(pool.imap_unordered(do_cell, J)):
            for i, x, m in res:
                X[i] = x; meta.loc[i, ['status', 'L_img', 'W_img', 'bg_dates']] = m
            done += len(res)
            if k % 500 == 0: print(k, 'cells', done, 'chips', flush=True)
    X.flush(); meta.to_csv('data/clip_ships/cutout_cleanais_meta.csv', index=False)
    print(meta.status.value_counts())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--diag', type=int, default=0); ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    diag(a.diag) if a.diag else main(a.workers)
