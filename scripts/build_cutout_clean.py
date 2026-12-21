"""
Cutouts after STATIC-HARBOR REMOVAL (user request 2026-11-17: "for harbor we absolutely need to remove the static part").

Per location cell (region, satellite track, ~1 km lat/lon cell):
  1. reference chip = the chip nearest the cell centre;
  2. up to 40 other dates of the same track within ~1.2 km: each whole chip aligned to the reference by phase
     correlation (shift <= 200 px, peak score >= 15; scene geolocation alone has ~20 px biases), stacked;
  3. background = per-pixel 10th percentile over dates (bright on >= 90% of dates = static: piers, breakwaters,
     cranes, terminals; a berth occupied on some dates is kept). Needs >= 8 aligned dates, else no cleaning.
Per chip: align to the reference, cut the centre 256 px (2.56 km), multiply VV and VH by sea / max(background, sea)
(open sea unchanged, static structures pushed to sea level), then the same detector + gates + cutout as before
(scripts/ship_detect.py, scripts/build_cutout_cache.py) on the cleaned image.

Output: /Volumes/Machine Learning/chip_cache/cutout48x16_clean.npy (row-aligned with index.csv),
        data/clip_ships/cutout_clean_meta.csv (status, L_img, W_img, bg_dates)
Usage: nice -n 10 venv/bin/python scripts/build_cutout_clean.py [n_workers]
"""
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from app.routes import _ais_geometry
from ship_detect import detect
from harbor_background import phase_shift, window
from build_cutout_cache import H_OUT, W_OUT, MARGIN, db

OUT = '/Volumes/Machine Learning/chip_cache/cutout48x16_clean.npy'
PCT, MIN_DATES, MAX_DATES, PEAK = 10, 8, 40, 15.0
C = 128                                   # centre of the 256 window


def load(p):
    d = np.load(p, allow_pickle=True)
    vv = np.nan_to_num(d['chip_vv'].astype(np.float32))
    vh = np.nan_to_num(d['chip_vh'].astype(np.float32)) if 'chip_vh' in d.files else np.zeros_like(vv)
    return d, vv, vh


def make_cutout(vv, vh, r):
    keep = ndi.binary_dilation(r['mask'], iterations=MARGIN)
    u, v = r['u'], r['v']
    if u[0] < 0: u, v = -u, -v
    cc = np.arange(W_OUT) - (W_OUT - 1) / 2; rr = np.arange(H_OUT) - (H_OUT - 1) / 2
    Cc, R = np.meshgrid(cc, rr)
    crd = np.array([r['cy'] + Cc * u[1] + R * v[1], r['cx'] + Cc * u[0] + R * v[0]])
    out = np.zeros((3, H_OUT, W_OUT), np.float32)
    m = ndi.map_coordinates(keep.astype(np.float32), crd, order=1, cval=0) > 0.5
    out[0] = np.where(m, ndi.map_coordinates(db(vv), crd, order=1, cval=0), 0)
    out[1] = np.where(m, ndi.map_coordinates(db(vh) + 1.0, crd, order=1, cval=0), 0)
    out[2] = m
    return out.astype(np.float16)


def do_cell(job):
    targets, ref_path, nbr_paths = job            # targets: list of (row_index, path)
    bg = None
    if len(nbr_paths) >= MIN_DATES:
        _, rv, rh = load(ref_path); R = rv + rh
        stack = []
        for p in nbr_paths:
            try:
                _, nv, nh = load(p); N = nv + nh
            except Exception:
                continue
            dr, dc, pk = phase_shift(R, N, maxs=200)
            if pk < PEAK: continue
            W = window(N, 256 - dr, 256 - dc, 512); W[W == 0] = np.nan
            stack.append(W)
        if len(stack) >= MIN_DATES:
            bg = np.nanpercentile(np.stack(stack), PCT, axis=0); n_bg = len(stack)
    out = []
    for i, p in targets:
        try:
            d, vv, vh = load(p)
            I = vv + vh; nb = 0
            Tv, Th = window(vv, 256, 256, 256), window(vh, 256, 256, 256)
            if bg is not None:
                dr, dc, pk = phase_shift(R, I, maxs=200) if p != ref_path else (0, 0, 99.0)
                if pk >= PEAK:
                    B = np.nan_to_num(window(bg, 256 - dr, 256 - dc, 256))
                    sea = np.median(B[B > 0]) if (B > 0).any() else np.median(Tv + Th)
                    f = sea / ndi.uniform_filter(np.maximum(B, sea), 3)
                    Tv, Th = Tv * f, Th * f; nb = n_bg
            g = _ais_geometry(d)
            r = detect(Tv, Th, center=(C, C), r_px=g['search_m'] / 10)
            if r is None:
                out.append((i, np.zeros((3, H_OUT, W_OUT), np.float16), ('none', np.nan, np.nan, nb)))
            else:
                out.append((i, make_cutout(Tv, Th, r), (r['status'], r['length_m'], r['width_m'], nb)))
        except Exception:
            out.append((i, np.zeros((3, H_OUT, W_OUT), np.float16), ('error', np.nan, np.nan, 0)))
    return out


def jobs():
    df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False,
                     usecols=['path', 'acq_time', 'region', 'in_classes'])
    df[['lat', 'lon']] = pd.read_csv('data/clip_ships/latlon.csv').values
    ok = df.in_classes.values & pd.read_csv('data/clip_ships/locate.csv').ok.values
    t = pd.to_datetime(df.acq_time, format='ISO8601')
    df['tod'] = t.dt.hour * 60 + t.dt.minute + t.dt.second / 60; df['date'] = t.dt.date.astype(str)
    tid = np.zeros(len(df), int)
    for _, g in df.groupby('region'):
        u = np.sort(g.tod.unique()); br = np.r_[0, np.cumsum(np.diff(u) > 3)]
        tid[g.index] = g.tod.map(dict(zip(u, br))).values
    df['track'] = tid
    df['cy'] = (df.lat / 0.01).round().astype(int); df['cx'] = (df.lon / 0.012).round().astype(int)
    J = []
    for (reg, tr), G in df.groupby(['region', 'track']):
        for (cy, cx), cell in G[ok[G.index]].groupby(['cy', 'cx']):
            la, lo = cy * 0.01, cx * 0.012
            near = G[(np.abs(G.lat - la) < 0.012) & (np.abs(G.lon - lo) < 0.014)]
            ref = near.iloc[np.argmin(np.hypot(near.lat - la, near.lon - lo))]
            nb = near[near.date != ref.date].assign(dd=np.hypot(near.lat - la, near.lon - lo)).sort_values('dd')
            nb = nb.drop_duplicates('date').head(MAX_DATES)
            J.append(([(int(i), p) for i, p in zip(cell.index, cell.path)], ref.path,
                      list(nb.path) if len(nb) >= MIN_DATES else []))
    return len(df), J


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n, J = jobs()
    J.sort(key=lambda j: -(len(j[0]) + len(j[2])))
    print('cells', len(J), 'with background', sum(1 for j in J if j[2]), 'chips', sum(len(j[0]) for j in J), flush=True)
    X = np.lib.format.open_memmap(OUT, mode='w+', dtype=np.float16, shape=(n, 3, H_OUT, W_OUT))
    meta = pd.DataFrame({'status': [None] * n, 'L_img': np.nan, 'W_img': np.nan, 'bg_dates': 0})
    done = 0
    with Pool(nw) as pool:
        for k, res in enumerate(pool.imap_unordered(do_cell, J)):
            for i, x, m in res:
                X[i] = x; meta.loc[i, ['status', 'L_img', 'W_img', 'bg_dates']] = m
            done += len(res)
            if k % 500 == 0: print(k, 'cells', done, 'chips', flush=True)
    X.flush(); meta.to_csv('data/clip_ships/cutout_clean_meta.csv', index=False)
    print(meta.status.value_counts()); print('chips cleaned (bg_dates>0):', (meta.bg_dates > 0).sum())


if __name__ == '__main__':
    main()
