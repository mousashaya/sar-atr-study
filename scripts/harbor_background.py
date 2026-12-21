"""
Static-harbor removal for Sentinel-1 ship chips, built from the chips themselves (full scenes were deleted).

For a target chip:
 1. Same pass ("track"): other chips whose acquisition time-of-day is within 3 min of the target's (same relative orbit
    -> same viewing geometry, so registration is a pure shift). Different dates only, one chip per date.
 2. Geolocation: per scene, an affine fit lat/lon -> (pixel_row, pixel_col) from all chips of that scene (each chip
    stores its AIS lat/lon and the scene pixel it is centred on). The target centre is mapped into each neighbour's
    scene, giving where the target centre lies inside the neighbour chip.
 3. Fine alignment: phase correlation of log-intensity windows (piers/shoreline dominate), shift <= MAXS px.
 4. Background = per-pixel PCT-th percentile over the aligned dates (low percentile: a structure must be bright on
    most dates to count as static; a berth occupied on some dates is kept as "not background").
 5. Cleaned = I * sea / max(background, sea): open sea unchanged, static bright structures pushed down to sea level.

Usage (prototype): venv/bin/python scripts/harbor_background.py --demo la
"""
import argparse
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

WIN = 256           # background window (centre of the 512 chip): 2.56 km
MAXS = 12           # max fine-alignment shift, px
PCT = 10
MIN_DATES = 8
_IDX = None


def index():
    global _IDX
    if _IDX is None:
        df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False,
                         usecols=['path', 'mmsi', 'scene', 'acq_time', 'pixel_row', 'pixel_col', 'region', 'label', 'in_classes'])
        df[['lat', 'lon']] = pd.read_csv('data/clip_ships/latlon.csv').values
        t = pd.to_datetime(df.acq_time, format='ISO8601')
        df['tod'] = t.dt.hour * 60 + t.dt.minute + t.dt.second / 60; df['date'] = t.dt.date.astype(str)
        # per-scene affine lat/lon -> row/col
        A = {}
        for sc, g in df.groupby('scene'):
            if len(g) < 4: continue
            X = np.c_[g.lat, g.lon, np.ones(len(g))]
            cr, *_ = np.linalg.lstsq(X, g[['pixel_row', 'pixel_col']].values, rcond=None)
            res = np.abs(X @ cr - g[['pixel_row', 'pixel_col']].values).max()
            if res < 30: A[sc] = cr
        df['geo_ok'] = df.scene.map(lambda s: s in A)
        _IDX = (df, A)
    return _IDX


def intensity(path):
    d = np.load(path, allow_pickle=True)
    I = d['chip_vv'].astype(np.float32) + (d['chip_vh'].astype(np.float32) if 'chip_vh' in d.files else 0)
    return np.nan_to_num(I)


def window(I, r, c, n=WIN):
    """n x n window of I centred at (r, c) (chip pixels), zero-padded."""
    out = np.zeros((n, n), np.float32)
    r0, c0 = int(round(r)) - n // 2, int(round(c)) - n // 2
    rs, cs = max(r0, 0), max(c0, 0); re, ce = min(r0 + n, I.shape[0]), min(c0 + n, I.shape[1])
    if re > rs and ce > cs: out[rs - r0:re - r0, cs - c0:ce - c0] = I[rs:re, cs:ce]
    return out


def phase_shift(a, b, maxs=MAXS):
    """Integer shift (dr, dc) of b's content relative to a (log images, same size), |shift| <= maxs; + peak score."""
    la, lb = np.log1p(a), np.log1p(b)
    la -= la.mean(); lb -= lb.mean()
    F = np.fft.fft2(la) * np.conj(np.fft.fft2(lb)); F /= np.abs(F) + 1e-9
    cc = np.fft.fftshift(np.real(np.fft.ifft2(F)))
    c0 = a.shape[0] // 2
    sub = cc[c0 - maxs:c0 + maxs + 1, c0 - maxs:c0 + maxs + 1]
    i, j = np.unravel_index(np.argmax(sub), sub.shape)
    return i - maxs, j - maxs, float(sub[i, j] / (np.std(cc) + 1e-9))


def background(row, max_dates=40, rng=None):
    """row: index row of the target chip. Returns (target_window, background, n_dates) or None."""
    df, A = index()
    I0 = intensity(row.path); T = window(I0, 256, 256)
    cand = df[(df.region == row.region) & (np.abs(df.tod - row.tod) < 3) & (df.date != row.date) & df.geo_ok]
    cand = cand[(np.abs(cand.lat - row.lat) < 0.012) & (np.abs(cand.lon - row.lon) < 0.015)]
    if cand.empty: return None
    # where the target centre falls in each candidate chip
    rc = np.array([np.r_[row.lat, row.lon, 1.0] @ A[s] for s in cand.scene])
    cand = cand.assign(tr=rc[:, 0] - cand.pixel_row.values + 256, tc=rc[:, 1] - cand.pixel_col.values + 256)
    cand = cand.assign(d=np.hypot(cand.tr - 256, cand.tc - 256))
    cand = cand[cand.d < 120].sort_values('d').drop_duplicates('date')
    if rng is not None and len(cand) > max_dates: cand = cand.sample(max_dates, random_state=0)
    else: cand = cand.head(max_dates)
    stack = []
    for _, c in cand.iterrows():
        N = intensity(c.path)
        # coarse: whole-chip phase correlation (scene geolocation has ~20 px range biases between dates)
        dr, dc, pk = phase_shift(I0, N, maxs=200)
        tr, tc = 256 - dr, 256 - dc                    # target centre inside the neighbour chip (a(x) = b(x - s))
        if pk < 15 or abs(tr - c.tr) > 60 or abs(tc - c.tc) > 60: continue
        stack.append(window(N, tr, tc))
    if len(stack) < MIN_DATES: return T, None, len(stack)
    S = np.stack(stack); S[S == 0] = np.nan
    B = np.nanpercentile(S, PCT, axis=0)
    return T, np.nan_to_num(B), len(stack)


def clean(T, B):
    sea = np.median(B[B > 0]) if (B > 0).any() else np.median(T)
    Bs = ndi.uniform_filter(np.maximum(B, sea), 3)
    return T * sea / Bs


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--demo', default='la'); ap.add_argument('--n', type=int, default=6)
    a = ap.parse_args()
    import sys; sys.path.insert(0, 'scripts')
    from ship_detect import detect
    from PIL import Image
    df, A = index()
    print('scenes with geo fit', len(A), 'of', df.scene.nunique())
    sub = df[(df.region == a.demo) & df.in_classes & df.geo_ok]
    # crowded port spots
    sub = sub[(np.abs(sub.lat - 33.755) < 0.03) & (np.abs(sub.lon + 118.23) < 0.04)] if a.demo == 'la' else sub
    rows = sub.sample(a.n, random_state=3)
    S = 'scratch/'
    tiles = []
    for _, r in rows.iterrows():
        out = background(r)
        if out is None or out[1] is None: print(r.label, 'not enough dates', None if out is None else out[2]); continue
        T, B, n = out; C = clean(T, B)
        def img(x):
            v = 10 * np.log10(np.maximum(x, 1)); lo, hi = np.percentile(v, [2, 99.7])
            return (np.clip((v - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        print(r.label, r.mmsi, r.date, 'dates', n)
        tiles.append(np.hstack([img(T), np.full((WIN, 4), 255, np.uint8), img(B), np.full((WIN, 4), 255, np.uint8), img(C)]))
    Image.fromarray(np.vstack([np.vstack([t, np.full((4, t.shape[1]), 255, np.uint8)]) for t in tiles])).save(S + 'harbor_demo.png')
