"""
One-to-one matching of AIS ships to image blobs, per Sentinel-1 scene (user, 2026-11-17: "if there are more than one
vessel then use them all and get scoring on all to be honest").

Stage 1 (per chip, all chips in the index, any class): CFAR blobs (same detector as scripts/ship_detect.py), recorded in
         SCENE pixel coordinates (chip = scene[row-256:row+256, col-256:col+256], verified exact).
Stage 2 (per scene): every AIS ship (unique scene+MMSI) may claim blobs within its own search radius
         (_ais_geometry: 150 m + drift + Doppler, <= 1 km) that are at least 1/4 as bright as its brightest candidate.
         Assignment is one-to-one (Hungarian). Cost = brightness rank among the ship's candidates + 0.5 * distance/radius,
         so a ship with no competitor keeps exactly the old choice (brightest blob in its circle); only when two ships
         want the same blob is it given to one of them, and the other takes its next candidate or stays unmatched.
Stage 3: cigar cutout of the matched blob (same canvas as build_cutout_cache.py) for every in-class chip.

Outputs: data/clip_ships/blobs_all.parquet (stage 1), data/clip_ships/match.csv (row-aligned with index.csv:
         matched, contested, n_cand, blob_r, blob_c, same_as_old), /Volumes/Machine Learning/chip_cache/cutout48x16_matched.npy,
         data/clip_ships/cutout_matched_meta.csv (status, L_img, W_img)
Usage: nice -n 10 venv/bin/python scripts/match_ships.py [n_workers]
"""
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from app.routes import _ais_geometry
from ship_detect import cfar_mask, detect
import build_cutout_cache as bcc

OUT = '/Volumes/Machine Learning/chip_cache/cutout48x16_matched.npy'


def blobs(p):
    """All CFAR blobs of one chip: local centroid, peak, size; plus the ship's search radius in px."""
    try:
        d = np.load(p, allow_pickle=True)
        vv = d['chip_vv'].astype(np.float64); vh = d['chip_vh'].astype(np.float64) if 'chip_vh' in d.files else 0.0
        I = np.nan_to_num(vv + vh)
        m = ndi.binary_closing(cfar_mask(I), np.ones((3, 3)))
        lab, n = ndi.label(m)
        r_px = _ais_geometry(d)['search_m'] / 10
        if n == 0: return r_px, np.zeros((0, 4))
        idx = np.arange(1, n + 1)
        size = ndi.sum(np.ones_like(I), lab, idx); peak = ndi.maximum(I, lab, idx)
        c = np.array(ndi.center_of_mass(I, lab, idx)).reshape(-1, 2)
        k = size >= 3
        return r_px, np.column_stack([c[k], peak[k], size[k]])
    except Exception:
        return np.nan, np.zeros((0, 4))


def cut(args):
    p, lr, lc = args
    try:
        d = np.load(p, allow_pickle=True)
        vv = d['chip_vv'].astype(np.float32); vh = d['chip_vh'].astype(np.float32) if 'chip_vh' in d.files else None
        r = detect(vv, vh, center=(lr, lc), r_px=1.5)
        if r is None: return np.zeros((3, 16, 48), np.float16), ('none', np.nan, np.nan)
        return bcc.render(vv, vh, r), (r['status'], r['length_m'], r['width_m'])
    except Exception:
        return np.zeros((3, 16, 48), np.float16), ('error', np.nan, np.nan)


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    df = pd.read_csv('data/clip_ships/index.csv', usecols=['path', 'scene', 'mmsi', 'pixel_row', 'pixel_col', 'in_classes'],
                     dtype={'mmsi': str}, low_memory=False)
    ok = df.in_classes.values & pd.read_csv('data/clip_ships/locate.csv').ok.values
    # one AIS ship = (scene, mmsi); keep the first chip of duplicates (same scene in two region folders)
    first = ~df.duplicated(['scene', 'mmsi'])
    rows = np.nonzero(first.values)[0]
    import os
    if os.path.exists('data/clip_ships/blobs_all.parquet'):
        A = pd.read_parquet('data/clip_ships/blobs_all.parquet'); print('stage 1: reusing saved blobs', len(A), flush=True)
    else:
        print('stage 1: blobs in', len(rows), 'chips', flush=True)
        with Pool(nw) as pool: res = pool.map(blobs, df.path.values[rows], chunksize=64)
        rec = []
        for i, (r_px, B) in zip(rows, res):
            R0, C0 = round(df.pixel_row[i]) - 256, round(df.pixel_col[i]) - 256
            for (br, bc, pk, sz) in B:
                rec.append((i, r_px, br + R0, bc + C0, br, bc, pk, sz, np.hypot(br - 256, bc - 256)))
        A = pd.DataFrame(rec, columns=['row', 'r_px', 'sr', 'sc', 'lr', 'lc', 'peak', 'size', 'd'])
        A['scene'] = df.scene.values[A.row]; A.to_parquet('data/clip_ships/blobs_all.parquet')
    print('stage 2: matching', flush=True)
    C = A[A.d <= A.r_px].copy()
    C['pmax'] = C.groupby('row').peak.transform('max'); C = C[C.peak >= 0.25 * C.pmax]
    C['rank'] = C.groupby('row').peak.rank(ascending=False, method='first') - 1
    C['old'] = C['rank'] == 0
    C['bid'] = C.scene + ':' + (C.sr.round() / 2).round().astype(int).astype(str) + ':' + (C.sc.round() / 2).round().astype(int).astype(str)
    n = len(df)
    matched = np.zeros(n, bool); contested = np.zeros(n, bool); n_cand = np.zeros(n, int)
    lr = np.full(n, np.nan); lc = np.full(n, np.nan); same = np.zeros(n, bool)
    for s, G in C.groupby('scene', sort=False):
        ships, si = np.unique(G.row.values, return_inverse=True)
        bl, bi = np.unique(G.bid.values, return_inverse=True)
        cost = np.full((len(ships), len(bl)), 1e6); pick = np.full((len(ships), len(bl)), -1)
        cv = G['rank'].values + 0.5 * G.d.values / G.r_px.values
        for k in np.argsort(-cv):                      # keep the cheapest entry per (ship, blob)
            cost[si[k], bi[k]] = cv[k]; pick[si[k], bi[k]] = k
        feas = cost < 1e6; claims = feas.sum(0)
        rr, cc = linear_sum_assignment(cost)
        for a, b in zip(rr, cc):
            if not feas[a, b]: continue
            k = pick[a, b]; r = ships[a]
            matched[r] = True; lr[r] = G.lr.values[k]; lc[r] = G.lc.values[k]; same[r] = bool(G.old.values[k])
        n_cand[ships] = feas.sum(1)
        contested[ships] = [(claims[feas[j]] > 1).any() for j in range(len(ships))]
    # duplicates (same scene+mmsi) inherit the first chip's match, shifted into their own chip frame
    key = (df.scene + ':' + df.mmsi).values
    firstpos = pd.Series(np.arange(n), index=key)
    firstpos = firstpos[~firstpos.index.duplicated()]
    src = firstpos.reindex(key).values
    dup = src != np.arange(n)
    for arr in (matched, contested, n_cand, same): arr[dup] = arr[src[dup]]
    dr = df.pixel_row.round().values - df.pixel_row.round().values[src]
    dcc = df.pixel_col.round().values - df.pixel_col.round().values[src]
    lr[dup] = lr[src[dup]] - dr[dup]; lc[dup] = lc[src[dup]] - dcc[dup]
    M = pd.DataFrame({'matched': matched, 'contested': contested, 'n_cand': n_cand, 'lr': lr, 'lc': lc, 'same_as_old': same})
    M.to_csv('data/clip_ships/match.csv', index=False)
    print(M[ok].agg({'matched': 'mean', 'contested': 'mean', 'same_as_old': 'mean'}), flush=True)
    print('stage 3: cutouts of matched blobs', flush=True)
    X = np.lib.format.open_memmap(OUT, mode='w+', dtype=np.float16, shape=(len(df), 3, 16, 48))
    meta = pd.DataFrame({'status': [None] * len(df), 'L_img': np.nan, 'W_img': np.nan})
    todo = np.nonzero(ok)[0]; got = M.matched.values[todo]
    meta.loc[todo[~got], 'status'] = 'none'
    jobs = todo[got]
    with Pool(nw) as pool:
        for k, (x, m) in enumerate(pool.imap(cut, zip(df.path.values[jobs], M.lr.values[jobs], M.lc.values[jobs]), chunksize=64)):
            X[jobs[k]] = x; meta.loc[jobs[k], ['status', 'L_img', 'W_img']] = m
            if k % 20000 == 0: print(k, '/', len(jobs), flush=True)
    X.flush(); meta.to_csv('data/clip_ships/cutout_matched_meta.csv', index=False)
    print(meta.status.value_counts())


if __name__ == '__main__':
    main()
