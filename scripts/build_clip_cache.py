"""
Image cache for the ship SAR-CLIP study (2026-11-14). Row i matches row i of data/clip_ships/index.csv.

View: crop96, the same as build_chip_cache.py: a 96 px (960 m) window centred on the ship, resized to 224 px,
VV and VH in dB with a per-chip 2-98 percentile stretch, uint8. The ship is located as the brightest 5x5 VV mean within
r = clip(15 + sog*dt/10 m, 15, 150) px of the chip centre (AIS position can lag for moving ships).

Written straight to a memory-mapped .npy (N, 2, 224, 224) so RAM use stays small (~20 GB on disk).

Output: /Volumes/Machine Learning/chip_cache/clip_crop96.npy, data/clip_ships/locate.csv (offsets, contrast, ok flag)

Usage:
    venv/bin/python scripts/build_clip_cache.py [--workers 6]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import uniform_filter

OUT = Path('/Volumes/Machine Learning/chip_cache/clip_crop96.npy')
INDEX = Path('data/clip_ships/index.csv')
S, CROP = 224, 96


def view(vv, vh):
    out = []
    for x in (vv, vh):
        d = 10 * np.log10(np.maximum(x.astype(np.float32), 0) + 1.0)
        p2, p98 = np.percentile(d, [2, 98])
        n = np.clip((d - p2) / max(p98 - p2, 1e-6), 0, 1)
        out.append(np.array(Image.fromarray((n * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)))
    return np.stack(out)


def work(args):
    i, p, sog, dt = args
    try:
        f = np.load(p, allow_pickle=True)
        vv = np.nan_to_num(f['chip_vv'].astype(np.float32))
        vh = np.nan_to_num(f['chip_vh'].astype(np.float32)) if 'chip_vh' in f.files else vv
        sog = 0.0 if not np.isfinite(sog) or sog > 50 else sog
        dt = 0.0 if not np.isfinite(dt) else abs(dt)
        r = int(np.clip(15 + sog * 0.5144 * dt / 10.0, 15, 150))
        h, w = vv.shape
        cy, cx = h // 2, w // 2
        sm = uniform_filter(vv, 5)
        yy, xx = np.ogrid[:h, :w]
        sm[(yy - cy) ** 2 + (xx - cx) ** 2 > r * r] = -np.inf
        py, px = np.unravel_index(np.argmax(sm), sm.shape)
        pad = CROP // 2
        cvv = np.pad(vv, pad, mode='reflect')[py:py + CROP, px:px + CROP]
        cvh = np.pad(vh, pad, mode='reflect')[py:py + CROP, px:px + CROP]
        return i, view(cvv, cvh), dict(off_r=int(py - cy), off_c=int(px - cx), search_r=r,
                                       contrast=float(sm[py, px] / (np.median(vv) + 1e-6)), ok=True)
    except Exception as e:
        return i, None, dict(off_r=0, off_c=0, search_r=0, contrast=np.nan, ok=False, err=str(e)[:80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    df = pd.read_csv(INDEX, usecols=['path', 'sog', 'dt_sec'])
    N = len(df)
    X = np.lib.format.open_memmap(OUT, mode='w+', dtype=np.uint8, shape=(N, 2, S, S))
    meta = [None] * N
    jobs = list(zip(range(N), df.path, df.sog, df.dt_sec))
    print(f'{N} chips -> {OUT}', flush=True)
    with Pool(a.workers) as pool:
        for k, (i, v, m) in enumerate(pool.imap_unordered(work, jobs, chunksize=32)):
            if v is not None: X[i] = v
            meta[i] = m
            if k % 10000 == 0:
                print(f'  {k}/{N}', flush=True); X.flush()
    X.flush()
    loc = pd.DataFrame(meta)
    loc.to_csv(INDEX.parent / 'locate.csv', index=False)
    print(f'done: {int(loc.ok.sum())} ok, {int((~loc.ok).sum())} failed')


if __name__ == '__main__':
    main()
