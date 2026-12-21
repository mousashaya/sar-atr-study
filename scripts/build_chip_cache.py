"""
Pre-process labelled S1 ship chips once into uint8 arrays for fast repeated training (leave-one-region-out etc.).

Two views per chip, both 2 x 224 x 224 (VV, VH), dB + per-view 2-98 percentile stretch (same as croma.chip_to_tensor):
  full   : whole 512 px chip (5.1 km at 10 m) resized to 224  -> ship ~9 px long, mostly background/context
  crop96 : 96 px (960 m) window centred on the ship, resized to 224 -> ship ~45 px long, little context
           The chip is centred on the AIS position, which can be off for moving ships, so the ship is located as the
           brightest point (5x5 mean of VV) within radius r = clip(15 + sog*dt/10 m, 15, 150) px of the chip centre.

Labels: data/resolved_labels_v2.json, HIGH+MEDIUM, classes Tanker/Cargo/Fishing/Tug/Special.
Duplicate (scene, mmsi, pixel) chips across region folders are kept once (first region wins).

Output: /Volumes/Machine Learning/chip_cache/{full,crop96}.npy  (N,2,224,224) uint8, meta.csv

Usage:
    venv/bin/python scripts/build_chip_cache.py [--workers 6]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import uniform_filter

ROOT = Path('/Volumes/Machine Learning')
REGIONS = ['gulf', 'chesapeake', 'la', 'ny', 'puget']
OUT = ROOT / 'chip_cache'
S, CROP = 224, 96
LAB = json.load(open('data/resolved_labels_v2.json'))
KEEP = {m: v for m, v in LAB.items()
        if v['label'] in ('Tanker', 'Cargo', 'Fishing', 'Tug/Special') and v['confidence'] in ('HIGH', 'MEDIUM')}


def view(vv, vh):
    out = []
    for x in (vv, vh):
        d = 10 * np.log10(x.astype(np.float32) + 1.0)
        p2, p98 = np.percentile(d, [2, 98])
        n = np.clip((d - p2) / max(p98 - p2, 1e-6), 0, 1)
        out.append(np.array(Image.fromarray((n * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)))
    return np.stack(out)


def work(p):
    try:
        f = np.load(p, allow_pickle=True)
        m = str(int(f['mmsi']))
        if m not in KEEP:
            return None
        vv = f['chip_vv'].astype(np.float32)
        vh = f['chip_vh'].astype(np.float32) if 'chip_vh' in f.files else vv
        sog, dt = float(f['sog']), float(f['dt_sec'])
        sog = 0.0 if not np.isfinite(sog) or sog > 50 else sog
        r = int(np.clip(15 + sog * 0.5144 * dt / 10.0, 15, 150))
        h, w = vv.shape
        cy, cx = h // 2, w // 2
        sm = uniform_filter(vv, 5)
        yy, xx = np.ogrid[:h, :w]
        sm[(yy - cy) ** 2 + (xx - cx) ** 2 > r * r] = -np.inf
        py, px = np.unravel_index(np.argmax(sm), sm.shape)
        pad = CROP // 2
        vvp, vhp = np.pad(vv, pad, mode='reflect'), np.pad(vh, pad, mode='reflect')
        cvv, cvh = vvp[py:py + CROP, px:px + CROP], vhp[py:py + CROP, px:px + CROP]
        contrast = float(sm[py, px] / (np.median(vv) + 1e-6))
        meta = dict(path=str(p), mmsi=m, label=KEEP[m]['label'], conf=KEEP[m]['confidence'],
                    length_m=float(f['length_m']), lat=float(f['lat']), lon=float(f['lon']), sog=sog,
                    scene=str(f['scene_id']), pixel_row=int(f['pixel_row']), pixel_col=int(f['pixel_col']),
                    off_r=int(py - cy), off_c=int(px - cx), search_r=r, contrast=contrast)
        return meta, view(vv, vh), view(cvv, cvh)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    jobs = [(reg, p) for reg in REGIONS for p in sorted((ROOT / f'sar_ship_chips_{reg}').glob('**/*.npz'))]
    print(f'{len(jobs)} chip files', flush=True)
    metas, full, crop, seen = [], [], [], set()
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap(work, [p for _, p in jobs], chunksize=16)):
            if i % 2000 == 0:
                print(f'  {i}/{len(jobs)}  kept {len(metas)}', flush=True)
            if res is None:
                continue
            meta, fv, cv = res
            key = (meta['scene'], meta['mmsi'], meta['pixel_row'], meta['pixel_col'])
            if key in seen:
                continue
            seen.add(key)
            meta['region'] = jobs[i][0]
            metas.append(meta); full.append(fv); crop.append(cv)
    np.save(OUT / 'full.npy', np.stack(full))
    np.save(OUT / 'crop96.npy', np.stack(crop))
    pd.DataFrame(metas).to_csv(OUT / 'meta.csv', index=False)
    df = pd.DataFrame(metas)
    print(f'saved {len(df)} chips'); print(df.groupby(['region', 'label']).size().unstack(fill_value=0))


if __name__ == '__main__':
    main()
