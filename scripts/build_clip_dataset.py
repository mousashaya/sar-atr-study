"""
Ship SAR-CLIP dataset index: one row per chip with AIS caption fields and fixed splits (2026-11-14).

Reads chip metadata only (no pixels), so it is CPU/disk-light. Image caching for training is a separate step.

Rows: every labelled chip in the 9 regions x {2024, 2025}, labels from data/resolved_labels_v2.json.
  Classes for training/eval: Tanker, Cargo, Fishing, Passenger, Tug (HIGH + MEDIUM). Other/Unresolved rows are kept
  with in_classes=False (usable for caption pre-training, never for class metrics).
  Duplicate (scene, mmsi, pixel) chips across region folders are kept once (first folder wins).

Captions are built from AIS fields only. Deliberately EXCLUDED: lat/lon, region, port, vessel name, MMSI, date
(location and identity are shortcuts this project has already measured). Three caption levels for the ablation:
  cap_type : "a SAR image of a tanker"
  cap_len  : + "about 180 m long"
  cap_full : + motion ("stationary" / "moving at about 12 knots")
Heading is stored but not yet captioned: image-relative heading needs per-region chip geometry
(the Gulf chips are in radar geometry; see memory chip-geometry-heading), still to be verified for the other regions.

Splits (all vessel-disjoint: a vessel never appears on both sides):
  split_vessel : train/val/test 70/10/20 by MMSI hash, stratified by label (random-vessel split)
  loro_<region>: leave-one-region-out. test = chips in <region>; train = chips of vessels NEVER seen in <region>;
                 exclude = other chips of vessels that also appear in <region>.

Output: data/clip_ships/index.csv, data/clip_ships/summary.txt

Usage:
    venv/bin/python scripts/build_clip_dataset.py [--workers 6]
"""
import argparse
import hashlib
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/Volumes/Machine Learning')
REGIONS = {'gulf': ['sar_ship_chips_gulf', 'sar_ship_chips_slc_gulf'], 'gulfopen': ['sar_ship_chips_gulfopen_2025'],
           **{r: [f'sar_ship_chips_{r}', f'sar_ship_chips_{r}_2025']
              for r in ['chesapeake', 'la', 'ny', 'puget', 'newengland', 'gulfeast', 'oregon', 'hawaii']}}
CLASSES = {'Tanker': 'tanker', 'Cargo': 'cargo ship', 'Fishing': 'fishing vessel', 'Passenger': 'passenger vessel',
           'Tug/Special': 'tug'}
LAB = json.load(open('data/resolved_labels_v2.json'))
OUT = Path('data/clip_ships')


def read(p):
    try:
        f = np.load(p, allow_pickle=True)
        g = lambda k, d=np.nan: f[k].item() if k in f.files else d
        return dict(path=str(p), mmsi=str(int(g('mmsi'))), scene=str(g('scene_id', '')), acq_time=str(g('acq_time', '')),
                    pixel_row=int(g('pixel_row', -1)), pixel_col=int(g('pixel_col', -1)), length_chip=float(g('length_m')),
                    sog=float(g('sog')), heading=float(g('heading')), dt_sec=float(g('dt_sec')),
                    n_other_ships=int(g('n_other_ships', -1)), clean=bool(g('clean', False)),
                    has_vh='chip_vh' in f.files, year=2025 if '_2025' in str(p.parent.parent.name) else 2024)
    except Exception:
        return None


def article(w):
    return 'an' if w[0] in 'aeiou' else 'a'


def captions(r):
    t = CLASSES.get(r['label'])
    if t is None:
        t = (r['other_type'] or 'vessel').replace('_', ' ') if r['label'] == 'Other' else 'vessel'
    c1 = f'a SAR image of {article(t)} {t}'
    L = r['length_m']
    c2 = c1 + (f', about {int(round(L / 10.0) * 10)} m long' if L and L > 0 else '')
    s = r['sog']
    mot = '' if not np.isfinite(s) or s > 50 else (', stationary' if s < 0.5 else f', moving at about {int(round(s))} knots')
    return c1, c2, c2 + mot


def bucket(m, salt):
    return int(hashlib.md5(f'{salt}:{m}'.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(reg, p) for reg, dirs in REGIONS.items() for d in dirs for p in sorted((ROOT / d).glob('**/*.npz'))]
    print(f'{len(jobs)} chip files', flush=True)
    rows, seen = [], set()
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(read, [p for _, p in jobs], chunksize=64)):
            if i % 20000 == 0: print(f'  {i}/{len(jobs)}', flush=True)
            if r is None or r['mmsi'] not in LAB: continue
            key = (r['scene'], r['mmsi'], r['pixel_row'], r['pixel_col'])
            if key in seen: continue
            seen.add(key)
            v = LAB[r['mmsi']]
            r.update(region=jobs[i][0], label=v['label'], confidence=str(v['confidence']), other_type=v.get('other_type', ''),
                     length_m=v['length_m'] or r['length_chip'])
            r['in_classes'] = r['label'] in CLASSES and r['confidence'] in ('HIGH', 'MEDIUM')
            r['cap_type'], r['cap_len'], r['cap_full'] = captions(r)
            rows.append(r)
    df = pd.DataFrame(rows)

    # random-vessel split, stratified by label: rank vessels within each label by hash
    vl = df.groupby('mmsi')['label'].first()
    split = {}
    for lab, ms in vl.groupby(vl):
        ms = sorted(ms.index, key=lambda m: bucket(m, 'vessel'))
        n = len(ms)
        for k, m in enumerate(ms):
            split[m] = 'train' if k < 0.7 * n else 'val' if k < 0.8 * n else 'test'
    df['split_vessel'] = df['mmsi'].map(split)

    # leave-one-region-out, vessel-disjoint
    regions_of = df.groupby('mmsi')['region'].agg(set)
    for R in REGIONS:
        inR = {m for m, s in regions_of.items() if R in s}
        df[f'loro_{R}'] = np.where(df['region'] == R, 'test', np.where(df['mmsi'].isin(inR), 'exclude', 'train'))
    df.to_csv(OUT / 'index.csv', index=False)

    c = df[df.in_classes]
    lines = [f'{len(df)} chips, {df.mmsi.nunique()} vessels; in 5 classes: {len(c)} chips, {c.mmsi.nunique()} vessels',
             '', 'vessels per region x class (5 classes, HIGH+MEDIUM):',
             c.groupby(['region', 'label']).mmsi.nunique().unstack(fill_value=0).to_string(),
             '', 'chips per region x class:', c.groupby(['region', 'label']).size().unstack(fill_value=0).to_string(),
             '', 'split_vessel (vessels):', c.groupby(['split_vessel', 'label']).mmsi.nunique().unstack(fill_value=0).to_string(),
             '', 'leave-one-region-out (chips in 5 classes): train / test / excluded']
    for R in REGIONS:
        s = c[f'loro_{R}'].value_counts()
        lines.append(f'  {R:11s} {s.get("train", 0):7d} {s.get("test", 0):7d} {s.get("exclude", 0):7d}')
    lines += ['', 'vessels seen in >1 region: ' + str(int((regions_of.map(len) > 1).sum())),
              '', 'example captions:'] + [f'  {x}' for x in df.sample(8, random_state=0).cap_full]
    open(OUT / 'summary.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
