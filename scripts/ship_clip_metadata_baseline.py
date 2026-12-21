"""
Metadata-only baselines on the ship SAR-CLIP splits (no image pixels). Random forest; scored like train_ship_clip.py
(per chip and per vessel by majority vote, balanced accuracy over the 5 classes).

Feature sets: length | length+sog | latlon | latlon+length+sog
lat/lon are read once from the chip files into data/clip_ships/latlon.csv (row-aligned with index.csv).

Usage:
    venv/bin/python scripts/ship_clip_metadata_baseline.py [vessel|<region>] [--seed 0]
"""
import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

CLASSES = ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']
ap = argparse.ArgumentParser()
ap.add_argument('split', nargs='?', default='vessel')
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()


def latlon(p):
    try:
        f = np.load(p, allow_pickle=True); return float(f['lat']), float(f['lon'])
    except Exception:
        return np.nan, np.nan


def main():
    df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False)
    LL = Path('data/clip_ships/latlon.csv')
    if not LL.exists():
        with Pool(6) as pool:
            ll = pool.map(latlon, df.path, chunksize=256)
        pd.DataFrame(ll, columns=['lat', 'lon']).to_csv(LL, index=False)
    df[['lat', 'lon']] = pd.read_csv(LL).values
    ok = df.in_classes.values & pd.read_csv('data/clip_ships/locate.csv').ok.values
    df['sog'] = df.sog.where(df.sog.between(0, 50), 0.0)
    df['y'] = [CLASSES.index(l) if l in CLASSES else -1 for l in df.label]
    if a.split == 'vessel':
        tr, te = ok & (df.split_vessel == 'train'), ok & (df.split_vessel == 'test')
    else:
        tr, te = ok & (df[f'loro_{a.split}'] == 'train'), ok & (df[f'loro_{a.split}'] == 'test')
    # same per-vessel cap as the CLIP training (8 chips per vessel)
    trd = df[tr].groupby('mmsi', group_keys=False).apply(lambda g: g.sample(min(len(g), 8), random_state=a.seed))
    ted = df[te]
    bal = lambda t, p: float(np.mean([(p[t == k] == k).mean() for k in np.unique(t)]))
    out = {}
    for name, cols in [('length', ['length_m']), ('length+sog', ['length_m', 'sog']), ('latlon', ['lat', 'lon']),
                       ('latlon+length+sog', ['lat', 'lon', 'length_m', 'sog'])]:
        rf = RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced', n_jobs=4, random_state=a.seed)
        rf.fit(trd[cols].fillna(0), trd.y)
        p = rf.predict(ted[cols].fillna(0))
        v = pd.DataFrame({'m': ted.mmsi.values, 't': ted.y.values, 'p': p}).groupby('m').agg(
            t=('t', 'first'), p=('p', lambda s: s.mode().iloc[0]))
        out[name] = dict(chip_bal=bal(ted.y.values, p), vessel_bal=bal(v.t.values, v.p.values), n_vessels=len(v))
        print(f'{a.split:10s} {name:20s} vessel balAcc {out[name]["vessel_bal"]*100:5.1f}  chip balAcc {out[name]["chip_bal"]*100:5.1f}  (n={len(v)} vessels)')
    Path('logs/ship_clip').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(f'logs/ship_clip/metadata_{a.split}_s{a.seed}.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
