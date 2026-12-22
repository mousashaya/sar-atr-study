"""Build the Hugging Face release of the chips used in paper 2 (Sentinel-1 dark-ship typing), 2026-12-21.

Exactly the open-water Cargo/Tanker chips the paper's tests use (same masks as eval_open_water.py and
eval_open_water_nych.py):
  us_train   : US training regions (loro_nych == 'train'), with the 5-fold vessel-disjoint fold of Table 2
  us_test    : New York + Chesapeake one-time test set (loro_nych == 'test'), Table 3
  denmark    : Danish waters; in_us_train marks the 96 vessels dropped from the US -> Denmark transfer test
Images are the model inputs: VV and VH in dB, per-chip 2-98 percentile stretch, uint8, 224 x 224 (= 960 m window,
radar geometry, not north-up), stored as two grayscale PNGs.

Output: /Volumes/Machine Learning/hf_paper2/data/{split}-NNNNN.parquet (+ README.md written separately)
Usage: venv/bin/python scripts/build_hf_paper2_dataset.py
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
import datasets as hd

C = '/Volumes/Machine Learning/chip_cache/'
OUT = Path('/Volumes/Machine Learning/hf_paper2/data'); OUT.mkdir(parents=True, exist_ok=True)
SHARD = 4000


def png(a):
    b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(a)).save(b, format='PNG', optimize=True); return b.getvalue()


def us():
    I = pd.read_csv('data/clip_ships/index.csv', low_memory=False, dtype={'mmsi': str})
    H = pd.read_csv('data/harbour_labels/us_s1.csv', dtype={'mmsi': str}); S = pd.read_csv('data/clip_ships/spots.csv')
    assert (H.mmsi.values == I.mmsi.values).all()
    I = I.assign(row=np.arange(len(I)), lat=H.lat.values, lon=H.lon.values, dist_land_m=H.dist_land_m.values,
                 nav_status=H.nav_status.values, n_spots=S.n_spots.values, found=S.found.values)
    I['product'] = np.where(I.scene.str.contains('_IW_SLC'), 'SLC', 'GRD')
    base = (I.dist_land_m > 300) & I.found & I.label.isin(['Cargo', 'Tanker'])
    tr = I[base & (I.loro_nych == 'train')].reset_index(drop=True)
    te = I[base & (I.loro_nych == 'test')].reset_index(drop=True)
    # folds exactly as eval_open_water.internal()
    V = tr.assign(y=(tr.label == 'Tanker').astype(int)).groupby('mmsi').agg(y=('y', 'first')); v = V.index.values
    fold = {}
    for k, (_, t) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(v, V.y.values, v)):
        fold.update({m: k for m in v[t]})
    tr['fold'] = tr.mmsi.map(fold).astype(int); te['fold'] = -1
    return tr, te


def dk(us_train_mmsi):
    D = pd.read_csv('data/denmark_s1_index.csv', dtype={'mmsi': str}); H = pd.read_csv('data/harbour_labels/denmark_s1.csv', dtype={'mmsi': str})
    S = pd.read_csv('data/denmark_s1_spots.csv'); assert (H.mmsi.values == D.mmsi.values).all()
    D = D.assign(row=np.arange(len(D)), dist_land_m=H.dist_land_m.values, nav_status=H.nav_status.values,
                 n_spots=S.n_spots.values, found=S.found.values, label=D.type_text, region='denmark', product='GRD',
                 confidence='AIS', scene=D.scene_id, fold=-1)
    d = D[(D.dist_land_m > 300) & D.found & D.type_text.isin(['Cargo', 'Tanker'])].reset_index(drop=True)
    d['in_us_train'] = d.mmsi.isin(us_train_mmsi)
    return d


COLS = ['mmsi', 'label', 'confidence', 'length_m', 'sog', 'heading', 'nav_status', 'lat', 'lon', 'acq_time', 'dt_sec',
        'region', 'scene', 'product', 'dist_land_m', 'n_spots', 'fold']


def write(name, M, X):
    feats = hd.Features({'vv': hd.Image(), 'vh': hd.Image(), 'mmsi': hd.Value('string'), 'label': hd.Value('string'),
                         'confidence': hd.Value('string'), 'length_m': hd.Value('float32'), 'sog': hd.Value('float32'),
                         'heading': hd.Value('float32'), 'nav_status': hd.Value('string'), 'lat': hd.Value('float64'),
                         'lon': hd.Value('float64'), 'acq_time': hd.Value('string'), 'dt_sec': hd.Value('float32'),
                         'region': hd.Value('string'), 'scene': hd.Value('string'), 'product': hd.Value('string'),
                         'dist_land_m': hd.Value('float32'), 'n_spots': hd.Value('int32'), 'fold': hd.Value('int32'),
                         'in_us_train': hd.Value('bool')})
    if 'in_us_train' not in M: M = M.assign(in_us_train=False)
    for s in range(0, len(M), SHARD):
        g = M.iloc[s:s + SHARD]
        rec = {c: g[c].tolist() for c in COLS + ['in_us_train']}
        rec['nav_status'] = [None if pd.isna(x) else str(x) for x in rec['nav_status']]
        rec['confidence'] = [None if pd.isna(x) else str(x) for x in rec['confidence']]
        rec['acq_time'] = [str(x) for x in rec['acq_time']]
        rec['vv'] = [{'bytes': png(X[r, 0]), 'path': None} for r in g.row]
        rec['vh'] = [{'bytes': png(X[r, 1]), 'path': None} for r in g.row]
        hd.Dataset.from_dict(rec, features=feats).to_parquet(OUT / f'{name}-{s // SHARD:05d}.parquet')
        print(name, s + len(g), '/', len(M), flush=True)


if __name__ == '__main__':
    XU = np.load(C + 'clip_crop96.npy', mmap_mode='r'); XD = np.load(C + 'denmark_crop96.npy', mmap_mode='r')
    tr, te = us(); d = dk(set(tr.mmsi))
    for n, M in [('us_train', tr), ('us_test', te), ('denmark', d)]:
        print(n, len(M), 'chips', M.mmsi.nunique(), 'vessels', M.drop_duplicates('mmsi').label.value_counts().to_dict(), flush=True)
    print('denmark vessels also in US train:', d[d.in_us_train].mmsi.nunique())
    write('us_train', tr, XU); write('us_test', te, XU); write('denmark', d, XD)
    print('done')
