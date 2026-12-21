"""
Run the image-only cigar detector (scripts/ship_detect.py) over every in-class, locatable chip of the ship CLIP
dataset and save the measurements, row-aligned with data/clip_ships/index.csv.
AIS position (+ drift/Doppler allowance) only chooses which blob; length/width/axis come from the pixels.

Output: data/clip_ships/detect_feats.csv  (found, status, L_img, W_img, elong, peak_db, n_px; NaN = not run)
Usage: nice -n 10 venv/bin/python scripts/ship_detect_features.py [n_workers]
"""
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from app.routes import _ais_geometry
from ship_detect import detect

COLS = ['found', 'status', 'L_img', 'W_img', 'elong', 'peak_db', 'n_px']


def feats(p):
    try:
        d = np.load(p, allow_pickle=True)
        g = _ais_geometry(d)
        r = detect(d['chip_vv'].astype(np.float32), d['chip_vh'] if 'chip_vh' in d.files else None,
                   r_px=g['search_m'] / 10)
        if r is None:
            return [0, 'none', np.nan, np.nan, np.nan, np.nan, np.nan]
        return [1, r['status'], r['length_m'], r['width_m'], r['elong'], r['peak_db'], r['n_px']]
    except Exception:
        return [np.nan, 'error'] + [np.nan] * 5


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    df = pd.read_csv('data/clip_ships/index.csv', low_memory=False)
    ok = df.in_classes.values & pd.read_csv('data/clip_ships/locate.csv').ok.values
    idx = np.nonzero(ok)[0]
    out = pd.DataFrame(np.nan, index=df.index, columns=COLS).astype({'status': object})
    with Pool(nw) as pool:
        res = []
        for i, r in enumerate(pool.imap(feats, df.path.values[idx], chunksize=64)):
            res.append(r)
            if i % 10000 == 0: print(i, '/', len(idx), flush=True)
    out.loc[idx, COLS] = res
    out.to_csv('data/clip_ships/detect_feats.csv', index=False)
    print(out.loc[idx, 'status'].value_counts())


if __name__ == '__main__':
    main()
