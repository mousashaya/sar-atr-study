"""
'Too many bright spots = not found' rule for the Denmark S1 chips (user suggestion 2026-12-03).
For each chip: local contrast lc = 3x3 mean / 41x41 mean of VV power; bright spots = local maxima of lc (11x11 neighbourhood)
with lc >= 5, counted inside a 960 m (96 px) window centred on the located ship (data/denmark_s1_locate.csv).
A chip is 'found' when that window holds few bright spots (threshold chosen by looking at the montage), else 'not found'.
Output: data/denmark_s1_spots.csv (n_spots per chip row)
Usage: nice venv/bin/python scripts/count_bright_spots.py [index.csv locate.csv out.csv]
  US S1: ... data/clip_ships/index.csv data/clip_ships/locate.csv data/clip_ships/spots.csv
"""
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.ndimage import uniform_filter, maximum_filter

import sys
IDX, LOC, OUT = (sys.argv[1:4] if len(sys.argv) > 3 else ('data/denmark_s1_index.csv', 'data/denmark_s1_locate.csv', 'data/denmark_s1_spots.csv'))
I = pd.read_csv(IDX, usecols=['path'], low_memory=False); L = pd.read_csv(LOC)


def work(k):
    vv = np.nan_to_num(np.load(I.path[k], allow_pickle=True)['chip_vv'].astype(np.float32))
    lc = uniform_filter(vv, 3) / (uniform_filter(vv, 41) + 1e-6)
    pk = (lc == maximum_filter(lc, 11)) & (lc >= 5)
    r, c = 256 + L.off_r[k], 256 + L.off_c[k]
    return int(pk[max(r - 48, 0):r + 48, max(c - 48, 0):c + 48].sum())


if __name__ == '__main__':
    with Pool(6) as p: n = p.map(work, range(len(I)), chunksize=64)
    S = pd.DataFrame(dict(n_spots=n)); S['found'] = S.n_spots <= 2; S.to_csv(OUT, index=False)
