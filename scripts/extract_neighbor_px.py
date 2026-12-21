"""Per chip: distance (px) to nearest other large AIS ship and count, from the chip npz -> data/clip_ships/neighbors.csv (row-aligned with index.csv)."""
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
idx = pd.read_csv('data/clip_ships/index.csv', usecols=['path'], low_memory=False)
def f(p):
    try:
        d = np.load(p, allow_pickle=True)
        return (float(d['nearest_large_px']) if 'nearest_large_px' in d.files else np.nan,
                int(d['n_other_large']) if 'n_other_large' in d.files else -1)
    except Exception:
        return (np.nan, -1)
with ThreadPoolExecutor(16) as ex: out = list(ex.map(f, idx.path, chunksize=256))
pd.DataFrame(out, columns=['nearest_large_px', 'n_other_large']).to_csv('data/clip_ships/neighbors.csv', index=False)
print('done', len(out))
