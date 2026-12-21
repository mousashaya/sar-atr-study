"""
Capella Cargo/Tanker test views in the SAME format as the Umbra ladder (build_umbra_ladder.py):
centre 512 m x 512 m of each Capella chip (1 m power, north-up, centred on the interpolated AIS position) ->
k x k block average of power (k = 1, 2, 5, 10, 20 -> 1, 2, 5, 10, 20 m) -> dB -> per-chip 2-98 % stretch -> 512 x 512 uint8.
Labels: AIS vessel type (70-79 Cargo, 80-89 Tanker); 'lab_s1' = our S1 resolver label where the vessel is also in the
S1 set (agreement reported). No Capella vessel is in the Umbra ladder (checked), so this is a vessel- and sensor-disjoint test.
Output: /Volumes/Machine Learning/chip_cache/capella_ladder/{capella_1m..capella_20m}.npy, meta.csv
Usage: venv/bin/python scripts/build_capella_ladder.py
"""
import os
import numpy as np, pandas as pd
from PIL import Image

OUT = '/Volumes/Machine Learning/chip_cache/capella_ladder/'
os.makedirs(OUT, exist_ok=True)
RES = {'capella_1m': 1, 'capella_2m': 2, 'capella_5m': 5, 'capella_10m': 10, 'capella_20m': 20}
D = pd.read_csv('data/capella_ships/index.csv')
D = D[(D.status == 'ok') & D.label.isin(['Cargo', 'Tanker'])].reset_index(drop=True)
s1 = pd.read_csv('data/clip_ships/index.csv', usecols=['mmsi', 'label'], dtype={'mmsi': str}, low_memory=False).dropna()
s1lab = s1.groupby('mmsi').label.first()
D['mmsi'] = D.mmsi.astype('int64').astype(str); D['lab_s1'] = D.mmsi.map(s1lab)


def stretch(db):
    p2, p98 = np.percentile(db, [2, 98]); return np.clip((db - p2) / max(p98 - p2, 1e-6), 0, 1)


arrs = {k: [] for k in RES}; keep = []
for i, r in D.iterrows():
    c = np.load(r.path)['chip'].astype(np.float64)[256:768, 256:768]
    if (c == 0).mean() > 0.2: continue
    keep.append(i)
    for name, k in RES.items():
        n = (512 // k) * k; b = c[:n, :n].reshape(n // k, k, n // k, k).mean((1, 3)) if k > 1 else c
        img = stretch(10 * np.log10(b * 1e4 + 1.0))  # *1e4: put sigma0 power on a DN-like scale so the +1 offset is negligible
        arrs[name].append(np.array(Image.fromarray((img * 255).astype(np.uint8)).resize((512, 512), Image.BILINEAR)))
for k, v in arrs.items(): np.save(OUT + k + '.npy', np.stack(v))
M = D.loc[keep].reset_index(drop=True); M.to_csv(OUT + 'meta.csv', index=False)
print('chips', len(M), 'vessels', M.mmsi.nunique(), M.groupby('label').mmsi.nunique().to_dict())
both = M.dropna(subset=['lab_s1']).groupby('mmsi').first()
print('label agreement with S1 resolver where available:', round((both.label == both.lab_s1).mean(), 3), 'n', len(both),
      pd.crosstab(both.label, both.lab_s1).to_dict())
