"""
Paired Umbra / Sentinel-1 resolution ladder: image cache.

Vessels seen by BOTH Umbra (~0.5 m) and Sentinel-1, Cargo vs Tanker, labels agreeing between the two resolvers.
Every view covers the same 512 m x 512 m field of view centred on the AIS position and is stored at 512 x 512 px:
  umbra_1m, umbra_2m, umbra_5m, umbra_10m, umbra_20m : Umbra chip (1024 px at ~0.5 m, treated as amplitude) ->
        power -> k x k block average (resolution loss + multi-looking) -> dB -> per-chip 2-98 % stretch -> resize to 512
  s1 : real Sentinel-1 VV from the existing crop96 cache (960 m at 224 px) -> centre 512 m -> resize to 512
Caveat: block averaging is an idealised degradation (no C-band physics, no S1 noise floor / sidelobes); the real
S1 row is there to show how far the idealisation is from the real sensor.
Output: /Volumes/Machine Learning/chip_cache/umbra_ladder/{view}.npy (uint8, N x 512 x 512), meta_umbra.csv, meta_s1.csv
Usage: venv/bin/python scripts/build_umbra_ladder.py
"""
import glob
import json
import os
import numpy as np
import pandas as pd
from PIL import Image

ROOT = '/Volumes/Machine Learning'
OUT = f'{ROOT}/chip_cache/umbra_ladder'
S = 512
RES = {'umbra_1m': 2, 'umbra_2m': 4, 'umbra_5m': 10, 'umbra_10m': 20, 'umbra_20m': 40}   # block size at 0.5 m
os.makedirs(OUT, exist_ok=True)

U = json.load(open('data/resolved_umbra_labels.json'))
df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False)
s1lab = df.groupby('mmsi').label.first()
keep = {m for m, v in U.items() if v['label'] in ('Cargo', 'Tanker') and s1lab.get(m) == v['label']}
print('paired Cargo/Tanker vessels with agreeing labels:', len(keep))


def stretch(db):
    p2, p98 = np.percentile(db, [2, 98])
    return np.clip((db - p2) / max(p98 - p2, 1e-6), 0, 1)


def ladder(a):
    pw = a.astype(np.float64) ** 2
    out = {}
    for name, k in RES.items():
        n = (pw.shape[0] // k) * k
        b = pw[:n, :n].reshape(n // k, k, n // k, k).mean((1, 3))
        img = stretch(10 * np.log10(b + 1.0))
        out[name] = np.array(Image.fromarray((img * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR))
    return out


rows, arrs = [], {k: [] for k in RES}
for p in sorted(glob.glob(f'{ROOT}/umbra_ship_chips_*/*/*.npz')):
    f = np.load(p, allow_pickle=True)
    m = str(int(f['mmsi']))
    if m not in keep:
        continue
    chip = np.nan_to_num(f['chip'])
    if (chip == 0).mean() > 0.2:      # chip runs off the scene edge
        continue
    for k, v in ladder(chip).items():
        arrs[k].append(v)
    rows.append(dict(path=p, mmsi=m, label=U[m]['label'], length_m=U[m]['length_m'], scene=str(f['scene_id']),
                     region=p.split('umbra_ship_chips_')[1].split('/')[0], clean=bool(f['clean'])))
meta = pd.DataFrame(rows)
for k, v in arrs.items():
    np.save(f'{OUT}/{k}.npy', np.stack(v))
meta.to_csv(f'{OUT}/meta_umbra.csv', index=False)
print('umbra chips', len(meta), 'vessels', meta.mmsi.nunique(), meta.groupby('label').mmsi.nunique().to_dict())

# real S1: same vessels, VV channel, centre 512 m of the 960 m crop
c = np.load(f'{ROOT}/chip_cache/clip_crop96.npy', mmap_mode='r')
sub = df[df.mmsi.isin(set(meta.mmsi))]
w = int(round(224 * 512 / 960)); a0 = (224 - w) // 2
s1 = np.stack([np.array(Image.fromarray(np.asarray(c[i, 0, a0:a0 + w, a0:a0 + w])).resize((S, S), Image.BILINEAR))
               for i in sub.index])
np.save(f'{OUT}/s1.npy', s1)
ms = sub[['path', 'mmsi', 'label', 'length_m', 'region']].copy()
ms['label'] = ms.mmsi.map(meta.groupby('mmsi').label.first())
ms.to_csv(f'{OUT}/meta_s1.csv', index=False)
print('s1 chips', len(ms), 'vessels', ms.mmsi.nunique())
