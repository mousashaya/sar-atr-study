"""
Capella ladder views with Umbra-matched intensity scale.
Umbra GEC .tif is an 8-bit DISPLAY product (uint8, non-linear scale), which build_umbra_ladder.py treats as amplitude;
Capella GEC is calibrated (sigma0 = (DN*scale)^2). To give the Umbra-trained models the same kind of input, Capella
1 m amplitude is mapped onto Umbra's 1 m amplitude distribution by pooled quantile matching (one monotone curve, label-free):
  Umbra target : sqrt(2x2 block mean of DN^2) on the Umbra ladder chips (= the Umbra 1 m view before dB)
  Capella src  : sqrt(1 m power) of the Capella chips (centre 512 m)
Then the same ladder as build_umbra_ladder.py: power = v^2 -> k x k block mean (k = 1,2,5,10,20 at 1 m) -> dB -> 2-98 % stretch.
Output: /Volumes/Machine Learning/chip_cache/capella_ladder_matched/{capella_1m..20m}.npy (+ masked 2 m views), meta.csv
Usage: venv/bin/python scripts/build_capella_ladder_matched.py
"""
import os, shutil
import numpy as np, pandas as pd
from PIL import Image

U = '/Volumes/Machine Learning/chip_cache/umbra_ladder/'; C0 = '/Volumes/Machine Learning/chip_cache/capella_ladder/'
OUT = '/Volumes/Machine Learning/chip_cache/capella_ladder_matched/'; os.makedirs(OUT, exist_ok=True)
RES = {'capella_1m': 1, 'capella_2m': 2, 'capella_5m': 5, 'capella_10m': 10, 'capella_20m': 20}
mu = pd.read_csv(U + 'meta_umbra.csv'); mc = pd.read_csv(C0 + 'meta.csv', dtype={'mmsi': str})
rng = np.random.default_rng(0); Q = np.linspace(0, 1, 2001)

tgt = []
for p in rng.choice(mu.path.values, 150, replace=False):
    a = np.nan_to_num(np.load(p, allow_pickle=True)['chip']).astype(np.float64)
    a = np.sqrt((a[:1024, :1024] ** 2).reshape(512, 2, 512, 2).mean((1, 3)))
    tgt.append(rng.choice(a.ravel(), 20000))
qt = np.quantile(np.concatenate(tgt), Q)
caps = [np.load(p)['chip'].astype(np.float64)[256:768, 256:768] for p in mc.path]
qs = np.quantile(np.concatenate([rng.choice(np.sqrt(c.ravel()), 20000) for c in caps]), Q)
qs = np.maximum.accumulate(qs + np.arange(len(qs)) * 1e-12)


def stretch(db):
    p2, p98 = np.percentile(db, [2, 98]); return np.clip((db - p2) / max(p98 - p2, 1e-6), 0, 1)


arrs = {k: [] for k in RES}
for c in caps:
    v = np.interp(np.sqrt(c), qs, qt); pw = v ** 2
    for name, k in RES.items():
        n = (512 // k) * k; b = pw[:n, :n].reshape(n // k, k, n // k, k).mean((1, 3)) if k > 1 else pw
        arrs[name].append(np.array(Image.fromarray((stretch(10 * np.log10(b + 1.0)) * 255).astype(np.uint8)).resize((512, 512), Image.BILINEAR)))
for k, v in arrs.items(): np.save(OUT + k + '.npy', np.stack(v))
mc.to_csv(OUT + 'meta.csv', index=False)
xu = np.load(U + 'umbra_2m.npy', mmap_mode='r'); xc = np.load(OUT + 'capella_2m.npy')
print('2 m view mean/std  umbra', np.asarray(xu[:300]).mean().round(1), np.asarray(xu[:300]).std().round(1),
      '| capella matched', xc.mean().round(1), xc.std().round(1))
