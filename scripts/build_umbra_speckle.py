"""
Speckle-matched degradation for the paired Umbra ladder: is the simulated-vs-real Sentinel-1 gap due to LOOKS?
Block averaging 0.5 m Umbra power to 20 m averages ~1,600 independent samples (nearly speckle-free), whereas S1 IW GRD
has ENL ~4.4. Here the block-averaged power is multiplied by unit-mean gamma speckle with ENL = 4.4 at the output pixel
(one draw per pixel, fixed seed per chip), then the same dB + 2-98 % stretch + resize to 512 as build_umbra_ladder.py.
Views: umbra_10m_enl4, umbra_20m_enl4, and umbra_20m_enl4_floor = the same plus an additive thermal-noise floor
(exponential, mean = the chip median block power: raises the water and weak hull returns, strong scatterers stay clear).
The floor level is a rough sensitivity setting, not a calibrated NESZ (Umbra GEC is not radiometrically calibrated).
Not modelled: C-band, noise floor, sidelobes, speckle correlation.
Usage: venv/bin/python scripts/build_umbra_speckle.py
"""
import numpy as np, pandas as pd
from PIL import Image
C = '/Volumes/Machine Learning/chip_cache/umbra_ladder/'
mu = pd.read_csv(C + 'meta_umbra.csv', dtype={'mmsi': str})
ENL, S = 4.4, 512
out = {'umbra_10m_enl4': (20, []), 'umbra_20m_enl4': (40, []), 'umbra_20m_enl4_floor': (40, [])}
for k, p in enumerate(mu.path):
    a = np.nan_to_num(np.load(p, allow_pickle=True)['chip']).astype(np.float64)
    pw = a ** 2; rng = np.random.default_rng(k)
    for name, (b, lst) in out.items():
        n = (pw.shape[0] // b) * b
        m = pw[:n, :n].reshape(n // b, b, n // b, b).mean((1, 3))
        if name.endswith('floor'): m = m + rng.exponential(np.percentile(m, 50), m.shape)
        m = m * rng.gamma(ENL, 1 / ENL, m.shape)
        d = 10 * np.log10(m + 1.0); p2, p98 = np.percentile(d, [2, 98])
        img = np.clip((d - p2) / max(p98 - p2, 1e-6), 0, 1)
        lst.append(np.array(Image.fromarray((img * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)))
for name, (_, lst) in out.items():
    np.save(C + name + '.npy', np.stack(lst))
print('saved', list(out), len(mu))
