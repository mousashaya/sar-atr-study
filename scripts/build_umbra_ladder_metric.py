"""
METRIC Umbra ladder (fixes the scale error in build_umbra_ladder.py, which assumed 0.5 m pixels). The Umbra GEC
geotransform is ROTATED: square ~0.22 m pixels (US), grid turned by a per-scene angle. v2 (2026-12-03) warps each chip onto a
north-up 1 m grid; v1 read a pixel window sized from s.res (ignores rotation -> chips turned and 10-30 % anisotropic). Here every view covers exactly 512 m x 512 m, north-up, centred on the AIS pixel, like Capella:
  DN^2 (power) -> rasterio reproject (average) onto a 512 x 512 north-up 1 m local grid ->
  k x k block mean, k = 1, 2, 5, 10, 20 -> dB(+1) -> per-chip 2-98 % stretch -> 512 x 512 uint8.
Sets: 'us' = the Umbra ladder vessels (meta_umbra.csv rows); 'melbourne' = data/umbra_melbourne_index.csv Cargo/Tanker.
Output: /Volumes/Machine Learning/chip_cache/umbra_metric/{us,melbourne}_{1m..20m}.npy + {us,melbourne}_meta.csv
Usage: venv/bin/python scripts/build_umbra_ladder_metric.py
"""
import glob, os
from multiprocessing import Pool
import numpy as np, pandas as pd, rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from PIL import Image
from rasterio.windows import Window

ML = '/Volumes/Machine Learning/'; OUT = ML + 'chip_cache/umbra_metric/'; os.makedirs(OUT, exist_ok=True)
K = {'1m': 1, '2m': 2, '5m': 5, '10m': 10, '20m': 20}
TIF = {os.path.basename(p).replace('_GEC.tif', ''): p for p in glob.glob(ML + 'umbra*/**/*_GEC.tif', recursive=True)}


def stretch(db):
    p2, p98 = np.percentile(db, [2, 98]); return np.clip((db - p2) / max(p98 - p2, 1e-6), 0, 1)


def one(path):
    """Warp a 512 m x 512 m north-up 1 m grid (local azimuthal-equidistant frame centred on the AIS pixel) out of the GEC tif.
    The Umbra GEC geotransform is ROTATED (square ~0.22 m pixels, grid turned by a per-scene angle), so a plain pixel window
    is neither north-up nor isotropic - fixed 2026-12-03 (the first metric build used s.res, which ignores the rotation)."""
    f = np.load(path, allow_pickle=True); sc = str(f['scene_id']); c, r = int(f['pixel_col']), int(f['pixel_row'])
    with rasterio.open(TIF[sc]) as s:
        A = s.transform; lon, lat = s.xy(r, c); k = 111320 * np.cos(np.radians(lat))
        pix = float(np.hypot(A.a * k, A.d * 110540)); ang = float(np.degrees(np.arctan2(A.a * k, A.d * 110540)))  # col step (m), +col bearing
        h = int(np.ceil(370 / pix)) + 8
        r0, r1, c0, c1 = max(0, r - h), min(s.height, r + h), max(0, c - h), min(s.width, c + h)
        a = s.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32); src_t = s.window_transform(Window(c0, r0, c1 - c0, r1 - r0)); src_crs = s.crs
    pw = np.zeros((512, 512), np.float32)
    reproject(a ** 2, pw, src_transform=src_t, src_crs=src_crs, src_nodata=0, dst_transform=from_origin(-256, 256, 1, 1),
              dst_crs=CRS.from_proj4(f'+proj=aeqd +lat_0={lat} +lon_0={lon} +units=m +datum=WGS84'), dst_nodata=0, resampling=Resampling.average)
    if (pw == 0).mean() > 0.2: return None
    pw = pw.astype(np.float64); out = {}
    for name, k in K.items():
        b = pw.reshape(512 // k, k, 512 // k, k).mean((1, 3)) if k > 1 and 512 % k == 0 else (pw[:(512 // k) * k, :(512 // k) * k].reshape(512 // k, k, 512 // k, k).mean((1, 3)) if k > 1 else pw)
        out[name] = np.array(Image.fromarray((stretch(10 * np.log10(b + 1.0)) * 255).astype(np.uint8)).resize((512, 512), Image.BILINEAR))
    return out, pix, ang


def build(tag, meta):
    with Pool(3) as p: res = p.map(one, meta.path.tolist(), chunksize=4)
    keep = [i for i, x in enumerate(res) if x is not None]
    for name in K: np.save(OUT + f'{tag}_{name}.npy', np.stack([res[i][0][name] for i in keep]))
    m = meta.iloc[keep].reset_index(drop=True); m['pix_m'] = [res[i][1] for i in keep]; m['col_bearing'] = [res[i][2] for i in keep]
    m.to_csv(OUT + f'{tag}_meta.csv', index=False); print(tag, len(m), 'chips', m.mmsi.nunique(), 'vessels', m.groupby('label').mmsi.nunique().to_dict(), flush=True)


if __name__ == '__main__':
    build('us', pd.read_csv(ML + 'chip_cache/umbra_ladder/meta_umbra.csv', dtype={'mmsi': str}))
    I = pd.read_csv('data/umbra_melbourne_index.csv'); I = I[I.vessel_type.isin([70, 80])].copy()
    I['label'] = np.where(I.vessel_type == 80, 'Tanker', 'Cargo'); I['mmsi'] = I.mmsi.astype(str)
    build('melbourne', I)
