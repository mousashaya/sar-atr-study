"""
External test set: embed2scale/S1-single-ship-downstream (HF, CC BY 4.0; 2,010 S1 GRD chips, 264 x 264 px at 10 m,
UTM north-up, sigma0 in dB with thermal-noise removal; one AIS-verified ship per chip, NOAA AIS 2020-2024, 13 US ports).

Kept: chips whose vessel (MMSI) is NOT in our final training set (loro_nych 'train' part) and whose (MMSI, date) is
not in our data at all -> vessel-disjoint external test. Labels from THEIR AIS type code (independent of our resolver):
  70-79 Cargo, 80-89 Tanker, 30 Fishing, 60-69 Passenger, 31/32/33/50-55/58/59 Tug/Special; anything else dropped.
Calibration: their sigma0 (dB) is mapped to our raw GRD scale by per-polarisation offsets matched on SEA LEVEL (20th percentile of each chip; label-free)
(20 log10 DN = sigma0_dB + C; C_VV = 60.57, C_VH = 63.32; scene medians gave 63.45 / 66.62 but are biased by land in our harbour chips). Orientation differs (map vs
radar geometry); the ViT was trained with flips/rot90 and the cutout is hull-aligned with flips, so this is tolerated.
Views produced exactly as for our chips:
  crop96 : 96 px window centred on the brightest smoothed point within 150 m of their ship centre -> view() of
           build_clip_cache.py (VV, VH; dB, 2-98 % stretch; 224 px uint8)
  cutout : detector (scripts/ship_detect.py) on a 256 px window centred on their ship centre, search radius 150 m,
           same gates and 16 x 48 canvas (build_cutout_cache.render)
Output: /Volumes/Machine Learning/chip_cache/ext_e2s_crop96.npy, ext_e2s_cutout.npy, data/clip_ships/ext_e2s_meta.csv
Usage: venv/bin/python scripts/build_ext_embed2scale.py
"""
import sys
import numpy as np, pandas as pd, rasterio
from scipy.ndimage import uniform_filter
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from build_clip_cache import view
from build_cutout_cache import render, H_OUT, W_OUT
from ship_detect import detect

E = '/Volumes/Machine Learning/ext_embed2scale/'
C_VV, C_VH, CROP, R_PX = 60.57, 63.32, 96, 15


def label(t):
    t = int(t) if np.isfinite(t) else -1
    if 70 <= t <= 79: return 'Cargo'
    if 80 <= t <= 89: return 'Tanker'
    if t == 30: return 'Fishing'
    if 60 <= t <= 69: return 'Passenger'
    if t in (31, 32, 33, 50, 51, 52, 53, 54, 55, 58, 59): return 'Tug/Special'
    return None


e = pd.read_csv(E + 'ship_labels_metadata.csv')
e['mmsi'] = e.vessel_mmsi.astype('Int64').astype(str)
e['date'] = pd.to_datetime(e.timestamp_s1, unit='s').dt.strftime('%Y-%m-%d')
e['label'] = e.vessel_type.map(label)
df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False, usecols=['mmsi', 'acq_time', 'loro_nych'])
train_v = set(df.mmsi[df.loro_nych == 'train']); pairs = set(zip(df.mmsi, df.acq_time.str[:10]))
e['excl_train_vessel'] = e.mmsi.isin(train_v)
e['excl_same_pass'] = [(m, d) in pairs for m, d in zip(e.mmsi, e.date)]
keep = e[e.label.notna() & ~e.excl_train_vessel & ~e.excl_same_pass].reset_index(drop=True)
print('all', len(e), '| labelled', e.label.notna().sum(), '| kept (vessel-disjoint)', len(keep), keep.label.value_counts().to_dict())

crops, cuts, rows = [], [], []
for _, r in keep.iterrows():
    with rasterio.open(E + 'data/s1/' + r.file_name + '.tif') as src:
        a = src.read().astype(np.float64)
    a = np.where(np.isfinite(a), a, np.nanmedian(a, axis=(1, 2), keepdims=True))
    vv, vh = 10 ** ((a[0] + C_VV) / 20), 10 ** ((a[1] + C_VH) / 20)
    cy, cx = int(round(r.vessel_y)), int(round(r.vessel_x))
    # crop96, as build_clip_cache.work
    sm = uniform_filter(vv, 5); yy, xx = np.ogrid[:vv.shape[0], :vv.shape[1]]
    sm[(yy - cy) ** 2 + (xx - cx) ** 2 > R_PX ** 2] = -np.inf
    py, px = np.unravel_index(np.argmax(sm), sm.shape)
    pad = 128
    pv, ph = np.pad(vv, pad, mode='reflect'), np.pad(vh, pad, mode='reflect')
    crops.append(view(pv[py + pad - CROP // 2:py + pad + CROP // 2, px + pad - CROP // 2:px + pad + CROP // 2],
                      ph[py + pad - CROP // 2:py + pad + CROP // 2, px + pad - CROP // 2:px + pad + CROP // 2]))
    # cutout on a 256 window centred on their ship centre
    wv, wh = pv[cy + pad - 128:cy + pad + 128, cx + pad - 128:cx + pad + 128], ph[cy + pad - 128:cy + pad + 128, cx + pad - 128:cx + pad + 128]
    det = detect(wv.astype(np.float32), wh.astype(np.float32), r_px=R_PX)
    if det is None:
        cuts.append(np.zeros((3, H_OUT, W_OUT), np.float16)); st, Li, Wi = 'none', np.nan, np.nan
    else:
        cuts.append(render(wv.astype(np.float32), wh.astype(np.float32), det)); st, Li, Wi = det['status'], det['length_m'], det['width_m']
    rows.append(dict(file=r.file_name, mmsi=r.mmsi, date=r.date, label=r.label, length_m=r.vessel_length,
                     width_m=r.vessel_width, ais_type=r.vessel_type, status=st, L_img=Li, W_img=Wi))
M = pd.DataFrame(rows)
np.save('/Volumes/Machine Learning/chip_cache/ext_e2s_crop96.npy', np.stack(crops))
np.save('/Volumes/Machine Learning/chip_cache/ext_e2s_cutout.npy', np.stack(cuts))
M.to_csv('data/clip_ships/ext_e2s_meta.csv', index=False)
print(M.status.value_counts().to_dict())
ok = (M.status == 'ship') & (M.length_m > 0)
print('ship-status length within 25 %:', round(float((abs(M.L_img[ok] - M.length_m[ok]) / M.length_m[ok] < .25).mean()), 3), 'n', ok.sum())
