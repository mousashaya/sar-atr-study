"""
Ship-only "cigar cutouts" for every in-class, locatable chip of the ship CLIP dataset (row-aligned with
data/clip_ships/index.csv).

For each chip: run the image-only detector (scripts/ship_detect.py; AIS position only picks the blob), then resample
the image into a hull-aligned canvas at TRUE scale (10 m/px, no stretching, so size stays visible):
  W_OUT=48 px along the hull (480 m) x H_OUT=16 px across (160 m), hull axis horizontal, centred on the blob.
Pixels outside the blob core dilated by MARGIN px are set to 0 (= typical sea level), so only the ship is kept.
Channels: VV, VH as (20 log10 DN - 36) / 10, plus the keep-mask. Bow/stern unknown -> training uses both flips.
Chips with no blob get an all-zero canvas and status 'none'.

Output: /Volumes/Machine Learning/chip_cache/cutout48x16.npy  float16 (N, 3, 16, 48)
        data/clip_ships/cutout_meta.csv  (status, L_img, W_img)
Usage: nice -n 10 venv/bin/python scripts/build_cutout_cache.py [n_workers]
"""
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from app.routes import _ais_geometry
from ship_detect import detect

H_OUT, W_OUT, MARGIN = 16, 48, 2
OUT = '/Volumes/Machine Learning/chip_cache/cutout48x16.npy'


def db(x):
    return (20 * np.log10(np.maximum(x, 1.0)) - 36.0) / 10.0


def cutout(p):
    try:
        d = np.load(p, allow_pickle=True)
        vv = d['chip_vv'].astype(np.float32); vh = d['chip_vh'].astype(np.float32) if 'chip_vh' in d.files else None
        g = _ais_geometry(d)
        r = detect(vv, vh, r_px=g['search_m'] / 10)
        if r is None:
            return np.zeros((3, H_OUT, W_OUT), np.float16), ('none', np.nan, np.nan)
        return render(vv, vh, r), (r['status'], r['length_m'], r['width_m'])
    except Exception:
        return np.zeros((3, H_OUT, W_OUT), np.float16), ('error', np.nan, np.nan)


def render(vv, vh, r):
    """Hull-aligned 16x48 true-scale canvas of detected blob r (sea blanked)."""
    if True:
        keep = ndi.binary_dilation(r['mask'], iterations=MARGIN)
        u, v = r['u'], r['v']
        if u[0] < 0: u = -u; v = -v                       # fix sign so the canvas is deterministic
        cc = np.arange(W_OUT) - (W_OUT - 1) / 2; rr = np.arange(H_OUT) - (H_OUT - 1) / 2
        C, R = np.meshgrid(cc, rr)
        xs = r['cx'] + C * u[0] + R * v[0]; ys = r['cy'] + C * u[1] + R * v[1]
        crd = np.array([ys, xs])
        out = np.zeros((3, H_OUT, W_OUT), np.float32)
        m = ndi.map_coordinates(keep.astype(np.float32), crd, order=1, cval=0) > 0.5
        out[0] = np.where(m, ndi.map_coordinates(db(vv), crd, order=1, cval=0), 0)
        if vh is not None:
            out[1] = np.where(m, ndi.map_coordinates(db(vh) + 1.0, crd, order=1, cval=0), 0)  # VH ~10 dB darker
        out[2] = m
        return out.astype(np.float16)


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    df = pd.read_csv('data/clip_ships/index.csv', low_memory=False)
    ok = df.in_classes.values & pd.read_csv('data/clip_ships/locate.csv').ok.values
    idx = np.nonzero(ok)[0]
    X = np.lib.format.open_memmap(OUT, mode='w+', dtype=np.float16, shape=(len(df), 3, H_OUT, W_OUT))
    meta = pd.DataFrame({'status': [None] * len(df), 'L_img': np.nan, 'W_img': np.nan})
    st = []
    with Pool(nw) as pool:
        for i, (x, m) in enumerate(pool.imap(cutout, df.path.values[idx], chunksize=64)):
            X[idx[i]] = x; st.append(m)
            if i % 10000 == 0: print(i, '/', len(idx), flush=True)
    X.flush()
    meta.loc[idx, ['status', 'L_img', 'W_img']] = st
    meta.to_csv('data/clip_ships/cutout_meta.csv', index=False)
    print(meta.status.value_counts())


if __name__ == '__main__':
    main()
