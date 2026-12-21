"""
AIS-matched ship chipping for the Capella open-data GEC scenes over US ports (scripts/download_capella_ports.py).

Per collect:
  time      : midpoint of collect start/stop (extended metadata)
  AIS       : /Volumes/Machine Learning/ais_capella_<area>/ (collect day and neighbour day), reports within +-15 min;
              position linearly interpolated to the collect time between the bracketing reports of each MMSI
              (nearest report if only one side exists)
  vessels   : AIS length >= 20 m, inside the scene's valid footprint
  chip      : 1024 m x 1024 m window centred on the interpolated AIS position, north-up (UTM),
              power sigma0 = (DN * scale)^2, block-averaged 4x4 (~1.07 m) then resampled to exactly 1 m -> 1024 x 1024 float16
              (a wide window because moving ships are displaced in azimuth; the ship is located in a later step)
  label     : AIS vessel type -> 5 classes (same mapping as build_ext_embed2scale.py); other types kept as 'Other'
Output: /Volumes/Machine Learning/capella_ship_chips/<area>/<collect_id>/<mmsi>.npz ; data/capella_ships/index.csv
Usage: nice -n 10 venv/bin/python scripts/chip_capella_ships.py [workers=3]
"""
import concurrent.futures as cf, glob, io, json, os, sys
import numpy as np, pandas as pd, rasterio, zstandard as zstd
from rasterio.warp import transform as warp_xy
from rasterio.windows import Window
from scipy.ndimage import zoom

ML = '/Volumes/Machine Learning/'
SRC = ML + 'capella_open_data/'; OUT = ML + 'capella_ship_chips/'
HALF_M, MIN_LEN, WIN_S = 512, 20, 900


def label(t):
    t = int(t) if np.isfinite(t) else -1
    if 70 <= t <= 79: return 'Cargo'
    if 80 <= t <= 89: return 'Tanker'
    if t == 30: return 'Fishing'
    if 60 <= t <= 69: return 'Passenger'
    if t in (31, 32, 33, 50, 51, 52, 53, 54, 55, 58, 59): return 'Tug/Special'
    return 'Other'


def load_ais(area, t):
    dfs = []
    for d in {(t - pd.Timedelta(seconds=WIN_S)).strftime('%Y-%m-%d'), t.strftime('%Y-%m-%d'), (t + pd.Timedelta(seconds=WIN_S)).strftime('%Y-%m-%d')}:
        p = f'{ML}ais_capella_{area}/ais-{d}.csv.zst'
        if os.path.exists(p):
            with open(p, 'rb') as f:
                dfs.append(pd.read_csv(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(f)), low_memory=False))
    if not dfs: return None
    a = pd.concat(dfs)
    a['t'] = pd.to_datetime(a.base_date_time, utc=True, errors='coerce')
    return a[(a.t - t).abs().dt.total_seconds() <= WIN_S]


def interp(g, t):
    g = g.sort_values('t'); s = (g.t - t).dt.total_seconds().values
    last = g.iloc[np.argmin(np.abs(s))]
    lo, hi = np.where(s <= 0)[0], np.where(s >= 0)[0]
    if len(lo) and len(hi) and s[hi[0]] != s[lo[-1]]:
        a, b = g.iloc[lo[-1]], g.iloc[hi[0]]; w = -s[lo[-1]] / (s[hi[0]] - s[lo[-1]])
        return a.latitude + w * (b.latitude - a.latitude), a.longitude + w * (b.longitude - a.longitude), last, min(-s[lo[-1]], s[hi[0]])
    return last.latitude, last.longitude, last, abs(s[np.argmin(np.abs(s))])


def do_collect(tif):
    area, cid = tif.split('/')[-3], tif.split('/')[-2]
    try:
        meta = json.load(open(glob.glob(os.path.dirname(tif) + '/*_extended.json')[0]))['collect']
        t0, t1 = pd.Timestamp(meta['start_timestamp']), pd.Timestamp(meta['stop_timestamp']); t = t0 + (t1 - t0) / 2
        scale = float(meta['image']['scale_factor'])
        ais = load_ais(area, t)
        if ais is None or not len(ais): return [dict(area=area, collect_id=cid, status='no AIS')]
        rows = []
        with rasterio.open(tif) as src:
            b = src.bounds; res = src.res[0]
            lon_b, lat_b = warp_xy(src.crs, 'EPSG:4326', [b.left, b.right, b.left, b.right], [b.bottom, b.bottom, b.top, b.top])
            ais = ais[ais.longitude.between(min(lon_b), max(lon_b)) & ais.latitude.between(min(lat_b), max(lat_b))]
            for mmsi, g in ais.groupby('mmsi'):
                lat, lon, r, dt = interp(g, t)
                L = float(r.length) if pd.notna(r.length) else 0.0
                if L < MIN_LEN: continue
                x, y = warp_xy('EPSG:4326', src.crs, [lon], [lat]); row, col = src.index(x[0], y[0])
                h = int(round(HALF_M / res)); n = 2 * h
                if not (0 <= row - h and row + h <= src.height and 0 <= col - h and col + h <= src.width): continue
                dn = src.read(1, window=Window(col - h, row - h, n, n)).astype(np.float32)
                if (dn == 0).mean() > 0.2: continue  # outside the valid swath
                p = (dn * scale) ** 2; k = 4; m = (n // k) * k
                pb = p[:m, :m].reshape(m // k, k, m // k, k).mean((1, 3))
                chip = zoom(pb, 1024 / pb.shape[0], order=1)[:1024, :1024].astype(np.float16)
                d = f'{OUT}{area}/{cid}/'; os.makedirs(d, exist_ok=True); fp = f'{d}{int(mmsi)}.npz'
                info = dict(area=area, collect_id=cid, mmsi=int(mmsi), path=fp, acq_time=t.isoformat(), dt_ais_s=float(dt),
                            lat=float(lat), lon=float(lon), length_m=L, width_m=float(r.width) if pd.notna(r.width) else np.nan,
                            vessel_type=int(r.vessel_type) if pd.notna(r.vessel_type) else -1,
                            label=label(r.vessel_type if pd.notna(r.vessel_type) else np.nan),
                            sog=float(r.sog) if pd.notna(r.sog) else np.nan, cog=float(r.cog) if pd.notna(r.cog) else np.nan,
                            heading=float(r.heading) if pd.notna(r.heading) else 511.0, status_nav=r.get('status', np.nan),
                            vessel_name=str(r.vessel_name), res_native=res, mode=meta.get('mode'),
                            look_angle=meta.get('image', {}).get('center_pixel', {}).get('incidence_angle', np.nan), status='ok')
                np.savez_compressed(fp, chip=chip, **{k: v for k, v in info.items() if k not in ('path',)})
                rows.append(info)
        return rows or [dict(area=area, collect_id=cid, status='no vessels')]
    except Exception as e:
        return [dict(area=area, collect_id=cid, status=f'fail: {e}')]


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    tifs = sorted(glob.glob(SRC + '*/*/*.tif'))
    print(len(tifs), 'collects', flush=True)
    rows = []
    with cf.ProcessPoolExecutor(w) as ex:
        for i, r in enumerate(ex.map(do_collect, tifs)):
            rows += r; print(i + 1, r[0]['area'], r[0]['collect_id'][-30:], len([x for x in r if x['status'] == 'ok']), r[0]['status'][:60], flush=True)
    os.makedirs('data/capella_ships', exist_ok=True)
    D = pd.DataFrame(rows); D.to_csv('data/capella_ships/index.csv', index=False)
    ok = D[D.status == 'ok']
    print('chips', len(ok), 'vessels', ok.mmsi.nunique()); print(pd.crosstab(ok.area, ok.label))


if __name__ == '__main__':
    main()
