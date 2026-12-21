"""
Harbour vs open-water label for every ship chip, from two sources independent of the radar image:
  (1) dist_land_m : distance from the AIS position to the nearest OpenStreetMap land polygon
      (osmdata.openstreetmap.de land-polygons-split-4326, downloaded 2026-12-03; 0 = position falls on land/quay).
      Computed per 0.5-degree tile in a local metric frame (x = lon*cos(lat0)*111320, y = lat*110540).
  (2) nav_status  : AIS navigational status nearest in time to the acquisition, same MMSI, same day
      (NOAA codes: 0 under way, 1 at anchor, 5 moored; Denmark DMA text; AMSA has none; Capella meta already has it).
Sets (row i = row i of the set's index/meta file):
  us_s1     data/clip_ships/index.csv (lat/lon read from each .npz)      denmark_s1  data/denmark_s1_index.csv
  umbra_us  chip_cache/umbra_metric/us_meta.csv                           melbourne   chip_cache/umbra_metric/melbourne_meta.csv
  capella   chip_cache/capella_ladder/meta.csv
Output: data/harbour_labels/<set>.csv (row, mmsi, lat, lon, acq_time, dist_land_m, nav_status)
Usage: nice -n 15 venv/bin/python scripts/harbour_label.py --stage osm [--sets ...]   then   --stage ais
"""
import argparse, os
from multiprocessing import Pool
import numpy as np, pandas as pd, shapefile, shapely
from shapely.geometry import shape

ML = '/Volumes/Machine Learning/'; SHP = ML + 'osm_land/land-polygons-split-4326/land_polygons'
OUT = 'data/harbour_labels/'; os.makedirs(OUT, exist_ok=True)
SETS = {'us_s1': 'data/clip_ships/index.csv', 'denmark_s1': 'data/denmark_s1_index.csv',
        'umbra_us': ML + 'chip_cache/umbra_metric/us_meta.csv', 'melbourne': ML + 'chip_cache/umbra_metric/melbourne_meta.csv',
        'capella': ML + 'chip_cache/capella_ladder/meta.csv'}


def npz_pos(p):
    try:
        f = np.load(p, allow_pickle=True); return float(f['lat']), float(f['lon']), str(f['acq_time'])
    except Exception:
        return np.nan, np.nan, ''


def positions(name):
    m = pd.read_csv(SETS[name], low_memory=False, dtype={'mmsi': str})
    if {'lat', 'lon'} <= set(m.columns):
        P = pd.DataFrame(dict(lat=m.lat, lon=m.lon, acq_time=m.acq_time.astype(str) if 'acq_time' in m.columns else ''))
    else:
        with Pool(2) as pool: r = pool.map(npz_pos, m.path, chunksize=256)
        P = pd.DataFrame(r, columns=['lat', 'lon', 'acq_time'])
    P.insert(0, 'row', range(len(m))); P.insert(1, 'mmsi', m.mmsi.values)
    for c in ['region', 'area', 'status_nav']:
        if c in m.columns: P[c] = m[c].values
    return P


def to_xy(lon, lat, lat0): return np.column_stack([lon * np.cos(np.radians(lat0)) * 111320, lat * 110540])


def dist_land(P):
    d = np.full(len(P), np.nan); R = shapefile.Reader(SHP)
    tile = (np.floor(P.lat * 2) / 2).astype(str) + '_' + (np.floor(P.lon * 2) / 2).astype(str)
    for t, g in P[P.lat.notna()].groupby(tile[P.lat.notna()]):
        la0, lo0 = map(float, t.split('_')); pad = 0.05
        geoms = [shape(s.__geo_interface__) for s in R.iterShapes(bbox=[lo0 - pad, la0 - pad, lo0 + 0.5 + pad, la0 + 0.5 + pad])]
        if not geoms: d[g.index] = 5000.0; continue          # no land within ~5 km
        lat0 = la0 + 0.25
        geoms = [shapely.transform(gm, lambda c: to_xy(c[:, 0], c[:, 1], lat0)) for gm in geoms]
        tree = shapely.STRtree(geoms); pts = shapely.points(to_xy(g.lon.values, g.lat.values, lat0))
        _, dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
        d[g.index] = np.minimum(dist, 5000.0); print(' tile', t, len(g), 'polys', len(geoms), flush=True)
    return d


def ais_status(name, P):
    """Nearest-in-time AIS status per chip (same MMSI, same day file)."""
    st = np.full(len(P), np.nan, dtype=object)
    if name == 'capella': return P.status_nav.values
    if name == 'melbourne': return st
    t = pd.to_datetime(P.acq_time, utc=True, errors='coerce', format='mixed').dt.tz_localize(None); P = P.assign(t=t, day=t.dt.strftime('%Y-%m-%d'))
    if name == 'denmark_s1':
        src = lambda r, day: ML + f'ais_denmark/ais-{day}.csv.zst'
    else:
        src = lambda r, day: ML + f'ais_{r}/ais-{day}.csv.zst'
    for (r, day), g in P.dropna(subset=['t']).groupby([P.get('region', pd.Series('denmark', index=P.index)), 'day']):
        f = src(r, day)
        if not os.path.exists(f): continue
        try:
            if name == 'denmark_s1':
                A = pd.read_csv(f, usecols=['# Timestamp', 'MMSI', 'Navigational status'], low_memory=False)
                A.columns = ['ts', 'mmsi', 'status']; A['ts'] = pd.to_datetime(A.ts, format='%d/%m/%Y %H:%M:%S')
            else:
                A = pd.read_csv(f, usecols=['mmsi', 'base_date_time', 'status'], low_memory=False)
                A.columns = ['mmsi', 'ts', 'status']; A['ts'] = pd.to_datetime(A.ts)
        except Exception as e:
            print(' skip', f, str(e)[:60]); continue
        A['mmsi'] = A.mmsi.astype(str); A = A[A.mmsi.isin(set(g.mmsi))]
        for i, row in g.iterrows():
            a = A[A.mmsi == row.mmsi]
            if len(a): st[i] = a.status.values[np.argmin((a.ts - row.t).abs().values)]
        print(' ais', r, day, len(g), flush=True)
    return st


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['osm', 'ais'], required=True); ap.add_argument('--sets', nargs='*', default=list(SETS))
    a = ap.parse_args()
    for name in a.sets:
        f = OUT + name + '.csv'
        if a.stage == 'osm':
            P = positions(name); P['dist_land_m'] = dist_land(P); P.to_csv(f, index=False)
            print(name, 'done', P.dist_land_m.describe(percentiles=[.1, .25, .5, .75]).round(0).to_dict(), flush=True)
        else:
            P = pd.read_csv(f, dtype={'mmsi': str}, low_memory=False); P['nav_status'] = ais_status(name, P); P.to_csv(f, index=False)
            print(name, 'ais done', P.nav_status.value_counts(dropna=False).head(6).to_dict(), flush=True)
