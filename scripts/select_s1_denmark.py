"""
Rank the Denmark Sentinel-1 GRD scenes (s1_scene_list.csv, 2024-03..08) by AIS ships inside the footprint at the
acquisition time (+-10 min, last fix per MMSI, Class A, length >= 25 m). Reads each AIS day once.
Output: /Volumes/Machine Learning/s1_denmark/s1_scene_ranked.csv (per-scene counts by ship type)
Usage: nice -n 19 venv/bin/python scripts/select_s1_denmark.py
"""
import ast
import numpy as np, pandas as pd
from shapely.geometry import shape, Point
from shapely import contains_xy

ML = '/Volumes/Machine Learning/'
S = pd.read_csv(ML + 's1_denmark/s1_scene_list.csv'); S['t'] = pd.to_datetime(S.time).dt.tz_localize(None)
S['day'] = S.t.dt.strftime('%Y-%m-%d')
cols = ['# Timestamp', 'MMSI', 'Latitude', 'Longitude', 'Ship type', 'Length']
rows = []
for day, g in S.groupby('day'):
    try:
        A = pd.read_csv(ML + f'ais_denmark/ais-{day}.csv.zst', usecols=cols)
    except Exception as e:
        print(day, 'skip', e); continue
    A['ts'] = pd.to_datetime(A['# Timestamp'], format='%d/%m/%Y %H:%M:%S')
    for _, r in g.iterrows():
        w = A[(A.ts - r.t).abs() <= pd.Timedelta(minutes=10)].sort_values('ts').groupby('MMSI').last()
        w = w[w.Length.fillna(0) >= 25]
        poly = shape(ast.literal_eval(r.footprint))
        w = w[contains_xy(poly, w.Longitude.values, w.Latitude.values)]
        c = w['Ship type'].value_counts()
        rows.append(dict(granule=r.granule, time=r.time, direction=r.direction, url=r.url, bytes=r.bytes, n=len(w),
                         cargo=int(c.get('Cargo', 0)), tanker=int(c.get('Tanker', 0)), fishing=int(c.get('Fishing', 0)),
                         passenger=int(c.get('Passenger', 0)), tug=int(c.get('Tug', 0)), other=int(len(w) - c.reindex(['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug']).fillna(0).sum())))
    print(day, len(g), 'scenes', flush=True)
R = pd.DataFrame(rows).sort_values('n', ascending=False); R.to_csv(ML + 's1_denmark/s1_scene_ranked.csv', index=False)
print(R.head(60)[['granule', 'n', 'cargo', 'tanker', 'fishing', 'passenger', 'tug']].to_string(index=False))
print('top-50 totals', R.head(50)[['n', 'cargo', 'tanker', 'fishing', 'passenger', 'tug']].sum().to_dict(), 'GB', round(R.head(50).bytes.sum() / 1e9, 1))
