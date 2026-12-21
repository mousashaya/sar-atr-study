"""
Denmark Sentinel-1 IW GRD ship chips with Danish Maritime Authority (DMA) AIS labels.
Same geometry and chip format as chip_ships_regions.py (512x512 dual-pol, radar geometry, degree-2 GCP polynomial,
nearest AIS fix within +-10 min, contamination flags), with these Denmark specifics:
  - scenes are read straight from the .zip (measurement TIFFs are stored uncompressed) via /vsizip/
  - DMA AIS: '# Timestamp' dd/mm/yyyy UTC, 'Ship type' text; Length/type filled per MMSI from the whole day
  - Class A only, length >= 25 m (keeps fishing boats and tugs), heading 511/NaN -> 0 (as in the US pipeline: NaN -> 0)
  - vessel_type mapped to US codes: Cargo 70, Tanker 80, Passenger 60, Tug 52, Fishing 30, else -1 (text kept in type_text)
  - Military / Law enforcement / SAR AIS types are not chipped
Output: /Volumes/Machine Learning/sar_ship_chips_denmark/<scene>/<mmsi>_<time>.npz, data/denmark_s1_index.csv
Usage: nice -n 10 venv/bin/python scripts/chip_s1_denmark.py [--limit N]
"""
import argparse, datetime, glob, os, sys
import numpy as np, pandas as pd, rasterio
sys.path.insert(0, os.path.dirname(__file__))
from chip_ships_regions import parse_acq_time, build_gcp_transform, extract_chip, count_others_in_chip, HALF, CLEAN_MAX_LARGE

ML = '/Volumes/Machine Learning/'
OUT = ML + 'sar_ship_chips_denmark/'
MIN_LENGTH = 25
CODE = {'Cargo': 70, 'Tanker': 80, 'Passenger': 60, 'Tug': 52, 'Fishing': 30}
SKIP = {'Military', 'Law enforcement', 'SAR'}
COLS = ['# Timestamp', 'Type of mobile', 'MMSI', 'Latitude', 'Longitude', 'SOG', 'COG', 'Heading', 'Ship type', 'Length', 'Width', 'Draught', 'Name']
_ais = {}


def load_day(day, times):
    """Chunked read (2M rows): keep only fixes within 15 min of this day's scene times; per-MMSI statics from the whole day."""
    if day not in _ais:
        _ais.clear(); pos, sts = [], []
        for A in pd.read_csv(ML + f'ais_denmark/ais-{day}.csv.zst', usecols=COLS, low_memory=False, chunksize=2_000_000):
            A = A[A['Type of mobile'] == 'Class A']
            A['ts'] = pd.to_datetime(A['# Timestamp'], format='%d/%m/%Y %H:%M:%S')
            near = np.zeros(len(A), bool)
            for t in times: near |= ((A.ts - t).abs() <= pd.Timedelta(minutes=15)).values
            pos.append(A.loc[near, ['ts', 'MMSI', 'Latitude', 'Longitude', 'SOG', 'COG', 'Heading']])
            A['Ship type'] = A['Ship type'].where(A['Ship type'].ne('Undefined'))
            sts.append(A.groupby('MMSI').agg(L=('Length', 'max'), W=('Width', 'max'), D=('Draught', 'max'), T=('Ship type', 'first'), N=('Name', 'first')))
            del A
        S = pd.concat(sts); st = S.groupby(level=0).agg(L=('L', 'max'), W=('W', 'max'), D=('D', 'max'), T=('T', 'first'), N=('N', 'first'))
        st['T'] = st['T'].fillna('Undefined'); st['N'] = st['N'].fillna('')
        _ais[day] = (pd.concat(pos), st)
    return _ais[day]


def process(zp):
    safe = os.path.basename(zp).replace('.zip', '.SAFE'); t = parse_acq_time(safe)
    meas = [f'/vsizip/{zp}/' + n for n in os.popen(f'unzip -Z1 "{zp}"').read().split() if '/measurement/' in n and n.endswith('.tiff')]
    vv = [m for m in meas if '-vv-' in m]; vh = [m for m in meas if '-vh-' in m]
    if not vv: return 0, 'no vv'
    A, st = load_day(t.strftime('%Y-%m-%d'), DAYT[t.strftime('%Y-%m-%d')])
    w = A[(A.ts - t).abs() <= pd.Timedelta(minutes=10)].copy()
    w['dt_sec'] = (w.ts - t).abs().dt.total_seconds()
    w = w.sort_values('dt_sec').groupby('MMSI').first().join(st)
    w = w[(w.L.fillna(0) >= MIN_LENGTH) & ~w['T'].isin(SKIP)].reset_index()
    with rasterio.open(vv[0]) as s:
        gcps, _ = s.gcps; Wd, Ht = s.width, s.height
    cc, rc = build_gcp_transform(gcps)
    lo, la = w.Longitude.values, w.Latitude.values
    B = np.column_stack([np.ones(len(lo)), lo, la, lo * la, lo ** 2, la ** 2])
    cols, rows = (B @ cc).astype(int), (B @ rc).astype(int)
    gl = np.array([g.x for g in gcps]); ga = np.array([g.y for g in gcps])
    ok = (lo >= gl.min()) & (lo <= gl.max()) & (la >= ga.min()) & (la <= ga.max()) & (cols >= HALF) & (cols < Wd - HALF) & (rows >= HALF) & (rows < Ht - HALF)
    w, cols, rows = w[ok].reset_index(drop=True), cols[ok], rows[ok]
    od = OUT + safe.replace('.SAFE', '') + '/'; os.makedirs(od, exist_ok=True)
    L = w.L.values; recs = []
    with rasterio.open(vv[0]) as sv, rasterio.open(vh[0]) if vh else open(os.devnull) as sh:
        for i, r in w.iterrows():
            c, rr = int(cols[i]), int(rows[i])
            cv = extract_chip(sv, c, rr)
            if (cv == 0).mean() > 0.2: continue
            n_o, n_l, near = count_others_in_chip(c, rr, cols, rows, L, i)
            hd = r.Heading if pd.notna(r.Heading) and r.Heading < 360 else 0.0
            d = dict(chip_vv=cv, mmsi=int(r.MMSI), vessel_name=str(r.N), vessel_type=CODE.get(r['T'], -1), type_text=str(r['T']),
                     length_m=float(r.L), width_m=float(r.W) if pd.notna(r.W) else 0.0, draught_m=float(r.D) if pd.notna(r.D) else 0.0,
                     lat=float(r.Latitude), lon=float(r.Longitude), sog=float(r.SOG) if pd.notna(r.SOG) else 0.0,
                     cog=float(r.COG) if pd.notna(r.COG) else -1.0, heading=float(hd), scene_id=safe, acq_time=t.isoformat(),
                     pixel_col=c, pixel_row=rr, dt_sec=float(r.dt_sec), n_other_ships=n_o, n_other_large=n_l,
                     nearest_large_px=near, clean=bool(n_l <= CLEAN_MAX_LARGE))
            if vh: d['chip_vh'] = extract_chip(sh, c, rr)
            p = od + f"{int(r.MMSI)}_{t.strftime('%Y%m%dT%H%M%S')}.npz"; np.savez_compressed(p, **d)
            recs.append({k: v for k, v in d.items() if not k.startswith('chip')} | dict(path=p))
    return recs, 'ok'


ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
zips = sorted(glob.glob(ML + 's1_denmark/grd/*.zip'), key=lambda z: parse_acq_time(os.path.basename(z)))
if a.limit: zips = zips[:a.limit]
DAYT = {}
for z in zips: tz = parse_acq_time(os.path.basename(z)); DAYT.setdefault(tz.strftime('%Y-%m-%d'), []).append(tz)
allr = []
for z in zips:
    od = OUT + os.path.basename(z).replace('.zip', '') + '/'
    if os.path.isdir(od) and os.path.exists(od + '_done'):
        allr += pd.read_csv(od + '_done').to_dict('records'); print('skip', os.path.basename(z)); continue
    recs, msg = process(z)
    if msg != 'ok': print(os.path.basename(z), msg); continue
    pd.DataFrame(recs).to_csv(od + '_done', index=False); allr += recs
    print(os.path.basename(z)[17:32], len(recs), 'chips', pd.Series([r['type_text'] for r in recs]).value_counts().head(6).to_dict(), flush=True)
I = pd.DataFrame(allr); I.to_csv('data/denmark_s1_index.csv', index=False)
print('TOTAL chips', len(I), 'vessels', I.mmsi.nunique(), I.groupby('type_text').mmsi.nunique().sort_values(ascending=False).head(10).to_dict())
