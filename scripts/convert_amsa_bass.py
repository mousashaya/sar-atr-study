"""
AMSA CTS monthly sub-area points (Bass Strait shapefile, CC BY-NC 3.0 AU) -> per-day AIS files in the NOAA column
names used by the Umbra/Capella chippers, restricted to the Melbourne/Port Phillip box (-38.4..-37.6, 144.4..145.2).
AMSA notes: timestamps UTC; points thinned to >= 15 min per vessel; MMSI removed (CRAFT_ID is an anonymous vessel id,
stored here as 'mmsi'). TYPE text is mapped to AIS type codes: Cargo 70, Tanker 80, Passenger 60, Tug 52, Fishing 30, else -1.
Output: /Volumes/Machine Learning/ais_melbourne/ais-YYYY-MM-DD.csv.zst
Usage: venv/bin/python scripts/convert_amsa_bass.py
"""
import glob, io, os, struct, sys, zipfile
import numpy as np, pandas as pd

ML = '/Volumes/Machine Learning/'; OUT = ML + 'ais_melbourne/'; os.makedirs(OUT, exist_ok=True)
BOX = (-38.4, -37.6, 144.4, 145.2)


def read_dbf(b):
    n, hl, rl = struct.unpack('<IHH', b[4:12]); flds, o = [], 32
    while b[o] != 0x0D:
        flds.append((b[o:o + 11].split(b'\0')[0].decode(), b[o + 16])); o += 32
    recs = np.frombuffer(b, dtype=f'S{rl}', count=n, offset=hl)
    out, pos = {}, 1
    for name, ln in flds:
        out[name] = np.char.strip(np.char.decode(recs.view('S1').reshape(n, rl)[:, pos:pos + ln].copy().view(f'S{ln}').ravel(), 'latin-1')); pos += ln
    return pd.DataFrame(out)


def code(t):
    t = t.lower()
    for k, c in (('cargo', 70), ('tanker', 80), ('passenger', 60), ('tug', 52), ('fishing', 30)):
        if k in t: return c
    return -1


for z in sorted(glob.glob(ML + 'ais_amsa/amsa_*_subareas_*.zip')):
    with zipfile.ZipFile(z) as zo:
        inner = zipfile.ZipFile(io.BytesIO(zo.read([n for n in zo.namelist() if n.endswith('_pt.zip')][0])))
        dbf = [n for n in inner.namelist() if 'bass_strait' in n and n.endswith('.dbf')][0]
        D = read_dbf(inner.read(dbf))
    for c in ['CRAFT_ID', 'LON', 'LAT', 'COURSE', 'SPEED', 'LENGTH', 'BEAM', 'DRAUGHT']: D[c] = pd.to_numeric(D[c], errors='coerce')
    D = D[D.LAT.between(BOX[0], BOX[1]) & D.LON.between(BOX[2], BOX[3])]
    ts = D.TIMESTAMP.where(D.TIMESTAMP.str.contains(':'), D.TIMESTAMP + ' 12:00:00 AM')  # midnight is written as a bare date
    t = pd.to_datetime(ts, format='%d/%m/%Y %I:%M:%S %p', utc=True)
    A = pd.DataFrame(dict(mmsi=D.CRAFT_ID.astype('int64'), base_date_time=t, latitude=D.LAT, longitude=D.LON, sog=D.SPEED, cog=D.COURSE,
                          heading=np.nan, vessel_name='', vessel_type=D.TYPE.map(code), type_text=D.TYPE + '|' + D.SUBTYPE,
                          length=D.LENGTH.where(D.LENGTH > 0), width=D.BEAM.where(D.BEAM > 0), draft=D.DRAUGHT))
    for day, g in A.groupby(A.base_date_time.dt.strftime('%Y-%m-%d')):
        g.sort_values('base_date_time').to_csv(OUT + f'ais-{day}.csv.zst', index=False, compression='zstd')
    print(os.path.basename(z), len(D), 'points in box,', A.mmsi.nunique(), 'vessels,', A.base_date_time.dt.date.nunique(), 'days', flush=True)
print(A.type_text.value_counts().head(15).to_string())
