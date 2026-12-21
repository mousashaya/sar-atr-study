"""
Melbourne (Port Phillip) Umbra GEC scenes x AMSA AIS (convert_amsa_bass.py) -> ship chips in the same format as
chip_umbra_ships.py (1024 px at ~0.5 m, float32 DN, same metadata fields), length >= 50 m.
AMSA points are thinned to >= 15 min per vessel and carry no MMSI (anonymous CRAFT_ID in 'mmsi'), so positions are
linearly interpolated to the acquisition time from the fixes just before and after (each within 30 min); a vessel with a
fix on one side only is kept if that fix is within 15 min and SOG < 1 kn (moored/anchored). dt_sec = gap to the nearer fix.
Output: /Volumes/Machine Learning/umbra_ship_chips_melbourne/<scene>/<id>_<time>.npz, data/umbra_melbourne_index.csv
Usage: venv/bin/python scripts/chip_umbra_melbourne.py
"""
import datetime, glob, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
sys.path.insert(0, 'scripts')
from chip_umbra_ships import parse_acq_time, extract_chip, count_others_in_chip, lonlat_to_pixel, HALF, MIN_LENGTH, CLEAN_MAX_LARGE

ML = Path('/Volumes/Machine Learning'); OUT = ML / 'umbra_ship_chips_melbourne'


def ais_at(t):
    days = {(t + datetime.timedelta(hours=h)).strftime('%Y-%m-%d') for h in (-1, 0, 1)}
    A = pd.concat([pd.read_csv(ML / f'ais_melbourne/ais-{d}.csv.zst') for d in days if (ML / f'ais_melbourne/ais-{d}.csv.zst').exists()])
    A['base_date_time'] = pd.to_datetime(A.base_date_time, utc=True)
    A['dts'] = (A.base_date_time - pd.Timestamp(t)).dt.total_seconds()
    A = A[A.dts.abs() <= 1800]; out = []
    for m, g in A.groupby('mmsi'):
        b, a = g[g.dts <= 0], g[g.dts > 0]
        if len(b) and len(a):
            p, q = b.iloc[-1], a.iloc[0]; w = -p.dts / (q.dts - p.dts)
            r = p.copy(); r['latitude'] = p.latitude + w * (q.latitude - p.latitude); r['longitude'] = p.longitude + w * (q.longitude - p.longitude)
            r['dt_sec'] = min(-p.dts, q.dts); r['interp'] = True
        else:
            r = (b.iloc[-1] if len(b) else a.iloc[0]).copy()
            if abs(r.dts) > 900 or not (r.sog < 1): continue
            r['dt_sec'] = abs(r.dts); r['interp'] = False
        out.append(r)
    return pd.DataFrame(out)


rows = []
for tif in sorted(glob.glob(str(ML / 'umbra_open_data/melbourne/*/*_GEC.tif'))):
    tif = Path(tif); t = parse_acq_time(tif.name); sid = tif.name.replace('_GEC.tif', '')
    with rasterio.open(tif) as src:
        tr, bd, W, H = src.transform, src.bounds, src.width, src.height
        V = ais_at(t)
        if len(V) == 0: print(sid, 'no AIS'); continue
        V = V[V.longitude.between(bd.left, bd.right) & V.latitude.between(bd.bottom, bd.top) & (V.length.fillna(0) >= MIN_LENGTH)].reset_index(drop=True)
        px = [lonlat_to_pixel(tr, r.longitude, r.latitude) for r in V.itertuples()]
        cols, rws = np.array([p[0] for p in px], dtype=int), np.array([p[1] for p in px], dtype=int)
        (OUT / sid).mkdir(parents=True, exist_ok=True); n = 0
        for i, r in V.iterrows():
            c, rr = cols[i], rws[i]
            if not (HALF <= c < W - HALF and HALF <= rr < H - HALF): continue
            chip = extract_chip(src, c, rr)
            if chip.max() == 0: continue
            n_o, n_l, near = count_others_in_chip(c, rr, cols, rws, V.length.fillna(0).values, i)
            f = OUT / sid / f"{int(r.mmsi)}_{t.strftime('%Y%m%dT%H%M%S')}.npz"
            np.savez_compressed(f, chip=chip, mmsi=int(r.mmsi), vessel_name='', vessel_type=int(r.vessel_type), length_m=float(r.length),
                                lat=float(r.latitude), lon=float(r.longitude), sog=float(r.sog), heading=float(r.cog) if pd.notna(r.cog) else 0.0,
                                scene_id=sid, acq_time=t.isoformat(), pixel_col=int(c), pixel_row=int(rr), dt_sec=float(r.dt_sec),
                                n_other_ships=n_o, n_other_large=n_l, nearest_large_px=near, clean=bool(n_l <= CLEAN_MAX_LARGE))
            rows.append(dict(scene=sid, path=str(f), mmsi=int(r.mmsi), vessel_type=int(r.vessel_type), type_text=r.type_text, length_m=r.length,
                             width_m=r.width, sog=r.sog, cog=r.cog, dt_sec=r.dt_sec, interp=r.interp, lat=r.latitude, lon=r.longitude, clean=n_l <= CLEAN_MAX_LARGE)); n += 1
        print(sid, len(V), 'vessels in scene,', n, 'chips', flush=True)
I = pd.DataFrame(rows); I.to_csv('data/umbra_melbourne_index.csv', index=False)
print(len(I), 'chips', I.mmsi.nunique(), 'vessels'); print(I.groupby('vessel_type').mmsi.nunique().to_dict())
