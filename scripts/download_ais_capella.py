"""
NOAA AIS (Marine Cadastre, public domain) for the Capella open-data collect dates over the US port boxes.
Source: NOAA's current host https://noaaocm.blob.core.windows.net/ais/csv2/csv{YYYY}/ais-{YYYY-MM-DD}.csv.zst
(2021 .. 2026-06-30 available as of 2026-12-01; same snake_case columns for all years).
Dates: each Capella GEC/GEO collect day in a box, plus the previous day when the collect is before 02:00 UTC,
plus the next day when after 22:00 UTC. One national file per date is streamed in chunks, split to every area box
(padded 0.1 deg) and discarded.
Output: /Volumes/Machine Learning/ais_capella_<area>/ais-YYYY-MM-DD.csv.zst ; manifest ais_capella_manifest.csv
Usage: nice -n 10 venv/bin/python scripts/download_ais_capella.py
"""
import datetime as dt, io, os, sys
import pandas as pd, requests, zstandard as zstd

ML = '/Volumes/Machine Learning/'
ITEMS = sys.argv[1] if len(sys.argv) > 1 else \
    'scratch/capella/capella_items.csv'
BLOB = 'https://noaaocm.blob.core.windows.net/ais/csv2/csv{y}/ais-{d}.csv.zst'
sys.path.insert(0, os.path.dirname(__file__))
from download_capella_ports import BOXES  # noqa: E402
PAD = 0.1


def needed():
    c = pd.read_csv(ITEMS); c = c[c['product'].isin(['GEC', 'GEO'])]
    need = {}
    for a, (y0, y1, x0, x1) in BOXES.items():
        s = c[c.lat.between(y0, y1) & c.lon.between(x0, x1)]
        for t in pd.to_datetime(s.dt, format='ISO8601', utc=True):
            days = [t.date()]
            if t.hour < 2: days.append(t.date() - dt.timedelta(days=1))
            if t.hour >= 22: days.append(t.date() + dt.timedelta(days=1))
            for d in days: need.setdefault(d.isoformat(), set()).add(a)
    return need


def main():
    need = needed(); rows = []
    print(len(need), 'dates', flush=True)
    for ds in sorted(need):
        areas = [a for a in need[ds] if not os.path.exists(f'{ML}ais_capella_{a}/ais-{ds}.csv.zst')]
        if not areas: rows.append(dict(date=ds, areas=' '.join(sorted(need[ds])), status='exists')); continue
        tmp = f'{ML}ais_tmp_capella_{ds}.csv.zst'
        try:
            with requests.get(BLOB.format(y=ds[:4], d=ds), stream=True, timeout=600,
                              headers={'User-Agent': 'research-data-client/1.0'}) as r:
                if r.status_code == 404:
                    rows.append(dict(date=ds, areas=' '.join(areas), status='not available')); print(ds, 'not available', flush=True); continue
                r.raise_for_status()
                with open(tmp, 'wb') as f:
                    for ch in r.iter_content(8 << 20): f.write(ch)
            parts = {a: [] for a in areas}
            with open(tmp, 'rb') as f:
                for ch in pd.read_csv(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(f)), chunksize=2_000_000, low_memory=False):
                    la = pd.to_numeric(ch.latitude, errors='coerce'); lo = pd.to_numeric(ch.longitude, errors='coerce')
                    for a in areas:
                        y0, y1, x0, x1 = BOXES[a]
                        parts[a].append(ch[la.between(y0 - PAD, y1 + PAD) & lo.between(x0 - PAD, x1 + PAD)])
            for a in areas:
                os.makedirs(f'{ML}ais_capella_{a}', exist_ok=True)
                df = pd.concat(parts[a])
                with open(f'{ML}ais_capella_{a}/ais-{ds}.csv.zst', 'wb') as f:
                    f.write(zstd.ZstdCompressor(level=3).compress(df.to_csv(index=False).encode()))
            rows.append(dict(date=ds, areas=' '.join(areas), status='ok', bytes=os.path.getsize(tmp)))
            print(ds, areas, 'ok', {a: len(pd.concat(parts[a])) for a in areas}, flush=True)
        except Exception as e:
            rows.append(dict(date=ds, areas=' '.join(areas), status=f'fail: {e}')); print(ds, 'FAIL', e, flush=True)
        finally:
            if os.path.exists(tmp): os.remove(tmp)
            pd.DataFrame(rows).to_csv(ML + 'ais_capella_manifest.csv', index=False)


if __name__ == '__main__':
    main()
