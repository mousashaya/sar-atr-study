"""
Danish Maritime Authority historical AIS (free; http://aisdata.ais.dk/, S3 bucket aisdata.ais.dk eu-central-1),
2024-03-01 .. 2024-08-31. Each daily zip is streamed to a temp file, read in chunks, filtered to Class A rows inside
54.5-57.8 N, 7.5-13.0 E, saved as csv.zst, and the zip deleted.
Output: /Volumes/Machine Learning/ais_denmark/ais-YYYY-MM-DD.csv.zst ; manifest ais_denmark_manifest.csv
Usage: nice -n 10 venv/bin/python scripts/download_ais_denmark.py [workers=2]
"""
import concurrent.futures as cf, datetime as dt, os, shutil, sys, zipfile
import pandas as pd, requests, zstandard as zstd

ML = '/Volumes/Machine Learning/'; OUT = ML + 'ais_denmark/'
URL = 'http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com/2024/aisdk-{d}.zip'
LAT, LON = (54.5, 57.8), (7.5, 13.0)


def day(ds):
    out = f'{OUT}ais-{ds}.csv.zst'
    if os.path.exists(out): return dict(date=ds, status='exists', bytes=os.path.getsize(out))
    if shutil.disk_usage(ML).free < 300e9: return dict(date=ds, status='skipped: disk low')
    tmp = f'{ML}ais_tmp_dk_{ds}.zip'
    try:
        with requests.get(URL.format(d=ds), stream=True, timeout=600, headers={'User-Agent': 'research-data-client/1.0'}) as r:
            r.raise_for_status()
            with open(tmp, 'wb') as f:
                for ch in r.iter_content(8 << 20): f.write(ch)
        parts, n = [], 0
        with zipfile.ZipFile(tmp) as z, z.open([m for m in z.namelist() if m.endswith('.csv')][0]) as f:
            for ch in pd.read_csv(f, chunksize=2_000_000, low_memory=False):
                n += len(ch)
                la, lo = pd.to_numeric(ch.Latitude, errors='coerce'), pd.to_numeric(ch.Longitude, errors='coerce')
                parts.append(ch[(ch['Type of mobile'] == 'Class A') & la.between(*LAT) & lo.between(*LON)])
        df = pd.concat(parts)
        with open(out + '.part', 'wb') as f: f.write(zstd.ZstdCompressor(level=3).compress(df.to_csv(index=False).encode()))
        os.rename(out + '.part', out)
        return dict(date=ds, status='ok', rows_all=n, rows_kept=len(df), vessels=df.MMSI.nunique(), bytes=os.path.getsize(out))
    except Exception as e:
        return dict(date=ds, status=f'fail: {e}')
    finally:
        if os.path.exists(tmp): os.remove(tmp)


def main():
    os.makedirs(OUT, exist_ok=True)
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    days = [(dt.date(2024, 3, 1) + dt.timedelta(i)).isoformat() for i in range(184)]
    rows = []
    with cf.ThreadPoolExecutor(w) as ex:
        for r in ex.map(day, days):
            rows.append(r); print(r, flush=True)
            pd.DataFrame(rows).to_csv(ML + 'ais_denmark_manifest.csv', index=False)


if __name__ == '__main__':
    main()
