"""
Download the top-N Denmark S1 GRD scenes from s1_scene_ranked.csv (most AIS ships in the footprint, see
select_s1_denmark.py). Sequential, Earthdata credentials from ~/.netrc, .part files + size check, skips finished scenes.
Output: /Volumes/Machine Learning/s1_denmark/grd/<granule>.zip
Usage: nice -n 19 venv/bin/python scripts/download_s1_denmark.py [N=50]
"""
import netrc, os, shutil, sys, time
import pandas as pd, requests

ML = '/Volumes/Machine Learning/'; OUT = ML + 's1_denmark/grd/'; os.makedirs(OUT, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
u, _, p = netrc.netrc().authenticators('urs.earthdata.nasa.gov')
R = pd.read_csv(ML + 's1_denmark/s1_scene_ranked.csv').head(N)
for i, r in enumerate(R.itertuples(), 1):
    f = OUT + r.granule + '.zip'
    if os.path.exists(f) and os.path.getsize(f) == r.bytes: continue
    if shutil.disk_usage(ML).free < 300e9: print('disk low, stop'); break
    for attempt in range(5):
        try:
            s = requests.Session(); s.auth = (u, p)
            with s.get(r.url, stream=True, timeout=300) as resp:
                resp.raise_for_status()
                with open(f + '.part', 'wb') as fh:
                    for c in resp.iter_content(8 << 20): fh.write(c)
            if os.path.getsize(f + '.part') != r.bytes: raise IOError(f'size {os.path.getsize(f + ".part")} != {r.bytes}')
            os.replace(f + '.part', f); print(i, r.granule, 'ok', r.n, 'ships', flush=True); break
        except Exception as e:
            print(i, r.granule, 'retry', attempt, e, flush=True); time.sleep(30)
print('done')
