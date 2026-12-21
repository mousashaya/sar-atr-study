"""
Umbra open data (CC BY 4.0) over Port Phillip Bay / Melbourne (-38.3..-37.7, 144.6..145.1): list all STAC items,
write a scene list, download each task's GEC.tif (resolved as in search_umbra_opendata.py) plus the STAC item JSON.
Output: /Volumes/Machine Learning/umbra_open_data/melbourne/ ; melbourne_scenes.csv there.
Usage: nice -n 10 venv/bin/python scripts/download_umbra_melbourne.py
"""
import json, os, sys
import pandas as pd, pystac, requests
sys.path.insert(0, os.path.dirname(__file__))
from search_umbra_opendata import CATALOG_URL, find_gec_url  # noqa: E402

OUT = '/Volumes/Machine Learning/umbra_open_data/melbourne/'
BOX = dict(lon_min=144.6, lat_min=-38.3, lon_max=145.1, lat_max=-37.7)


def hit(b):
    return not (b[2] < BOX['lon_min'] or b[0] > BOX['lon_max'] or b[3] < BOX['lat_min'] or b[1] > BOX['lat_max'])


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, n = [], 0
    for it in pystac.Catalog.from_file(CATALOG_URL).get_all_items():
        n += 1
        if n % 200 == 0: print(n, 'items scanned', len(rows), 'hits', flush=True)
        if it.bbox and hit(it.bbox):
            p = it.properties
            rows.append(dict(id=it.id, datetime=p.get('datetime'), task_id=p.get('umbra:task_id'), bbox=str(it.bbox),
                             license=it.to_dict().get('license', ''), item=json.dumps(it.to_dict())))
    S = pd.DataFrame(rows); print('scanned', n, 'melbourne items', len(S), flush=True)
    S.drop(columns='item').to_csv(OUT + 'melbourne_scenes.csv', index=False)
    status = []
    for r in S.itertuples():
        d = OUT + r.id + '/'; os.makedirs(d, exist_ok=True)
        open(d + 'stac_item.json', 'w').write(r.item)
        url = find_gec_url(r.task_id) if r.task_id else None
        if not url: status.append('no GEC'); continue
        dst = d + url.rsplit('/', 1)[1]
        if not os.path.exists(dst):
            try:
                with requests.get(url, stream=True, timeout=600, headers={'User-Agent': 'research-data-client/1.0'}) as q, open(dst + '.part', 'wb') as f:
                    q.raise_for_status()
                    for ch in q.iter_content(8 << 20): f.write(ch)
                os.rename(dst + '.part', dst)
            except Exception as e:
                status.append(f'fail: {e}'); continue
        status.append(f'ok {os.path.getsize(dst)}'); print(r.id, status[-1], flush=True)
    S['status'] = status; S.drop(columns='item').to_csv(OUT + 'melbourne_scenes.csv', index=False)
    print(S.status.str[:4].value_counts().to_dict())


if __name__ == '__main__':
    main()
