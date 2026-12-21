"""
Download Capella Space open data (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/, per the STAC collection
'license' link) GEC products over US port boxes; GEO as fallback when a collect has no GEC.
Saves the image .tif, the _extended.json metadata and the STAC item JSON to
/Volumes/Machine Learning/capella_open_data/<area>/<collect_id>/ ; manifest.csv alongside.
Order: 2024-2025 collects first, 2026 last.  Stops if free disk < 300 GB.
Usage: nice -n 10 venv/bin/python scripts/download_capella_ports.py
"""
import concurrent.futures as cf, json, os, re, shutil, urllib.parse, urllib.request
import pandas as pd

OUT = '/Volumes/Machine Learning/capella_open_data/'
STAC = 'https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-product-type/'
UA = {'User-Agent': 'research-data-client/1.0'}
BOXES = {  # lat_min, lat_max, lon_min, lon_max
    'la_anchorage': (33.70, 33.90, -118.50, -118.35), 'miami': (25.70, 26.15, -80.20, -80.05),
    'charleston': (32.60, 33.00, -80.20, -79.50), 'savannah': (31.90, 32.20, -81.20, -80.80),
    'houston': (29.20, 29.90, -95.30, -94.60), 'nynj': (40.45, 40.75, -74.20, -73.95),
    'sf_bay': (37.60, 38.10, -122.50, -122.10), 'chesapeake': (36.80, 39.40, -76.60, -75.90),
    'chicago': (41.70, 42.00, -87.80, -87.50)}


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()


def area_of(lat, lon):
    for a, (y0, y1, x0, x1) in BOXES.items():
        if y0 <= lat <= y1 and x0 <= lon <= x1: return a
    return None


def collect_key(item_id):  # same collect across products: drop the product token
    return re.sub(r'_(GEC|GEO)_', '_', item_id)


def items(product):
    base = STAC + f'capella-open-data-{product}/'
    col = json.loads(get(base + 'collection.json'))
    return [urllib.parse.urljoin(base + 'collection.json', l['href']) for l in col['links'] if l['rel'] == 'item']


def fetch_item(url):
    try:
        d = json.loads(get(url)); b = d['bbox']; lat, lon = (b[1] + b[3]) / 2, (b[0] + b[2]) / 2
        a = area_of(lat, lon)
        return None if a is None else (a, d)
    except Exception as e:
        print('item fail', url, e); return None


def download(area, d, product):
    cid = d['id']; folder = OUT + area + '/' + cid + '/'; os.makedirs(folder, exist_ok=True)
    total = 0
    with open(folder + 'stac_item.json', 'w') as f: json.dump(d, f)
    for k, v in d['assets'].items():
        if k in ('preview', 'thumbnail'): continue
        dst = folder + v['href'].rsplit('/', 1)[1]
        if not os.path.exists(dst):
            tmp = dst + '.part'
            with urllib.request.urlopen(urllib.request.Request(v['href'], headers=UA), timeout=600) as r, open(tmp, 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.rename(tmp, dst)
        total += os.path.getsize(dst)
    p = d['properties']
    return dict(area=area, collect_id=cid, datetime_utc=p.get('datetime'), product=product, mode=p.get('sar:instrument_mode'),
                resolution=p.get('sar:resolution_range'), bbox=str(d['bbox']), bytes=total, status='ok',
                license='CC BY 4.0 https://creativecommons.org/licenses/by/4.0/')


def main():
    os.makedirs(OUT, exist_ok=True)
    found = {}
    for product in ('gec', 'geo'):
        urls = items(product); print(product, len(urls), 'items', flush=True)
        with cf.ThreadPoolExecutor(16) as ex:
            for r in ex.map(fetch_item, urls):
                if r is None: continue
                a, d = r; k = collect_key(d['id'])
                if k not in found: found[k] = (a, d, product.upper())  # GEC listed first -> preferred
    todo = sorted(found.values(), key=lambda t: (t[1]['properties']['datetime'][:4] == '2026', t[1]['properties']['datetime']))
    print('collects in boxes', len(todo), pd.Series([t[0] for t in todo]).value_counts().to_dict(),
          pd.Series([t[2] for t in todo]).value_counts().to_dict(), flush=True)
    rows = []
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {}
        for a, d, prod in todo:
            futs[ex.submit(download, a, d, prod)] = (a, d, prod)
        for f in cf.as_completed(futs):
            a, d, prod = futs[f]
            try: rows.append(f.result())
            except Exception as e: rows.append(dict(area=a, collect_id=d['id'], product=prod, status=f'fail: {e}'))
            free = shutil.disk_usage(OUT).free / 1e9
            print(len(rows), '/', len(todo), rows[-1]['collect_id'], rows[-1]['status'], f'free {free:.0f} GB', flush=True)
            pd.DataFrame(rows).to_csv(OUT + 'manifest.csv', index=False)
            if free < 300:
                print('DISK LOW, stopping'); [g.cancel() for g in futs]; break
    pd.DataFrame(rows).to_csv(OUT + 'manifest.csv', index=False)
    print('done', pd.DataFrame(rows).groupby('area').bytes.sum().div(1e9).round(2).to_dict())


if __name__ == '__main__':
    main()
