"""
AMSA Craft Tracking System monthly AIS (CC BY-NC 3.0 AU; the user accepted AMSA's copyright and disclaimer terms on
2026-12-01, text saved in /Volumes/Machine Learning/ais_amsa/terms/). Months matching the Umbra Melbourne scenes
(2025-01 .. 2025-07): the full Search-and-Rescue-Region file and the higher-density sub-area file of each month.
Download = POST to /spatial/DataServices/Download with TermsAccepted=true. Retries; keeps only valid zips.
Usage: nice -n 19 venv/bin/python scripts/download_amsa_months.py
"""
import os, time, zipfile
import pandas as pd, requests

OUT = '/Volumes/Machine Learning/ais_amsa/'
U = 'https://www.operations.amsa.gov.au/spatial/DataServices/Download'
ITEMS = {  # content item id -> (month, kind), from the DigitalData page listing on 2026-12-01
    6029: ('2025-01', 'full'), 6030: ('2025-01', 'subareas'), 6049: ('2025-02', 'full'), 6050: ('2025-02', 'subareas'),
    6069: ('2025-03', 'full'), 6070: ('2025-03', 'subareas'), 6089: ('2025-04', 'full'), 6090: ('2025-04', 'subareas'),
    6129: ('2025-05', 'full'), 6130: ('2025-05', 'subareas'), 6149: ('2025-06', 'full'), 6150: ('2025-06', 'subareas'),
    6189: ('2025-07', 'full'), 6190: ('2025-07', 'subareas')}
H = {'User-Agent': 'Mozilla/5.0 (research-data-client)'}

rows = []
for cid, (month, kind) in ITEMS.items():
    dst = f'{OUT}amsa_{month}_{kind}_{cid}.zip'; st = 'exists'
    if not (os.path.exists(dst) and zipfile.is_zipfile(dst)):
        st = 'fail'
        for attempt in range(4):
            try:
                s = requests.Session(); s.headers.update(H)
                form = s.get(U, params={'contentItemId': cid}, timeout=60).text
                title = form.split('id="Title" name="Title" type="hidden" value="')[1].split('"')[0]
                with s.post(U, data=[('ContentItemId', cid), ('Title', title), ('TermsAccepted', 'true'), ('TermsAccepted', 'false')],
                            stream=True, timeout=(60, 900)) as r, open(dst + '.part', 'wb') as f:
                    r.raise_for_status()
                    for ch in r.iter_content(1 << 20): f.write(ch)
                if zipfile.is_zipfile(dst + '.part'):
                    os.rename(dst + '.part', dst); st = f'ok {title}'; break
                st = f'bad zip ({os.path.getsize(dst + ".part")} B)'
            except Exception as e:
                st = f'fail: {e}'
            time.sleep(30 * (attempt + 1))
        if os.path.exists(dst + '.part'): os.remove(dst + '.part')
    rows.append(dict(content_id=cid, month=month, kind=kind, file=dst, status=st,
                     bytes=os.path.getsize(dst) if os.path.exists(dst) else 0,
                     license='CC BY-NC 3.0 AU (AMSA); terms accepted by user 2026-12-01'))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT + 'manifest.csv', index=False)
