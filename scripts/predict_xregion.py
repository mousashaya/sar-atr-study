"""
Per-chip predictions of a saved cross-region model (from train_cross_region.py) on all regions,
for error analysis (e.g. which cargo sub-types are mistaken for tankers).

Output: logs/<tag>/predictions.csv  (path, region, mmsi, label, pred, prob_*, length_m, lat, lon, sog)

Usage:
    venv/bin/python scripts/predict_xregion.py --tag xregion_3cls_medium_cap1000_s42
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, 'models')
from croma import build_model, chip_to_tensor

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='xregion_3cls_medium_cap1000_s42')
a = ap.parse_args()

ROOT = Path('/Volumes/Machine Learning')
REGIONS = {r: ROOT / f'sar_ship_chips_{r}' for r in ['gulf', 'chesapeake', 'la', 'ny', 'puget']}
res = json.load(open(f'logs/{a.tag}/results.json'))
CLASSES = res['classes']
OK = {'HIGH'} if res['args']['high'] else {'HIGH', 'MEDIUM'}
LAB = json.load(open('data/resolved_labels_v2.json'))
TRUST = {m: v['label'] for m, v in LAB.items() if v['label'] in CLASSES and v['confidence'] in OK}

dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = build_model(num_classes=len(CLASSES)).to(dev)
model.load_state_dict(torch.load(f'models/saved/{a.tag}.pt', map_location=dev))
model.eval()

out = open(f'logs/{a.tag}/predictions.csv', 'w', newline='')
w = csv.writer(out)
w.writerow(['path', 'region', 'mmsi', 'label', 'pred'] + [f'p_{c}' for c in CLASSES] + ['length_m', 'lat', 'lon', 'sog'])
seen = set()
for reg, d in REGIONS.items():
    batch, meta, n = [], [], 0

    def flush():
        if not batch: return
        with torch.no_grad():
            p = torch.softmax(model(torch.stack(batch).to(dev)), 1).cpu().numpy()
        for mrow, pr in zip(meta, p):
            w.writerow(mrow[:4] + [CLASSES[int(pr.argmax())]] + [f'{x:.4f}' for x in pr] + mrow[4:])
        batch.clear(); meta.clear()

    for pth in sorted(d.glob('**/*.npz')):
        try:
            f = np.load(pth, allow_pickle=True)
            m = str(int(f['mmsi']))
            if m not in TRUST: continue
            key = (str(f['scene_id']), m, int(f['pixel_row']), int(f['pixel_col']))
            if key in seen: continue
            seen.add(key)
            batch.append(chip_to_tensor(f['chip_vv'], f['chip_vh'] if 'chip_vh' in f.files else None, augment=False))
            meta.append([str(pth), reg, m, TRUST[m], float(f['length_m']), float(f['lat']), float(f['lon']), float(f['sog'])])
            n += 1
            if len(batch) == 64: flush()
        except Exception:
            continue
    flush()
    print(f'{reg:11s} {n} chips', flush=True)
out.close()
