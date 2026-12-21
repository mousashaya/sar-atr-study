"""
Which cargo ships does the Gulf-trained cross-region model call 'Tanker'?
Splits Cargo-labelled test chips (other regions, vessels never in the Gulf data) by
  - sub-type: VesselAPI registry type (local cache) > name keyword (container lines, BULK) > unknown
  - length band, and length/beam band (beam from data/ais_dims_2024.csv)
and reports P(pred = Tanker) per group, at chip level and vessel level (majority vote over the vessel's chips).

Usage:
    venv/bin/python scripts/analyze_cargo_confusion.py [--tag xregion_3cls_medium_cap1000_s42]
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='xregion_3cls_medium_cap1000_s42')
a = ap.parse_args()

df = pd.read_csv(f'logs/{a.tag}/predictions.csv', dtype={'mmsi': str})
gulf_mmsi = set(df.loc[df.region == 'gulf', 'mmsi'])
test = df[(df.region != 'gulf') & ~df.mmsi.isin(gulf_mmsi)].drop_duplicates(['mmsi', 'path'])
test = test.assign(key=test.path.str.extract(r'([^/]+)$')[0]).drop_duplicates(['mmsi', 'key'])

LAB = json.load(open('data/resolved_labels_v2.json'))
try:
    REG = json.load(open('data/vessel_tonnage.json'))
except FileNotFoundError:
    REG = {}
dims = pd.read_csv('data/ais_dims_2024.csv', dtype={'mmsi': str}).set_index('mmsi')

CONTAINER_NAMES = r'\b(MSC|MAERSK|CMA CGM|EVER|COSCO|OOCL|HMM|YM|YANG MING|ZIM|HAPAG|APL|MATSON|SEASPAN|NYK|WAN HAI|KOTA|CSCL|SEALAND|SAFMARINE|HAMBURG SUD)\b'


def subtype(m):
    t = ((REG.get(m) or {}).get('vessel_type') or '').lower()
    if 'container' in t: return 'Container'
    if 'bulk' in t: return 'Bulk'
    if 'general cargo' in t: return 'General cargo'
    if 'vehicle' in t or 'ro-ro' in t: return 'Ro-Ro/Vehicle'
    n = (LAB.get(m, {}).get('name') or '').upper()
    if re.search(CONTAINER_NAMES, n): return 'Container'
    if 'BULK' in n: return 'Bulk'
    return 'unknown'


test = test.assign(subtype=test.mmsi.map(subtype),
                   width=test.mmsi.map(lambda m: dims['width'].get(m, np.nan)),
                   ais_len=test.mmsi.map(lambda m: dims['length'].get(m, np.nan)))
test['LB'] = test.ais_len / test.width
test['len_band'] = pd.cut(test.length_m, [0, 150, 180, 200, 230, 270, 500], labels=['<150', '150-180', '180-200', '200-230', '230-270', '270+'])
test['LB_band'] = pd.cut(test.LB, [0, 5.5, 6.0, 6.5, 7.0, 8.0, 20], labels=['<5.5', '5.5-6', '6-6.5', '6.5-7', '7-8', '8+'])


def table(sub, by, title):
    print(f'\n{title}')
    print(f"  {'group':14s} {'chips':>6s} {'vessels':>8s} {'%Tanker':>8s} {'%Cargo':>7s} {'%Fish':>6s}  {'vessel %Tanker':>14s}")
    for k, g in sub.groupby(by, observed=True):
        vv = g.groupby('mmsi').pred.agg(lambda s: s.value_counts().idxmax())
        print(f"  {str(k):14s} {len(g):6d} {g.mmsi.nunique():8d} {100*(g.pred=='Tanker').mean():8.1f} "
              f"{100*(g.pred=='Cargo').mean():7.1f} {100*(g.pred=='Fishing').mean():6.1f}  {100*(vv=='Tanker').mean():14.1f}")


cargo, tank = test[test.label == 'Cargo'], test[test.label == 'Tanker']
print(f'{a.tag}: test chips {len(test)} (vessels never in Gulf data); cargo {len(cargo)}, tanker {len(tank)}')
print(f'beam known for {test.width.notna().mean()*100:.0f}% of chips')
table(cargo, 'subtype', 'CARGO chips by sub-type')
table(cargo, 'len_band', 'CARGO chips by length (m)')
table(tank, 'len_band', 'TANKER chips by length (m)')
table(cargo, 'LB_band', 'CARGO chips by length/beam')
table(tank, 'LB_band', 'TANKER chips by length/beam')
table(cargo, 'region', 'CARGO chips by region')
