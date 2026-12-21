"""
Region-neutral multi-signal vessel type resolver (v2, 2026-11-08).

Differences from resolve_vessel_labels.py (v1, used for the JSTARS/GRSL Gulf results):
  - NO length vote. v1 voted 'Tanker' for every ship >= 200 m ("almost nothing else this big in Gulf"),
    which is wrong in LA/NY/Chesapeake where most >= 200 m ships are container/bulk carriers.
    v1 also had an unreachable 'Fishing if < 30 m' branch (shadowed by '< 50 m -> Tug/Special').
  - Votes come only from AIS type code, Global Fishing Watch type and vessel-name keywords.
  - Length is kept only as a sanity veto: Fishing/Tug/Special labels on ships > 150 m are not used (mostly tugs whose AIS
    length includes the tow; labelled Other/tug_with_tow).
  - 2026-11-14: Passenger class (AIS 60-69, GFW PASSENGER, FERRY/CRUISE in name); known non-class types -> 'Other'.
  - Runs over several chip directories at once and records which regions each vessel was seen in.

Confidence rule unchanged from v1:
  top class >= 3 votes, or 2 votes with no conflict -> HIGH
  2 votes with conflict, or 1 vote with no conflict -> MEDIUM
  otherwise -> Unresolved

Output: data/resolved_labels_v2.json (keyed by MMSI). v1 file is NOT modified.

Usage:
    venv/bin/python scripts/resolve_vessel_labels_v2.py
"""
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = '/Volumes/Machine Learning'
REGIONS = {      # each region = 2024 chips (+ 2025 bolster chips, added 2026-11-14)
    'gulf':       [f'{ROOT}/sar_ship_chips_gulf', f'{ROOT}/sar_ship_chips_slc_gulf'],
    'gulfopen':   [f'{ROOT}/sar_ship_chips_gulfopen_2025'],
    **{r: [f'{ROOT}/sar_ship_chips_{r}', f'{ROOT}/sar_ship_chips_{r}_2025']
       for r in ['chesapeake', 'la', 'ny', 'puget', 'newengland', 'gulfeast', 'oregon', 'hawaii']},
}
GFW_PATH = 'data/gfw_vessel_types.json'
OUT_PATH = 'data/resolved_labels_v2.json'
V1_PATH = 'data/resolved_labels.json'

TANKER_AIS, CARGO_AIS, FISHING_AIS = set(range(80, 90)), set(range(70, 80)), {30}
TUG_AIS = {31, 32, 52}      # towing + tug only (2026-11-14; was 31, 32, 50-59 incl. pilot/SAR/law enforcement/local)
PASSENGER_AIS = set(range(60, 70))
PASSENGER_KW = ['FERRY', 'CRUISE']
# Known types outside the trained classes (added 2026-11-14 at the user's request: 'Unresolved' should mean
# "we don't know what it is", not "it isn't one of our classes"). Label 'Other', subtype in other_type.
OTHER_AIS = {33: 'dredging', 34: 'diving', 35: 'military', 36: 'sailing', 37: 'pleasure', 50: 'pilot', 51: 'search_rescue',
             53: 'port_tender', 54: 'anti_pollution', 55: 'law_enforcement', 56: 'local_vessel', 57: 'local_vessel', 58: 'medical', 59: 'noncombatant',
             **{c: 'high_speed_craft' for c in range(40, 50)}, **{c: 'wing_in_ground' for c in range(20, 30)}}
OTHER_GFW = {'DREDGE_NON_FISHING': 'dredging', 'PATROL_VESSEL': 'law_enforcement', 'GEAR': 'fishing_gear_buoy',
             'RESEARCH': 'research', 'SUPPORT': 'support', 'DIVE_VESSEL': 'diving', 'SUBMARINE': 'military'}
TANKER_KW = ['TANKER', 'CRUDE', 'LNG', 'LPG', 'VLCC', 'ULCC', 'FPSO', 'CHEMICAL', 'BITUMEN', 'ASPHALT', 'GAS CARRIER']
CARGO_KW = ['BULK CARRIER', 'CONTAINER', 'CARGO', 'BULKER', 'CEMENT', 'GRAIN', 'COAL CARRIER', 'GENERAL CARGO']
TUG_KW = ['TUG', 'AHTS', 'PSV', 'OSV', 'OFFSHORE SUPPLY', 'ANCHOR HANDLING']
FISHING_KW = ['FISHING', 'TRAWL', 'SEINER']
MAX_SMALL_CLASS_LEN = 150.0


def ais_vote(c):
    if c in TANKER_AIS: return 'Tanker'
    if c in CARGO_AIS: return 'Cargo'
    if c in FISHING_AIS: return 'Fishing'
    if c in TUG_AIS: return 'Tug/Special'
    if c in PASSENGER_AIS: return 'Passenger'
    return None


def gfw_vote(t, gear=''):
    """GFW ship_type, falling back to gear_type: GFW files tankers as ship_type OTHER_NON_FISHING / gear_type TANKER
    (fix 2026-11-08; before this, GFW never voted Tanker, so tankers could not reach HIGH)."""
    for x in ((t or '').upper(), (gear or '').upper()):
        if x in ('TANKER', 'BUNKER'): return 'Tanker'
        if x in ('CARGO', 'CARRIER', 'SEISMIC_VESSEL'): return 'Cargo'
        if x in ('FISHING', 'TRAWLERS', 'OTHER_PURSE_SEINES', 'PURSE_SEINES', 'SET_LONGLINES', 'DRIFTING_LONGLINES',
                 'TRAWLERS', 'POTS_AND_TRAPS', 'SET_GILLNETS', 'TUNA_PURSE_SEINES', 'SQUID_JIGGER', 'POLE_AND_LINE', 'TROLLERS'):
            return 'Fishing'
        if x == 'PASSENGER': return 'Passenger'
    return None


def name_vote(n):
    n = (n or '').upper()
    for kws, c in ((TANKER_KW, 'Tanker'), (CARGO_KW, 'Cargo'), (TUG_KW, 'Tug/Special'), (FISHING_KW, 'Fishing'), (PASSENGER_KW, 'Passenger')):
        if any(k in n for k in kws):
            return c
    return None


def resolve(ais_code, length, gfw_type, name, gfw_gear=''):
    cast = [(s, v) for s, v in (('ais', ais_vote(ais_code)), ('gfw', gfw_vote(gfw_type, gfw_gear)), ('name', name_vote(name))) if v]
    if not cast:
        return 'Unresolved', 0, []
    counts = Counter(v for _, v in cast)
    top, k = counts.most_common(1)[0]
    conflict = len(counts) > 1
    srcs = [s for s, v in cast if v == top]
    if k >= 3 or (k == 2 and not conflict): conf = 'HIGH'
    elif k == 2 or (k == 1 and not conflict): conf = 'MEDIUM'
    else: return 'Unresolved', 0, srcs
    if top in ('Fishing', 'Tug/Special') and length and length > MAX_SMALL_CLASS_LEN:
        return 'Unresolved', 0, srcs + ['length_veto']
    return top, conf, srcs


def main():
    gfw = json.load(open(GFW_PATH))
    by = defaultdict(lambda: {'codes': [], 'lens': [], 'names': [], 'regions': Counter()})
    for region, dirs in REGIONS.items():
        n = 0
        for d in dirs:
            for p in glob.glob(f'{d}/**/*.npz', recursive=True):
                try:
                    f = np.load(p, allow_pickle=True)
                    m = str(int(f['mmsi']))
                    by[m]['codes'].append(int(float(f['vessel_type'])))
                    by[m]['lens'].append(float(f['length_m']))
                    by[m]['names'].append(str(f['vessel_name']) if 'vessel_name' in f.files else '')
                    by[m]['regions'][region] += 1
                    n += 1
                except Exception:
                    continue
        print(f'{region:11s} {n:6d} chips', flush=True)

    out = {}
    for m, d in by.items():
        code = Counter(d['codes']).most_common(1)[0][0]
        lens = [x for x in d['lens'] if x and x > 0]
        length = float(np.median(lens)) if lens else 0.0
        g = gfw.get(m) or {}
        name = next((x for x in d['names'] if x and x not in ('nan', 'None')), '') or g.get('name', '')
        label, conf, srcs = resolve(code, length, g.get('ship_type', ''), name, g.get('gear_type', ''))
        out[m] = dict(mmsi=m, label=label, confidence=conf, sources=srcs, ais_code=code, length_m=length,
                      gfw_type=g.get('ship_type', ''), gfw_gear=g.get('gear_type', ''), name=name, n_chips=len(d['codes']), regions=dict(d['regions']))
    # Unresolved split into: known type outside our classes -> 'Other' (+ other_type); conflicts and no-info stay Unresolved
    for v in out.values():
        if v['label'] != 'Unresolved': continue
        if 'length_veto' in v['sources']:
            v['label'], v['other_type'] = 'Other', 'tug_with_tow' if v['ais_code'] in (31, 32, 52) or name_vote(v['name']) == 'Tug/Special' else 'long_small_class'
        elif not v['sources']:
            t = OTHER_AIS.get(v['ais_code']) or OTHER_GFW.get((v['gfw_gear'] or '').upper()) or OTHER_GFW.get((v['gfw_type'] or '').upper())
            if t: v['label'], v['other_type'] = 'Other', t
    json.dump(out, open(OUT_PATH, 'w'), indent=2)
    print(f'\nSaved {len(out)} vessels -> {OUT_PATH}')

    # vessels per class/confidence, by region (a vessel counts in every region it appears in)
    classes = ['Tanker', 'Cargo', 'Fishing', 'Tug/Special', 'Passenger']
    print(f"\n{'region':11s} " + ' '.join(f'{c[:7]:>13s}' for c in classes) + '   Other Unres  (HIGH/MED vessels)')
    for region in REGIONS:
        vs = [v for v in out.values() if region in v['regions']]
        cells = [f"{sum(v['label']==c and v['confidence']=='HIGH' for v in vs):5d}/{sum(v['label']==c and v['confidence']=='MEDIUM' for v in vs):<5d}" for c in classes]
        print(f'{region:11s} ' + ' '.join(f'{x:>13s}' for x in cells) + f"   {sum(v['label']=='Other' for v in vs):5d} {sum(v['label']=='Unresolved' for v in vs):5d}")

    # how much do Gulf labels change vs v1 (the paper's labels)?
    v1 = json.load(open(V1_PATH))
    common = [m for m in v1 if m in out]
    same = sum(v1[m]['label'] == out[m]['label'] for m in common)
    print(f'\nGulf v1 vs v2: {len(common)} vessels in both, same label {same} ({same/len(common)*100:.1f}%)')
    trans = Counter((f"{v1[m]['label']}/{v1[m]['confidence']}", f"{out[m]['label']}/{out[m]['confidence']}")
                    for m in common if (v1[m]['label'], v1[m]['confidence']) != (out[m]['label'], out[m]['confidence']))
    for (a, b), n in trans.most_common(12):
        print(f'   {a:22s} -> {b:22s} {n}')


if __name__ == '__main__':
    main()
