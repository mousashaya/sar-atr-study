"""
Routing rules for the cutout / full-chip hybrid (fixes for tugs whose measured blob is the ship they tow or push).
Every rule decides per VESSEL whether to trust the cutout; all parameters are picked on the other 4 regions (nested LORO).
Rules (image-only unless noted):
  median   : median image length >= T                              (the original rule)
  q25      : 25th-percentile image length >= T                     (big on nearly every date, not just sometimes)
  consist  : median >= T and the length is steady across dates (IQR/median <= c)
  bright   : median >= T and median blob peak brightness >= b dB (towed barges are dimmer than ships)
  conf     : median >= T and cutout ensemble confidence >= p
  near     : (AIS context) drop cutout chips with another large ship within D px before voting / measuring
  near+q25 : both
Usage: venv/bin/python scripts/cutout_routing.py [raw|clean]
"""
import itertools, json, sys
import numpy as np
import pandas as pd

CLASSES = ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']
SH = ['Cargo', 'Tanker', 'Fish', 'Pass', 'Tug']
REG = ['gulfeast', 'newengland', 'gulf', 'la', 'puget']
kind = sys.argv[1] if len(sys.argv) > 1 else 'raw'
pre = 'cutout_ship' if kind == 'raw' else 'cutout_clean_ship'
meta = pd.read_csv('data/clip_ships/' + ('cutout_meta.csv' if kind == 'raw' else 'cutout_clean_meta.csv'))
L = 'logs/ship_clip/'
df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False)
try:
    nb = pd.read_csv('data/clip_ships/neighbors.csv').nearest_large_px.values
except FileNotFoundError:
    nb = None
pk = pd.read_csv('data/clip_ships/detect_feats.csv').peak_db.values
y = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in df.label])
mode = lambda s: s.mode().iloc[0]
CH, VS = {}, {}
for r in REG:
    runs = [np.load(f'{L}{pre}_{r}_s{s}_probs.npz') for s in range(5)]
    te = runs[0]['test_idx']; pr = np.mean([x['probs'] for x in runs], 0)
    CH[r] = pd.DataFrame({'m': df.mmsi.values[te], 'p': pr.argmax(1), 'conf': pr.max(1), 'L': meta.L_img.values[te],
                          'nb': nb[te] if nb is not None else np.inf, 'pk': pk[te]})
    d = json.load(open(f'{L}label_{r}_ViT-B-16_s0.json')); ti = np.array(d['test_idx'])
    k = max(d['test'], key=lambda q: d['test'][q]['vessel_bal'])
    full = pd.Series(d['test'][k]['pred'], index=df.mmsi.values[ti]).groupby(level=0).agg(mode)
    t = pd.Series(y[ti], index=df.mmsi.values[ti]).groupby(level=0).first()
    VS[r] = pd.DataFrame({'t': t, 'full': full.reindex(t.index)})
    VS[r] = VS[r][VS[r].t >= 0]


def bal(t, p):
    return 100 * np.mean([np.mean(p[t == c] == c) for c in range(5) if (t == c).any()])


def predict(r, rule, P):
    C = CH[r]
    if rule.startswith('near'):
        C = C[~(C.nb < P['D'])]
    g = C.groupby('m')
    A = pd.DataFrame({'cut': g.p.agg(mode), 'med': g.L.median(), 'q25': g.L.quantile(0.25),
                      'iqr': g.L.quantile(0.75) - g.L.quantile(0.25), 'conf': g.conf.mean(), 'pk': g.pk.median()}).reindex(VS[r].index)
    if rule in ('median', 'near'): use = A.med >= P['T']
    elif rule in ('q25', 'near+q25'): use = A.q25 >= P['T']
    elif rule == 'consist': use = (A.med >= P['T']) & (A.iqr / A.med <= P['c'])
    elif rule == 'bright': use = (A.med >= P['T']) & (A.pk >= P['b'])
    elif rule == 'conf': use = (A.med >= P['T']) & (A.conf >= P['p'])
    use = use.fillna(False).values & A.cut.notna().values
    return np.where(use, A.cut.fillna(-1).values, VS[r].full.values).astype(int), use


GRIDS = {'median': dict(T=[100, 120, 140, 160, 180, 200]),
         'q25': dict(T=[80, 100, 120, 140, 160, 180]),
         'consist': dict(T=[120, 140, 160, 180], c=[0.2, 0.3, 0.5, 1.0]),
         'bright': dict(T=[140, 160, 180], b=[0, 10, 11, 12, 13, 14, 15]),
         'conf': dict(T=[120, 140, 160, 180], p=[0.4, 0.5, 0.6, 0.7])}
if nb is not None:
    GRIDS['near'] = dict(T=[120, 140, 160, 180], D=[0, 20, 40, 60, 100])
    GRIDS['near+q25'] = dict(T=[100, 120, 140, 160], D=[0, 20, 40, 60, 100])
score = {}
for rule, G in GRIDS.items():
    combos = [dict(zip(G, v)) for v in itertools.product(*G.values())]
    for i, P in enumerate(combos):
        for r in REG: score[rule, i, r] = bal(VS[r].t.values, predict(r, rule, P)[0])
    res, cls, routed = [], [], []
    for r in REG:
        best = max(range(len(combos)), key=lambda i: np.mean([score[rule, i, q] for q in REG if q != r]))
        h, use = predict(r, rule, combos[best]); t = VS[r].t.values
        res.append(score[rule, best, r]); routed.append(use.mean())
        cls.append([100 * np.mean(h[t == c] == c) for c in range(5)])
        cls_full = None
    c = np.mean(cls, 0)
    print(f'{rule:9s} nested mean {np.mean(res):5.1f}  per region ' + ' '.join(f'{x:5.1f}' for x in res) +
          f'  | Cargo {c[0]:3.0f} Tanker {c[1]:3.0f} Fish {c[2]:3.0f} Pass {c[3]:3.0f} Tug {c[4]:3.0f}'
          f'  | cutout used {100 * np.mean(routed):3.0f}%  picked {combos[best]}')
full = [bal(VS[r].t.values, VS[r].full.values.astype(int)) for r in REG]
fc = np.mean([[100 * np.mean(VS[r].full.values[VS[r].t.values == c] == c) for c in range(5)] for r in REG], 0)
print(f'{"full chip":9s} mean        {np.mean(full):5.1f}  per region ' + ' '.join(f'{x:5.1f}' for x in full) +
      f'  | Cargo {fc[0]:3.0f} Tanker {fc[1]:3.0f} Fish {fc[2]:3.0f} Pass {fc[3]:3.0f} Tug {fc[4]:3.0f}')
