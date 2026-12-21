"""
Confusion matrices (vessel level, pooled over the 5 held-out regions) for the cutout CNN (5-seed ensemble) and the
full-chip network on the SAME vessels, plus per-class recall and open-vs-crowded split.
Usage: venv/bin/python scripts/cutout_confusion.py [raw|clean]
"""
import json, sys
import numpy as np
import pandas as pd

CLASSES = ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']
SH = ['Cargo', 'Tanker', 'Fish', 'Pass', 'Tug']
REG = ['gulfeast', 'newengland', 'gulf', 'la', 'puget']
kind = sys.argv[1] if len(sys.argv) > 1 else 'raw'
pre = 'cutout_ship' if kind == 'raw' else 'cutout_clean_ship'
L = 'logs/ship_clip/'
df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False)
y = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in df.label])
vp = lambda idx, p: pd.DataFrame({'m': df.mmsi.values[idx], 'p': p}).groupby('m').p.agg(lambda s: s.mode().iloc[0])
allv = []
for r in REG:
    runs = [np.load(f'{L}{pre}_{r}_s{s}_probs.npz') for s in range(5)]
    te = runs[0]['test_idx']
    vt = pd.Series(y[te], index=df.mmsi.values[te]).groupby(level=0).first()
    cut = vp(te, np.mean([x['probs'] for x in runs], 0).argmax(1)).reindex(vt.index)
    d = json.load(open(f'{L}label_{r}_ViT-B-16_s0.json')); ti = np.array(d['test_idx'])
    k = max(d['test'], key=lambda q: d['test'][q]['vessel_bal'])
    full = vp(ti, np.array(d['test'][k]['pred'])).reindex(vt.index)
    openv = pd.Series(df.n_other_ships.values[te] == 0, index=df.mmsi.values[te]).groupby(level=0).mean().reindex(vt.index) > 0.5
    allv.append(pd.DataFrame({'region': r, 't': vt.values, 'cut': cut.values, 'full': full.values, 'open': openv.values}))
V = pd.concat(allv)


def cm(t, p):
    M = np.zeros((5, 5), int)
    for a, b in zip(t, p): M[a, b] += 1
    return M


def show(title, t, p):
    M = cm(t, p); R = 100 * M / M.sum(1, keepdims=True)
    print(f'\n{title}  (rows = true type, columns = predicted, % of row; n = vessels)')
    print(f'{"":8s}' + ''.join(f'{c:>8s}' for c in SH) + f'{"n":>7s}')
    for i in range(5):
        print(f'{SH[i]:8s}' + ''.join(f'{R[i, j]:8.0f}' for j in range(5)) + f'{M[i].sum():7d}')
    print('balanced acc %.1f' % np.mean(np.diag(R)))


for name, sub in [('ALL vessels', V), ('OPEN water', V[V.open]), ('CROWDED', V[~V.open])]:
    show(f'CUTOUT ({kind}) - {name}', sub.t.values, sub.cut.values.astype(int))
    show(f'FULL CHIP      - {name}', sub.t.values, sub.full.values.astype(int))
V.to_csv(f'{L}confusion_vessels_{kind}.csv', index=False)
