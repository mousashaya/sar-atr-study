"""
Hybrid: use the cutout CNN when the image-measured ship is big enough to trust, otherwise fall back to the full-chip
network (also when no cigar was found at all). The size threshold is chosen without looking at the test region:
for each held-out region it is picked on the other four regions (nested LORO), so the score is honest.
Usage: venv/bin/python scripts/cutout_fallback.py [raw|clean]
"""
import json, sys
import numpy as np
import pandas as pd

CLASSES = ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']
SH = ['Cargo', 'Tanker', 'Fish', 'Pass', 'Tug']
REG = ['gulfeast', 'newengland', 'gulf', 'la', 'puget']
kind = sys.argv[1] if len(sys.argv) > 1 else 'clean'
pre = 'cutout_ship' if kind == 'raw' else 'cutout_clean_ship'
meta = pd.read_csv('data/clip_ships/' + ('cutout_meta.csv' if kind == 'raw' else 'cutout_clean_meta.csv'))
L = 'logs/ship_clip/'
df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False)
y = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in df.label])
vote = lambda idx, p: pd.DataFrame({'m': df.mmsi.values[idx], 'p': p}).groupby('m').p.agg(lambda s: s.mode().iloc[0])
rows = []
for r in REG:
    runs = [np.load(f'{L}{pre}_{r}_s{s}_probs.npz') for s in range(5)]
    te = runs[0]['test_idx']
    cut = vote(te, np.mean([x['probs'] for x in runs], 0).argmax(1))
    Limg = pd.Series(meta.L_img.values[te], index=df.mmsi.values[te]).groupby(level=0).median()
    d = json.load(open(f'{L}label_{r}_ViT-B-16_s0.json')); ti = np.array(d['test_idx'])
    k = max(d['test'], key=lambda q: d['test'][q]['vessel_bal'])
    full = vote(ti, np.array(d['test'][k]['pred']))
    t = pd.Series(y[ti], index=df.mmsi.values[ti]).groupby(level=0).first()
    openv = pd.Series(df.n_other_ships.values[ti] == 0, index=df.mmsi.values[ti]).groupby(level=0).mean() > 0.5
    rows.append(pd.DataFrame({'region': r, 't': t, 'full': full.reindex(t.index), 'cut': cut.reindex(t.index),
                              'L_img': Limg.reindex(t.index), 'open': openv.reindex(t.index)}))
V = pd.concat(rows); V = V[V.t >= 0]
V['has_cut'] = V.cut.notna()


def bal(t, p):
    return 100 * np.mean([np.mean(p[t == c] == c) for c in range(5) if (t == c).any()])


def hybrid(D, T):
    use = D.has_cut & (D.L_img >= T)
    return np.where(use, D.cut.fillna(-1), D.full).astype(int)


GRID = [0, 60, 80, 100, 120, 140, 160, 180, 200, 250]
print('Threshold sweep, pooled over regions (for reference only; the honest number is the nested one below)')
print(f'{"T (m)":>6s} {"all vessels":>12s} {"cutout used":>12s}')
for T in GRID:
    print(f'{T:6d} {np.mean([bal(D.t.values, hybrid(D, T)) for _, D in V.groupby("region")]):12.1f} '
          f'{100 * (V.has_cut & (V.L_img >= T)).mean():11.0f}%')

print('\nPer held-out region (threshold picked on the other 4 regions):')
print(f'{"region":11s} {"T":>4s} {"full chip":>9s} {"hybrid":>7s} {"cutout only*":>12s} {"n":>6s}')
out, preds = [], []
for r in REG:
    tr = V[V.region != r]
    T = max(GRID, key=lambda T: np.mean([bal(D.t.values, hybrid(D, T)) for _, D in tr.groupby('region')]))
    D = V[V.region == r]; h = hybrid(D, T)
    C = D[D.has_cut]
    out.append((bal(D.t.values, D.full.values.astype(int)), bal(D.t.values, h),
                bal(C.t.values, C.cut.values.astype(int)), bal(C.t.values, C.full.values.astype(int))))
    preds.append(D.assign(h=h))
    print(f'{r:11s} {T:4d} {out[-1][0]:9.1f} {out[-1][1]:7.1f} {out[-1][2]:12.1f} {len(D):6d}')
o = np.mean(out, 0)
print(f'{"MEAN":11s} {"":4s} {o[0]:9.1f} {o[1]:7.1f} {o[2]:12.1f}')
print(f'* cutout only = vessels with a cigar (full chip on those same vessels: {o[3]:.1f})')
P = pd.concat(preds)
for name, S in [('ALL', P), ('OPEN', P[P.open == True]), ('CROWDED', P[P.open != True])]:
    for lab, col in [('HYBRID', 'h'), ('FULL CHIP', 'full')]:
        M = np.zeros((5, 5), int)
        for a, b in zip(S.t.astype(int), S[col].astype(int)): M[a, b] += 1
        R = 100 * M / M.sum(1, keepdims=True)
        print(f'\n{lab} - {name} vessels (rows = true, % of row)')
        print(f'{"":8s}' + ''.join(f'{c:>8s}' for c in SH) + f'{"n":>7s}')
        for i in range(5): print(f'{SH[i]:8s}' + ''.join(f'{R[i, j]:8.0f}' for j in range(5)) + f'{M[i].sum():7d}')
        print('balanced acc %.1f' % np.mean(np.diag(R)))
P.to_csv(f'{L}fallback_vessels_{kind}.csv')
