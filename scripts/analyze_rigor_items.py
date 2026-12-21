"""
VARIANTS_TRIED items 14-16 on the 5 DEVELOPMENT regions only (never reads the untouched nych split).
  14  one-to-one AIS<->blob matching per scene ('matched' cutouts) vs the original 'ship' cutouts
  15  architecture control: the same small CNN on the 960 m crop the ViT sees (smallcnn_crop96)
  16  full-crop ViT seeds 0-2 (the baseline gets several seeds), and the hybrid with each ViT seed
Hybrid rule is the FROZEN one: cutout vote if the vessel's median image length >= 160 m, else full-crop ViT vote.
Metric: vessel-vote balanced accuracy over 5 classes, mean of the 5 regions.
Usage: venv/bin/python scripts/analyze_rigor_items.py
"""
import json
import numpy as np
import pandas as pd

CLASSES = ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']
REG = ['gulfeast', 'newengland', 'gulf', 'la', 'puget']   # development regions only
T = 160
L = 'logs/ship_clip/'
df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False)
y = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in df.label])
mode = lambda s: s.mode().iloc[0]
assert 'nych' not in REG


def bal(t, p):
    return 100 * np.mean([np.mean(p[t == c] == c) for c in range(5) if (t == c).any()])


def vit(r, s, pick='best'):
    d = json.load(open(f'{L}label_{r}_ViT-B-16_s{s}.json')); ti = np.array(d['test_idx'])
    k = max(d['test'], key=lambda q: d['test'][q]['vessel_bal']) if pick == 'best' else pick
    full = pd.Series(d['test'][k]['pred'], index=df.mmsi.values[ti]).groupby(level=0).agg(mode)
    t = pd.Series(y[ti], index=df.mmsi.values[ti]).groupby(level=0).first()
    v = pd.DataFrame({'t': t, 'full': full.reindex(t.index)})
    return v[v.t >= 0], 100 * d['test'][k]['vessel_bal'], k


def cutout_chips(r, pre, meta, seeds=range(5)):
    runs = [np.load(f'{L}{pre}_{r}_s{s}_probs.npz') for s in seeds]
    te = runs[0]['test_idx']; pr = np.mean([x['probs'] for x in runs], 0)
    return pd.DataFrame({'m': df.mmsi.values[te], 'p': pr.argmax(1), 'L': meta.L_img.values[te]})


def hybrid(V, C):
    g = C.groupby('m')
    A = pd.DataFrame({'cut': g.p.agg(mode), 'med': g.L.median()}).reindex(V.index)
    use = (A.med >= T) & A.cut.notna()
    pred = np.where(use, A.cut, V.full).astype(int)
    return bal(V.t.values, pred), bal(V.t.values, V.full.values.astype(int)), use.mean()


def jtest(tag, r, s):
    return json.load(open(f'{L}{tag}_{r}_s{s}.json'))['test']


out = []
# 16: ViT seeds
vs = {s: {r: vit(r, s) for r in REG} for s in range(3)}
for s in range(3):
    out.append(dict(item='16 ViT full crop (best of head/probe)', seed=s,
                    mean=np.mean([vs[s][r][1] for r in REG]), **{r: vs[s][r][1] for r in REG},
                    picked=','.join(vs[s][r][2] for r in REG)))
for s in range(3):  # fixed choice: linear probe, no test-set selection
    v = [vit(r, s, 'linear_probe')[1] for r in REG]
    out.append(dict(item='16 ViT full crop (linear probe, fixed)', seed=s, mean=np.mean(v), **dict(zip(REG, v))))
# 15: small CNN on the 960 m crop
for s in range(5):
    v = [100 * jtest('smallcnn_crop96', r, s)['cutout_cnn']['vessel_bal'] for r in REG]
    out.append(dict(item='15 small CNN on 960 m crop', seed=s, mean=np.mean(v), **dict(zip(REG, v))))
v = [100 * jtest('smallcnn_crop96', r, 0)['ais_length_same_vessels']['vessel_bal'] for r in REG]
out.append(dict(item='   AIS length, same vessels', seed='-', mean=np.mean(v), **dict(zip(REG, v))))
# 14: original vs matched cutouts (single CNN, per seed)
for tag in ['cutout_ship', 'cutout_matched_ship']:
    for s in range(5):
        j = {r: jtest(tag, r, s) for r in REG}
        v = [100 * j[r]['cutout_cnn']['vessel_bal'] for r in REG]
        out.append(dict(item=f'14 {tag} CNN', seed=s, mean=np.mean(v), **dict(zip(REG, v)),
                        coverage=np.mean([j[r]['test_vessel_coverage'] for r in REG])))
# hybrids (frozen T=160, 5-seed cutout ensemble)
meta_raw = pd.read_csv('data/clip_ships/cutout_meta.csv')
meta_mat = pd.read_csv('data/clip_ships/cutout_matched_meta.csv')
for ctag, meta in [('cutout_ship', meta_raw), ('cutout_matched_ship', meta_mat)]:
    C = {r: cutout_chips(r, ctag, meta) for r in REG}
    for s in range(3):
        res = {r: hybrid(vs[s][r][0], C[r]) for r in REG}
        out.append(dict(item=f'hybrid T=160 [{ctag} x ViT s{s}]', seed=s, mean=np.mean([res[r][0] for r in REG]),
                        **{r: res[r][0] for r in REG}, full_same=np.mean([res[r][1] for r in REG]),
                        wins=sum(res[r][0] > res[r][1] for r in REG), cut_share=np.mean([res[r][2] for r in REG])))

R = pd.DataFrame(out)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(R.round(1).to_string(index=False))
R.to_csv(L + 'rigor_items_dev.csv', index=False)
print('\nsaved', L + 'rigor_items_dev.csv')
