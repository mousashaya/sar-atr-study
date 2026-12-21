"""
Summarise cutout-CNN seeds (logs/ship_clip/cutout_ship_<region>_s<k>_probs.npz) against the full-chip network
(label_<region>_s0) and ship-only square (label_tgt32_<region>_s0) and AIS length, on the same test vessels.
Also splits vessels by setting: 'open' = chip has no other ship (n_other_ships == 0) vs 'crowded'.
Usage: venv/bin/python scripts/analyze_cutout_seeds.py
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

CLASSES = ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']
REG = ['gulfeast', 'newengland', 'gulf', 'la', 'puget']
L = 'logs/ship_clip/'
import sys; PFX = 'cutout_clean_ship' if 'clean' in sys.argv[1:] else 'cutout_ship'; SUF = '_clean' if 'clean' in sys.argv[1:] else ''
df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False)
ok = df.in_classes.values & pd.read_csv('data/clip_ships/locate.csv').ok.values
y = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in df.label])
bal = lambda t, p: 100 * float(np.mean([(p[t == k] == k).mean() for k in np.unique(t)]))


def vessel_pred(idx, pred):
    v = pd.DataFrame({'m': df.mmsi.values[idx], 'p': pred}).groupby('m').p.agg(lambda s: s.mode().iloc[0])
    return v


rows, sub = [], []
for r in REG:
    runs = [np.load(f'{L}{PFX}_{r}_s{s}_probs.npz') for s in range(5)]
    te = runs[0]['test_idx']; assert all((x['test_idx'] == te).all() for x in runs)
    vt = pd.Series(y[te], index=df.mmsi.values[te]).groupby(level=0).first()
    per_seed = [bal(vt.values, vessel_pred(te, x['probs'].argmax(1)).reindex(vt.index).values) for x in runs]
    ens_p = vessel_pred(te, np.mean([x['probs'] for x in runs], 0).argmax(1)).reindex(vt.index)
    others = {}
    for name in ['label', 'label_tgt32']:
        d = json.load(open(f'{L}{name}_{r}_ViT-B-16_s0.json')); ti = np.array(d['test_idx'])
        k = max(d['test'], key=lambda q: d['test'][q]['vessel_bal'])
        others[name] = vessel_pred(ti, np.array(d['test'][k]['pred'])).reindex(vt.index)
    col = df[f'loro_{r}'].values; tr = np.where(ok & (col == 'train'))[0]
    rng = np.random.default_rng(0)
    trd = np.array([i for l in pd.Series(tr).groupby(df.mmsi.values[tr]).apply(list) for i in rng.permutation(l)[:8]])
    rf = RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced', n_jobs=4, random_state=0)
    rf.fit(df.length_m.values[trd, None], y[trd])
    others['ais_length'] = vessel_pred(te, rf.predict(df.length_m.values[te, None])).reindex(vt.index)
    rows.append(dict(region=r, seed_mean=np.mean(per_seed), seed_sd=np.std(per_seed), seed_min=min(per_seed),
                     seed_max=max(per_seed), ensemble=bal(vt.values, ens_p.values),
                     full_chip=bal(vt.values, others['label'].values), ship_square=bal(vt.values, others['label_tgt32'].values),
                     ais_length=bal(vt.values, others['ais_length'].values), n_vessels=len(vt)))
    # setting split: vessel is "open" if most of its test chips have no other ship in the chip
    openv = pd.Series(df.n_other_ships.values[te] == 0, index=df.mmsi.values[te]).groupby(level=0).mean().reindex(vt.index) > 0.5
    for setting, msk in [('open (no other ship in chip)', openv.values), ('crowded', ~openv.values)]:
        if msk.sum() < 30: continue
        sub.append(dict(region=r, setting=setting, n=int(msk.sum()), cutout_ens=bal(vt.values[msk], ens_p.values[msk]),
                        full_chip=bal(vt.values[msk], others['label'].values[msk]),
                        ais_length=bal(vt.values[msk], others['ais_length'].values[msk])))
R = pd.DataFrame(rows).set_index('region'); R.loc['MEAN'] = R.mean()
pd.set_option('display.width', 200); pd.set_option('display.precision', 1)
print(R)
S = pd.DataFrame(sub)
print(S.to_string(index=False, float_format='%.1f'))
print(S.groupby('setting')[['n', 'cutout_ens', 'full_chip', 'ais_length']].mean().round(1))
R.to_csv(f'logs/ship_clip/cutout_seeds_summary{SUF}.csv'); S.to_csv(f'logs/ship_clip/cutout_seeds_by_setting{SUF}.csv', index=False)
