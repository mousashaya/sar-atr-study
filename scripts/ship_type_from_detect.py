"""
Ship type from IMAGE-MEASURED size (cigar detector) vs AIS length, on the same leave-one-region-out splits and
scoring as scripts/ship_clip_metadata_baseline.py (random forest, 8 chips/vessel cap in training, vessel majority
vote, balanced accuracy over 5 classes, chance 20%).

Feature sets
  ais_length          : AIS length (the existing "length baseline")
  img_all             : image length, width, elongation, peak brightness + gate status (every chip; rejected/none
                        chips keep whatever was measured, status tells the forest how much to trust it)
  img_accepted        : only chips whose blob passed the gates; vessels with no accepted chip are NOT scored
                        (coverage reported) - "measure only what we can see"
  ais_length_same     : AIS length on exactly the img_accepted vessels (fair partner for img_accepted)
Usage: venv/bin/python scripts/ship_type_from_detect.py [--seed 0]
"""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

CLASSES = ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']
REGIONS = ['gulfeast', 'newengland', 'gulf', 'la', 'puget']
ST = {'ship': 3, 'not_cigar': 2, 'too_wide': 1, 'too_long': 1, 'none': 0, 'error': 0}
ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=0); a = ap.parse_args()

df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False)
f = pd.read_csv('data/clip_ships/detect_feats.csv')
df = pd.concat([df, f], axis=1)
ok = df.in_classes.values & pd.read_csv('data/clip_ships/locate.csv').ok.values & df.status.notna().values
df['y'] = [CLASSES.index(l) if l in CLASSES else -1 for l in df.label]
df['st'] = df.status.map(ST).fillna(0)
df['acc'] = df.status == 'ship'
bal = lambda t, p: float(np.mean([(p[t == k] == k).mean() for k in np.unique(t)]))


def run(tr, te, cols, name, region):
    trd = tr.groupby('mmsi', group_keys=False).apply(lambda g: g.sample(min(len(g), 8), random_state=a.seed))
    rf = RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced', n_jobs=4, random_state=a.seed)
    rf.fit(trd[cols].fillna(-1), trd.y)
    p = rf.predict(te[cols].fillna(-1))
    v = pd.DataFrame({'m': te.mmsi.values, 't': te.y.values, 'p': p}).groupby('m').agg(
        t=('t', 'first'), p=('p', lambda s: s.mode().iloc[0]))
    return dict(vessel_bal=100 * bal(v.t.values, v.p.values), n_vessels=len(v))


IMG = ['L_img', 'W_img', 'elong', 'peak_db', 'st']
out = {}
for r in REGIONS:
    tr = df[ok & (df[f'loro_{r}'] == 'train')]; te = df[ok & (df[f'loro_{r}'] == 'test')]
    n_all = te.mmsi.nunique()
    tra, tea = tr[tr.acc], te[te.acc]
    res = {'ais_length': run(tr, te, ['length_m'], 'ais', r),
           'img_all': run(tr, te, IMG, 'img', r),
           'img_accepted': run(tra, tea, IMG[:4], 'imga', r),
           'ais_length_same': run(tra, tea, ['length_m'], 'aiss', r)}
    res['coverage_%'] = 100 * tea.mmsi.nunique() / n_all
    out[r] = res
    print(f"{r:11s} AIS len {res['ais_length']['vessel_bal']:5.1f} | image all {res['img_all']['vessel_bal']:5.1f} | "
          f"image accepted {res['img_accepted']['vessel_bal']:5.1f} vs AIS len same vessels "
          f"{res['ais_length_same']['vessel_bal']:5.1f} (coverage {res['coverage_%']:.0f}% of {n_all} vessels)", flush=True)
m = lambda k: np.mean([out[r][k]['vessel_bal'] for r in REGIONS])
print(f"{'MEAN':11s} AIS len {m('ais_length'):5.1f} | image all {m('img_all'):5.1f} | image accepted "
      f"{m('img_accepted'):5.1f} vs AIS len same {m('ais_length_same'):5.1f} | coverage "
      f"{np.mean([out[r]['coverage_%'] for r in REGIONS]):.0f}%")
json.dump(out, open(f'logs/ship_clip/type_from_detect_s{a.seed}.json', 'w'), indent=2)
