"""
Leave-one-region-out (LORO) ship-type training on the cached chips (scripts/build_chip_cache.py).

Train on all regions except --holdout, test on vessels of the held-out region never seen in the training regions.
Shortcut controls:
  --view crop96      : 960 m ship-centred crop (little context) vs 'full' 5.1 km chip
  --balance rl       : in train and val, subsample so every (region, 5 m length bin) has equal chips per class
                       -> neither region nor length predicts the class during training (binary TC only)
Test is reported on (a) the natural held-out distribution and (b) a length-matched subset (equal chips per class
of every exact AIS length (1 m), so length alone scores 50% balanced accuracy there).

Usage:
    venv/bin/python scripts/train_loro.py --holdout la --view crop96 --balance rl
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, 'models')
from croma import build_model

ap = argparse.ArgumentParser()
ap.add_argument('--holdout', required=True)
ap.add_argument('--view', default='crop96', choices=['crop96', 'full'])
ap.add_argument('--classes', default='TC', choices=['TC', 'TCF'])
ap.add_argument('--balance', default='rl', choices=['rl', 'none'])
ap.add_argument('--per-vessel', type=int, default=5)
ap.add_argument('--epochs', type=int, default=12)
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()

CACHE = Path('/Volumes/Machine Learning/chip_cache')
CLASSES = ['Tanker', 'Cargo'] if a.classes == 'TC' else ['Tanker', 'Cargo', 'Fishing']
TAG = f'loro_{a.classes}_{a.view}_{a.balance}_ho-{a.holdout}_s{a.seed}'
OUT = Path('logs/loro') / TAG; OUT.mkdir(parents=True, exist_ok=True)
MODEL_PATH = Path(f'models/saved/{TAG}.pt')
rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)

meta = pd.read_csv(CACHE / 'meta.csv', dtype={'mmsi': str})
X = np.load(CACHE / f'{a.view}.npy', mmap_mode='r')
meta['idx'] = np.arange(len(meta))
meta = meta[meta.label.isin(CLASSES)].copy()
meta['y'] = meta.label.map(CLASSES.index)
meta['lbin'] = (meta.length_m // 5).astype(int)   # 5 m bins for train balancing
meta['mbin'] = meta.length_m.round().astype(int)   # exact metre for test matching (AIS lengths cluster, e.g. 183 m)

train_pool = meta[meta.region != a.holdout]
test = meta[(meta.region == a.holdout) & ~meta.mmsi.isin(set(train_pool.mmsi))]

# vessel-level val split (15%), per-vessel chip cap in train/val
ves = np.array(sorted(train_pool.mmsi.unique())); rng.shuffle(ves)
val_v = set(ves[:int(0.15 * len(ves))])


def cap(df):
    return df.sample(frac=1, random_state=a.seed).groupby('mmsi').head(a.per_vessel)


def balance(df, keys):
    parts = []
    for _, g in df.groupby(keys):
        n = g.y.value_counts().reindex(range(len(CLASSES)), fill_value=0).min()
        if n == 0: continue
        parts += [g[g.y == c].sample(n, random_state=a.seed) for c in range(len(CLASSES))]
    return pd.concat(parts) if parts else df.iloc[:0]


tr, va = cap(train_pool[~train_pool.mmsi.isin(val_v)]), cap(train_pool[train_pool.mmsi.isin(val_v)])
if a.balance == 'rl':
    tr, va = balance(tr, ['region', 'lbin']), balance(va, ['region', 'lbin'])
test_matched = balance(test, ['mbin'])

for name, d in [('train', tr), ('val', va), ('test', test), ('test_matched', test_matched)]:
    print(f'{name:12s} {len(d):6d} chips {d.mmsi.nunique():5d} vessels  ' +
          ' '.join(f'{c}={int((d.y == i).sum())}' for i, c in enumerate(CLASSES)), flush=True)
print('train by region:', tr.groupby('region').size().to_dict(), flush=True)

dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def batches(df, shuffle=False, aug=False, bs=64):
    idx = df.idx.values.copy(); ys = df.y.values.copy()
    order = rng.permutation(len(idx)) if shuffle else np.arange(len(idx))
    for s in range(0, len(idx), bs):
        o = order[s:s + bs]
        srt = np.argsort(idx[o])                         # sorted reads from memmap
        x = torch.from_numpy(X[idx[o][srt]].astype(np.float32) / 255.0)
        y = torch.from_numpy(ys[o][srt])
        if aug:
            f1 = torch.rand(len(x)) > 0.5; x[f1] = x[f1].flip(-1)
            f2 = torch.rand(len(x)) > 0.5; x[f2] = x[f2].flip(-2)
        yield x, y


def predict(model, df):
    model.eval(); P = []
    with torch.no_grad():
        for x, _ in batches(df, bs=128):
            P.append(torch.softmax(model(x.to(dev)), 1).cpu())
    # undo the per-batch sort
    idx = df.idx.values; out = np.zeros((len(df), len(CLASSES)), np.float32); s = 0
    allp = torch.cat(P).numpy() if P else np.zeros((0, len(CLASSES)))
    for b in range(0, len(idx), 128):
        o = np.arange(b, min(b + 128, len(idx))); srt = np.argsort(idx[o])
        out[o[srt]] = allp[s:s + len(o)]; s += len(o)
    return out


def metrics(y, p):
    k = len(CLASSES); cm = np.zeros((k, k), int)
    for t, q in zip(y, p): cm[t, q] += 1
    pres = [i for i in range(k) if cm[i].sum()]
    rec = [cm[i, i] / cm[i].sum() for i in pres]
    f1 = [2 * cm[i, i] / (cm[i].sum() + cm[:, i].sum()) if cm[i, i] else 0 for i in pres]
    return dict(n=int(len(y)), oa=float((np.array(y) == np.array(p)).mean()) if len(y) else 0, bal_acc=float(np.mean(rec)),
                macro_f1=float(np.mean(f1)), majority_oa=float(cm.sum(1).max() / max(cm.sum(), 1)), confusion=cm.tolist())


model = build_model(num_classes=len(CLASSES)).to(dev)
opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
best = -1
for ep in range(1, a.epochs + 1):
    model.train(); t0 = time.time(); ls = []
    for x, y in batches(tr, shuffle=True, aug=True):
        loss = F.cross_entropy(model(x.to(dev)), y.to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); ls.append(loss.item())
    sch.step()
    m = metrics(va.y.values, predict(model, va).argmax(1))
    flag = ''
    if m['bal_acc'] > best:
        best = m['bal_acc']; torch.save(model.state_dict(), MODEL_PATH); flag = ' *'
    mem = ''
    if dev.type == 'mps':                       # free MPS cache each epoch; the 2026-11-10 NY run grew to 65 GB and thrashed swap
        torch.mps.empty_cache(); mem = f' mps {torch.mps.driver_allocated_memory()/2**30:.1f}GB'
    print(f'  epoch {ep:2d} loss {np.mean(ls):.4f} val balAcc {m["bal_acc"]*100:.1f} ({time.time()-t0:.0f}s){mem}{flag}', flush=True)

model.load_state_dict(torch.load(MODEL_PATH, map_location=dev))
res = {'args': vars(a), 'classes': CLASSES, 'n_train': len(tr), 'n_val': len(va), 'tests': {}}
pt = predict(model, test)
test = test.assign(pred=pt.argmax(1), **{f'p_{c}': pt[:, i] for i, c in enumerate(CLASSES)})
test.drop(columns=['idx']).to_csv(OUT / 'test_predictions.csv', index=False)
res['tests']['natural'] = metrics(test.y.values, test.pred.values)
tm = test.loc[test_matched.index]
res['tests']['length_matched'] = metrics(tm.y.values, tm.pred.values)
vv = test.groupby('mmsi').agg(y=('y', 'first'), p=(f'p_{CLASSES[0]}', 'mean'))
vote = np.where(vv.p >= 0.5, 0, 1) if len(CLASSES) == 2 else None
if vote is not None:
    res['tests']['vessel_vote'] = metrics(vv.y.values, vote)
for k, m in res['tests'].items():
    print(f'TEST {k:15s} n={m["n"]:6d} OA {m["oa"]*100:5.1f} (maj {m["majority_oa"]*100:5.1f}) balAcc {m["bal_acc"]*100:5.1f} '
          f'macroF1 {m["macro_f1"]*100:5.1f} cm {m["confusion"]}', flush=True)
json.dump(res, open(OUT / 'results.json', 'w'), indent=2)
