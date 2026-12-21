"""
Paired Umbra / Sentinel-1 resolution ladder: Cargo vs Tanker on the SAME vessels.

For each view (umbra_1m ... umbra_20m, s1 = real Sentinel-1 with the same number of chips per vessel as Umbra),
an ImageNet ResNet-18 is fine-tuned with vessel-grouped stratified 5-fold CV, repeated 3 times (reps 0-2).
The folds are identical across views (same vessels in the same fold), so views are compared on the same splits.
Each vessel gets one out-of-fold prediction per rep (mean of its chips' probabilities).
Baseline on the same folds: AIS length only (shallow decision tree, class-balanced).
Metrics per rep: vessel balanced accuracy (threshold 0.5 with class-balanced training) and ROC AUC.
Output: logs/umbra_ladder/{view}_rep{r}.npz (oof probs), logs/umbra_ladder/summary.csv
Usage: venv/bin/python scripts/train_umbra_ladder.py [view ...]
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

C = '/Volumes/Machine Learning/chip_cache/umbra_ladder/'
OUT = 'logs/umbra_ladder/'
os.makedirs(OUT, exist_ok=True)
VIEWS = sys.argv[1:] or ['umbra_1m', 'umbra_2m', 'umbra_5m', 'umbra_10m', 'umbra_20m', 's1']
REPS, EPOCHS, BS, SIZE = 3, 12, 16, 384
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

mu = pd.read_csv(C + 'meta_umbra.csv', dtype={'mmsi': str})
ms = pd.read_csv(C + 'meta_s1.csv', dtype={'mmsi': str})
ves = mu.groupby('mmsi').agg(label=('label', 'first'), length=('length_m', 'first'), n=('path', 'size'))
ves['y'] = (ves.label == 'Tanker').astype(int)
# S1 rows matched in count: for each vessel, the same number of S1 chips as it has Umbra chips (fixed seed)
rng = np.random.default_rng(0)
s1_rows = np.concatenate([rng.choice(np.where(ms.mmsi.values == m)[0], min(n, (ms.mmsi == m).sum()), replace=False)
                          for m, n in ves.n.items()])


def folds(rep):
    sgk = StratifiedGroupKFold(5, shuffle=True, random_state=rep)
    v = ves.index.values
    return [set(v[te]) for _, te in sgk.split(v, ves.y.values, v)]


def model():
    m = torchvision.models.resnet18(weights='IMAGENET1K_V1')
    m.fc = nn.Linear(512, 2)
    return m.to(dev)


def batches(X, idx, train):
    if train:
        idx = np.random.permutation(idx)
    for i in range(0, len(idx), BS):
        b = torch.from_numpy(np.stack([X[j] for j in idx[i:i + BS]])).float().div(255).unsqueeze(1)
        b = nn.functional.interpolate(b, size=SIZE, mode='bilinear', align_corners=False)
        if train:
            if np.random.rand() < .5: b = b.flip(3)
            if np.random.rand() < .5: b = b.flip(2)
            b = torch.rot90(b, np.random.randint(4), (2, 3))
        b = ((b - 0.45) / 0.225).expand(-1, 3, -1, -1)
        yield idx[i:i + BS], b.to(dev)


def run(X, mm, y, tr, te, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = model()
    w = torch.tensor([1.0, float((y[tr] == 0).sum()) / max((y[tr] == 1).sum(), 1)], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    steps = EPOCHS * int(np.ceil(len(tr) / BS)); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps)
    lossf = nn.CrossEntropyLoss(weight=w)
    for ep in range(EPOCHS):
        net.train()
        for ib, b in batches(X, tr, True):
            loss = lossf(net(b), torch.from_numpy(y[ib]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval(); p = np.zeros(len(te))
    with torch.no_grad():
        for k, (ib, b) in enumerate(batches(X, te, False)):
            p[k * BS:k * BS + len(ib)] = torch.softmax(net(b), 1)[:, 1].cpu().numpy()
    return pd.Series(p, index=mm[te]).groupby(level=0).mean()


rows = []
for rep in range(REPS):
    F = folds(rep)
    # length baseline on the same folds
    pl = pd.Series(0.0, index=ves.index)
    for f in F:
        trm = ves.index[~ves.index.isin(f)]
        dt = DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=0)
        dt.fit(ves.loc[trm, ['length']].values, ves.loc[trm, 'y'].values)
        pl[list(f)] = dt.predict_proba(ves.loc[list(f), ['length']].values)[:, 1]
    rows.append(dict(view='AIS length (tree)', rep=rep, bal=100 * balanced_accuracy_score(ves.y, pl > .5),
                     auc=100 * roc_auc_score(ves.y, pl)))
    for view in VIEWS:
        fn = f'{OUT}{view}_rep{rep}.npz'
        if os.path.exists(fn):
            p = pd.Series(np.load(fn, allow_pickle=True)['p'], index=np.load(fn, allow_pickle=True)['m'])
        else:
            t0 = time.time()
            if view == 's1':
                X = np.load(C + 's1.npy', mmap_mode='r')[np.sort(s1_rows)]; mm = ms.mmsi.values[np.sort(s1_rows)]
            else:
                X = np.load(C + view + '.npy'); mm = mu.mmsi.values
            y = ves.y.reindex(mm).values
            p = pd.concat([run(X, mm, y, np.where(~np.isin(mm, list(f)))[0], np.where(np.isin(mm, list(f)))[0],
                               seed=rep * 10 + k) for k, f in enumerate(F)])
            np.savez(fn, p=p.values, m=p.index.values)
            print(f'{view} rep{rep} {time.time() - t0:.0f}s', flush=True)
        yy = ves.y.reindex(p.index).values
        rows.append(dict(view=view, rep=rep, bal=100 * balanced_accuracy_score(yy, p.values > .5),
                         auc=100 * roc_auc_score(yy, p.values)))
        print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT + ('summary.csv' if len(sys.argv) == 1 else 'summary_' + '_'.join(VIEWS) + '.csv'), index=False)
print(R.groupby('view', sort=False)[['bal', 'auc']].agg(['mean', 'std']).round(1))
print('vessels', len(ves), ves.label.value_counts().to_dict())
open(OUT + ('DONE' if len(sys.argv) == 1 else 'DONE_' + '_'.join(VIEWS)), 'w').write(time.ctime())
