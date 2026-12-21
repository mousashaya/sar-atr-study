"""
Cross-sensor, vessel-disjoint test: Cargo vs Tanker models trained on ALL Umbra ladder chips (549 vessels) are applied to
Capella chips (92 vessels, none in the Umbra set) at the same resolution and in the same format.
Training = train_umbra_ladder.run settings (ResNet-18 ImageNet, 384 px, 12 epochs, AdamW 3e-4, class weights, flips/rot90).
Per view pair (umbra_Xm -> capella_Xm) and seed 0-2: vessel probability = mean over its chips (+ 8-fold flip/rot TTA).
Baselines trained on the Umbra vessels: AIS length random forest and 5-NN (length only).
Metrics: vessel balanced accuracy (0.5) and AUC, mean over seeds, 1,000-draw vessel bootstrap 95 % CI on the seed-mean probs;
also the stationary subset (all chips of the vessel with SOG < 1 kn).
Output: logs/umbra_ladder/umbra_to_capella.csv
Usage: venv/bin/python scripts/umbra_to_capella.py [pairs: 1m 2m 5m 10m 20m]
"""
import os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score as bas, roc_auc_score as auc
from sklearn.neighbors import KNeighborsClassifier

U = '/Volumes/Machine Learning/chip_cache/umbra_ladder/'; Cp = os.environ.get('CAPELLA_DIR', '/Volumes/Machine Learning/chip_cache/capella_ladder/'); TAG = os.environ.get('TAG', '')
RES = sys.argv[1:] or ['1m', '2m', '5m', '10m', '20m']
EPOCHS, BS, SIZE = 12, 16, 384
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
mu = pd.read_csv(U + 'meta_umbra.csv', dtype={'mmsi': str}); yu = (mu.label == 'Tanker').astype(int).values
mc = pd.read_csv(Cp + 'meta.csv', dtype={'mmsi': str}); yc = (mc.label == 'Tanker').astype(int).values
vc = mc.groupby('mmsi').agg(y=('label', lambda s: int(s.iloc[0] == 'Tanker')), L=('length_m', 'first'), still=('sog', lambda s: bool((s.fillna(0) < 1).all())))


def prep(x):
    b = torch.from_numpy(x).float().div(255).unsqueeze(1)
    return nn.functional.interpolate(b, size=SIZE, mode='bilinear', align_corners=False)


def train(X, y, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = torchvision.models.resnet18(weights='IMAGENET1K_V1'); net.fc = nn.Linear(512, 2); net = net.to(dev)
    w = torch.tensor([1.0, float((y == 0).sum()) / max((y == 1).sum(), 1)], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=EPOCHS * int(np.ceil(len(y) / BS))); lf = nn.CrossEntropyLoss(weight=w)
    for _ in range(EPOCHS):
        net.train()
        for i in range(0, len(y), BS):
            idx = np.random.permutation(len(y))[:0] if False else None
        perm = np.random.permutation(len(y))
        for i in range(0, len(y), BS):
            ib = perm[i:i + BS]; b = prep(X[ib])
            if np.random.rand() < .5: b = b.flip(3)
            if np.random.rand() < .5: b = b.flip(2)
            b = torch.rot90(b, np.random.randint(4), (2, 3))
            loss = lf(net(((b - 0.45) / 0.225).expand(-1, 3, -1, -1).to(dev)), torch.from_numpy(y[ib]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()


def predict(net, X):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), BS):
            b = ((prep(X[i:i + BS]) - 0.45) / 0.225).expand(-1, 3, -1, -1).to(dev); p = 0
            for r in range(4):
                for fl in (False, True):
                    t = torch.rot90(b.flip(3) if fl else b, r, (2, 3)); p = p + torch.softmax(net(t), 1)[:, 1]
            out.append((p / 8).cpu().numpy())
    return pd.Series(np.concatenate(out), index=mc.mmsi.values).groupby(level=0).mean().reindex(vc.index)


def score(name, p, rows, extra=None):
    rng = np.random.default_rng(0); y = vc.y.values; pv = p.values
    bs = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: bs.append(100 * bas(y[i], pv[i] > .5))
    st = vc.still.values
    rows.append(dict(method=name, n=len(y), bal=100 * bas(y, pv > .5), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                     auc=100 * auc(y, pv), rec_cargo=100 * np.mean(pv[y == 0] <= .5), rec_tanker=100 * np.mean(pv[y == 1] > .5),
                     n_still=int(st.sum()), bal_still=100 * bas(y[st], pv[st] > .5), **(extra or {})))
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)


rows = []
vu = mu.groupby('mmsi').agg(y=('label', lambda s: int(s.iloc[0] == 'Tanker')), L=('length_m', 'first'))
rf = RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', random_state=0).fit(vu[['L']], vu.y)
score('AIS length RF (trained on Umbra vessels)', pd.Series(rf.predict_proba(vc[['L']])[:, 1], index=vc.index), rows)
kn = KNeighborsClassifier(5).fit(vu[['L']], vu.y)
score('AIS length 5-NN (trained on Umbra vessels)', pd.Series(kn.predict_proba(vc[['L']])[:, 1], index=vc.index), rows)
for r in RES:
    Xu = np.load(U + f'umbra_{r}.npy'); Xc = np.load(Cp + f'capella_{r}.npy')
    ps = []
    for s in range(3):
        ps.append(predict(train(Xu, yu, 100 + s), Xc))
        score(f'umbra_{r} -> capella_{r} seed{s}', ps[-1], rows, dict(res=r, seed=s))
    score(f'umbra_{r} -> capella_{r} MEAN', sum(ps) / 3, rows, dict(res=r, seed='mean'))
    pd.DataFrame(rows).to_csv('logs/umbra_ladder/umbra_to_capella' + TAG + ('' if len(sys.argv) == 1 else '_' + '_'.join(RES)) + '.csv', index=False)
print(pd.DataFrame(rows).round(1).to_string(index=False))
print('capella vessels', len(vc), vc.y.value_counts().to_dict(), 'stationary', int(vc.still.sum()))
