"""
(1) Capella-internal Cargo vs Tanker: ResNet-18 with the Umbra-ladder settings, StratifiedGroupKFold(5) by MMSI, reps 0-2,
    on the matched-intensity Capella views (2 m, 20 m) and the AIS-length RF/5-NN on the same folds.
(2) Umbra -> Capella per port: Umbra-trained 2 m and 10 m models (3 seeds, matched views) scored separately on Capella vessels
    in ports Umbra also imaged (Savannah, NY/NJ) vs ports it did not (Houston, Charleston, other).
Output: logs/umbra_ladder/capella_internal_cv.csv, logs/umbra_ladder/umbra_to_capella_by_port.csv
Usage: venv/bin/python scripts/capella_internal_cv.py
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score as bas, roc_auc_score as auc
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

U = '/Volumes/Machine Learning/chip_cache/umbra_ladder/'; Cp = '/Volumes/Machine Learning/chip_cache/capella_ladder_matched/'
EPOCHS, BS, SIZE = 12, 16, 384
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
mc = pd.read_csv(Cp + 'meta.csv', dtype={'mmsi': str}); yc = (mc.label == 'Tanker').astype(int).values
vc = mc.groupby('mmsi').agg(y=('label', lambda s: int(s.iloc[0] == 'Tanker')), L=('length_m', 'first'), area=('area', 'first'))
mu = pd.read_csv(U + 'meta_umbra.csv', dtype={'mmsi': str}); yu = (mu.label == 'Tanker').astype(int).values


def prep(x):
    return nn.functional.interpolate(torch.from_numpy(x).float().div(255).unsqueeze(1), size=SIZE, mode='bilinear', align_corners=False)


def train(X, y, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = torchvision.models.resnet18(weights='IMAGENET1K_V1'); net.fc = nn.Linear(512, 2); net = net.to(dev)
    w = torch.tensor([1.0, float((y == 0).sum()) / max((y == 1).sum(), 1)], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=EPOCHS * int(np.ceil(len(y) / BS))); lf = nn.CrossEntropyLoss(weight=w)
    for _ in range(EPOCHS):
        net.train(); perm = np.random.permutation(len(y))
        for i in range(0, len(y), BS):
            ib = perm[i:i + BS]; b = prep(X[ib])
            if np.random.rand() < .5: b = b.flip(3)
            if np.random.rand() < .5: b = b.flip(2)
            b = torch.rot90(b, np.random.randint(4), (2, 3))
            loss = lf(net(((b - 0.45) / 0.225).expand(-1, 3, -1, -1).to(dev)), torch.from_numpy(y[ib]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()


def predict(net, X, mm):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), BS):
            b = ((prep(X[i:i + BS]) - 0.45) / 0.225).expand(-1, 3, -1, -1).to(dev); p = 0
            for r in range(4):
                for fl in (False, True): p = p + torch.softmax(net(torch.rot90(b.flip(3) if fl else b, r, (2, 3))), 1)[:, 1]
            out.append((p / 8).cpu().numpy())
    return pd.Series(np.concatenate(out), index=mm).groupby(level=0).mean()


rows = []
for view in ['2m', '20m']:
    X = np.load(Cp + f'capella_{view}.npy')
    for rep in range(3):
        sg = StratifiedGroupKFold(5, shuffle=True, random_state=rep); v = vc.index.values
        p = pd.Series(0.0, index=vc.index); pl = p.copy(); pk = p.copy()
        for k, (_, te) in enumerate(sg.split(v, vc.y.values, v)):
            tv = set(v[te]); tr = ~mc.mmsi.isin(tv).values
            p[list(tv)] = predict(train(X[tr], yc[tr], rep * 10 + k), X[~tr], mc.mmsi.values[~tr]).reindex(list(tv)).values
            trv = vc.index[~vc.index.isin(tv)]
            rf = RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', random_state=0).fit(vc.loc[trv, ['L']], vc.loc[trv, 'y'])
            pl[list(tv)] = rf.predict_proba(vc.loc[list(tv), ['L']])[:, 1]
            pk[list(tv)] = KNeighborsClassifier(5).fit(vc.loc[trv, ['L']], vc.loc[trv, 'y']).predict_proba(vc.loc[list(tv), ['L']])[:, 1]
        for name, q in [(f'capella_{view} CNN', p), ('AIS length RF', pl), ('AIS length 5-NN', pk)]:
            if name.startswith('AIS') and view != '2m': continue
            rows.append(dict(method=name, rep=rep, bal=100 * bas(vc.y, q > .5), auc=100 * auc(vc.y, q))); print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv('logs/umbra_ladder/capella_internal_cv.csv', index=False)
print(R.groupby('method', sort=False)[['bal', 'auc']].agg(['mean', 'std']).round(1))

# (2) Umbra -> Capella by port
vc['port'] = np.where(vc.area.isin(['savannah', 'nynj']), 'shared (Savannah, NY)', 'not in Umbra')
rows = []
for view in ['2m', '10m']:
    Xu = np.load(U + f'umbra_{view}.npy'); Xc = np.load(Cp + f'capella_{view}.npy')
    p = sum(predict(train(Xu, yu, 100 + s), Xc, mc.mmsi.values).reindex(vc.index) for s in range(3)) / 3
    for port, g in vc.groupby('port'):
        rows.append(dict(view=view, port=port, n=len(g), tankers=int(g.y.sum()), bal=100 * bas(g.y, p[g.index] > .5),
                         auc=100 * auc(g.y, p[g.index]) if g.y.nunique() == 2 else np.nan)); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('logs/umbra_ladder/umbra_to_capella_by_port.csv', index=False)
print(pd.DataFrame(rows).round(1).to_string(index=False))
