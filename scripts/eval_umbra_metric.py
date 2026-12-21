"""
Re-run of the Umbra Cargo-vs-Tanker tests on the METRIC Umbra views (build_umbra_ladder_metric.py; 512 m field of view
at 1 m like Capella - the old Umbra ladder covered only ~190 x 270 m because the GEC pixel is ~0.2 m, not 0.5 m).
 (A) Umbra-internal: StratifiedGroupKFold(5) by MMSI, ResNet-18 (Umbra-ladder settings), views 2m / 20m, + AIS length RF/5-NN.
 (B) Cross: train on all US Umbra metric views (3 seeds) -> test on
       Melbourne Umbra metric (same sensor, new port/country; AMSA anonymous ids, 15-min AIS),
       Capella raw ladder, Capella matched ladder (different sensor);  + length RF/5-NN trained on US vessels.
Vessel-level balanced accuracy (0.5) and AUC; vessel prob = mean over chips with 8-fold flip/rot TTA.
Output: logs/umbra_ladder/umbra_metric_internal.csv, logs/umbra_ladder/umbra_metric_cross.csv (with bootstrap 95 % CIs),
        umbra_metric_preds.csv (per-vessel probs), umbra_metric_paired.csv (paired CNN - length AUC bootstrap)
Usage: venv/bin/python scripts/eval_umbra_metric.py
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score as bas, roc_auc_score as auc
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

C = '/Volumes/Machine Learning/chip_cache/'; UM = C + 'umbra_metric/'
EPOCHS, BS, SIZE = 12, 16, 384
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def prep(x): return nn.functional.interpolate(torch.from_numpy(np.asarray(x)).float().div(255).unsqueeze(1), size=SIZE, mode='bilinear', align_corners=False)


def train(X, y, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = torchvision.models.resnet18(weights='IMAGENET1K_V1'); net.fc = nn.Linear(512, 2); net = net.to(dev)
    w = torch.tensor([1.0, float((y == 0).sum()) / max((y == 1).sum(), 1)], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=EPOCHS * int(np.ceil(len(y) / BS))); lf = nn.CrossEntropyLoss(weight=w)
    for _ in range(EPOCHS):
        net.train(); perm = np.random.permutation(len(y))
        for i in range(0, len(y), BS):
            ib = np.sort(perm[i:i + BS]); b = prep(X[ib])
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


def vessels(m): return m.groupby('mmsi').agg(y=('label', lambda s: int(s.iloc[0] == 'Tanker')), L=('length_m', 'first'))


def sc(y, p, B=1000):
    """Point estimates + 1,000-draw vessel bootstrap 95 % CIs (draws with one class only are skipped)."""
    y, p = np.asarray(y), np.asarray(p); rng = np.random.default_rng(0); bb, ba = [], []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: bb.append(100 * bas(y[i], p[i] > .5)); ba.append(100 * auc(y[i], p[i]))
    return dict(bal=100 * bas(y, p > .5), bal_lo=np.percentile(bb, 2.5), bal_hi=np.percentile(bb, 97.5),
                auc=100 * auc(y, p), auc_lo=np.percentile(ba, 2.5), auc_hi=np.percentile(ba, 97.5))


def paired(y, p, q, B=1000):
    """Paired vessel bootstrap of AUC(p) - AUC(q): mean difference and 95 % CI, share of draws with p better."""
    y, p, q = map(np.asarray, (y, p, q)); rng = np.random.default_rng(1); d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: d.append(100 * (auc(y[i], p[i]) - auc(y[i], q[i])))
    return dict(d_auc=100 * (auc(y, p) - auc(y, q)), d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5), p_better=float(np.mean(np.array(d) > 0)))


PRED = []  # per-vessel predictions: (part, test, view, method, mmsi, y, p)


def keep(part, test, view, method, y, p): PRED.extend(dict(part=part, test=test, view=view, method=method, mmsi=i, y=int(a), p=float(b)) for i, a, b in zip(y.index, y.values, np.asarray(p)))


mu = pd.read_csv(UM + 'us_meta.csv', dtype={'mmsi': str}); yu = (mu.label == 'Tanker').astype(int).values; vu = vessels(mu)
# (A) internal
rows = []
for view in ['2m', '20m']:
    X = np.load(UM + f'us_{view}.npy', mmap_mode='r'); v = vu.index.values
    p = pd.Series(0.0, index=vu.index); pl = p.copy(); pk = p.copy()
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(v, vu.y.values, v)):
        tv = list(v[te]); tr = ~mu.mmsi.isin(tv).values
        p[tv] = predict(train(X[np.where(tr)[0]], yu[tr], k), X[np.where(~tr)[0]], mu.mmsi.values[~tr]).reindex(tv).values
        trv = vu.index[~vu.index.isin(tv)]
        pl[tv] = RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', random_state=0).fit(vu.loc[trv, ['L']], vu.loc[trv, 'y']).predict_proba(vu.loc[tv, ['L']])[:, 1]
        pk[tv] = KNeighborsClassifier(5).fit(vu.loc[trv, ['L']], vu.loc[trv, 'y']).predict_proba(vu.loc[tv, ['L']])[:, 1]
        print(view, 'fold', k, flush=True)
    for name, q in [(f'umbra_metric_{view} CNN', p)] + ([('AIS length RF', pl), ('AIS length 5-NN', pk)] if view == '2m' else []):
        rows.append(dict(method=name, **sc(vu.y.values, q.values))); keep('internal', 'us', view, name, vu.y, q.values); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv('logs/umbra_ladder/umbra_metric_internal.csv', index=False)

# (B) cross
tests = {'melbourne': (UM + 'melbourne_{v}.npy', UM + 'melbourne_meta.csv'), 'capella_raw': (C + 'capella_ladder/capella_{v}.npy', C + 'capella_ladder/meta.csv'),
         'capella_matched': (C + 'capella_ladder_matched/capella_{v}.npy', C + 'capella_ladder_matched/meta.csv')}
TM = {k: pd.read_csv(m, dtype={'mmsi': str}) for k, (_, m) in tests.items()}
rows = []
rf = RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', random_state=0).fit(vu[['L']], vu.y); kn = KNeighborsClassifier(5).fit(vu[['L']], vu.y)
for k, m in TM.items():
    vt = vessels(m)
    for nm, mdl in [('AIS length RF', rf), ('AIS length 5-NN', kn)]:
        q = mdl.predict_proba(vt[['L']])[:, 1]; keep('cross', k, '-', nm, vt.y, q)
        rows.append(dict(test=k, view='-', method=nm, n=len(vt), tankers=int(vt.y.sum()), **sc(vt.y.values, q))); print(rows[-1], flush=True)
for view in ['2m', '10m', '20m']:
    Xu = np.load(UM + f'us_{view}.npy'); nets = [train(Xu, yu, 100 + s) for s in range(3)]; del Xu
    for k, (xp, _) in tests.items():
        m = TM[k]; vt = vessels(m); Xt = np.load(xp.format(v=view))
        p = sum(predict(n, Xt, m.mmsi.values).reindex(vt.index) for n in nets) / 3
        keep('cross', k, view, 'CNN', vt.y, p.values)
        rows.append(dict(test=k, view=view, method='CNN trained on US Umbra (3 seeds)', n=len(vt), tankers=int(vt.y.sum()), **sc(vt.y.values, p.values))); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv('logs/umbra_ladder/umbra_metric_cross.csv', index=False)
print(pd.DataFrame(rows).round(1).to_string(index=False))
P = pd.DataFrame(PRED); P.to_csv('logs/umbra_ladder/umbra_metric_preds.csv', index=False)
# paired CNN - length AUC differences (same vessels)
D = []
for (part, test), g in P.groupby(['part', 'test']):
    W = g.pivot_table(index='mmsi', columns=['view', 'method'], values='p'); y = g.groupby('mmsi').y.first().reindex(W.index)
    base = {m: W[c] for c in W.columns for m in ['AIS length RF', 'AIS length 5-NN'] if c[1] == m}
    for c in W.columns:
        if c[1].startswith('AIS'): continue
        for bn, bq in base.items(): D.append(dict(part=part, test=test, view=c[0], cnn=c[1], vs=bn, **paired(y.values, W[c].values, bq.values)))
D = pd.DataFrame(D); D.to_csv('logs/umbra_ladder/umbra_metric_paired.csv', index=False); print(D.round(1).to_string(index=False))
