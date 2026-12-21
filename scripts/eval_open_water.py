"""
Open-water Cargo vs Tanker on Sentinel-1 (paper 2 core test after the harbour decision of 2026-12-03).
Open water = AIS position > 300 m from OSM land (data/harbour_labels/<set>.csv) AND ship 'found' by the bright-spot
rule (<= 2 bright spots in the 960 m window; data/clip_ships/spots.csv, data/denmark_s1_spots.csv).
US = loro_nych == 'train' rows only (NY + Chesapeake held out, never read here).
Images: crop96 caches (VV, VH dB, 224 px uint8): clip_crop96.npy (paper cache) and denmark_crop96.npy.
 (A) internal, US and Denmark separately: StratifiedGroupKFold(5) by MMSI; ResNet-18 (ImageNet init, input VV,VH,VV),
     flips only (radar geometry: no rot90), vs AIS length RF / 5-NN on the same folds.
 (B) transfer: CNN trained on all US open-water (3 seeds) -> Denmark open-water vessels NOT in the US set;
     length RF / 5-NN trained on US vessels.
Vessel prob = mean over its chips (flip TTA). Vessel bootstrap 95 % CIs; paired CNN - length AUC bootstrap.
Output: logs/open_water/{results,paired,preds}.csv, logs/open_water/run.log
Usage: nice -n 10 venv/bin/python scripts/eval_open_water.py
"""
import os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(__file__))
from eval_umbra_metric_lib import sc, paired, length_models

torch.set_num_threads(3)
C = '/Volumes/Machine Learning/chip_cache/'; OUT = 'logs/open_water/'; os.makedirs(OUT, exist_ok=True)
EPOCHS, BS, MAXC = 10, 64, 6   # max chips per vessel in training (keeps frequent ferries/tankers from dominating)
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def load_us():
    I = pd.read_csv('data/clip_ships/index.csv', low_memory=False, dtype={'mmsi': str}, usecols=['mmsi', 'label', 'length_m', 'loro_nych'])
    H = pd.read_csv('data/harbour_labels/us_s1.csv', usecols=['dist_land_m']); S = pd.read_csv('data/clip_ships/spots.csv')
    m = (I.loro_nych == 'train') & (H.dist_land_m > 300) & S.found & I.label.isin(['Cargo', 'Tanker'])
    r = np.where(m)[0]; X = np.load(C + 'clip_crop96.npy', mmap_mode='r')[r]
    M = I.iloc[r].reset_index(drop=True); return X, pd.DataFrame(dict(mmsi=M.mmsi, y=(M.label == 'Tanker').astype(int), L=M.length_m))


def load_dk():
    D = pd.read_csv('data/denmark_s1_index.csv', dtype={'mmsi': str}); H = pd.read_csv('data/harbour_labels/denmark_s1.csv'); S = pd.read_csv('data/denmark_s1_spots.csv')
    m = (H.dist_land_m > 300) & S.found & D.type_text.isin(['Cargo', 'Tanker'])
    r = np.where(m)[0]; X = np.load(C + 'denmark_crop96.npy', mmap_mode='r')[r]
    M = D.iloc[r].reset_index(drop=True); return X, pd.DataFrame(dict(mmsi=M.mmsi, y=(M.type_text == 'Tanker').astype(int), L=M.length_m))


def tens(x):
    b = torch.from_numpy(np.asarray(x)).float().div(255); b = torch.cat([b, b[:, :1]], 1)
    return ((b - 0.45) / 0.225)


def cap(M, seed):
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.permutation(g)[:MAXC] for g in M.groupby('mmsi').indices.values()]))


def train(X, M, seed):
    idx = cap(M, seed); y = M.y.values
    torch.manual_seed(seed); np.random.seed(seed)
    net = torchvision.models.resnet18(weights='IMAGENET1K_V1'); net.fc = nn.Linear(512, 2); net = net.to(dev)
    w = torch.tensor([1.0, float((y[idx] == 0).sum()) / max((y[idx] == 1).sum(), 1)], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=EPOCHS * int(np.ceil(len(idx) / BS))); lf = nn.CrossEntropyLoss(weight=w)
    for _ in range(EPOCHS):
        net.train(); perm = np.random.permutation(idx)
        for i in range(0, len(perm), BS):
            ib = np.sort(perm[i:i + BS]); b = tens(X[ib])
            if np.random.rand() < .5: b = b.flip(3)
            if np.random.rand() < .5: b = b.flip(2)
            loss = lf(net(b.to(dev)), torch.from_numpy(y[ib]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()


def predict(net, X, mmsi):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), BS):
            b = tens(X[i:i + BS]).to(dev); p = 0
            for f in [lambda t: t, lambda t: t.flip(3), lambda t: t.flip(2), lambda t: t.flip(2).flip(3)]: p = p + torch.softmax(net(f(b)), 1)[:, 1]
            out.append((p / 4).cpu().numpy())
    return pd.Series(np.concatenate(out), index=mmsi).groupby(level=0).mean()


R, P = [], []


def report(part, test, name, V, q):
    R.append(dict(part=part, test=test, method=name, vessels=len(V), tankers=int(V.y.sum()), **sc(V.y.values, q)))
    P.extend(dict(part=part, test=test, method=name, mmsi=i, y=int(a), p=float(b)) for i, a, b in zip(V.index, V.y.values, q))
    print(R[-1], flush=True); pd.DataFrame(R).to_csv(OUT + 'results.csv', index=False); pd.DataFrame(P).to_csv(OUT + 'preds.csv', index=False)


def internal(tag, X, M):
    V = M.groupby('mmsi').agg(y=('y', 'first'), L=('L', 'first')); v = V.index.values
    p, pl, pk = (pd.Series(0.0, index=V.index) for _ in range(3))
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(v, V.y.values, v)):
        tv = v[te]; tr = ~M.mmsi.isin(tv).values; trv = V.index[~V.index.isin(tv)]
        Mt = M[tr].reset_index(drop=True); net = train(X[np.where(tr)[0]], Mt, k)
        p[tv] = predict(net, X[np.where(~tr)[0]], M.mmsi.values[~tr]).reindex(tv).values
        rf, kn = length_models(V.loc[trv]); pl[tv] = rf.predict_proba(V.loc[tv, ['L']])[:, 1]; pk[tv] = kn.predict_proba(V.loc[tv, ['L']])[:, 1]
        print(tag, 'fold', k, flush=True)
    for name, q in [('CNN', p), ('AIS length RF', pl), ('AIS length 5-NN', pk)]: report('internal', tag, name, V, q.values)


if __name__ == '__main__':
    Xu, Mu = load_us(); Xd, Md = load_dk(); Xu = np.ascontiguousarray(Xu); Xd = np.ascontiguousarray(Xd)
    print('US', len(Mu), 'chips', Mu.mmsi.nunique(), 'vessels | DK', len(Md), 'chips', Md.mmsi.nunique(), 'vessels', flush=True)
    internal('denmark', Xd, Md)
    internal('us', Xu, Mu)
    # (B) transfer US -> Denmark (Danish vessels never seen in the US set)
    keep = ~Md.mmsi.isin(set(Mu.mmsi)).values; Xt, Mt = Xd[keep], Md[keep].reset_index(drop=True)
    Vu = Mu.groupby('mmsi').agg(y=('y', 'first'), L=('L', 'first')); Vt = Mt.groupby('mmsi').agg(y=('y', 'first'), L=('L', 'first'))
    rf, kn = length_models(Vu)
    for nm, mdl in [('AIS length RF', rf), ('AIS length 5-NN', kn)]: report('transfer', 'us->denmark', nm, Vt, mdl.predict_proba(Vt[['L']])[:, 1])
    nets = [train(Xu, Mu, 100 + s) for s in range(3)]
    report('transfer', 'us->denmark', 'CNN', Vt, (sum(predict(n, Xt, Mt.mmsi.values).reindex(Vt.index) for n in nets) / 3).values)
    # paired CNN - length
    Pd = pd.DataFrame(P); D = []
    for (part, test), g in Pd.groupby(['part', 'test']):
        W = g.pivot_table(index='mmsi', columns='method', values='p'); y = g.groupby('mmsi').y.first().reindex(W.index)
        for b in ['AIS length RF', 'AIS length 5-NN']: D.append(dict(part=part, test=test, vs=b, **paired(y.values, W['CNN'].values, W[b].values)))
    D = pd.DataFrame(D); D.to_csv(OUT + 'paired.csv', index=False)
    print(pd.DataFrame(R).round(1).to_string(index=False)); print(D.round(1).to_string(index=False))
