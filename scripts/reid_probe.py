"""
Sentinel-1 ship re-identification probe (development regions only; never reads nych).

Question: given a short list of K=10 candidate vessels of the SAME class and similar AIS length (+-10 %) in the same
region, can the image pick out which one this is, from a pass on a DIFFERENT date?
  query      : a chip of vessel v on date d (gate-passing 'ship' cutout)
  gallery    : one chip of v from another date + one chip each of 9 other same-class, similar-length vessels
  metric     : Recall@1 (chance 10 %), mean over the 5 development regions (each held out in turn)
Feature rows:
  image L/W         : detector length and width of the blob (no learning)
  location          : AIS lat/lon of the chip (the berth / lane shortcut, for reference only)
  CLIP frozen crop  : frozen OpenAI CLIP ViT-B/16 on the 960 m crop (includes surroundings, so location leaks in)
  identity cutout   : small CNN on the ship-only cutout trained to tell vessels apart (normalised-softmax over vessel
                      IDs) on the OTHER 4 regions, so test vessels are unseen
  identity + L/W    : sum of the two standardised distances
Usage: venv/bin/python scripts/reid_probe.py
"""
import os, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as Fn

REG = ['gulfeast', 'newengland', 'gulf', 'la', 'puget']
K, Q_PER_V, EPOCHS = 10, 3, 15
OUT = 'logs/reid/'; os.makedirs(OUT, exist_ok=True)
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
rng = np.random.default_rng(0); torch.manual_seed(0)

df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False,
                 usecols=['mmsi', 'acq_time', 'region', 'label', 'length_m'])
df[['lat', 'lon']] = pd.read_csv('data/clip_ships/latlon.csv').values
meta = pd.read_csv('data/clip_ships/cutout_meta.csv')
df['date'] = df.acq_time.str[:10]; df['Limg'] = meta.L_img; df['Wimg'] = meta.W_img
ok = (meta.status == 'ship').values & df.region.isin(REG).values & df.label.isin(
    ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']).values & (df.length_m > 0).values
D = df[ok].copy()
nd = D.groupby('mmsi').date.nunique(); D = D[D.mmsi.isin(nd[nd >= 2].index)]
print('chips', len(D), 'vessels with >=2 dates', D.mmsi.nunique(), D.groupby('region').mmsi.nunique().to_dict(), flush=True)
X = np.load('/Volumes/Machine Learning/chip_cache/cutout48x16.npy', mmap_mode='r')


class Emb(nn.Module):
    def __init__(s, n_id):
        super().__init__()
        c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        s.f = nn.Sequential(*c(3, 32), *c(32, 32), nn.MaxPool2d(2), *c(32, 64), *c(64, 64), nn.MaxPool2d(2),
                            *c(64, 128), *c(128, 128), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 12, 128))
        s.W = nn.Parameter(torch.randn(n_id, 128) * 0.01)

    def emb(s, x):
        return Fn.normalize(s.f(x), dim=1)

    def forward(s, x):
        return 16 * s.emb(x) @ Fn.normalize(s.W, dim=1).T


def load(idx):
    return torch.from_numpy(np.stack([X[i] for i in idx]).astype(np.float32))


def aug(x):
    f = torch.rand(len(x)) < .5; x[f] = x[f].flip(3)
    f = torch.rand(len(x)) < .5; x[f] = x[f].flip(2)
    return torch.roll(x, int(rng.integers(-2, 3)), 3)


def train_identity(tr):
    ids = {m: k for k, m in enumerate(sorted(tr.mmsi.unique()))}
    idx = tr.index.values; y = tr.mmsi.map(ids).values
    Xtr = load(idx); net = Emb(len(ids)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for ep in range(EPOCHS):
        net.train(); p = rng.permutation(len(idx))
        for b in range(0, len(p), 256):
            j = p[b:b + 256]
            loss = Fn.cross_entropy(net(aug(Xtr[j].clone()).to(dev)), torch.from_numpy(y[j]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
    return net


@torch.no_grad()
def embed(net, idx):
    net.eval(); out = []
    for b in range(0, len(idx), 1024):
        x = load(idx[b:b + 1024]).to(dev)
        e = sum(net.emb(t) for t in (x, x.flip(3), x.flip(2), x.flip(2).flip(3)))
        out.append(Fn.normalize(e, dim=1).cpu().numpy())
    return np.concatenate(out)


_clip = None
@torch.no_grad()
def clip_feats(idx):
    global _clip
    import open_clip
    if _clip is None:
        m, _, _ = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai'); _clip = m.to(dev).eval()
    C = np.load('/Volumes/Machine Learning/chip_cache/clip_crop96.npy', mmap_mode='r')
    mean = torch.tensor([0.481, 0.458, 0.408], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.269, 0.261, 0.276], device=dev).view(1, 3, 1, 1)
    out = []
    for b in range(0, len(idx), 128):
        x = torch.from_numpy(np.stack([C[i] for i in idx[b:b + 128]]).astype(np.float32) / 255).to(dev)
        x = torch.cat([x, x[:, :1]], 1)
        out.append(Fn.normalize(_clip.encode_image((x - mean) / std), dim=1).cpu().numpy())
    return np.concatenate(out)


def galleries(te):
    G = []
    byv = {m: g for m, g in te.groupby('mmsi')}
    vstat = te.groupby('mmsi').agg(label=('label', 'first'), L=('length_m', 'median'))
    for m, g in byv.items():
        lab, L = vstat.loc[m, 'label'], vstat.loc[m, 'L']
        cand = vstat[(vstat.label == lab) & (np.abs(vstat.L - L) <= 0.1 * L) & (vstat.index != m)].index.values
        if len(cand) < K - 1: continue
        for q in rng.choice(g.index.values, min(Q_PER_V, len(g)), replace=False):
            pos = g[g.date != g.date[q]].index.values
            if len(pos) == 0: continue
            neg = [rng.choice(byv[c].index.values) for c in rng.choice(cand, K - 1, replace=False)]
            G.append((q, rng.choice(pos), neg))
    return G


def recall1(G, dist):
    return 100 * np.mean([np.argmin([dist(q, c) for c in [p] + n]) == 0 for q, p, n in G])


rows = []
for r in REG:
    t0 = time.time()
    tr, te = D[D.region != r], D[D.region == r]
    G = galleries(te); used = sorted({i for q, p, n in G for i in [q, p] + n})
    net = train_identity(tr)
    E = dict(zip(used, embed(net, np.array(used))))
    CL = dict(zip(used, clip_feats(np.array(used))))
    lw = te.loc[used, ['Limg', 'Wimg']]; lw = (lw - lw.mean()) / lw.std(); LW = dict(zip(used, lw.values))
    ll = te.loc[used, ['lat', 'lon']].values; LL = dict(zip(used, ll))
    ide = lambda a, b: 1 - E[a] @ E[b]
    lwd = lambda a, b: np.linalg.norm(LW[a] - LW[b])
    sd_i = np.std([ide(q, c) for q, p, n in G[:300] for c in [p] + n]); sd_l = np.std([lwd(q, c) for q, p, n in G[:300] for c in [p] + n])
    res = {'chance': 100 / K,
           'image L/W': recall1(G, lwd),
           'location (AIS lat/lon)': recall1(G, lambda a, b: np.linalg.norm(LL[a] - LL[b])),
           'CLIP frozen 960 m crop': recall1(G, lambda a, b: 1 - CL[a] @ CL[b]),
           'identity cutout CNN': recall1(G, ide),
           'identity + L/W': recall1(G, lambda a, b: ide(a, b) / sd_i + lwd(a, b) / sd_l)}
    for k, v in res.items():
        rows.append(dict(region=r, features=k, recall1=v, queries=len(G)))
    print(r, len(G), 'queries', {k: round(v, 1) for k, v in res.items()}, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(OUT + 'reid_probe_dev.csv', index=False)
R = pd.DataFrame(rows)
print(R.pivot_table(index='features', columns='region', values='recall1').assign(mean=lambda x: x.mean(1)).round(1))
open(OUT + 'DONE', 'w').write(time.ctime())
