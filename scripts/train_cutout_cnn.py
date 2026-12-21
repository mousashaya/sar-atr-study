"""
Ship type from the SHIP ONLY: small CNN on hull-aligned "cigar cutouts" (scripts/build_cutout_cache.py; 16x48 px at
true 10 m scale, sea blanked). Same splits, per-vessel cap, val-based epoch choice and vessel-vote balanced accuracy as
scripts/train_ship_clip.py, so results sit next to the CLIP / ship-only-square runs.

--keep found : chips where any bright blob was found near the AIS position (any gate status)
--keep ship  : only blobs that passed the cigar/size gates
Vessels without a usable cutout are not scored by the CNN (coverage reported). For a fair comparison the script also
scores, on exactly the covered test vessels: the full-crop network (label_<region>), the ship-only square
(label_tgt32_<region>) from their saved per-chip predictions, and an AIS-length random forest.

Usage: venv/bin/python scripts/train_cutout_cnn.py --split gulfeast [--keep found] [--seed 0] [--epochs 20]
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

CLASSES = ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']
ap = argparse.ArgumentParser()
ap.add_argument('--split', default='gulfeast'); ap.add_argument('--keep', default='found', choices=['found', 'ship'])
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--epochs', type=int, default=20)
ap.add_argument('--bs', type=int, default=256); ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--per_vessel', type=int, default=8)
ap.add_argument('--tag-suffix', default='', help='appended to the run tag so reruns never overwrite earlier outputs')
ap.add_argument('--save', default='', help='if set: save the best weights to this .pt path (for external tests)')
ap.add_argument('--cache', default='raw', choices=['raw', 'clean', 'cleanais', 'crop96', 'matched'])   # clean = after static-harbor removal;
# crop96 = SAME small CNN on the 960 m crop the full-crop ViT sees (96x96 px, VV+VH), all ok chips (architecture control)
a = ap.parse_args()
TAG = (f'smallcnn_crop96_{a.split}_s{a.seed}' if a.cache == 'crop96' else
       f'cutout{"" if a.cache == "raw" else "_" + a.cache}_{a.keep}_{a.split}_s{a.seed}')
TAG += a.tag_suffix
OUT = Path('logs/ship_clip')
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False)
loc = pd.read_csv('data/clip_ships/locate.csv'); meta = pd.read_csv({'raw': 'data/clip_ships/cutout_meta.csv', 'clean': 'data/clip_ships/cutout_clean_meta.csv',
                    'matched': 'data/clip_ships/cutout_matched_meta.csv', 'cleanais': 'data/clip_ships/cutout_cleanais_meta.csv'}.get(a.cache, 'data/clip_ships/cutout_meta.csv'))
if a.cache == 'crop96':
    X = np.load('/Volumes/Machine Learning/chip_cache/crop96_96.npy', mmap_mode='r')        # uint8 on disk, scaled in batch()
else:
    X = torch.from_numpy(np.load(f'/Volumes/Machine Learning/chip_cache/cutout48x16{"" if a.cache == "raw" else "_" + a.cache}.npy').astype(np.float32))
ok = df.in_classes.values & loc.ok.values
y_all = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in df.label])
usable = np.ones(len(df), bool) if a.cache == 'crop96' else meta.status.isin(['ship'] if a.keep == 'ship' else ['ship', 'not_cigar', 'too_wide', 'too_long']).values


def h(m, salt):
    return int(hashlib.md5(f'{salt}:{m}'.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


col = f'loro_{a.split}'
pool_ = np.where(ok & (df[col] == 'train'))[0]
isva = np.array([h(m, 'loro_val') < 0.1 for m in df.mmsi.values[pool_]])
tr_all, va_all = pool_[~isva], pool_[isva]
te_all = np.where(ok & (df[col] == 'test'))[0]
tr, va, te = [i[usable[i]] for i in (tr_all, va_all, te_all)]
vessels_tr = pd.Series(tr).groupby(df.mmsi.values[tr]).apply(list)
cov = len(set(df.mmsi.values[te])) / len(set(df.mmsi.values[te_all]))
print(f'{TAG}: train {len(tr)} chips / {len(vessels_tr)} vessels, val {len(va)}, test {len(te)} '
      f'(test vessel coverage {cov*100:.0f}%)', flush=True)


class Net(nn.Module):
    def __init__(s, n=len(CLASSES)):
        super().__init__()
        c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        s.f = nn.Sequential(*c(3, 32), *c(32, 32), nn.MaxPool2d(2), *c(32, 64), *c(64, 64), nn.MaxPool2d(2),
                            *c(64, 128), *c(128, 128))                       # 128 x 4 x 12, position kept
        s.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 12, 256), nn.ReLU(), nn.Dropout(0.3),
                            nn.Linear(256, n))

    def forward(s, x):
        return s.h(s.f(x))


class Net96(nn.Module):
    """Same conv blocks as Net, two extra poolings so a 96x96 crop ends at 128 x 6 x 6 (comparable head size)."""
    def __init__(s, n=len(CLASSES)):
        super().__init__()
        c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        s.f = nn.Sequential(*c(2, 32), *c(32, 32), nn.MaxPool2d(2), *c(32, 64), *c(64, 64), nn.MaxPool2d(2),
                            *c(64, 128), *c(128, 128), nn.MaxPool2d(2), nn.MaxPool2d(2))
        s.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 6 * 6, 256), nn.ReLU(), nn.Dropout(0.3),
                            nn.Linear(256, n))

    def forward(s, x):
        return s.h(s.f(x))


def batch(idx, aug):
    x = torch.from_numpy(X[np.asarray(idx)].astype(np.float32) / 255.0) if a.cache == 'crop96' else X[idx].clone()
    if aug:
        f1 = torch.rand(len(x)) < 0.5; x[f1] = x[f1].flip(3)          # bow/stern unknown
        f2 = torch.rand(len(x)) < 0.5; x[f2] = x[f2].flip(2)          # mirror across the hull
        sh = int(rng.integers(-2, 3)); x = torch.roll(x, sh, 3)
    return x.to(dev)


@torch.no_grad()
def probs(idx):
    model.eval(); P = []
    for s in range(0, len(idx), 1024):
        x = batch(idx[s:s + 1024], False)
        p = sum(model(t).softmax(1) for t in (x, x.flip(3), x.flip(2), x.flip(2).flip(3))) / 4
        P.append(p.cpu().numpy())
    return np.concatenate(P)


def vessel_scores(idx, pred):
    yt = y_all[idx]; m = df.mmsi.values[idx]
    bal = lambda t, p: float(np.mean([(p[t == k] == k).mean() for k in np.unique(t)]))
    v = pd.DataFrame({'m': m, 't': yt, 'p': pred}).groupby('m').agg(t=('t', 'first'), p=('p', lambda s: s.mode().iloc[0]))
    return dict(vessel_bal=bal(v.t.values, v.p.values), chip_bal=bal(yt, pred), n_vessels=len(v), n_chips=len(idx))


model = (Net96() if a.cache == 'crop96' else Net()).to(dev)
cnt = np.bincount(y_all[tr], minlength=len(CLASSES)).astype(float)
crit = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / (len(CLASSES) * cnt), dtype=torch.float32).to(dev))
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
steps = sum(min(len(l), a.per_vessel) for l in vessels_tr) // a.bs
sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs)
best, best_state, hist = -1, None, []
for ep in range(1, a.epochs + 1):
    t0 = time.time(); model.train()
    ep_idx = rng.permutation(np.array([i for l in vessels_tr for i in (rng.permutation(l)[:a.per_vessel])]))
    L = []
    for s in range(steps):
        b = ep_idx[s * a.bs:(s + 1) * a.bs]
        loss = crit(model(batch(b, True)), torch.from_numpy(y_all[b]).to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); L.append(loss.item())
    v = vessel_scores(va, probs(va).argmax(1))['vessel_bal']
    star = v > best
    if star: best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
    hist.append(dict(epoch=ep, loss=float(np.mean(L)), val_vessel_bal=v, sec=time.time() - t0))
    print(f'  epoch {ep:2d} loss {np.mean(L):.3f} val vessel balAcc {v*100:.1f} ({time.time()-t0:.0f}s){" *" if star else ""}', flush=True)
model.load_state_dict(best_state)

Pte = probs(te); pred = Pte.argmax(1)
np.savez_compressed(OUT / f'{TAG}_probs.npz', test_idx=te, probs=Pte.astype(np.float32))
res = {'cutout_cnn': vessel_scores(te, pred), 'test_vessel_coverage': cov}
# same covered vessels: other methods
cov_m = set(df.mmsi.values[te])
for name in ['label', 'label_tgt32']:
    p = OUT / f'{name}_{a.split}_ViT-B-16_s{a.seed}.json'
    if p.exists():
        d = json.load(open(p)); ti = np.array(d['test_idx']); best_k = max(d['test'], key=lambda k: d['test'][k]['vessel_bal'])
        pr = np.array(d['test'][best_k]['pred']); keep = np.isin(df.mmsi.values[ti], list(cov_m))
        res[f'{name}_same_vessels'] = vessel_scores(ti[keep], pr[keep]) | {'which': best_k}
trd = pd.Series(tr_all).groupby(df.mmsi.values[tr_all]).apply(lambda l: list(rng.permutation(l)[:8]))
trd = np.array([i for l in trd for i in l])
rf = RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced', n_jobs=4, random_state=a.seed)
rf.fit(df.length_m.values[trd, None], y_all[trd])
res['ais_length_same_vessels'] = vessel_scores(te, rf.predict(df.length_m.values[te, None]))
for k, m in res.items():
    if isinstance(m, dict):
        print(f'TEST {k:26s} vessel balAcc {m["vessel_bal"]*100:5.1f}  (n={m["n_vessels"]} vessels)', flush=True)
print(f'coverage {cov*100:.0f}% of test vessels')
json.dump({'args': vars(a), 'history': hist, 'test': res}, open(OUT / f'{TAG}.json', 'w'), indent=2)
if a.save:
    torch.save({k: t.cpu() for k, t in model.state_dict().items()}, a.save); print('saved', a.save)
