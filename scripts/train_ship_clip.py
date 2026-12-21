"""
Ship SAR-CLIP: fine-tune OpenAI CLIP ViT-B/16 on Sentinel-1 ship chips with AIS-derived captions (2026-11-14).

Modes (same image encoder, same data, same splits, so differences come from the training signal):
  clip     : contrastive image-text fine-tuning with captions from data/clip_ships/index.csv
  shuffled : as clip, but captions randomly re-assigned across training chips (control: does the TEXT CONTENT matter?)
  label    : image encoder + linear head, cross-entropy on the 5 classes (control: does text add anything over labels?)
  frozen   : no training; evaluates the off-the-shelf OpenAI weights (floor)

Captions (--caption): type | len | full  (see build_clip_dataset.py). Captions never contain location, name or MMSI.
Many chips share a caption, so the contrastive loss uses multi-positive targets: every pair in the batch with the same
caption counts as a positive (avoids pushing identical texts apart).

Sampling: at most --per-vessel chips per vessel per epoch (tugs/ferries have ~30 chips per vessel, cargo ~6).
Splits (--split): vessel  -> split_vessel train/val/test
                  <region> -> leave-one-region-out: train = loro_<region>=='train' (val = 10% of those vessels), test = region
Evaluation on the test set (all vessel-disjoint):
  zero-shot    : nearest class prompt "a SAR image of a {class}" (clip/shuffled/frozen)
  linear probe : logistic regression on frozen image features (all modes)
  head         : the trained classifier (label mode)
  reported per chip and per vessel (majority vote), as accuracy and balanced accuracy.

Usage:
    venv/bin/python scripts/train_ship_clip.py --mode clip --caption full --split vessel --seed 0
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=['clip', 'shuffled', 'label', 'frozen'])
ap.add_argument('--caption', default='full', choices=['type', 'len', 'full'])
ap.add_argument('--split', default='vessel')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--epochs', type=int, default=10)
ap.add_argument('--bs', type=int, default=128)
ap.add_argument('--lr', type=float, default=1e-5)
ap.add_argument('--per-vessel', type=int, default=8)
ap.add_argument('--arch', default='ViT-B-16')
ap.add_argument('--mask', default='none', choices=['none', 'bg', 'tgt'],
                help='bg = zero a square around the ship (background only); tgt = zero everything outside it (ship only)')
ap.add_argument('--mask-size', type=int, default=32, help='square side in ORIGINAL 10 m pixels (32 px = 320 m)')
ap.add_argument('--tag-suffix', default='', help='appended to the run tag so reruns never overwrite earlier outputs')
ap.add_argument('--save', default='', help='if set: save fine-tuned weights + linear probe to this .pt path (for external tests)')
ap.add_argument('--max-steps', type=int, default=0, help='debug: stop each epoch after N steps')
a = ap.parse_args()

CLASSES = ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']
CLASS_TEXT = {'Cargo': 'cargo ship', 'Tanker': 'tanker', 'Fishing': 'fishing vessel', 'Passenger': 'passenger vessel',
              'Tug/Special': 'tug'}
TAG = (f'{a.mode}{"_" + a.caption if a.mode in ("clip", "shuffled") else ""}'
       f'{"" if a.mask == "none" else f"_{a.mask}{a.mask_size}"}_{a.split}_{a.arch}_s{a.seed}')
TAG += a.tag_suffix
OUT = Path('logs/ship_clip'); OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

# ---------------- data ----------------
df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False)
loc = pd.read_csv('data/clip_ships/locate.csv')
X = np.load('/Volumes/Machine Learning/chip_cache/clip_crop96.npy', mmap_mode='r')
assert len(df) == len(loc) == len(X)
ok = df.in_classes.values & loc.ok.values
y_all = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in df.label])


def h(m, salt):
    return int(hashlib.md5(f'{salt}:{m}'.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


if a.split == 'vessel':
    tr = np.where(ok & (df.split_vessel == 'train'))[0]
    va = np.where(ok & (df.split_vessel == 'val'))[0]
    te = np.where(ok & (df.split_vessel == 'test'))[0]
else:
    col = f'loro_{a.split}'
    pool_ = np.where(ok & (df[col] == 'train'))[0]
    isva = np.array([h(m, 'loro_val') < 0.1 for m in df.mmsi.values[pool_]])
    tr, va = pool_[~isva], pool_[isva]
    te = np.where(ok & (df[col] == 'test'))[0]
captions = df[f'cap_{a.caption}'].values.astype(object).copy()
if a.mode == 'shuffled':
    captions[tr] = captions[rng.permutation(tr)]
vessels_tr = pd.Series(tr).groupby(df.mmsi.values[tr]).apply(list)
print(f'{TAG}: train {len(tr)} chips / {len(vessels_tr)} vessels, val {len(va)}, test {len(te)}', flush=True)

MEAN = torch.tensor(open_clip.OPENAI_DATASET_MEAN)[None, :, None, None]
STD = torch.tensor(open_clip.OPENAI_DATASET_STD)[None, :, None, None]


def batch_x(idx, aug):
    x = torch.from_numpy(np.stack([X[i] for i in idx]).astype(np.float32) / 255.0)    # B,2,H,W
    x = torch.cat([x, x[:, :1]], 1)                                                        # VV, VH, VV -> 3 ch
    if a.mask != 'none':     # ship is at the crop centre (crop96 is centred on the located ship); 96 px -> 224 px
        k = int(round(a.mask_size * 224 / 96)); o = (224 - k) // 2
        inner = torch.zeros(224, 224, dtype=torch.bool); inner[o:o + k, o:o + k] = True
        x[:, :, inner if a.mask == 'bg' else ~inner] = 0.0
    if aug:
        if rng.random() < 0.5: x = x.flip(3)
        if rng.random() < 0.5: x = x.flip(2)
        x = torch.rot90(x, int(rng.integers(4)), (2, 3))
    return ((x - MEAN) / STD).to(dev)


# ---------------- model ----------------
model, _, _ = open_clip.create_model_and_transforms(a.arch, pretrained='openai')
tok = open_clip.get_tokenizer(a.arch)
model = model.to(dev)
head = nn.Linear(model.visual.output_dim, len(CLASSES)).to(dev) if a.mode == 'label' else None


def encode_text(texts):
    return F.normalize(model.encode_text(tok(list(texts)).to(dev)), dim=-1)


@torch.no_grad()
def features(idx):
    model.eval(); out = []
    for s in range(0, len(idx), 256):
        out.append(F.normalize(model.encode_image(batch_x(idx[s:s + 256], False)), dim=-1).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def class_text():
    model.eval()
    return encode_text([f'a SAR image of a {CLASS_TEXT[c]}' for c in CLASSES]).cpu().numpy()


def scores(idx, pred):
    yt = y_all[idx]; m = df.mmsi.values[idx]
    bal = lambda t, p: float(np.mean([(p[t == k] == k).mean() for k in np.unique(t)]))
    v = pd.DataFrame({'m': m, 't': yt, 'p': pred}).groupby('m').agg(t=('t', 'first'), p=('p', lambda s: s.mode().iloc[0]))
    return dict(chip_acc=float((pred == yt).mean()), chip_bal=bal(yt, pred),
                vessel_acc=float((v.p == v.t).mean()), vessel_bal=bal(v.t.values, v.p.values), n_chips=len(idx),
                n_vessels=len(v), pred=[int(x) for x in pred])     # per-chip predictions, aligned with test_idx


def per_vessel_subsample(idx, k, seed):
    r = np.random.default_rng(seed)
    g = pd.Series(idx).groupby(df.mmsi.values[idx]).apply(list)
    return np.array([i for l in g for i in (r.permutation(l)[:k] if len(l) > k else l)])


def evaluate(idx, with_probe):
    res = {}
    F_ = features(idx)
    if a.mode != 'label':
        res['zero_shot'] = scores(idx, (F_ @ class_text().T).argmax(1))
    if with_probe:
        ptr = per_vessel_subsample(tr, a.per_vessel, 1234)
        Ftr = features(ptr); sc = StandardScaler().fit(Ftr)
        clf = LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0).fit(sc.transform(Ftr), y_all[ptr])
        res['linear_probe'] = scores(idx, clf.predict(sc.transform(F_)))
        global PROBE; PROBE = (sc, clf)
    return res


@torch.no_grad()
def head_predict(idx):
    model.eval(); P = []
    for s in range(0, len(idx), 256):
        f = model.encode_image(batch_x(idx[s:s + 256], False))
        P.append(head(F.normalize(f, dim=-1)).argmax(1).cpu().numpy())
    return np.concatenate(P)


def val_metric():
    if a.mode == 'label':
        return scores(va, head_predict(va))['vessel_bal']
    return evaluate(va, False)['zero_shot']['vessel_bal']


# ---------------- train ----------------
hist = []
if a.mode != 'frozen':
    params = list(model.parameters()) + (list(head.parameters()) if head is not None else [])
    if a.mode == 'label':                      # text tower unused
        params = list(model.visual.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.1)
    steps_per_epoch = sum(min(len(l), a.per_vessel) for l in vessels_tr) // a.bs
    total = a.epochs * (min(steps_per_epoch, a.max_steps) if a.max_steps else steps_per_epoch)
    warm = max(1, total // 20)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    best, best_state = -1, None
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); losses = []
        ep_idx = rng.permutation(per_vessel_subsample(tr, a.per_vessel, a.seed * 1000 + ep))
        for s in range(0, len(ep_idx) - a.bs + 1, a.bs):
            if a.max_steps and s // a.bs >= a.max_steps: break
            b = ep_idx[s:s + a.bs]
            img = F.normalize(model.encode_image(batch_x(b, True)), dim=-1)
            if a.mode == 'label':
                loss = F.cross_entropy(head(img), torch.from_numpy(y_all[b]).to(dev))
            else:
                caps = captions[b]
                uniq, inv = np.unique(caps, return_inverse=True)
                txt = encode_text(uniq)[torch.from_numpy(inv).to(dev)]
                logits = model.logit_scale.exp().clamp(max=100) * img @ txt.T
                same = torch.from_numpy(inv[:, None] == inv[None, :]).float().to(dev)
                tgt = same / same.sum(1, keepdim=True)
                loss = 0.5 * (-(tgt * logits.log_softmax(1)).sum(1).mean() - (tgt * logits.log_softmax(0).T).sum(1).mean())
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); losses.append(loss.item())
        if dev.type == 'mps': torch.mps.empty_cache()
        v = val_metric()
        hist.append(dict(epoch=ep, loss=float(np.mean(losses)), val_vessel_bal=v, sec=time.time() - t0))
        star = v > best
        if star:
            best = v
            best_state = ({k: t.detach().cpu().clone() for k, t in model.state_dict().items()},
                          {k: t.detach().cpu().clone() for k, t in head.state_dict().items()} if head is not None else None)
        print(f'  epoch {ep:2d} loss {np.mean(losses):.3f} val vessel balAcc {v*100:.1f} ({time.time()-t0:.0f}s){" *" if star else ""}',
              flush=True)
    model.load_state_dict(best_state[0])
    if head is not None: head.load_state_dict(best_state[1])

# ---------------- test ----------------
res = evaluate(te, True)
if a.mode == 'label':
    res['head'] = scores(te, head_predict(te))
res = {k: v for k, v in res.items() if v is not None}
for k, m in res.items():
    print(f'TEST {k:13s} vessel balAcc {m["vessel_bal"]*100:5.1f}  chip balAcc {m["chip_bal"]*100:5.1f}  '
          f'(n={m["n_vessels"]} vessels, {m["n_chips"]} chips; chance 20.0)', flush=True)
json.dump({'args': vars(a), 'classes': CLASSES, 'history': hist, 'test': res,
           'n_train': int(len(tr)), 'n_val': int(len(va)), 'n_test': int(len(te)), 'test_idx': [int(i) for i in te]},
          open(OUT / f'{TAG}.json', 'w'), indent=2)
if a.save:
    import pickle
    torch.save({'model': {k: t.cpu() for k, t in model.state_dict().items()}, 'head': head.state_dict() if head is not None else None,
                'probe': pickle.dumps(PROBE), 'args': vars(a), 'classes': CLASSES}, a.save)
    print('saved', a.save)
