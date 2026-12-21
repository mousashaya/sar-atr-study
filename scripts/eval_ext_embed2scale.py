"""
External, vessel-disjoint test on embed2scale/S1-single-ship-downstream (built by scripts/build_ext_embed2scale.py).
Uses the FROZEN pipeline with the final saved models (scripts/run_final_models.sh; trained on everything except NY+Ches):
  ViT full crop    : linear-probe predictions, seeds 0-2 (each reported, plus vote fractions for the stacker)
  cutout CNN       : 5-seed mean probabilities (4-flip TTA), only where the detector gave a gate-passing 'ship' blob
  hybrid T=160     : cutout if image length >= 160 m and a cutout exists, else ViT (per ViT seed)
  item-17 stacker  : image-only RF (frozen settings), trained on the 5 development regions' vessel tables
  baselines        : AIS-length RF trained on our training vessels; image-length RF (same); majority class
Metric: balanced accuracy over the 5 classes (vessel level = chip level here, ~1 chip per vessel), with a 1,000-draw
vessel bootstrap 95 % interval; per-class recall.
Usage: HF_HUB_DISABLE_IMPLICIT_TOKEN=1 venv/bin/python scripts/eval_ext_embed2scale.py
"""
import json, pickle, sys
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, open_clip
from sklearn.ensemble import RandomForestClassifier

CLASSES = ['Cargo', 'Tanker', 'Fishing', 'Passenger', 'Tug/Special']
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
M = pd.read_csv('data/clip_ships/ext_e2s_meta.csv', dtype={'mmsi': str})
y = np.array([CLASSES.index(l) for l in M.label])
CR = np.load('/Volumes/Machine Learning/chip_cache/ext_e2s_crop96.npy')
CU = torch.from_numpy(np.load('/Volumes/Machine Learning/chip_cache/ext_e2s_cutout.npy').astype(np.float32))
has_cut = (M.status == 'ship').values


def bal(t, p):
    return 100 * np.mean([np.mean(p[t == c] == c) for c in range(5) if (t == c).any()])


def ci(t, p, n=1000):
    rng = np.random.default_rng(0); vs = M.mmsi.values; u = np.unique(vs); g = {m: np.where(vs == m)[0] for m in u}
    b = [bal(t[i], p[i]) for i in (np.concatenate([g[m] for m in rng.choice(u, len(u))]) for _ in range(n))]
    return np.percentile(b, [2.5, 97.5])


# ---- ViT (3 seeds) ----
MEAN = torch.tensor(open_clip.OPENAI_DATASET_MEAN)[None, :, None, None]; STD = torch.tensor(open_clip.OPENAI_DATASET_STD)[None, :, None, None]
vit_pred = {}
for s in range(3):
    ck = torch.load(f'models/ship_final/vit_label_s{s}.pt', map_location='cpu', weights_only=False)
    model, _, _ = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai'); model.load_state_dict(ck['model']); model = model.to(dev).eval()
    sc, clf = pickle.loads(ck['probe']); feats = []
    with torch.no_grad():
        for b in range(0, len(CR), 256):
            x = torch.from_numpy(CR[b:b + 256].astype(np.float32) / 255.0); x = torch.cat([x, x[:, :1]], 1)
            feats.append(F.normalize(model.encode_image(((x - MEAN) / STD).to(dev)), dim=-1).float().cpu())
    vit_pred[s] = clf.predict(sc.transform(torch.cat(feats).numpy()))
    del model; torch.mps.empty_cache() if dev.type == 'mps' else None


# ---- cutout CNN (5 seeds) ----
class Net(nn.Module):
    def __init__(s, n=5):
        super().__init__()
        c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        s.f = nn.Sequential(*c(3, 32), *c(32, 32), nn.MaxPool2d(2), *c(32, 64), *c(64, 64), nn.MaxPool2d(2), *c(64, 128), *c(128, 128))
        s.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 12, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n))

    def forward(s, x):
        return s.h(s.f(x))


P = []
for s in range(5):
    net = Net().to(dev); net.load_state_dict(torch.load(f'models/ship_final/cutout_ship_s{s}.pt', map_location='cpu')); net.eval()
    with torch.no_grad():
        x = CU.to(dev); P.append((sum(net(t).softmax(1) for t in (x, x.flip(3), x.flip(2), x.flip(2).flip(3))) / 4).cpu().numpy())
cut_p = np.mean(P, 0); cut_pred = cut_p.argmax(1)

rows = []
def add(name, pred, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    lo, hi = ci(y[m] if False else y, pred) if mask is None else (np.nan, np.nan)
    rows.append(dict(method=name, n=int(m.sum()), bal=bal(y[m], pred[m]), ci_lo=lo, ci_hi=hi,
                     **{f'rec_{c}': 100 * np.mean(pred[m][y[m] == k] == k) for k, c in enumerate(CLASSES)}))

for s in range(3):
    add(f'ViT full crop s{s}', vit_pred[s])
    hyb = np.where(has_cut & (M.L_img.fillna(0).values >= 160), cut_pred, vit_pred[s])
    add(f'hybrid T=160 (ViT s{s})', hyb)
add('cutout CNN (covered chips only)', cut_pred, has_cut)

# ---- item-17 image-only stacker, trained on the 5 development regions (frozen settings) ----
sys.argv = ['x']; src = open('scripts/image_plus_length.py').read().split('TAB = pd.concat')[0]; ns = {}; exec(src, ns)
TAB = pd.concat([ns['table'](r) for r in ns['REG']])
IMG = [f'vit{c}' for c in range(5)] + [f'cut{c}' for c in range(5)] + ['Limg', 'has_cut']
rf = RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', n_jobs=-1, random_state=0).fit(TAB[IMG].values, TAB.t.values)
vf = np.mean([np.eye(5)[vit_pred[s]] for s in range(3)], 0)
Z = np.c_[vf, np.where(has_cut[:, None], cut_p, 0.2), np.where(has_cut, M.L_img.fillna(0).values, 0.0), has_cut.astype(float)]
add('item-17 stacker (image only)', rf.predict(Z))

# ---- baselines trained on OUR training vessels (loro_nych train part) ----
df = pd.read_csv('data/clip_ships/index.csv', dtype={'mmsi': str}, low_memory=False, usecols=['mmsi', 'label', 'length_m', 'loro_nych'])
meta = pd.read_csv('data/clip_ships/cutout_meta.csv')
tr = df[(df.loro_nych == 'train') & df.label.isin(CLASSES) & (df.length_m > 0)].copy(); tr['Li'] = meta.L_img.reindex(tr.index).values
v = tr.groupby('mmsi').agg(t=('label', 'first'), L=('length_m', 'median'), Li=('Li', 'median'))
v['t'] = v.t.map(CLASSES.index)
rfl = RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced', n_jobs=-1, random_state=0).fit(v[['L']].values, v.t.values)
add('AIS length RF (their AIS length)', rfl.predict(M[['length_m']].fillna(0).values))
vi = v[v.Li.notna()]
rfi = RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced', n_jobs=-1, random_state=0).fit(vi[['Li']].values, vi.t.values)
add('image length RF (covered chips only)', rfi.predict(M[['L_img']].fillna(0).values), has_cut)
add('majority class (Cargo)', np.zeros(len(y), int))

R = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print('external chips', len(M), 'vessels', M.mmsi.nunique(), M.label.value_counts().to_dict(), '| cutout coverage', round(has_cut.mean(), 3))
print(R.round(1).to_string(index=False))
R.to_csv('logs/ship_clip/ext_embed2scale_results.csv', index=False)
