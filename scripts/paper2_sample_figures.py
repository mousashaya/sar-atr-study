"""Sample-image figures for the ship paper (paper2_ships.md), added 2026-12-10 so readers can see the data.
Fig S1 (fig_s1_samples.png): random Sentinel-1 chips, VV, centre 480 m of the 960 m crop96 chip, one chip per vessel:
   US open-water cargo / US open-water tankers / US near-land (<50 m from land) cargo+tanker / Denmark open water.
   Random draws (fixed seed), NOT selected by any model score; sorted by AIS length within a row.
Fig S2 (fig_resolution_ladder.png): the same Umbra ships at 1, 2, 5, 10, 20 m (512 m north-up windows) vs Sentinel-1 scale.
Reads caches only; changes no results.  Usage: venv/bin/python scripts/paper2_sample_figures.py"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C = '/Volumes/Machine Learning/chip_cache/'; N = 6; MPP = 960 / 224          # metres per displayed pixel (crop96 cache)
I = pd.read_csv('data/clip_ships/index.csv', low_memory=False, dtype={'mmsi': str}, usecols=['mmsi', 'region', 'label', 'loro_nych', 'length_m', 'sog'])
H = pd.read_csv('data/harbour_labels/us_s1.csv', usecols=['dist_land_m']); S = pd.read_csv('data/clip_ships/spots.csv')
I = I.assign(row=np.arange(len(I)), dist=H.dist_land_m.values, found=S.found.values)
ct = I.label.isin(['Cargo', 'Tanker']) & (I.loro_nych == 'train')
ow = ct & (I.dist > 300) & I.found
def pick(df, seed): return df.groupby('mmsi').first().sample(N, random_state=seed).sort_values('length_m')
D = pd.read_csv('data/denmark_s1_index.csv', dtype={'mmsi': str}); HD = pd.read_csv('data/harbour_labels/denmark_s1.csv'); SD = pd.read_csv('data/denmark_s1_spots.csv')
D = D.assign(row=np.arange(len(D)), dist=HD.dist_land_m.values, label=D.type_text)
dk = D[(D.dist > 300) & SD.found.values & D.type_text.isin(['Cargo', 'Tanker'])]
XU = np.load(C + 'clip_crop96.npy', mmap_mode='r'); XD = np.load(C + 'denmark_crop96.npy', mmap_mode='r')
rows = [('US open water: cargo', pick(I[ow & (I.label == 'Cargo')], 3), XU),
        ('US open water: tankers', pick(I[ow & (I.label == 'Tanker')], 3), XU),
        ('US near land (<50 m)', pick(I[ct & (I.dist < 50)], 3), XU),
        ('Denmark open water', pick(dk, 3), XD)]
c0, c1 = 56, 168                                                              # centre 112 px = 480 m
fig, ax = plt.subplots(len(rows), N, figsize=(2.0 * N, 2.25 * len(rows)))
for i, (title, g, X) in enumerate(rows):
    for j in range(N):
        a = ax[i, j]; r = g.iloc[j]; a.imshow(X[int(r.row), 0, c0:c1, c0:c1], cmap='gray', vmin=0, vmax=255)
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{r.label}, {r.length_m:.0f} m" + (f", sog {r.sog:.0f} kn" if 'sog' in r and pd.notna(r.sog) else ''), fontsize=8)
        if j == N - 1:                                                       # 100 m scale bar
            px = 100 / MPP; a.plot([104 - px, 104], [104, 104], color='yellow', lw=2.5); a.text(104 - px / 2, 100, '100 m', color='yellow', ha='center', fontsize=7)
    ax[i, 0].set_ylabel(title, fontsize=9)
plt.tight_layout(); plt.savefig('figures/paper2/fig_s1_samples.png', dpi=150); plt.close()

# ---- resolution ladder (Umbra US, ships CHOSEN FOR CLARITY, not random; metric v2 cache: 512 x 512 px = 512 m north-up, per-chip 2-98 % stretch) ----
M = pd.read_csv(C + 'umbra_metric/us_meta.csv', dtype={'mmsi': str})
lv = ['1m', '2m', '5m', '10m', '20m']; U = {k: np.load(C + f'umbra_metric/us_{k}.npy', mmap_mode='r') for k in lv}
cand = M[M.clean & M.label.isin(['Cargo', 'Tanker'])].reset_index()
# hand-picked for clarity (random draws were mostly crowded berths); indices into us_meta.csv
sel = M.reset_index().loc[[628, 271, 298, 319]]
fig, ax = plt.subplots(len(sel), len(lv), figsize=(2.2 * len(lv), 2.3 * len(sel)))
for i, (_, r) in enumerate(sel.iterrows()):
    for j, k in enumerate(lv):
        a = ax[i, j]; im = U[k][int(r['index'])]; im = im[0] if im.ndim == 3 else im
        a.imshow(im[128:384, 128:384], cmap='gray'); a.set_xticks([]); a.set_yticks([])   # centre 256 m
        if i == 0: a.set_title(f"{k} pixels" + ('\n(Sentinel-1 is 10 m pixels,\n~20 m resolution)' if k == '20m' else ''), fontsize=8)
        if j == len(lv) - 1: a.plot([226 - 100, 226], [238, 238], color='yellow', lw=2.5); a.text(176, 230, '100 m', color='yellow', ha='center', fontsize=7)
    ax[i, 0].set_ylabel(f"{r.label}, {r.length_m:.0f} m", fontsize=9)
plt.tight_layout(); plt.savefig('figures/paper2/fig_resolution_ladder.png', dpi=150); plt.close()
print('done')

# ---- typical Umbra chips (added 2026-12-21): RANDOM vessels, one chip each, fixed seed, 1 m, centre 256 m; complements the hand-picked ladder ----
Mv = M.reset_index().groupby('mmsi').first().reset_index()
rowsU = [('Umbra cargo (random)', Mv[Mv.label == 'Cargo'].sample(N, random_state=3).sort_values('length_m')),
         ('Umbra tankers (random)', Mv[Mv.label == 'Tanker'].sample(N, random_state=3).sort_values('length_m'))]
fig, ax = plt.subplots(2, N, figsize=(2.0 * N, 2.3 * 2))
for i, (title, g) in enumerate(rowsU):
    for j in range(N):
        a = ax[i, j]; r = g.iloc[j]; im = U['1m'][int(r['index'])]; im = im[0] if im.ndim == 3 else im
        a.imshow(im[128:384, 128:384], cmap='gray'); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{r.label}, {r.length_m:.0f} m", fontsize=8)
        if j == N - 1: a.plot([226 - 100, 226], [238, 238], color='yellow', lw=2.5); a.text(176, 230, '100 m', color='yellow', ha='center', fontsize=7)
    ax[i, 0].set_ylabel(title, fontsize=9)
plt.tight_layout(); plt.savefig('figures/paper2/fig_umbra_samples.png', dpi=150); plt.close()
print('umbra samples done')
