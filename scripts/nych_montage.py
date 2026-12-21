"""Post-hoc diagnosis (2026-12-10) of the one-time NY/Chesapeake test: what do the Chesapeake cargo ships the CNN calls
'tanker' look like? Rows: Chesapeake cargo with highest CNN p(tanker); Chesapeake cargo with lowest p; Chesapeake
tankers; NY cargo (lowest p); NY tankers. One open-water chip per vessel (VV, crop96 cache, 224 px = 960 m).
Reads logs/open_water_nych/preds.csv only; changes no results. Output figures/checks/nych_cnn_montage.png"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
I = pd.read_csv('data/clip_ships/index.csv', low_memory=False, dtype={'mmsi': str}, usecols=['mmsi', 'region', 'label', 'loro_nych', 'length_m', 'sog', 'acq_time'])
H = pd.read_csv('data/harbour_labels/us_s1.csv', usecols=['dist_land_m']); S = pd.read_csv('data/clip_ships/spots.csv')
m = (I.loro_nych == 'test') & (H.dist_land_m > 300) & S.found & I.label.isin(['Cargo', 'Tanker'])
T = I[m].assign(row=np.where(m)[0], dist=H.dist_land_m[m].values)
first = T.groupby('mmsi').first()
P = pd.read_csv('logs/open_water_nych/preds.csv', dtype={'mmsi': str}).set_index('mmsi').join(first)
X = np.load('/Volumes/Machine Learning/chip_cache/clip_crop96.npy', mmap_mode='r')
rng = np.random.default_rng(0)
ch, ny = P[P.region == 'chesapeake'], P[P.region == 'ny']
rows = [('Chesapeake cargo, CNN says tanker (highest p)', ch[ch.y == 0].nlargest(8, 'CNN')),
        ('Chesapeake cargo, CNN says cargo (lowest p)', ch[ch.y == 0].nsmallest(8, 'CNN')),
        ('Chesapeake tankers (random)', ch[ch.y == 1].sample(8, random_state=0)),
        ('NY cargo, lowest p', ny[ny.y == 0].nsmallest(8, 'CNN')),
        ('NY tankers (random)', ny[ny.y == 1].sample(8, random_state=0))]
fig, ax = plt.subplots(len(rows), 8, figsize=(16, 2.35 * len(rows)))
for i, (title, g) in enumerate(rows):
    for j in range(8):
        a = ax[i, j]; a.axis('off')
        if j >= len(g): continue
        r = g.iloc[j]; a.imshow(X[int(r.row), 0], cmap='gray', vmin=0, vmax=255)
        a.set_title(f"{r.length_m:.0f} m  p={r.CNN:.2f}\nsog {r.sog:.0f} kn  {r.dist/1000:.1f} km", fontsize=7)
    ax[i, 0].text(-0.08, 0.5, title, transform=ax[i, 0].transAxes, rotation=90, va='center', ha='right', fontsize=8)
fig.suptitle('One-time test, open water, VV dB (960 m chips). p = CNN P(tanker). Post-hoc diagnosis, no numbers changed.', fontsize=10)
plt.tight_layout(); plt.savefig('figures/checks/nych_cnn_montage.png', dpi=110)
# summary stats that might explain the shift
for nm, g in [('ches cargo hi-p', rows[0][1]), ('ches cargo all', ch[ch.y == 0]), ('ny cargo all', ny[ny.y == 0]), ('ches tank', ch[ch.y == 1]), ('ny tank', ny[ny.y == 1])]:
    print(f"{nm:16s} n={len(g):4d} len med {g.length_m.median():.0f}  sog med {g.sog.median():.1f}  dist med {g.dist.median()/1000:.1f} km  moving>3kn {100*(g.sog>3).mean():.0f}%")
c = ch[ch.y == 0]
print('Chesapeake cargo: corr(p, length)', round(np.corrcoef(c.CNN, c.length_m)[0, 1], 2), ' corr(p, sog)', round(np.corrcoef(c.CNN, c.sog.fillna(0))[0, 1], 2))
print(c.groupby(pd.cut(c.sog, [-1, 1, 5, 10, 30])).CNN.agg(['size', 'mean']).round(2))

# --- 2026-12-10 follow-up: RANDOM cargo samples (not selected by p), to check whether streaks are more common in NY ---
fig, ax = plt.subplots(3, 10, figsize=(19, 6.6))
ri = I.loro_nych == 'train'
tr = I[(H.dist_land_m > 300) & S.found & (I.label == 'Cargo') & ri].assign(row=lambda d: d.index).groupby('mmsi').first().sample(10, random_state=1)
sets = [('NY cargo (random)', ny[ny.y == 0].sample(10, random_state=1)), ('Chesapeake cargo (random)', ch[ch.y == 0].sample(10, random_state=1)),
        ('Training-region cargo (random)', tr.assign(CNN=np.nan))]
for i, (title, g) in enumerate(sets):
    for j in range(10):
        a = ax[i, j]; a.axis('off'); r = g.iloc[j]; a.imshow(X[int(r.row), 0], cmap='gray', vmin=0, vmax=255)
        pp = '' if np.isnan(r.CNN) else f'  p={r.CNN:.2f}'
        a.set_title(f"{r.length_m:.0f} m{pp}\nsog {r.sog:.0f} kn", fontsize=7)
    ax[i, 0].text(-0.08, 0.5, title, transform=ax[i, 0].transAxes, rotation=90, va='center', ha='right', fontsize=8)
fig.suptitle('Random cargo ships, open water, VV (960 m chips, each contrast-stretched on its own)', fontsize=10)
plt.tight_layout(); plt.savefig('figures/checks/nych_cargo_random.png', dpi=100)
