"""Shared helpers: vessel bootstrap CIs, paired AUC bootstrap, AIS-length baselines (same as eval_umbra_metric.py)."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score as bas, roc_auc_score as auc
from sklearn.neighbors import KNeighborsClassifier


def sc(y, p, B=1000):
    y, p = np.asarray(y), np.asarray(p); rng = np.random.default_rng(0); bb, ba = [], []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: bb.append(100 * bas(y[i], p[i] > .5)); ba.append(100 * auc(y[i], p[i]))
    return dict(bal=100 * bas(y, p > .5), bal_lo=np.percentile(bb, 2.5), bal_hi=np.percentile(bb, 97.5),
                auc=100 * auc(y, p), auc_lo=np.percentile(ba, 2.5), auc_hi=np.percentile(ba, 97.5))


def paired(y, p, q, B=1000):
    y, p, q = map(np.asarray, (y, p, q)); rng = np.random.default_rng(1); d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: d.append(100 * (auc(y[i], p[i]) - auc(y[i], q[i])))
    return dict(d_auc=100 * (auc(y, p) - auc(y, q)), d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5), p_better=float(np.mean(np.array(d) > 0)))


def length_models(V):
    rf = RandomForestClassifier(500, min_samples_leaf=5, class_weight='balanced', random_state=0, n_jobs=2).fit(V[['L']], V.y)
    return rf, KNeighborsClassifier(5).fit(V[['L']], V.y)
