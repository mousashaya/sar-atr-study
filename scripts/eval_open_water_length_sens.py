"""
Paper 2 (2026-12-09): sensitivity of the open-water combined result to EXACT AIS length.
98.8 % of US and 97.2 % of DK vessels share their exact AIS length with another vessel (series-built designs),
so a flexible length RF can act as a design lookup. Re-runs length-only and CNN+length RF with min_samples_leaf 5/50
and with lengths rounded to 10 m (roughly what a SAR image can measure). Reads logs/open_water/preds.csv only.
Usage: venv/bin/python scripts/eval_open_water_length_sens.py  (prints table; writes logs/open_water/length_sens.csv)
"""
import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from eval_umbra_metric_lib import sc, paired
# reuse helpers without rerunning: copy minimal
D='logs/open_water/'; P=pd.read_csv(D+'preds.csv',dtype={'mmsi':str})
I=pd.read_csv('data/clip_ships/index.csv',low_memory=False,dtype={'mmsi':str},usecols=['mmsi','length_m']).groupby('mmsi').length_m.first()
K=pd.read_csv('data/denmark_s1_index.csv',dtype={'mmsi':str},usecols=['mmsi','length_m']).groupby('mmsi').length_m.first()
def T(part,test,L):
    g=P[(P.part==part)&(P.test==test)]; W=g.pivot_table(index='mmsi',columns='method',values='p')
    W['y']=g.groupby('mmsi').y.first().reindex(W.index); W['L']=L.reindex(W.index).values; return W
def rf(leaf): return RandomForestClassifier(500,min_samples_leaf=leaf,class_weight='balanced',random_state=0,n_jobs=3)
def oof(X,y,m):
    q=np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y): q[te]=m.fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
    return q
Wu=T('internal','us',I); Wd=T('internal','denmark',K); Wt=T('transfer','us->denmark',K)
rows=[]
for rnd in [0,10]:
  for leaf in [5,50]:
    f=(lambda L: np.round(L/rnd)*rnd) if rnd else (lambda L:L)
    for nm,W in [('us',Wu),('denmark',Wd)]:
        y=W.y.values.astype(int); Lx=f(W.L.values)[:,None]; C=np.c_[W.CNN.values,Lx]
        ql=oof(Lx,y,rf(leaf)); qc=oof(C,y,rf(leaf))
        rows.append(dict(test=nm,round_m=rnd,leaf=leaf,len_auc=sc(y,ql)['auc'],cnn_auc=sc(y,W.CNN.values)['auc'],comb_auc=sc(y,qc)['auc'],**{'comb-len':paired(y,qc,ql)['d_auc'],'lo':paired(y,qc,ql)['d_lo'],'hi':paired(y,qc,ql)['d_hi']}))
    yu=Wu.y.values.astype(int); yt=Wt.y.values.astype(int)
    ml=rf(leaf).fit(f(Wu.L.values)[:,None],yu); mc=rf(leaf).fit(np.c_[Wu.CNN.values,f(Wu.L.values)],yu)
    ql=ml.predict_proba(f(Wt.L.values)[:,None])[:,1]; qc=mc.predict_proba(np.c_[Wt.CNN.values,f(Wt.L.values)])[:,1]
    pp=paired(yt,qc,ql)
    rows.append(dict(test='us->dk',round_m=rnd,leaf=leaf,len_auc=sc(yt,ql)['auc'],cnn_auc=sc(yt,Wt.CNN.values)['auc'],comb_auc=sc(yt,qc)['auc'],**{'comb-len':pp['d_auc'],'lo':pp['d_lo'],'hi':pp['d_hi']}))
S=pd.DataFrame(rows); S.to_csv(D+'length_sens.csv',index=False); print(S.round(1).to_string(index=False))
# exact-length sharing
for nm,W in [('us',Wu),('dk',Wd)]:
    c=W.groupby('L').size(); print(nm,'vessels sharing exact length with >=1 other:',round(100*(W.L.map(c)>1).mean(),1),'%')
