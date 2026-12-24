"""Exact vs histogram metrics on the exact_check.py sample (rare codes, seed 1)."""
import sys,glob; import numpy as np
from sklearn.metrics import average_precision_score as ap, roc_auc_score as au
P='/home/omerdw/final_project/'; sys.path.insert(0,P+'experiments/common'); from hist_metrics import LOGIT_MIN,LOGIT_MAX,N_BINS
f=[np.load(x) for x in sorted(glob.glob(P+'data/v3.1/pos_weight/exact.*.npz'))]; D={k:np.concatenate([x[k] for x in f]) for k in f[0].files}; y=D['y']; ok=np.flatnonzero(y.sum(0)>=8); print('parts',len(f),'rows',len(y),'codes',len(ok))
bn=lambda z:np.clip(((z-LOGIT_MIN)*N_BINS/(LOGIT_MAX-LOGIT_MIN)).astype(int),0,N_BINS-1)
r={}
for a in('base','w3','w10'):
    z=D[a]; r[a]=np.array([(au(y[:,k],z[:,k]),ap(y[:,k],z[:,k]),au(y[:,k],bn(z[:,k])),ap(y[:,k],bn(z[:,k]))) for k in ok]); print(a,'below LOGIT_MIN',(z<LOGIT_MIN).mean().round(5),'exact AUROC,AUPRC | binned',r[a].mean(0).round(4))
for a in('w3','w10'):
    d=r[a]-r['base']; b=d[np.random.default_rng(0).integers(0,len(d),(1000,len(d)))].mean(1); print(a,d.mean(0).round(4),'CI exact AUROC',np.percentile(b[:,0],[2.5,97.5]).round(4),'AUPRC',np.percentile(b[:,1],[2.5,97.5]).round(4))
