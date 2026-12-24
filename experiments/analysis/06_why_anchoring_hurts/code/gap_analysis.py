"""Train patients vs held-out patients: loss and macro AUROC, per model (patient bootstrap)."""
import glob, numpy as np, polars as pl
from pathlib import Path
from scipy.stats import rankdata
P=Path('/home/omerdw/final_project'); W=P/'data/v3.1/why_anchoring_hurts'
R=['REF_N10M','REF_N10M_s2','A_N10M_m2_r1','A_N10M_m5_r5','A_N10M_m5_r10']
meta=pl.read_parquet(P/'data/v3.1/tensorized_cohort/metadata/codes.parquet',columns=['code/vocab_index','code/n_subjects']).drop_nulls(); ns=dict(meta.rows())
def au(z,y):
    r=np.apply_along_axis(rankdata,0,z.astype(np.float32)); p=y.sum(0); n=len(y)-p
    return ((r*y).sum(0)-p*(p+1)/2)/(p*n)
D={}
for s in('train','held_out'):
    f=[np.load(x) for x in sorted(glob.glob(str(W/f'gap.{s}.*.npz')))]; print(s,len(f),'parts')
    D[s]={k:(f[0][k] if k=='vi' else np.concatenate([x[k] for x in f])) for k in f[0].files}
pr=np.array([ns[v]/228945 for v in D['train']['vi']])
ok=(D['train']['y'].sum(0)>=8)&(D['held_out']['y'].sum(0)>=8); print('rows',len(D['train']['h']),len(D['held_out']['h']),'codes',ok.sum(),[(ok&m).sum() for m in(pr<.01,(pr>=.01)&(pr<.1),pr>=.1)])
rng=np.random.default_rng(0); out=[]
def cl(sid):
    u,i=np.unique(sid,return_inverse=True); return lambda x:(np.bincount(i,x),np.bincount(i))
A={}
for r in R:
    row={'run':r}
    for s in D:
        l=D[s]['loss_'+r]; row['loss_'+s]=l.mean(); A[r,s]=au(D[s]['z_'+r][:,ok],D[s]['y'][:,ok])
        for n,m in(('rare',pr[ok]<.01),('mid',(pr[ok]>=.01)&(pr[ok]<.1)),('common',pr[ok]>=.1)): row[f'auc_{n}_{s}']=A[r,s][m].mean()
        d=l-D[s]['loss_REF_N10M']; a,b=cl(D[s]['sid'])(d); w=rng.multinomial(len(a),np.ones(len(a))/len(a),500); v=(w@a)/(w@b); row['dloss_'+s]=(d.mean(),*np.percentile(v,[2.5,97.5]))
    out.append(row); print({k:v if k=="run" else (round(float(v),5) if not isinstance(v,tuple) else [round(float(x),5) for x in v]) for k,v in row.items()})
for r in R[1:]: print(r,'dAUROC train',round((A[r,'train']-A['REF_N10M','train']).mean(),4),'held',round((A[r,'held_out']-A['REF_N10M','held_out']).mean(),4))
