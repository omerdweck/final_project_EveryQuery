"""What rare-event anchoring did to the 10M training set, next to the held-out change."""
import polars as pl, numpy as np, json
from pathlib import Path
P=Path('/home/omerdw/final_project'); G=P/'experiments/sampling/grid'; N=228945
R=['REF_N10M','REF_N10M_s2','A_N10M_m2_r1','A_N10M_m5_r1','A_N10M_m2_r5','A_N10M_m2_r10','A_N10M_m10_r1','A_N10M_m5_r5','A_N10M_m10_r2','A_N10M_m10_r3','A_N10M_m5_r10']
b=pl.read_parquet(G/'REF_N10M/results/realized_train.per_code.parquet'); print(b.columns)
c0='pos_windows'
key='code' if 'code' in b.columns else 'vocab_index'
pm={r:pl.read_parquet(G/r/'results/panel_metrics.parquet') for r in R}
meta=pm['REF_N10M'].select('code','vocab_index',p=pl.col('code_n_subjects')/N).unique()
ev=pm['REF_N10M'].filter((pl.col('n_pos')>=10)).select('horizon_days','code','auroc','auprc','mean_pred',prev=pl.col('n_pos')/pl.col('n'))
out=[]
for r in R:
    s=pl.scan_parquet(str(P/f'data/v3.1/grid/{r}/train/*.parquet')).group_by('subject_id').len().collect()['len'].to_numpy().astype(float)
    d=pl.read_parquet(G/r/'results/realized_train.per_code.parquet').select(key,x=pl.col(c0)).join(b.select(key,y=pl.col(c0)),on=key).join(meta,on=key).filter(pl.col('y')>=200).with_columns(e=pl.col('x')/pl.col('y'))
    t=float(r.split('_r')[1])/100 if '_m' in r else 0
    q=lambda f:d.filter(f)['e'].median()
    m=pm[r].select('horizon_days','code',a=pl.col('auroc'),ap=pl.col('auprc'),mp=pl.col('mean_pred')).join(ev,on=['horizon_days','code']).join(meta,on='code').with_columns(da=pl.col('a')-pl.col('auroc'),dap=pl.col('ap')-pl.col('auprc'))
    rep=json.loads((G/r/'results/sampling_report.json').read_text()); sh=(rep.get('anchoring') or {}).get('multiplier_mode',{}).get('realized_anchor_share',0)
    row=dict(run=r,anchored=sh,eff_patients=s.sum()**2/(s**2).sum(),median_ctx=np.median(s),max_ctx=s.max(),top1pct_share=np.sort(s)[-len(s)//100:].sum()/s.sum(),zero_or_lt10=(s<10).mean(),
        enrich_target=q(pl.col('p')<t) if t else None,enrich_rare=q(pl.col('p')<.01),enrich_common=q(pl.col('p')>=.1),
        d_auroc_target=m.filter(pl.col('p')<t)['da'].mean() if t else None,d_auroc_other=m.filter(pl.col('p')>=t)['da'].mean(),d_auprc_target=m.filter(pl.col('p')<t)['dap'].mean() if t else None,d_auprc_all=m['dap'].mean(),d_auroc_all=m['da'].mean(),
        overpredict=float(np.exp(m.filter(pl.col('mp')>0).select((pl.col('mp')/pl.col('prev')).log().median()).item())))
    out.append(row); print({k:(round(v,4) if isinstance(v,float) else v) for k,v in row.items()},flush=True)
o=pl.DataFrame(out,infer_schema_length=None); o.write_csv(P/'experiments/analysis/06_why_anchoring_hurts/results/selection.csv')
a=o.filter(pl.col('anchored')>0); print('spearman share~dAUPRC',a.select(pl.corr('anchored','d_auprc_all',method='spearman').alias('x'),pl.corr('eff_patients','d_auprc_all',method='spearman').alias('y')).rows())
