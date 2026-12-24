"""Weighted vs unweighted loss, same contexts and seed. Mean over (code, horizon) with >=10 positives and negatives."""
import polars as pl
from pathlib import Path
R=Path(__file__).parent/'results'; out=[]
for sp in ('tuning','held_out'):
    B={}
    for s in ('s1','s2','s3'):
        L=lambda a:pl.read_parquet(R/f'{a}_{s}.{sp}.parquet').filter((pl.col('n_pos')>=10)&(pl.col('n')-pl.col('n_pos')>=10)).select('horizon_days','code','n',p=pl.col('code_n_subjects')/228945,a='auroc',ap='auprc',p5='prec_top5')
        if not (R/f'base_{s}.{sp}.parquet').exists(): continue
        b=B[s]=L('base')
        for arm in ('base','w3','w10'):
            if not (R/f'{arm}_{s}.{sp}.parquet').exists(): continue
            w=L(arm); assert w['n'].equals(b['n']) if w.height==b.height else False
            j=b.join(w,on=['horizon_days','code'],suffix='2')
            for g,f in (('rare <1%',pl.col('p')<.01),('1-10%',pl.col('p').is_between(.01,.1,closed='left')),('>=10%',pl.col('p')>=.1),('all others >=1%',pl.col('p')>=.01)):
                k=j.filter(f); out.append(dict(split=sp,seed=s,arm=arm,group=g,tasks=k.height,auroc=k['a2'].mean(),auprc=k['ap2'].mean(),d_auroc=(k['a2']-k['a']).mean(),d_auprc=(k['ap2']-k['ap']).mean(),d_prec5=(k['p52']-k['p5']).mean()))
o=pl.DataFrame(out); o.write_csv(R/'summary.csv')
pl.Config.set_tbl_rows(100); pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(200); print(o.with_columns(pl.col(pl.Float64).round(4)))
