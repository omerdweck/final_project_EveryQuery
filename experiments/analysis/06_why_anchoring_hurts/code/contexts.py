"""What kind of training context anchoring adds: Reference rows vs anchored rows (train, sample of shards)."""
import polars as pl
from pathlib import Path
P=Path('/home/omerdw/final_project/data/v3.1')
a=pl.read_parquet(P/'grid/A_N10M_m5_r10_artifacts/train/_anchors.parquet'); print(a.columns, a.height)
shards=['0','50','100','150']
out=[]
for s in shards:
    f=P/f'tokenized_events/data/train/{s}.parquet'
    if not f.exists(): print('no',f); continue
    ev=pl.read_parquet(f,columns=['subject_id','time','code']).filter(pl.col('time').is_not_null()).sort('subject_id','time')
    for r in ['REF_N10M','A_N10M_m2_r1','A_N10M_m5_r10']:
        c=pl.read_parquet(P/f'grid/{r}/train/{s}.parquet',columns=['subject_id','prediction_time']); n=c.height
        c=c.sample(min(3000,n),seed=0).with_row_index('i')
        j=c.join(ev,on='subject_id').with_columns(dt=(pl.col('prediction_time')-pl.col('time')).dt.total_seconds()/3600)
        p=j.filter(pl.col('dt')>=0)
        g=p.group_by('i').agg(n_past=pl.len(),per24=(pl.col('dt')<=24).sum(),win_h=pl.col('dt').bottom_k(256).max(),icu=(pl.col('code').str.starts_with('ICU_ADM')&(pl.col('dt')<=72)).any(),n_dx=pl.col('code').str.starts_with('DIAGNOSIS').sum())
        ln=j.group_by('i').agg(total=pl.len())
        out.append(g.join(ln,on='i').with_columns(run=pl.lit(r)))
o=pl.concat(out)
q=o.group_by('run').agg(pl.len(),pl.col('n_past','per24','win_h','n_dx','total').median(),n_past_mean=pl.col('n_past').mean(),icu=pl.col('icu').mean(),long=(pl.col('n_past')>2048).mean()).sort('run')
print(q.columns); [print(r) for r in q.rows()]
