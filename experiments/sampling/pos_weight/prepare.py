"""Positive-weight pilot, inputs: 500K-context halves of the 1M Reference label sets + weight vectors.
s1 = random half of REF_N1M, s2 = half of REF_N1M_s2, s3 = the OTHER half of REF_N1M (disjoint from s1)."""
import json, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, polars as pl, pyarrow.parquet as pq
P=Path('/home/omerdw/final_project'); G=P/'data/v3.1/grid'; O=P/'data/v3.1/pos_weight'
src={'s1':(G/'REF_N1M',0),'s2':(G/'REF_N1M_s2',0),'s3':(G/'REF_N1M',1)}
def one(a):
    s,f=a; d,half=src[s]; o=O/s/'train'; k=int(f.stem)
    t=pq.read_table(f); L=np.load(f.with_name(f.stem+'.labels.npy'),mmap_mode='r'); assert len(L)==t.num_rows
    perm=np.random.default_rng([7,k]).permutation(t.num_rows); h=t.num_rows//2
    i=np.sort(perm[:h] if half==0 else perm[h:2*h]); sub=t.take(i)
    pq.write_table(sub,o/f.name); np.save(o/(f.stem+'.labels.npy'),np.asarray(L[i]))
    assert pq.read_table(o/f.name).equals(sub) and np.array_equal(np.load(o/(f.stem+'.labels.npy')),L[i]); return h
for s,(d,_) in src.items():
    o=O/s; (o/'train').mkdir(parents=True,exist_ok=True)
    if not (o/'tuning').exists(): (o/'tuning').mkdir(); [os.symlink(os.path.realpath(f),o/'tuning'/f.name) for f in (d/'tuning').iterdir()]
    shutil.copy(d/'train/_multitask_manifest.json',o/'train')
    with ThreadPoolExecutor(4) as e: n=sum(e.map(one,[(s,f) for f in (d/'train').glob('*.parquet')]))
    print(s,n,'contexts',flush=True)
c=pl.read_parquet(P/'data/v3.1/tensorized_cohort/metadata/codes.parquet',columns=['code/vocab_index','code/n_subjects']).drop_nulls()
r=c.filter((pl.col('code/n_subjects')<.01*228945)&(pl.col('code/vocab_index')>0))['code/vocab_index'].to_numpy()
for w in (3,10):
    v=np.ones(21072,np.float32); v[r]=w; np.save(O/f'w{w}.npy',v)   # 21,072 = leaves + ontology ancestors (ancestors stay at 1)
print('rare leaves weighted',len(r))
