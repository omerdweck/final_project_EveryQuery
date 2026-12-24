"""Exact (unbinned, float32) AUROC/AUPRC of the seed-1 arms on a random 12K-context tuning sample (CPU):
does the histogram's logit range (clipping, bin width) create the difference?"""
import sys,glob; from pathlib import Path
import numpy as np, polars as pl, torch
from sklearn.metrics import average_precision_score as ap, roc_auc_score as au
P=Path('/home/omerdw/final_project'); sys.path[:0]=[str(P/'experiments/common')]
from vocab_panel_score import load; from hist_metrics import LOGIT_MIN,LOGIT_MAX,N_BINS
from every_query.data.multitask_dataset import MultitaskBoundaryPytorchDataset
part,parts=int(sys.argv[1]),int(sys.argv[2]); torch.set_num_threads(8)
c=pl.read_parquet(P/'data/v3.1/tensorized_cohort/metadata/codes.parquet').drop_nulls('code/n_subjects').filter((pl.col('code/n_subjects')<2289)&(pl.col('code/n_subjects')>1000)&(pl.col('code/vocab_index')>0)).sample(1500,seed=0)
vi=torch.tensor(sorted(c['code/vocab_index'].to_list())); Z={}
for a in('base','w3','w10'):
    cfg,m,_,inst=load(Path(glob.glob(str(P/f'data/v3.1/results/pos_weight/{a}_s1/*/*'))[0]),'last')
    dc=inst(cfg.datamodule.config,task_labels_dir=str(P/'data/v3.1/eval_vocab_panel_tuning')); ds=MultitaskBoundaryPytorchDataset(dc,'tuning',expected_vocab_size=int(dc.vocab_size),strip_delta_tokens=True,ontology_dir=None)
    idx=np.sort(np.random.default_rng(1).choice(len(ds.schema_df),12000,replace=False))[part::parts]; z=[];y=[]
    with torch.no_grad():
        for b in torch.utils.data.DataLoader(torch.utils.data.Subset(ds,idx.tolist()),batch_size=128,collate_fn=ds.collate,num_workers=2):
            z.append(m.window_hidden_states(b)[:,0].float()@m._readout_weight()[vi].float().T+m.code_bias[vi].float()); y.append(b.targets[:,0][:,vi].bool())
    Z[a]=torch.cat(z).numpy(); Y=torch.cat(y).numpy()
np.savez(P/f'data/v3.1/pos_weight/exact.{part}.npz',y=Y,**Z); print('done',LOGIT_MIN,LOGIT_MAX,N_BINS)
