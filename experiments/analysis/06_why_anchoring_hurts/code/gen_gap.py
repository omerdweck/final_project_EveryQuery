"""Overfitting or not: the same models on TRAIN patients and on HELD-OUT patients (natural panel, CPU).

Per row: mean BCE over all leaf codes, and logits of 3,000 sampled codes (AUROC by rarity).
    python gen_gap.py PART PARTS [ROWS_PER_SPLIT]
"""
import sys, time
from pathlib import Path
import numpy as np, polars as pl, torch
P = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(P / "experiments/common")]
from vocab_panel_score import load  # noqa: E402
from runcfg import load_run  # noqa: E402
from every_query.data.multitask_dataset import MultitaskBoundaryPytorchDataset  # noqa: E402
RUNS = ["REF_N10M", "REF_N10M_s2", "A_N10M_m2_r1", "A_N10M_m5_r5", "A_N10M_m5_r10"]
part, parts, n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 8000
OUT = P / "data/v3.1/why_anchoring_hurts"; OUT.mkdir(exist_ok=True)
models = {}
for r in RUNS:
    cfg, m, _, inst = load(Path(load_run(P / "experiments/sampling/grid" / r)["run_dir_resolved"]), "best")
    models[r] = m
codes = pl.read_parquet(P / "data/v3.1/tensorized_cohort/metadata/codes.parquet", columns=["code/vocab_index", "code/n_subjects"]).drop_nulls().filter(pl.col("code/vocab_index") > 0).with_columns(p=pl.col("code/n_subjects") / 228945).sort("code/vocab_index")
pick = pl.concat([codes.filter(pl.col("p") < .01).sample(1500, seed=0), codes.filter(pl.col("p").is_between(.01, .1, closed="left")).sample(1000, seed=0), codes.filter(pl.col("p") >= .1).pipe(lambda d: d.sample(min(500, d.height), seed=0))])["code/vocab_index"].sort().to_list()
vi = torch.tensor(pick)
for split, d in (("train", "eval_vocab_panel_train"), ("held_out", "eval_vocab_panel")):
    dc = inst(cfg.datamodule.config, task_labels_dir=str(P / "data/v3.1" / d)); V = int(dc.vocab_size)
    ds = MultitaskBoundaryPytorchDataset(dc, split, expected_vocab_size=V, strip_delta_tokens=True, ontology_dir=None)
    idx = np.sort(np.random.default_rng(0).choice(len(ds.schema_df), n, replace=False))[part::parts]
    W = {k: m._readout_weight()[:V].float().T for k, m in models.items()}
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=96, collate_fn=ds.collate, num_workers=2)
    L, Z, Y, H, t0 = {k: [] for k in models}, {k: [] for k in models}, [], [], time.time()
    with torch.no_grad():
        for i, b in enumerate(dl):
            y = b.targets[:, 0, :V].float(); Y.append(y[:, vi].bool()); H.append(b.q_durations[:, 0])
            for k, m in models.items():
                z = m.window_hidden_states(b)[:, 0].float() @ W[k] + m.code_bias[:V].float()
                L[k].append(torch.nn.functional.binary_cross_entropy_with_logits(z[:, 1:], y[:, 1:], reduction="none").mean(1)); Z[k].append(z[:, vi].half())
            print(split, i, len(dl), f"{time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / f"gap.{split}.{part}.npz", vi=vi.numpy(), y=torch.cat(Y).numpy(), h=torch.cat(H).numpy(), sid=ds.schema_df["subject_id"].to_numpy()[idx],
             **{f"loss_{k}": torch.cat(L[k]).detach().numpy() for k in models}, **{f"z_{k}": torch.cat(Z[k]).detach().numpy() for k in models})
