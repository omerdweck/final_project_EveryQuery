"""Generate EQ-multitask training labels under any combination of sampling strategies.

    python generate_labels.py config=EXP/sampler.yaml data_dir=$TOKENIZED_EVENTS_DIR out_dir=OUT \
        query_codes=$TENSORIZED_COHORT_DIR ontology_dir=$ONTOLOGY_DIR split=train [report_dir=EXP/results]

``sampler.yaml`` = overrides of EveryQuery's ``sample_multitask_sequences_config.yaml`` (any key) plus

    strategies:            # applied in this order; empty / missing = the baseline sampler
      - name: my_rule          # a method from strategies/ or plugins (see strategies/_template.py)
        some_param: 0.5
    plugins: [code/my_strategy.py]   # optional experiment-specific strategy files

Stages 0, 1M, 3M and 4M are the repository's own functions, unchanged.  Outputs: the usual split
directory (directly usable as ``task_labels_dir``), the manifest with a ``context_sampling`` record
of the strategies, and under ``{out_dir}_artifacts/{split}/``: ``_sampling_report.json`` and one
parquet per strategy side table (e.g. ``_anchors.parquet``); report_dir gets copies of the small ones.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from importlib.resources import files
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategies as S  # noqa: E402

from every_query.generate_tasks import sample_multitask_sequences as smt  # noqa: E402
from every_query.generate_tasks.sample_tasks import (  # noqa: E402
    _atomic_write_json,
    _require_path_arg,
    build_prediction_times,
    default_artifacts_dir,
    prediction_time_counts_path,
    sample_patient_contexts,
)
from every_query.utils.seeds import derive_seed  # noqa: E402

logger = logging.getLogger("generate_labels")
BASE_CFG = files("every_query") / "generate_tasks" / "configs" / "sample_multitask_sequences_config.yaml"


def load_config(argv: list[str]):
    cli = OmegaConf.from_cli(argv)
    base = OmegaConf.load(str(BASE_CFG))
    base.pop("hydra", None)
    layers = [base]
    exp_dir = None
    if cli.get("config"):
        layers.append(OmegaConf.load(cli.config))
        exp_dir = Path(str(cli.config)).resolve().parent
    # `strategies.<i>.<param>=value` on the command line tweaks one listed strategy
    strat_over = cli.pop("strategies", None) if OmegaConf.is_dict(cli.get("strategies")) else None
    layers.append(cli)
    cfg = OmegaConf.merge(*layers)
    cfg.pop("config", None)
    if strat_over is not None:
        for i, params in strat_over.items():
            cfg.strategies[int(i)] = OmegaConf.merge(cfg.strategies[int(i)], params)
    plugins = [str((exp_dir / p) if exp_dir and not Path(p).is_absolute() else p) for p in cfg.get("plugins") or []]
    return cfg, plugins


def run(cfg, plugins=()) -> dict:
    raw = cfg.get("strategies")
    specs = OmegaConf.to_container(raw, resolve=True) if raw is not None and OmegaConf.is_config(raw) else list(raw or [])
    strategies = S.build(specs, plugins)
    for st in strategies:
        st.configure(cfg)
    logger.info("Strategies: %s", [s.describe() for s in strategies] or "baseline (none)")

    ontology_mode = smt.resolve_ontology_mode(cfg.get("ontology_dir"), cfg.get("ontology_mode"))
    ontology_dir = None if ontology_mode == smt.ONTOLOGY_MODE_NONE else str(cfg.get("ontology_dir"))
    path_to_data = _require_path_arg(cfg.get("data_dir"), "data_dir")
    out_root = _require_path_arg(cfg.get("out_dir"), "out_dir")
    art = default_artifacts_dir(out_root)
    vocab = smt.build_target_vocabulary(cfg.get("query_codes"), ontology_dir, ontology_mode)
    bc, bw, sc, sw = smt.resolve_boundary_pools(cfg, vocab)
    dist = smt.BoundaryDistribution.from_config(cfg, bc, vocab.condition_candidates(), sc, bw, sw)

    build_prediction_times(path_to_data=path_to_data, training_task_artifacts_dir=art, split=cfg.split,
                           min_prediction_times_per_subject=cfg.min_prediction_times_per_subject,
                           overwrite=cfg.overwrite)
    n = int(cfg.num_training_examples)
    rngs = {k: np.random.default_rng(derive_seed(cfg.seed, k)) for k in (
        "contexts", "bound_forms", "bound_durations", "bound_codes", "condition_codes",
        "start_forms", "start_durations", "start_codes")}
    sample = dist.sample(n, rngs["bound_forms"], rngs["bound_durations"], rngs["bound_codes"],
                         rngs["condition_codes"], rngs["start_forms"], rngs["start_durations"], rngs["start_codes"])
    counts = pl.read_parquet(prediction_time_counts_path(art, cfg.split)).sort("subject_id")
    contexts = sample_patient_contexts(counts, n, cfg.min_prediction_times_per_subject, rngs["contexts"])
    logger.info("Stages 0/1M/2: %s eligible subjects, %s contexts x K=%d", f"{counts.height:,}", f"{n:,}", dist.num_bounds)

    state = S.SamplerState(
        cfg=cfg, vocab=vocab, dist=dist, sample=sample, contexts=contexts, counts=counts,
        events_dir=path_to_data / "data" / cfg.split, artifacts_split_dir=art / cfg.split,
        min_pt_index=int(cfg.min_prediction_times_per_subject), seed=int(cfg.seed),
        max_workers=smt.resolve_workers(cfg.get("max_workers")),
    )
    for st in strategies:
        st.select(state)
        if state.contexts.height != n or state.contexts.columns != contexts.columns:
            raise RuntimeError(f"strategy {st.name} must keep {n} contexts with columns {contexts.columns}")
        logger.info("Strategy %s: %s", st.name, json.dumps(state.report.get(st.name, {}), default=str)[:1500])

    exp = state.contexts.group_by("subject_id").len()["len"].to_numpy()
    report = {"strategies": [s.describe() for s in strategies], "n_contexts": n,
              "distinct_subjects": int(exp.size), "contexts_per_subject": {
                  "mean": float(exp.mean()), "p99": float(np.quantile(exp, 0.99)), "max": int(exp.max())},
              **state.report}
    split_art = art / cfg.split
    split_art.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(report, split_art / "_sampling_report.json")
    for stem, df in state.tables.items():
        df.write_parquet(split_art / f"_{stem}.parquet")

    smt.build_multitask_index(sample, state.contexts, art, cfg.split)
    manifest = smt.build_manifest(dist, vocab)
    manifest["context_sampling"] = {"strategies": report["strategies"]}
    manifest = smt.write_manifest(out_root / cfg.split, manifest)
    smt.label_multitask_shards(cfg, path_to_data, out_root, art, manifest, n)

    if cfg.get("report_dir"):
        rep = Path(str(cfg.report_dir))
        rep.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(split_art / "_sampling_report.json", rep / "sampling_report.json")
        if "code_groups" in state.tables:
            shutil.copyfile(split_art / "_code_groups.parquet", rep / "anchor_code_groups.parquet")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    cfg, plugins = load_config(sys.argv[1:])
    run(cfg, plugins)


if __name__ == "__main__":
    main()
