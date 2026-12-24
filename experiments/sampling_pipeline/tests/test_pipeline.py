"""Tests of the sampling pipeline on a synthetic cohort (labels via EveryQuery's own Stage 3M/4M).

    EveryQuery/.venv/bin/python -m pytest experiments -q
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import generate_labels as G  # noqa: E402
import strategies as S  # noqa: E402
from conftest import CODES, _cohort  # noqa: E402
from validate_labels import check_shard  # noqa: E402

from every_query.generate_tasks import sample_multitask_sequences as smt  # noqa: E402

N = 3000


def _cfg(tmp_path, name, strategies=(), **over):
    if not (tmp_path / "cohort").exists():
        _cohort(tmp_path)
    base = OmegaConf.load(str(G.BASE_CFG))
    base.pop("hydra", None)
    return OmegaConf.merge(base, OmegaConf.create({
        "data_dir": str(tmp_path / "data_dir"), "out_dir": str(tmp_path / name), "query_codes": str(tmp_path / "cohort"),
        "split": "train", "num_training_examples": N, "max_workers": 1, "duration_max": 60, "start_duration_max": 10,
        "strategies": list(strategies), **over}))


def _read(out: Path):
    out = out / "train"
    meta = pl.concat([pl.read_parquet(p) for p in sorted(out.glob("*.parquet"))])
    labels = np.concatenate([np.load(p) for p in sorted(out.glob("*.labels.npy"))])
    return meta, labels


def _valid(out: Path):
    idx = out.parent / f"{out.name}_artifacts" / "train" / "_index"
    for p in (out / "train").glob("*.parquet"):
        assert check_shard((out / "train", idx, p.stem, 5, CODES))[1] == []


def test_registry_has_only_the_original_sampler():
    S.load_builtin()
    assert "reference" in S.REGISTRY and "my_method" not in S.REGISTRY  # the template is not loaded
    with pytest.raises(KeyError):
        S.build([{"name": "nope"}])


def test_pipeline_reproduces_the_original_everyquery_sampler(tmp_path):
    ref = _cfg(tmp_path, "original")
    smt.run(ref)  # EQ_generate_multitask_sequences itself
    G.run(_cfg(tmp_path, "pipeline"))
    G.run(_cfg(tmp_path, "pipeline_ref", [{"name": "reference"}]))
    m0, l0 = _read(tmp_path / "original")
    for name in ("pipeline", "pipeline_ref"):
        m, lab = _read(tmp_path / name)
        assert m.equals(m0) and np.array_equal(lab, l0)
    _valid(tmp_path / "pipeline")


def test_configure_hook_changes_original_settings(tmp_path):
    plug = tmp_path / "no_event_ends.py"
    plug.write_text("from strategies import Strategy, register\n"
                    "@register('no_event_ends')\n"
                    "class X(Strategy):\n"
                    "    def configure(self, cfg):\n"
                    "        cfg.eventbound_fraction = 0.0\n")
    S.load_plugin(plug)
    G.run(_cfg(tmp_path, "ne", [{"name": "no_event_ends"}]))
    m, _ = _read(tmp_path / "ne")
    assert m["bound_events"].explode().drop_nulls().len() == 0
    _valid(tmp_path / "ne")


def test_select_hook_and_contract(tmp_path):
    plug = tmp_path / "longest.py"
    plug.write_text("import numpy as np\n"
                    "from strategies import Strategy, register, draw_contexts\n"
                    "@register('weight_by_length')\n"
                    "class W(Strategy):\n"
                    "    def select(self, state):\n"
                    "        w = state.counts['n_prediction_times'].to_numpy().astype(float) ** self.params['alpha']\n"
                    "        state.contexts = draw_contexts(state.counts, state.contexts.height, state.min_pt_index, state.rng(self.name), w)\n"
                    "        state.report[self.name] = {'alpha': self.params['alpha']}\n"
                    "@register('drops_rows')\n"
                    "class D(Strategy):\n"
                    "    def select(self, state):\n"
                    "        state.contexts = state.contexts.head(10)\n")
    S.load_plugin(plug)
    rep = G.run(_cfg(tmp_path, "w", [{"name": "weight_by_length", "alpha": 3.0}]))
    assert rep["weight_by_length"] == {"alpha": 3.0}
    m, _ = _read(tmp_path / "w")
    counts = pl.read_parquet(tmp_path / "w_artifacts" / "train" / "_prediction_time_counts.parquet")
    assert m.join(counts, on="subject_id")["n_prediction_times"].mean() > counts["n_prediction_times"].mean()
    _valid(tmp_path / "w")
    with pytest.raises(RuntimeError, match="must keep"):
        G.run(_cfg(tmp_path, "d", [{"name": "drops_rows"}]))


def test_new_experiment_scaffold(tmp_path, monkeypatch):
    import new_experiment as NE

    monkeypatch.setattr(NE, "SAMPLING", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "demo", "--new-method", "my_rule"])
    NE.main()
    exp = next(tmp_path.glob("01_demo"))
    cfg = OmegaConf.load(exp / "sampler.yaml")
    assert cfg.strategies[0].name == "my_rule" and cfg.plugins == ["code/my_rule.py"]
    S.load_plugin(exp / "code" / "my_rule.py")
    assert "my_rule" in S.REGISTRY
