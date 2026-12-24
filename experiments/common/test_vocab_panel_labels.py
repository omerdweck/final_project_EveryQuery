"""``contexts_from``: a panel rebuilt on a cohort with more codes asks the same questions."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

_spec = importlib.util.spec_from_file_location(
    "pipeline_conftest", Path(__file__).resolve().parents[1] / "sampling_pipeline" / "tests" / "conftest.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
CODES, _cohort = _mod.CODES, _mod._cohort


def _build(data, cohort, out, *extra):
    subprocess.run([sys.executable, str(Path(__file__).with_name("vocab_panel_labels.py")), f"data_dir={data}", f"out_dir={out}",
                    f"query_codes={cohort}", "split=train", "n_contexts=500", "max_workers=1", *extra], check=True, capture_output=True)
    fs = sorted((out / "train").glob("*.parquet"))
    return (pl.concat([pl.read_parquet(f) for f in fs]),
            np.unpackbits(np.concatenate([np.load(f.parent / f"{f.stem}.labels.npy") for f in fs]), axis=-1, bitorder="little"))


def test_same_rows_and_labels_when_codes_are_added(tmp_path):
    data, cohort = _cohort(tmp_path)
    m0, l0 = _build(data, cohort, tmp_path / "old")
    # the lower-filter cohort: one more code, at new timestamps, so prediction-time indices shift
    for f in (data / "data/train").glob("*.parquet"):
        e = pl.read_parquet(f)
        new = e.filter(pl.col("code") == "MID").with_columns(pl.col("time") + pl.duration(minutes=30), code=pl.lit("NEW"))
        pl.concat([e, new]).sort("subject_id", "time").write_parquet(f)
    pl.DataFrame({"code": [*CODES, "NEW"], "code/vocab_index": range(1, len(CODES) + 2)}).write_parquet(cohort / "metadata/codes.parquet")
    m1, l1 = _build(data, cohort, tmp_path / "new", f"contexts_from={tmp_path / 'old'}")
    key = lambda m: m.with_row_index("i").with_columns(h=pl.col("durations").list.get(0)).sort("subject_id", "prediction_time", "h", "i")  # noqa: E731
    a, b = key(m0), key(m1)
    assert a.select("subject_id", "prediction_time", "h").equals(b.select("subject_id", "prediction_time", "h"))
    n = len(CODES) + 1
    assert np.array_equal(l0[a["i"].to_numpy(), 0, :n], l1[b["i"].to_numpy(), 0, :n])
    assert l1[:, 0, n].any()  # the added code is labelled
