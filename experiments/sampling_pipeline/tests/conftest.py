"""Synthetic cohort shared by the pipeline tests."""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

CODES = ["COMMON", "RARE//A", "RARE//B", "MID", "TIMELINE//END"]


def _cohort(tmp_path: Path, n_subjects: int = 60, seed: int = 0) -> tuple[Path, Path]:
    """Two event shards; every subject has 70-90 daily timestamps of COMMON, some carry rare codes."""
    rng = np.random.default_rng(seed)
    data = tmp_path / "data_dir"
    (data / "data" / "train").mkdir(parents=True)
    base = datetime(2020, 1, 1)  # noqa: DTZ001
    for shard, sids in (("0", range(1, n_subjects // 2 + 1)), ("1", range(n_subjects // 2 + 1, n_subjects + 1))):
        rows = []
        for sid in sids:
            n_t = int(rng.integers(70, 90))
            for t in range(n_t):
                rows.append((sid, base + timedelta(days=t), "COMMON"))
                if rng.random() < 0.3:
                    rows.append((sid, base + timedelta(days=t, hours=1), "MID"))
            for code, p in (("RARE//A", 0.5), ("RARE//B", 0.3)):
                if rng.random() < p:
                    for t in rng.integers(55, n_t, 2):
                        rows.append((sid, base + timedelta(days=int(t), hours=2), code))
        pl.DataFrame(rows, schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.Utf8},
                     orient="row").sort("subject_id", "time").write_parquet(data / "data" / "train" / f"{shard}.parquet")
    meta = tmp_path / "cohort" / "metadata"
    meta.mkdir(parents=True)
    pl.DataFrame({"code": CODES, "code/vocab_index": list(range(1, len(CODES) + 1))}).write_parquet(meta / "codes.parquet")
    return data, meta.parent
