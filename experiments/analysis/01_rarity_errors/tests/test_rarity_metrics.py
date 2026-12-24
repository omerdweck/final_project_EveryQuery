"""Unit tests for the rarity-analysis helpers (synthetic data with known answers)."""

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from rarity_common import (binormal_auprc, category, cluster_wls, derived_metrics, design, family,  # noqa: E402
                           hanley_mcneil_se, icd_chapter, pbin_expr)
from strata_analysis import recal_fit  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
from hist_metrics import bin_centers, bin_edges, metrics_from_hist  # noqa: E402


def test_derived_metrics_known_values():
    df = pl.DataFrame({"prevalence": [0.01, 0.2], "auprc": [0.01, 1.0], "prec_top1": [0.5, 1.0], "prec_top5": [0.2, 1.0],
                       "brier": [0.01 * 0.99, 0.0], "mean_pred": [0.01, 0.4], "auroc": [0.5, 0.9]}).with_columns(derived_metrics())
    assert df["auprc_norm"].to_list() == pytest.approx([0.0, 1.0])          # random / perfect
    assert df["recall_top5"].to_list() == pytest.approx([1.0, 0.25])         # 0.2*0.05/0.01 capped at 1; 1*0.05/0.2
    assert df["recall_top1"].to_list() == pytest.approx([0.5, 0.05])
    assert df["bss"].to_list() == pytest.approx([0.0, 1.0])                  # prevalence forecast / perfect
    assert df["cal_log_ratio"].to_list() == pytest.approx([0.0, np.log(2)])
    assert df["logit_auroc"][0] == pytest.approx(0.0)


def test_hanley_mcneil_matches_bootstrap():
    rng = np.random.default_rng(0)
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(200), np.zeros(5000)].astype(bool)
    s = rng.normal(0, 1, y.size) + 1.5 * y
    auc = roc_auc_score(y, s)
    boots = [roc_auc_score(y[i], s[i]) for i in (rng.integers(0, y.size, y.size) for _ in range(400))]
    # Hanley-McNeil (exponential model) is conservative for binormal scores: between 1x and 1.5x the bootstrap SE
    assert 1.0 <= hanley_mcneil_se(auc, 200, 5000) / np.std(boots) <= 1.5


def test_binormal_auprc_matches_simulation():
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(1)
    for d, p in [(1.5, 0.01), (1.0, 0.2)]:
        y = rng.random(2_000_000) < p
        s = rng.normal(0, 1, y.size) + d * y
        assert binormal_auprc([roc_auc_score(y, s)], [p])[0] == pytest.approx(average_precision_score(y, s), rel=0.06)


def test_cluster_wls_recovers_slope_and_widens_se_with_clusters():
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(300), 5)
    x = np.repeat(rng.normal(size=300), 5)                 # regressor constant within cluster
    y = 0.7 * x + np.repeat(rng.normal(size=300), 5) + 0.1 * rng.normal(size=g.size)
    X = np.c_[np.ones_like(x), x]
    r = cluster_wls(y, X, np.ones_like(y), g, ["c", "x"])
    assert r["x"][0] == pytest.approx(0.7, abs=0.15)
    naive = cluster_wls(y, X, np.ones_like(y), np.arange(y.size), ["c", "x"])
    assert r["x"][1] > 1.8 * naive["x"][1]                  # ~sqrt(5) for 5 identical rows per cluster


def test_within_family_slope_ignores_between_family_confounding():
    rng = np.random.default_rng(3)
    fam = np.repeat(np.arange(200), 4)
    level = np.repeat(rng.normal(size=200), 4)
    x = level + rng.normal(size=fam.size)                   # families with high x also have high y ...
    y = 3.0 * level - 0.5 * x + 0.05 * rng.normal(size=fam.size)   # ... but within a family the slope is -0.5
    df = pl.DataFrame({"f": fam, "x": x, "y": y}).with_columns(
        (pl.col("y") - pl.col("y").mean().over("f")).alias("yw"), (pl.col("x") - pl.col("x").mean().over("f")).alias("xw"))
    r = cluster_wls(df["yw"].to_numpy(), df["xw"].to_numpy()[:, None], np.ones(df.height), fam, ["x"])
    assert r["x"][0] == pytest.approx(-0.5, abs=0.02)


def test_design_drops_first_level():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "c": ["b", "a", "b"]})
    X, names = design(df, ["x"], ["c"])
    assert names == ["intercept", "x", "c=b"] and X[:, 2].tolist() == [1, 0, 1]


def test_taxonomy():
    assert family("LAB//RESULT//50909//ug/dL//value_[-inf,3.7)") == "LAB//RESULT//50909//ug/dL"
    assert family("DIAGNOSIS//ICD//10//E1151") == "DIAGNOSIS//ICD//10//E11"
    assert family("DIAGNOSIS//ICD//9//E8798") == "DIAGNOSIS//ICD//9//E879"
    assert family("PROCEDURE//ICD//9//9604") == "PROCEDURE//ICD//9//96"
    assert family("MEDICATION//START//Midazolam//00409230521") == "MEDICATION//START//Midazolam//00409230521"
    assert category("INFUSION_END//226452//value_[60.0,100.0)") == "INFUSION"
    assert category("TIMELINE//END") == "OTHER"
    assert icd_chapter("DIAGNOSIS//ICD//9//49390") == icd_chapter("DIAGNOSIS//ICD//10//J45") == "respiratory"
    assert icd_chapter("DIAGNOSIS//ICD//10//D649") == "blood" and icd_chapter("DIAGNOSIS//ICD//10//D369") == "neoplasm"
    assert icd_chapter("LAB//RESULT//1") is None
    got = pl.DataFrame({"pp": [0.005, 0.01, 0.07, 0.5]}).select(pbin_expr("pp").alias("b"))["b"].to_list()
    assert got == ["<1%", "1-5%", "5-10%", ">=10%"]


def test_recalibration_fit_recovers_slope_and_intercept():
    rng = np.random.default_rng(4)
    z = rng.normal(-3, 1.5, 400_000)                        # model logits
    y = rng.random(z.size) < 1 / (1 + np.exp(-(0.4 + 0.7 * z)))   # truth: a = 0.4, b = 0.7
    e = bin_edges()
    b = np.clip(np.digitize(z, e) - 1, 0, len(e) - 2)
    allc = np.bincount(b, minlength=len(e) - 1)[None].astype(float)
    pos = np.bincount(b[y], minlength=len(e) - 1)[None].astype(float)
    a, s, _ = recal_fit(pos, allc, bin_centers())
    assert s[0] == pytest.approx(0.7, abs=0.03) and a[0] == pytest.approx(0.4, abs=0.08)
    # and the AUROC from the same histograms is a sane number (shared binning)
    assert 0.5 < metrics_from_hist(pos, allc, bin_centers())["auroc"][0] < 1
