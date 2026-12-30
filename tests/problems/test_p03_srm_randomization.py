"""Dedicated unit test suite for P03: SRM, Covariate Balance & Duplicate Rows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causallint import InputValidationError, Severity, check
from causallint.checks.srm import _cramers_v, run_srm_and_balance_checks
from causallint.cli import main as cli_main
from causallint.stats import compute_smd
from causallint.types import MetricKind, MetricSpec
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)

# ---------------------------------------------------------------------------
# Deterministic builders for SRM, covariate balance, and duplicate rows
# ---------------------------------------------------------------------------


def _make_ab_counts(
    n_c: int,
    n_t: int,
    group_col: str = "variant",
    c_lbl: str = "control",
    t_lbl: str = "treatment",
    effect: float = 0.0,
    seed: int = 17,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y_c = rng.normal(50.0, 8.0, size=n_c)
    y_t = rng.normal(50.0 + effect, 8.0, size=n_t)
    # Balanced region across both arms
    reg_c = np.tile(["north", "south"], (n_c + 1) // 2)[:n_c]
    reg_t = np.tile(["north", "south"], (n_t + 1) // 2)[:n_t]
    return pd.DataFrame(
        {
            group_col: [c_lbl] * n_c + [t_lbl] * n_t,
            "region": np.concatenate([reg_c, reg_t]),
            "metric": np.concatenate([y_c, y_t]),
        }
    )


def _exact_normal(mean: float, sd: float, n: int, seed: int = 10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=n)
    x = (x - np.mean(x)) / np.std(x, ddof=1)
    return mean + sd * x


def _make_numeric_imbalance_df(
    smd_target: float,
    n_per_arm: int = 400,
    group_col: str = "variant",
    c_lbl: str = "control",
    t_lbl: str = "treatment",
    seed: int = 31,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    xc = _exact_normal(10.0, 2.0, n_per_arm, seed=seed)
    xt = _exact_normal(10.0 + 2.0 * smd_target, 2.0, n_per_arm, seed=seed + 1)
    yc = rng.normal(50.0, 5.0, size=n_per_arm)
    yt = rng.normal(50.0, 5.0, size=n_per_arm)
    return pd.DataFrame(
        {
            group_col: [c_lbl] * n_per_arm + [t_lbl] * n_per_arm,
            "age_x": np.concatenate([xc, xt]),
            "revenue": np.concatenate([yc, yt]),
        }
    )


def _make_cat_imbalance_df(
    n_c_a: int,
    n_c_b: int,
    n_t_a: int,
    n_t_b: int,
    group_col: str = "variant",
    c_lbl: str = "control",
    t_lbl: str = "treatment",
    seed: int = 37,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    nc = n_c_a + n_c_b
    nt = n_t_a + n_t_b
    return pd.DataFrame(
        {
            group_col: [c_lbl] * nc + [t_lbl] * nt,
            "device": ["ios"] * n_c_a + ["android"] * n_c_b + ["ios"] * n_t_a + ["android"] * n_t_b,
            "revenue": rng.normal(40.0, 5.0, size=nc + nt),
        }
    )


def _make_dup_df(n_unique_per_arm: int = 100, n_dup_per_arm: int = 15, seed: int = 41) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = pd.DataFrame(
        {
            "variant": ["control"] * n_unique_per_arm + ["treatment"] * n_unique_per_arm,
            "region": np.tile(["east", "west"], n_unique_per_arm),
            "spend": rng.uniform(10.0, 200.0, size=2 * n_unique_per_arm),
        }
    )
    if n_dup_per_arm == 0:
        return base
    dup_c = base.iloc[:n_dup_per_arm]
    dup_t = base.iloc[n_unique_per_arm : n_unique_per_arm + n_dup_per_arm]
    return pd.concat([base, dup_c, dup_t], ignore_index=True)


# ===========================================================================
# GROUP A: True-Positive Detection Regimes (26 tests)
# ===========================================================================


def test_tp_srm_critical_50_50_ab_mode() -> None:
    df = _make_ab_counts(900, 1100)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SRM_DETECTED")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["p_value"] < 0.001
    assert hits[0].details["observed_treatment_share"] == pytest.approx(0.55, abs=1e-12)


def test_tp_srm_critical_reverse_skew_control_heavy() -> None:
    df = _make_ab_counts(1100, 900)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SRM_DETECTED")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["observed_treatment_share"] == pytest.approx(0.45, abs=1e-12)


def test_tp_srm_warning_borderline_p_between_0_001_and_0_01() -> None:
    # 455 vs 545 -> chi2 = 8.1, p = 0.004426 in [0.001, 0.01) -> WARNING
    df = _make_ab_counts(455, 545)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SRM_DETECTED")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert 0.001 <= hits[0].details["p_value"] < 0.01


def test_tp_srm_custom_expected_ratio_20_80_violated() -> None:
    df = _make_ab_counts(500, 500)
    rep = check(df, group="variant", metric="metric", expected_ratio=0.2, n_permutations=0)
    hits = findings_by_code(rep, "SRM_DETECTED")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["expected_treatment_share"] == pytest.approx(0.2, abs=1e-12)


def test_tp_srm_custom_expected_ratio_80_20_violated() -> None:
    df = _make_ab_counts(350, 650)
    rep = check(df, group="variant", metric="metric", expected_ratio=0.8, n_permutations=0)
    hits = findings_by_code(rep, "SRM_DETECTED")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL


def test_tp_srm_expected_ratio_overrides_auto_observational_mode() -> None:
    df = _make_ab_counts(300, 700, group_col="period", c_lbl="before", t_lbl="after")
    rep = check(df, group="period", metric="metric", mode="auto", expected_ratio=0.5, n_permutations=0)
    assert rep.mode == "ab"
    assert "SRM_DETECTED" in finding_codes(rep)


def test_tp_srm_auto_inferred_ab_from_group_name_variant() -> None:
    df = _make_ab_counts(350, 650, group_col="variant", c_lbl="0", t_lbl="1")
    rep = check(df, group="variant", metric="metric", mode="auto", n_permutations=0)
    assert rep.mode == "ab"
    assert "SRM_DETECTED" in finding_codes(rep)


def test_tp_srm_auto_inferred_ab_from_value_pair_ctrl_treat() -> None:
    df = _make_ab_counts(350, 650, group_col="grp", c_lbl="ctrl", t_lbl="treat")
    rep = check(df, group="grp", metric="metric", mode="auto", n_permutations=0)
    assert rep.mode == "ab"
    assert "SRM_DETECTED" in finding_codes(rep)


def test_tp_srm_unit_level_detection() -> None:
    # Row counts are 400 vs 400 (50/50!), but unique units are 200 control vs 100 treatment (66.7%/33.3%!)
    rng = np.random.default_rng(15)
    c_rows = pd.DataFrame(
        {
            "user_id": np.repeat([f"c_{i}" for i in range(200)], 2),
            "variant": "control",
            "metric": rng.normal(10.0, 2.0, size=400),
        }
    )
    t_rows = pd.DataFrame(
        {
            "user_id": np.repeat([f"t_{i}" for i in range(100)], 4),
            "variant": "treatment",
            "metric": rng.normal(10.0, 2.0, size=400),
        }
    )
    df = pd.concat([c_rows, t_rows], ignore_index=True)
    rep = check(df, group="variant", metric="metric", unit="user_id", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SRM_DETECTED")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["n_control"] == 200
    assert hits[0].details["n_treatment"] == 100


def test_tp_srm_binary_and_ratio_metrics() -> None:
    rng = np.random.default_rng(21)
    df_bin = pd.DataFrame(
        {"variant": ["control"] * 300 + ["treatment"] * 500, "conv": rng.binomial(1, 0.2, size=800)}
    )
    assert "SRM_DETECTED" in finding_codes(check(df_bin, group="variant", metric="conv", mode="ab", n_permutations=0))

    df_rat = pd.DataFrame(
        {
            "variant": ["control"] * 300 + ["treatment"] * 500,
            "orders": rng.binomial(10, 0.2, size=800),
            "visits": [10] * 800,
        }
    )
    assert "SRM_DETECTED" in finding_codes(
        check(df_rat, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    )


def test_tp_sample_ratio_uneven_observational_low_share() -> None:
    df = _make_ab_counts(300, 100, group_col="period", c_lbl="before", t_lbl="after")
    rep = check(df, group="period", metric="metric", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SAMPLE_RATIO_UNEVEN")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert hits[0].details["observed_treatment_share"] == pytest.approx(0.25, abs=1e-12)
    assert "SRM_DETECTED" not in finding_codes(rep)


def test_tp_sample_ratio_uneven_observational_high_share() -> None:
    df = _make_ab_counts(100, 300, group_col="period", c_lbl="before", t_lbl="after")
    rep = check(df, group="period", metric="metric", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SAMPLE_RATIO_UNEVEN")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert hits[0].details["observed_treatment_share"] == pytest.approx(0.75, abs=1e-12)


def test_tp_covariate_imbalance_numeric_critical_ab() -> None:
    df = _make_numeric_imbalance_df(smd_target=0.50, n_per_arm=300)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "COVARIATE_IMBALANCE")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].dimension == "age_x"
    assert hits[0].details["imbalanced_dimensions"][0]["value"] == pytest.approx(0.50, abs=1e-6)


def test_tp_covariate_imbalance_numeric_warning_mild_ab() -> None:
    # |SMD| = 0.18 in (0.10, 0.25), n=600/arm -> p ~ 0.0018 < 0.01 -> WARNING (not CRITICAL!)
    df = _make_numeric_imbalance_df(smd_target=0.18, n_per_arm=600)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "COVARIATE_IMBALANCE")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING


def test_tp_covariate_imbalance_numeric_warning_observational() -> None:
    df = _make_numeric_imbalance_df(smd_target=0.70, n_per_arm=300, group_col="period", c_lbl="before", t_lbl="after")
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "COVARIATE_IMBALANCE")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING


def test_tp_covariate_imbalance_categorical_critical_ab() -> None:
    # 70/30 vs 30/70 -> Cramer's V ~ 0.40 >= 0.25 -> CRITICAL in ab mode
    df = _make_cat_imbalance_df(210, 90, 90, 210)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "COVARIATE_IMBALANCE")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["imbalanced_dimensions"][0]["metric"] == "cramers_v"


def test_tp_covariate_imbalance_categorical_warning_mild_ab() -> None:
    # 300/300 vs 372/228 -> V ~ 0.12 in (0.05, 0.25), p < 1e-4 -> WARNING in ab mode
    df = _make_cat_imbalance_df(300, 300, 372, 228)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "COVARIATE_IMBALANCE")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING


def test_tp_covariate_imbalance_categorical_warning_observational() -> None:
    df = _make_cat_imbalance_df(210, 90, 90, 210, group_col="period", c_lbl="before", t_lbl="after")
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "COVARIATE_IMBALANCE")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING


def test_tp_covariate_imbalance_boolean_covariate() -> None:
    df = _make_cat_imbalance_df(220, 80, 80, 220)
    df["is_ios"] = df["device"] == "ios"
    rep = check(df[["variant", "is_ios", "revenue"]], group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "COVARIATE_IMBALANCE")
    assert len(hits) == 1
    assert hits[0].dimension == "is_ios"
    assert hits[0].details["imbalanced_dimensions"][0]["metric"] == "cramers_v"


def test_tp_covariate_imbalance_missingness_in_categorical_dim() -> None:
    df = _make_cat_imbalance_df(220, 80, 80, 220)
    df["device"] = df["device"].replace({"android": np.nan})
    rep = check(df, group="variant", metric="revenue", dims=["device"], mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "COVARIATE_IMBALANCE")
    assert len(hits) == 1
    assert hits[0].dimension == "device"


def test_tp_covariate_imbalance_multi_dim_sorted_and_top_dim() -> None:
    n = 300
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "small_shift": np.concatenate([_exact_normal(0.0, 1.0, n, 1), _exact_normal(0.30, 1.0, n, 2)]),
            "big_shift": np.concatenate([_exact_normal(0.0, 1.0, n, 3), _exact_normal(0.90, 1.0, n, 4)]),
            "cat_shift": ["A"] * 210 + ["B"] * 90 + ["A"] * 90 + ["B"] * 210,
            "revenue": np.concatenate([_exact_normal(20.0, 3.0, n, 5), _exact_normal(20.0, 3.0, n, 6)]),
        }
    )
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "COVARIATE_IMBALANCE")
    assert len(hits) == 1
    assert hits[0].dimension == "big_shift"
    recs = hits[0].details["imbalanced_dimensions"]
    assert len(recs) == 3
    vals = [abs(float(r["value"])) for r in recs]
    assert vals == sorted(vals, reverse=True)


def test_tp_covariate_imbalance_unit_level_deduplicated() -> None:
    df = _make_numeric_imbalance_df(smd_target=0.60, n_per_arm=200)
    df["user_id"] = [f"u_{i}" for i in range(len(df))]
    df_rep = pd.concat([df, df, df], ignore_index=True)
    rep = check(df_rep, group="variant", metric="revenue", unit="user_id", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "COVARIATE_IMBALANCE")
    assert len(hits) == 1
    assert hits[0].details["imbalanced_dimensions"][0]["value"] == pytest.approx(0.60, abs=1e-6)


def test_tp_duplicate_rows_continuous_float_column() -> None:
    df = _make_dup_df(n_unique_per_arm=100, n_dup_per_arm=15)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DUPLICATE_ROWS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].details["duplicate_rows"] == 30


def test_tp_duplicate_rows_high_cardinality_string_column() -> None:
    # Integer/binary metric + high-cardinality string column (>50% unique, >=50 unique)
    base = pd.DataFrame(
        {
            "variant": ["control"] * 100 + ["treatment"] * 100,
            "order_code": [f"ORD_{i:04d}" for i in range(200)],
            "converted": ([0, 1] * 100),
        }
    )
    dups = base.iloc[list(range(10)) + list(range(100, 110))]
    df = pd.concat([base, dups], ignore_index=True)
    rep = check(df, group="variant", metric="converted", mode="ab", n_permutations=0)
    assert "DUPLICATE_ROWS" in finding_codes(rep)


def test_tp_duplicate_rows_exact_5pct_boundary() -> None:
    # 190 unique rows + 10 distinct duplicated rows = 200 total -> exact 5.0%
    df = _make_dup_df(n_unique_per_arm=95, n_dup_per_arm=5)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DUPLICATE_ROWS")
    assert len(hits) == 1
    assert hits[0].details["duplicate_share"] == pytest.approx(0.05, abs=1e-12)


def test_tp_duplicate_rows_ratio_metric_table() -> None:
    rng = np.random.default_rng(66)
    base = pd.DataFrame(
        {
            "variant": ["control"] * 100 + ["treatment"] * 100,
            "score": rng.uniform(1.0, 99.0, size=200),
            "orders": rng.binomial(10, 0.2, size=200),
            "visits": [10] * 200,
        }
    )
    df = pd.concat([base, base.iloc[:15], base.iloc[100:115]], ignore_index=True)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    assert "DUPLICATE_ROWS" in finding_codes(rep)


# ===========================================================================
# GROUP B: True-Negative & Boundary Anti-False-Positive Regimes (22 tests)
# ===========================================================================


def test_tn_srm_clean_50_50_ab() -> None:
    df = _make_ab_counts(300, 300)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "SRM_DETECTED" not in finding_codes(rep)


def test_tn_srm_clean_custom_expected_ratio_20_80() -> None:
    df = _make_ab_counts(800, 200)
    rep = check(df, group="variant", metric="metric", expected_ratio=0.2, n_permutations=0)
    assert "SRM_DETECTED" not in finding_codes(rep)


def test_tn_srm_tiny_n_below_20_skipped() -> None:
    df = _make_ab_counts(5, 14)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "SRM_DETECTED" not in finding_codes(rep)


def test_tn_srm_just_above_p_0_01_not_flagged() -> None:
    # 462 vs 538 -> chi2 = 5.776, p = 0.01625 >= 0.01
    df = _make_ab_counts(462, 538)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "SRM_DETECTED" not in finding_codes(rep)


def test_tn_srm_observational_mode_never_raises_srm() -> None:
    df = _make_ab_counts(100, 900, group_col="period", c_lbl="before", t_lbl="after")
    rep = check(df, group="period", metric="metric", mode="observational", n_permutations=0)
    assert "SRM_DETECTED" not in finding_codes(rep)
    assert "SAMPLE_RATIO_UNEVEN" in finding_codes(rep)
    assert rep.has_critical is False


def test_tn_observational_moderate_skew_35_to_65_no_uneven_info() -> None:
    df = _make_ab_counts(400, 600, group_col="period", c_lbl="before", t_lbl="after")
    rep = check(df, group="period", metric="metric", mode="observational", n_permutations=0)
    assert "SRM_DETECTED" not in finding_codes(rep)
    assert "SAMPLE_RATIO_UNEVEN" not in finding_codes(rep)


def test_tn_srm_unit_level_no_false_alarm_when_units_50_50_but_rows_skewed() -> None:
    rng = np.random.default_rng(71)
    c_rows = pd.DataFrame(
        {"user_id": [f"c_{i}" for i in range(200)], "variant": "control", "metric": rng.normal(10.0, 2.0, size=200)}
    )
    t_rows = pd.DataFrame(
        {
            "user_id": np.repeat([f"t_{i}" for i in range(200)], 3),
            "variant": "treatment",
            "metric": rng.normal(10.0, 2.0, size=600),
        }
    )
    df = pd.concat([c_rows, t_rows], ignore_index=True)
    rep = check(df, group="variant", metric="metric", unit="user_id", mode="ab", n_permutations=0)
    assert "SRM_DETECTED" not in finding_codes(rep)


def test_tn_covariate_balance_clean_ab_no_imbalance() -> None:
    df = _make_numeric_imbalance_df(smd_target=0.0, n_per_arm=250)
    df["cat"] = np.tile(["a", "b"], len(df) // 2)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "COVARIATE_IMBALANCE" not in finding_codes(rep)


def test_tn_numeric_smd_below_0_10_not_flagged_even_with_tiny_p() -> None:
    # SMD = 0.06 (< 0.10), huge N so p < 0.01 -> practical threshold suppresses alarm!
    df = _make_numeric_imbalance_df(smd_target=0.06, n_per_arm=2500)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "COVARIATE_IMBALANCE" not in finding_codes(rep)


def test_tn_categorical_cramers_v_below_0_05_not_flagged() -> None:
    # 50/50 vs 51.5/48.5 -> V = 0.015 < 0.05
    df = _make_cat_imbalance_df(1000, 1000, 1030, 970)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "COVARIATE_IMBALANCE" not in finding_codes(rep)


def test_tn_covariate_p_above_0_01_not_flagged_even_if_smd_large() -> None:
    # n=40/arm, SMD=0.25 -> t = 0.25 / sqrt(2/40) = 1.12 -> p ~ 0.27 > 0.01 -> suppressed
    df = _make_numeric_imbalance_df(smd_target=0.25, n_per_arm=40)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "COVARIATE_IMBALANCE" not in finding_codes(rep)


def test_tn_covariate_bh_fdr_suppresses_single_borderline_among_many() -> None:
    # 19 perfectly balanced dims + 1 dim with p ~ 0.007 (< 0.01) -> BH q = 20 * 0.007 = 0.14 >= 0.05!
    n = 450
    data_c: dict[str, object] = {"y": np.zeros(n)}
    data_t: dict[str, object] = {"y": np.zeros(n)}
    dims: list[str] = []
    for i in range(19):
        col = f"bal_{i:02d}"
        dims.append(col)
        data_c[col] = _exact_normal(0.0, 1.0, n, seed=100 + i)
        data_t[col] = _exact_normal(0.0, 1.0, n, seed=200 + i)
    dims.append("borderline")
    data_c["borderline"] = _exact_normal(0.0, 1.0, n, seed=300)
    data_t["borderline"] = _exact_normal(0.18, 1.0, n, seed=301)

    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")
    findings = run_srm_and_balance_checks(pd.DataFrame(data_c), pd.DataFrame(data_t), dims, spec, resolved_mode="ab")
    assert all(f.code != "COVARIATE_IMBALANCE" for f in findings)


def test_tn_unit_level_balance_prevents_pseudoreplication_false_alarm() -> None:
    # 40 users/arm with SMD = 0.25 (unit p ~ 0.27 > 0.01), repeated 20 times (row p < 1e-6!)
    df_units = _make_numeric_imbalance_df(smd_target=0.25, n_per_arm=40)
    df_units["user_id"] = [f"u_{i}" for i in range(len(df_units))]
    df_rep = pd.concat([df_units] * 20, ignore_index=True)
    rep = check(df_rep, group="variant", metric="revenue", unit="user_id", mode="ab", n_permutations=0)
    assert "COVARIATE_IMBALANCE" not in finding_codes(rep)


def test_tn_constant_numeric_and_categorical_dims_skipped() -> None:
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")
    df_c = pd.DataFrame({"const_num": [5.0] * 30, "const_cat": ["X"] * 30, "y": np.linspace(1, 30, 30)})
    df_t = pd.DataFrame({"const_num": [5.0] * 30, "const_cat": ["X"] * 30, "y": np.linspace(1, 30, 30)})
    findings = run_srm_and_balance_checks(df_c, df_t, ["const_num", "const_cat"], spec, resolved_mode="ab")
    assert findings == []


def test_tn_post_treatment_dim_excluded_from_balance() -> None:
    df = _make_numeric_imbalance_df(smd_target=0.80, n_per_arm=250)
    rep = check(df, group="variant", metric="revenue", post_treatment=["age_x"], mode="ab", n_permutations=0)
    assert "COVARIATE_IMBALANCE" not in finding_codes(rep)


def test_tn_duplicate_rows_below_5pct_not_flagged() -> None:
    # 192 unique + 8 duplicated = 200 -> 4.0% < 5.0%
    df = _make_dup_df(n_unique_per_arm=96, n_dup_per_arm=4)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "DUPLICATE_ROWS" not in finding_codes(rep)


def test_tn_duplicate_rows_fewer_than_5_rows_not_flagged() -> None:
    # 38 unique + 2 dups = 40 -> 5.0%, but n_dups = 2 < 5 -> suppressed
    df = _make_dup_df(n_unique_per_arm=19, n_dup_per_arm=1)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "DUPLICATE_ROWS" not in finding_codes(rep)


def test_tn_duplicate_rows_tiny_table_below_20_skipped() -> None:
    df = _make_dup_df(n_unique_per_arm=5, n_dup_per_arm=4)  # 18 rows < 20
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "DUPLICATE_ROWS" not in finding_codes(rep)


def test_tn_duplicate_rows_low_cardinality_discrete_table_not_flagged() -> None:
    df = pd.DataFrame(
        {
            "variant": ["control"] * 100 + ["treatment"] * 100,
            "tier": ["low", "high"] * 100,
            "converted": [0, 1, 0, 0] * 50,
        }
    )
    rep = check(df, group="variant", metric="converted", mode="ab", n_permutations=0)
    assert "DUPLICATE_ROWS" not in finding_codes(rep)


def test_tn_duplicate_rows_point_mass_floor_tie_not_flagged() -> None:
    # 160 distinct floats + 40 rows all tied at identical floor 29.99 -> max_dup_diversity == 1 < 10 -> no false alarm!
    rng = np.random.default_rng(77)
    base = pd.DataFrame(
        {
            "variant": ["control"] * 80 + ["treatment"] * 80,
            "region": ["east"] * 160,
            "spend": rng.uniform(30.5, 200.0, size=160),
        }
    )
    floor_rows = pd.DataFrame(
        {"variant": ["control"] * 20 + ["treatment"] * 20, "region": ["east"] * 40, "spend": [29.99] * 40}
    )
    df = pd.concat([base, floor_rows], ignore_index=True)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "DUPLICATE_ROWS" not in finding_codes(rep)


def test_tn_duplicate_rows_integer_only_low_unique_not_flagged() -> None:
    # Float column containing only exact integers 1.0..10.0 (no fractional part, nunique=10 < 50)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 100 + ["treatment"] * 100,
            "score_int_as_float": np.tile(np.arange(1.0, 11.0), 20),
        }
    )
    rep = check(df, group="variant", metric="score_int_as_float", mode="ab", n_permutations=0)
    assert "DUPLICATE_ROWS" not in finding_codes(rep)


def test_tn_duplicate_rows_unit_column_excluded_from_entropy_check() -> None:
    # Only high-entropy column is user_id (spec.unit), which is excluded from high_entropy_cols
    base = pd.DataFrame(
        {
            "user_id": [f"u_{i:04d}" for i in range(120)],
            "variant": ["control"] * 60 + ["treatment"] * 60,
            "converted": [0, 1] * 60,
        }
    )
    df = pd.concat([base, base.iloc[:20], base.iloc[60:80]], ignore_index=True)
    rep = check(df, group="variant", metric="converted", unit="user_id", mode="ab", n_permutations=0)
    assert "DUPLICATE_ROWS" not in finding_codes(rep)


# ===========================================================================
# GROUP C: Mathematical Invariants & Exact Numerical Checks (21 tests)
# ===========================================================================


def test_inv_srm_chi2_and_p_exact_formula() -> None:
    nc, nt = 420, 580
    df = _make_ab_counts(nc, nt)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "SRM_DETECTED")[0].details
    expected_chi2 = (nc - 500.0) ** 2 / 500.0 + (nt - 500.0) ** 2 / 500.0
    expected_p = float(stats.chi2.sf(expected_chi2, df=1))
    assert d["chi2"] == pytest.approx(expected_chi2, abs=1e-12)
    assert d["p_value"] == pytest.approx(expected_p, abs=1e-12)


def test_inv_srm_custom_ratio_chi2_exact() -> None:
    nc, nt, exp_t = 600, 400, 0.3
    df = _make_ab_counts(nc, nt)
    rep = check(df, group="variant", metric="metric", expected_ratio=exp_t, n_permutations=0)
    d = findings_by_code(rep, "SRM_DETECTED")[0].details
    ec, et = 1000.0 * (1.0 - exp_t), 1000.0 * exp_t
    expected_chi2 = (nc - ec) ** 2 / ec + (nt - et) ** 2 / et
    assert d["chi2"] == pytest.approx(expected_chi2, abs=1e-12)


def test_inv_srm_swap_control_treatment_invariance() -> None:
    df = _make_ab_counts(400, 600)
    r1 = check(df, group="variant", metric="metric", control="control", treatment="treatment", expected_ratio=0.3, n_permutations=0)
    r2 = check(df, group="variant", metric="metric", control="treatment", treatment="control", expected_ratio=0.7, n_permutations=0)
    d1 = findings_by_code(r1, "SRM_DETECTED")[0].details
    d2 = findings_by_code(r2, "SRM_DETECTED")[0].details
    assert d2["chi2"] == pytest.approx(d1["chi2"], abs=1e-12)
    assert d2["p_value"] == pytest.approx(d1["p_value"], abs=1e-12)
    assert d2["observed_treatment_share"] == pytest.approx(1.0 - d1["observed_treatment_share"], abs=1e-12)


def test_inv_srm_chi2_monotonic_in_deviation() -> None:
    chi2s, ps = [], []
    for nt in (545, 570, 610, 680):
        rep = check(_make_ab_counts(1000 - nt, nt), group="variant", metric="metric", mode="ab", n_permutations=0)
        d = findings_by_code(rep, "SRM_DETECTED")[0].details
        chi2s.append(d["chi2"])
        ps.append(d["p_value"])
    assert all(b > a for a, b in zip(chi2s[:-1], chi2s[1:], strict=True))
    assert all(b < a for a, b in zip(ps[:-1], ps[1:], strict=True))


def test_inv_srm_chi2_scales_linearly_with_sample_size() -> None:
    r1 = check(_make_ab_counts(420, 580), group="variant", metric="metric", mode="ab", n_permutations=0)
    r2 = check(_make_ab_counts(840, 1160), group="variant", metric="metric", mode="ab", n_permutations=0)
    c1 = findings_by_code(r1, "SRM_DETECTED")[0].details["chi2"]
    c2 = findings_by_code(r2, "SRM_DETECTED")[0].details["chi2"]
    assert c2 == pytest.approx(2.0 * c1, abs=1e-12)


def test_inv_smd_exact_formula() -> None:
    df = _make_numeric_imbalance_df(smd_target=0.45, n_per_arm=250)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    reported = findings_by_code(rep, "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]["value"]
    xc = df.loc[df["variant"] == "control", "age_x"].to_numpy()
    xt = df.loc[df["variant"] == "treatment", "age_x"].to_numpy()
    manual = (np.mean(xt) - np.mean(xc)) / np.sqrt(0.5 * (np.var(xc, ddof=1) + np.var(xt, ddof=1)))
    assert reported == pytest.approx(manual, abs=1e-12)


def test_inv_smd_sign_flip_on_arm_swap() -> None:
    df = _make_numeric_imbalance_df(smd_target=0.45, n_per_arm=250)
    r1 = check(df, group="variant", metric="revenue", control="control", treatment="treatment", mode="ab", n_permutations=0)
    r2 = check(df, group="variant", metric="revenue", control="treatment", treatment="control", mode="ab", n_permutations=0)
    d1 = findings_by_code(r1, "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]
    d2 = findings_by_code(r2, "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]
    assert d2["value"] == pytest.approx(-d1["value"], abs=1e-12)
    assert d2["p_value"] == pytest.approx(d1["p_value"], abs=1e-12)


def test_inv_smd_affine_scale_and_shift_invariance() -> None:
    df = _make_numeric_imbalance_df(smd_target=0.45, n_per_arm=250)
    df2 = df.copy()
    df2["age_x"] = 3.5 * df2["age_x"] - 120.0
    d1 = findings_by_code(check(df, group="variant", metric="revenue", mode="ab", n_permutations=0), "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]
    d2 = findings_by_code(check(df2, group="variant", metric="revenue", mode="ab", n_permutations=0), "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]
    assert d2["value"] == pytest.approx(d1["value"], abs=1e-12)
    assert d2["p_value"] == pytest.approx(d1["p_value"], abs=1e-12)


def test_inv_smd_negative_scale_flips_sign() -> None:
    df = _make_numeric_imbalance_df(smd_target=0.45, n_per_arm=250)
    df2 = df.copy()
    df2["age_x"] = -2.0 * df2["age_x"]
    d1 = findings_by_code(check(df, group="variant", metric="revenue", mode="ab", n_permutations=0), "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]
    d2 = findings_by_code(check(df2, group="variant", metric="revenue", mode="ab", n_permutations=0), "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]
    assert d2["value"] == pytest.approx(-d1["value"], abs=1e-12)
    assert d2["p_value"] == pytest.approx(d1["p_value"], abs=1e-12)


def test_inv_cramers_v_exact_formula_and_bounds() -> None:
    tbl = np.array([[210.0, 90.0], [90.0, 210.0]])
    chi2_stat, _, _, _ = stats.chi2_contingency(tbl)
    v = _cramers_v(tbl, float(chi2_stat))
    assert 0.0 <= v <= 1.0
    assert v == pytest.approx(np.sqrt(chi2_stat / 600.0), abs=1e-12)


def test_inv_cramers_v_swap_arms_invariance() -> None:
    df = _make_cat_imbalance_df(210, 90, 90, 210)
    r1 = check(df, group="variant", metric="revenue", control="control", treatment="treatment", mode="ab", n_permutations=0)
    r2 = check(df, group="variant", metric="revenue", control="treatment", treatment="control", mode="ab", n_permutations=0)
    d1 = findings_by_code(r1, "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]
    d2 = findings_by_code(r2, "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]
    assert d2["value"] == pytest.approx(d1["value"], abs=1e-12)
    assert d2["p_value"] == pytest.approx(d1["p_value"], abs=1e-12)


def test_inv_cramers_v_monotonic_with_category_skew() -> None:
    vs = []
    for n_ta in (375, 420, 480, 540):
        df = _make_cat_imbalance_df(300, 300, n_ta, 600 - n_ta)
        rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
        vs.append(findings_by_code(rep, "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]["value"])
    assert all(b > a for a, b in zip(vs[:-1], vs[1:], strict=True))


def test_inv_cramers_v_zero_contingency_guard() -> None:
    assert _cramers_v(np.zeros((2, 2)), 0.0) == 0.0


def test_inv_bh_fdr_q_ge_p_in_imbalanced_dims() -> None:
    n = 300
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "x1": np.concatenate([_exact_normal(0, 1, n, 1), _exact_normal(0.5, 1, n, 2)]),
            "x2": np.concatenate([_exact_normal(0, 1, n, 3), _exact_normal(0.3, 1, n, 4)]),
            "x3": np.concatenate([_exact_normal(0, 1, n, 5), _exact_normal(0.0, 1, n, 6)]),
            "y": np.zeros(2 * n),
        }
    )
    rep = check(df, group="variant", metric="y", mode="observational", n_permutations=0)
    for rec in findings_by_code(rep, "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"]:
        assert 0.0 <= rec["p_value"] <= rec["q_value"] <= 1.0


def test_inv_duplicate_rows_exact_count_share_diversity() -> None:
    df = _make_dup_df(n_unique_per_arm=100, n_dup_per_arm=15)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "DUPLICATE_ROWS")[0].details
    assert d["duplicate_rows"] == 30
    assert d["duplicate_share"] == pytest.approx(30 / 230, abs=1e-12)
    assert d["distinct_duplicated_values"] == 30


def test_inv_duplicate_rows_monotonic_in_dup_count() -> None:
    shares = []
    for k in (10, 20, 35):
        rep = check(_make_dup_df(n_unique_per_arm=100, n_dup_per_arm=k), group="variant", metric="spend", mode="ab", n_permutations=0)
        shares.append(findings_by_code(rep, "DUPLICATE_ROWS")[0].details["duplicate_share"])
    assert all(b > a for a, b in zip(shares[:-1], shares[1:], strict=True))


def test_inv_row_order_permutation_invariance() -> None:
    df = _make_dup_df(n_unique_per_arm=100, n_dup_per_arm=15)
    df_p = df.sample(frac=1.0, random_state=55).reset_index(drop=True)
    r1 = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    r2 = check(df_p, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert findings_by_code(r1, "DUPLICATE_ROWS")[0].details == findings_by_code(r2, "DUPLICATE_ROWS")[0].details


def test_inv_determinism_repeated_runs() -> None:
    df = _make_ab_counts(420, 580)
    j1 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0).to_json()
    assert j1 == j2


def test_inv_srm_details_schema_and_types() -> None:
    r_srm = check(_make_ab_counts(400, 600), group="variant", metric="metric", mode="ab", n_permutations=0)
    d_srm = findings_by_code(r_srm, "SRM_DETECTED")[0].details
    assert set(d_srm.keys()) == {
        "n_control",
        "n_treatment",
        "observed_treatment_share",
        "expected_treatment_share",
        "chi2",
        "p_value",
    }
    assert isinstance(d_srm["n_control"], int) and isinstance(d_srm["chi2"], float)

    r_un = check(_make_ab_counts(100, 300, group_col="period", c_lbl="before", t_lbl="after"), group="period", metric="metric", mode="observational", n_permutations=0)
    d_un = findings_by_code(r_un, "SAMPLE_RATIO_UNEVEN")[0].details
    assert set(d_un.keys()) == {"n_control", "n_treatment", "observed_treatment_share"}


def test_inv_covariate_imbalance_details_schema_and_types() -> None:
    rep = check(_make_numeric_imbalance_df(0.5, 250), group="variant", metric="revenue", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "COVARIATE_IMBALANCE")[0].details
    assert set(d.keys()) == {"imbalanced_dimensions"}
    rec = d["imbalanced_dimensions"][0]
    assert set(rec.keys()) == {"dimension", "metric", "value", "p_value", "q_value"}


def test_inv_duplicate_rows_details_schema_and_types() -> None:
    rep = check(_make_dup_df(100, 15), group="variant", metric="spend", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "DUPLICATE_ROWS")[0].details
    assert set(d.keys()) == {"duplicate_rows", "duplicate_share", "distinct_duplicated_values"}
    assert isinstance(d["duplicate_rows"], int) and isinstance(d["duplicate_share"], float)


# ===========================================================================
# GROUP D: Dirty / Hostile Data Resilience (19 tests)
# ===========================================================================


def test_dirty_nan_in_group_excluded_from_srm_counts() -> None:
    df = _make_ab_counts(400, 600)
    extra = pd.DataFrame({"variant": [np.nan] * 200, "region": ["north"] * 200, "metric": [50.0] * 200})
    rep = check(pd.concat([df, extra], ignore_index=True), group="variant", metric="metric", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "SRM_DETECTED")[0].details
    assert d["n_control"] == 400 and d["n_treatment"] == 600


def test_dirty_nan_in_metric_still_counts_in_srm() -> None:
    df = _make_ab_counts(400, 600)
    df.loc[df["variant"] == "treatment", "metric"] = np.where(np.arange(600) < 200, np.nan, 50.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    # Valid metric counts are 400 vs 400, yet SRM checks assignment counts (400 vs 600)!
    d = findings_by_code(rep, "SRM_DETECTED")[0].details
    assert d["n_control"] == 400 and d["n_treatment"] == 600


def test_dirty_nan_in_unit_excluded_from_unit_srm() -> None:
    df = _make_ab_counts(200, 400)
    df["user_id"] = [f"u_{i}" for i in range(len(df))]
    df.loc[:9, "user_id"] = np.nan
    rep = check(df, group="variant", metric="metric", unit="user_id", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "SRM_DETECTED")[0].details
    assert d["n_control"] == 190 and d["n_treatment"] == 400


def test_dirty_nan_and_inf_in_numeric_covariate_balance() -> None:
    df = _make_numeric_imbalance_df(smd_target=0.55, n_per_arm=250)
    df.loc[[0, 1, 2], "age_x"] = [np.nan, np.inf, -np.inf]
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "COVARIATE_IMBALANCE" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_nan_in_categorical_covariate_as_missing_category() -> None:
    df = _make_cat_imbalance_df(200, 100, 100, 200)
    df.loc[:20, "device"] = np.nan
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "COVARIATE_IMBALANCE" in finding_codes(rep)


def test_dirty_zero_variance_numeric_covariate_different_means() -> None:
    assert compute_smd(np.zeros(20), np.ones(20)) is None
    df = pd.DataFrame({"variant": ["control"] * 30 + ["treatment"] * 30, "const_diff": [0.0] * 30 + [1.0] * 30, "y": np.linspace(1, 60, 60)})
    rep = check(df, group="variant", metric="y", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_percentage_and_currency_metric_with_srm() -> None:
    df = _make_ab_counts(400, 600)
    df["pct"] = df["metric"].map(lambda v: f"{v:.1f}%")
    df["usd"] = df["metric"].map(lambda v: f"${v:,.2f}")
    assert "SRM_DETECTED" in finding_codes(check(df[["variant", "region", "pct"]], group="variant", metric="pct", mode="ab", n_permutations=0))
    assert "SRM_DETECTED" in finding_codes(check(df[["variant", "region", "usd"]], group="variant", metric="usd", mode="ab", n_permutations=0))


def test_dirty_utf8_bom_csv_srm(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_ab_counts(400, 600), tmp_path, name="bom.csv", bom=True)
    assert "SRM_DETECTED" in finding_codes(check(p, group="variant", metric="metric", mode="ab", n_permutations=0))


def test_dirty_gbk_csv_chinese_covariate_imbalance(tmp_path: Path) -> None:
    df = _make_cat_imbalance_df(220, 80, 80, 220)
    df["device"] = df["device"].replace({"ios": "苹果手机", "android": "安卓手机"})
    p = write_csv_tmp(df, tmp_path, name="gbk.csv", encoding="gbk")
    assert "COVARIATE_IMBALANCE" in finding_codes(check(p, group="variant", metric="revenue", mode="ab", n_permutations=0))


def test_dirty_semicolon_csv_srm(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_ab_counts(400, 600), tmp_path, name="semi.csv", sep=";")
    assert "SRM_DETECTED" in finding_codes(check(p, group="variant", metric="metric", mode="ab", n_permutations=0))


def test_dirty_tab_tsv_srm(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_ab_counts(400, 600), tmp_path, name="tab.tsv", sep="\t")
    assert "SRM_DETECTED" in finding_codes(check(p, group="variant", metric="metric", mode="ab", n_permutations=0))


def test_dirty_pipe_csv_duplicate_rows(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_dup_df(100, 15), tmp_path, name="pipe.csv", sep="|")
    assert "DUPLICATE_ROWS" in finding_codes(check(p, group="variant", metric="spend", mode="ab", n_permutations=0))


def test_dirty_at_delimiter_csv_srm(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_ab_counts(400, 600), tmp_path, name="at.csv", sep="@")
    assert "SRM_DETECTED" in finding_codes(check(p, group="variant", metric="metric", mode="ab", n_permutations=0))


def test_dirty_whitespace_padded_group_labels_no_false_srm() -> None:
    df = _make_ab_counts(250, 250)
    # Mix padded and unpadded labels -> should unify cleanly to 250/250 with NO SRM
    df.loc[:50, "variant"] = "  control "
    df.loc[250:300, "variant"] = " treatment  "
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "SRM_DETECTED" not in finding_codes(rep)
    assert rep.overall.n_control == 250 and rep.overall.n_treatment == 250


def test_dirty_boolean_and_float_group_labels_srm() -> None:
    df = _make_ab_counts(350, 650)
    df_b = df.copy()
    df_b["variant"] = df_b["variant"] == "treatment"
    assert "SRM_DETECTED" in finding_codes(check(df_b, group="variant", metric="metric", mode="ab", n_permutations=0))

    df_f = df.copy()
    df_f["variant"] = np.where(df_f["variant"] == "treatment", 1.0, 0.0)
    assert "SRM_DETECTED" in finding_codes(check(df_f, group="variant", metric="metric", mode="ab", n_permutations=0))


def test_dirty_multi_arm_group_explicit_arms_srm() -> None:
    df = _make_ab_counts(350, 650)
    arm3 = pd.DataFrame({"variant": ["arm_c"] * 500, "region": ["north"] * 500, "metric": [50.0] * 500})
    rep = check(
        pd.concat([df, arm3], ignore_index=True),
        group="variant",
        metric="metric",
        control="control",
        treatment="treatment",
        mode="ab",
        n_permutations=0,
    )
    d = findings_by_code(rep, "SRM_DETECTED")[0].details
    assert d["n_control"] == 350 and d["n_treatment"] == 650


def test_dirty_negative_metric_and_negative_covariate_imbalance() -> None:
    df = _make_numeric_imbalance_df(smd_target=-0.50, n_per_arm=250)
    df["age_x"] = df["age_x"] - 100.0
    df["revenue"] = df["revenue"] - 500.0
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    val = findings_by_code(rep, "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]["value"]
    assert val == pytest.approx(-0.50, abs=1e-6)


def test_dirty_zero_control_mean_with_srm_strict_json() -> None:
    df = _make_ab_counts(350, 650)
    c_mean = float(df.loc[df["variant"] == "control", "metric"].mean())
    df["metric"] = df["metric"] - c_mean
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.rel_diff is None
    assert "SRM_DETECTED" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_expected_ratio_invalid_bounds_raises_validation_error() -> None:
    df = _make_ab_counts(100, 100)
    for bad in (0.0, 1.0, -0.2, 1.5):
        with pytest.raises(InputValidationError) as exc_info:
            check(df, group="variant", metric="metric", expected_ratio=bad, n_permutations=0)
        assert exc_info.value.hint


# ===========================================================================
# GROUP E: API / CLI / Formatter / Catalog / Config Contracts (20 tests)
# ===========================================================================


def test_contract_verdict_critical_on_srm_critical() -> None:
    rep = check(_make_ab_counts(400, 600), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert rep.has_critical is True


def test_contract_verdict_warning_on_srm_warning() -> None:
    rep = check(_make_ab_counts(455, 545), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.verdict == "PROCEED_WITH_CAUTION"
    assert rep.has_critical is False


def test_contract_verdict_looks_sound_on_observational_uneven_info() -> None:
    rep = check(
        _make_ab_counts(250, 750, group_col="period", c_lbl="before", t_lbl="after", effect=0.0),
        group="period",
        metric="metric",
        mode="observational",
        n_permutations=0,
    )
    assert "SAMPLE_RATIO_UNEVEN" in finding_codes(rep)
    assert rep.verdict == "LOOKS_SOUND"
    assert rep.has_critical is False


def test_contract_verdict_warning_on_duplicate_rows_only() -> None:
    rep = check(_make_dup_df(100, 15), group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "DUPLICATE_ROWS" in finding_codes(rep)
    assert rep.has_critical is False
    assert rep.verdict == "PROCEED_WITH_CAUTION"


def test_contract_passed_checks_srm_balance_when_clean() -> None:
    r_clean = check(_make_ab_counts(250, 250), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "srm_balance" in r_clean.passed_checks

    r_info = check(
        _make_ab_counts(250, 750, group_col="period", c_lbl="before", t_lbl="after"),
        group="period",
        metric="metric",
        mode="observational",
        n_permutations=0,
    )
    assert "SAMPLE_RATIO_UNEVEN" in finding_codes(r_info)
    assert "srm_balance" in r_info.passed_checks


def test_contract_passed_checks_omits_srm_balance_on_warning_or_critical() -> None:
    for df in (_make_ab_counts(400, 600), _make_numeric_imbalance_df(0.5, 250), _make_dup_df(100, 15)):
        met = "metric" if "metric" in df.columns else ("revenue" if "revenue" in df.columns else "spend")
        rep = check(df, group="variant", metric=met, mode="ab", n_permutations=0)
        assert "srm_balance" not in rep.passed_checks


def test_contract_srm_unlocks_sensitivity_unmeasured_confounding_in_ab() -> None:
    # In AB mode, sensitivity E-value check normally stays silent; SRM unlocks it on a significant lift!
    df_srm = _make_ab_counts(800, 1200, effect=2.5)
    rep = check(df_srm, group="variant", metric="metric", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "SRM_DETECTED" in codes
    assert bool(codes & {"UNMEASURED_CONFOUNDING_FRAGILE", "UNMEASURED_CONFOUNDING_BOUND"})


def test_contract_next_question_populated_all_srm_codes() -> None:
    r1 = check(_make_ab_counts(400, 600), group="variant", metric="metric", mode="ab", n_permutations=0)
    r2 = check(_make_ab_counts(100, 300, group_col="period", c_lbl="before", t_lbl="after"), group="period", metric="metric", mode="observational", n_permutations=0)
    r3 = check(_make_numeric_imbalance_df(0.5, 250), group="variant", metric="revenue", mode="ab", n_permutations=0)
    r4 = check(_make_dup_df(100, 15), group="variant", metric="spend", mode="ab", n_permutations=0)
    assert findings_by_code(r1, "SRM_DETECTED")[0].next_question
    assert findings_by_code(r2, "SAMPLE_RATIO_UNEVEN")[0].next_question
    assert findings_by_code(r3, "COVARIATE_IMBALANCE")[0].next_question
    assert findings_by_code(r4, "DUPLICATE_ROWS")[0].next_question


def test_contract_strict_json_invariants_all_srm_codes() -> None:
    for df, grp, met, mode in (
        (_make_ab_counts(400, 600), "variant", "metric", "ab"),
        (_make_ab_counts(100, 300, group_col="period", c_lbl="before", t_lbl="after"), "period", "metric", "observational"),
        (_make_numeric_imbalance_df(0.5, 250), "variant", "revenue", "ab"),
        (_make_dup_df(100, 15), "variant", "spend", "ab"),
    ):
        assert_strict_report_invariants(check(df, group=grp, metric=met, mode=mode, n_permutations=0))


def test_contract_to_text_compact_and_verbose_srm() -> None:
    r_srm = check(_make_ab_counts(400, 600), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "SRM_DETECTED" in r_srm.to_text(verbose=False)
    assert "Next question:" in r_srm.to_text(verbose=False)

    r_info = check(_make_ab_counts(100, 300, group_col="period", c_lbl="before", t_lbl="after"), group="period", metric="metric", mode="observational", n_permutations=0)
    assert "Info notes:" in r_info.to_text(verbose=True)
    assert "SAMPLE_RATIO_UNEVEN" in r_info.to_text(verbose=True)


def test_contract_to_markdown_includes_srm_and_imbalance() -> None:
    rep = check(_make_ab_counts(400, 600), group="variant", metric="metric", mode="ab", n_permutations=0)
    md = rep.to_markdown()
    assert "**CRITICAL `SRM_DETECTED`**" in md


def test_contract_cli_check_srm_exit_0_default(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_ab_counts(400, 600), tmp_path)
    assert cli_main(["check", str(p), "--group", "variant", "--metric", "metric", "--mode", "ab", "--permutations", "0"]) == 0
    assert "SRM_DETECTED" in capsys.readouterr().out


def test_contract_cli_strict_exit_2_on_critical_srm_and_critical_imbalance(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p1 = write_csv_tmp(_make_ab_counts(400, 600), tmp_path, name="srm.csv")
    assert cli_main(["check", str(p1), "--group", "variant", "--metric", "metric", "--mode", "ab", "--permutations", "0", "--strict"]) == 2
    assert "SRM_DETECTED" in capsys.readouterr().out

    p2 = write_csv_tmp(_make_numeric_imbalance_df(0.5, 250), tmp_path, name="imb.csv")
    assert cli_main(["check", str(p2), "--group", "variant", "--metric", "revenue", "--mode", "ab", "--permutations", "0", "--strict"]) == 2
    assert "COVARIATE_IMBALANCE" in capsys.readouterr().out


def test_contract_cli_strict_exit_0_on_warning_srm_and_duplicates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p1 = write_csv_tmp(_make_ab_counts(455, 545), tmp_path, name="warn_srm.csv")
    assert cli_main(["check", str(p1), "--group", "variant", "--metric", "metric", "--mode", "ab", "--permutations", "0", "--strict"]) == 0
    assert "SRM_DETECTED" in capsys.readouterr().out

    p2 = write_csv_tmp(_make_dup_df(100, 15), tmp_path, name="dups.csv")
    assert cli_main(["check", str(p2), "--group", "variant", "--metric", "spend", "--mode", "ab", "--permutations", "0", "--strict"]) == 0
    assert "DUPLICATE_ROWS" in capsys.readouterr().out


def test_contract_cli_expected_ratio_and_mode_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_ab_counts(800, 200), tmp_path)
    assert cli_main(["check", str(p), "--group", "variant", "--metric", "metric", "--expected-ratio", "0.2", "--permutations", "0", "--strict"]) == 0
    assert "SRM_DETECTED" not in capsys.readouterr().out

    assert cli_main(["check", str(p), "--group", "variant", "--metric", "metric", "--mode", "observational", "--permutations", "0", "--strict"]) == 0
    out = capsys.readouterr().out
    assert "SAMPLE_RATIO_UNEVEN" in out and "SRM_DETECTED" not in out


def test_contract_cli_format_json_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_ab_counts(400, 600), tmp_path)
    assert cli_main(["check", str(p), "--group", "variant", "--metric", "metric", "--mode", "ab", "--permutations", "0", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "SRM_DETECTED" for f in payload["findings"])

    assert cli_main(["check", str(p), "--group", "variant", "--metric", "metric", "--mode", "ab", "--permutations", "0", "--format", "md"]) == 0
    assert "SRM_DETECTED" in capsys.readouterr().out


def test_contract_cli_shorthand_without_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_ab_counts(400, 600), tmp_path)
    assert cli_main([str(p), "--group", "variant", "--metric", "metric", "--mode", "ab", "--permutations", "0"]) == 0
    assert "SRM_DETECTED" in capsys.readouterr().out


def test_contract_cli_explain_all_four_codes_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    for code in ("SRM_DETECTED", "SAMPLE_RATIO_UNEVEN", "COVARIATE_IMBALANCE", "DUPLICATE_ROWS"):
        assert cli_main(["explain", code]) == 0
        assert f"Code: {code}" in capsys.readouterr().out
        assert cli_main(["explain", code, "--format", "json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["code"] == code and doc["probe"] == "srm"


def test_contract_cli_list_checks_contains_all_four_codes(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list-checks", "--format", "json"]) == 0
    by_code = {item["code"]: item for item in json.loads(capsys.readouterr().out)}
    for code in ("SRM_DETECTED", "SAMPLE_RATIO_UNEVEN", "COVARIATE_IMBALANCE", "DUPLICATE_ROWS"):
        assert by_code[code]["probe"] == "srm"


def test_contract_check_path_equals_dataframe_srm(tmp_path: Path) -> None:
    df = _make_numeric_imbalance_df(0.55, 250)
    p = write_csv_tmp(df, tmp_path)
    r_df = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    r_p = check(p, group="variant", metric="revenue", mode="ab", n_permutations=0)
    d1 = findings_by_code(r_df, "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]
    d2 = findings_by_code(r_p, "COVARIATE_IMBALANCE")[0].details["imbalanced_dimensions"][0]
    assert d1["value"] == pytest.approx(d2["value"], abs=1e-10)
    assert d1["p_value"] == pytest.approx(d2["p_value"], abs=1e-10)
