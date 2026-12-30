"""Problem P06: Differential Attrition / Survivorship Missingness test suite.

Covers ``src/causallint/checks/missing.py`` (``DIFF_MISSINGNESS``, ``HIGH_MISSINGNESS``),
analytical two-proportion z-test cross-checks, boundary conditions, dirty-data resilience,
and API/CLI/formatter/catalog contracts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causallint import InputValidationError, Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks.missing import run_missingness_check
from causallint.cli import main
from causallint.stats import two_proportion_z_test
from causallint.types import MetricKind, MetricSpec
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_missing_df(
    n_c: int,
    n_t: int,
    k_miss_c: int,
    k_miss_t: int,
    *,
    binary: bool = False,
    seed: int = 101,
    group_col: str = "variant",
    metric_col: str = "metric",
    c_label: str = "control",
    t_label: str = "treatment",
) -> pd.DataFrame:
    """Create a deterministic dataset with exact missing counts in each arm."""
    rng = np.random.default_rng(seed)
    if binary:
        yc = rng.binomial(1, 0.30, size=n_c).astype(float)
        yt = rng.binomial(1, 0.30, size=n_t).astype(float)
    else:
        yc = rng.normal(50.0, 8.0, size=n_c)
        yt = rng.normal(50.0, 8.0, size=n_t)
    if k_miss_c > 0:
        yc[:k_miss_c] = np.nan
    if k_miss_t > 0:
        yt[:k_miss_t] = np.nan
    return pd.DataFrame(
        {
            group_col: [c_label] * n_c + [t_label] * n_t,
            metric_col: np.concatenate([yc, yt]),
        }
    )


def _make_ratio_missing_df(
    n_c: int,
    n_t: int,
    k_num_c: int,
    k_num_t: int,
    k_den_c: int,
    k_den_t: int,
    *,
    seed: int = 202,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dc = rng.integers(1, 10, size=n_c).astype(float)
    dt = rng.integers(1, 10, size=n_t).astype(float)
    nc = rng.binomial(dc.astype(int), 0.25).astype(float)
    nt = rng.binomial(dt.astype(int), 0.25).astype(float)
    if k_num_c > 0:
        nc[:k_num_c] = np.nan
    if k_num_t > 0:
        nt[:k_num_t] = np.nan
    if k_den_c > 0:
        dc[-k_den_c:] = np.nan
    if k_den_t > 0:
        dt[-k_den_t:] = np.nan
    return pd.DataFrame(
        {
            "variant": ["control"] * n_c + ["treatment"] * n_t,
            "orders": np.concatenate([nc, nt]),
            "visits": np.concatenate([dc, dt]),
        }
    )


# =============================================================================
# Section 1: True-Positive Detection Regimes (26 tests)
# =============================================================================


def test_tp_critical_diff_missingness_treatment_higher_continuous() -> None:
    df = _make_missing_df(500, 500, 10, 75)  # 2% vs 15%
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].dimension == "metric"


def test_tp_critical_diff_missingness_control_higher_continuous() -> None:
    df = _make_missing_df(500, 500, 90, 10)  # 18% vs 2%
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["missing_rate_control"] > hits[0].details["missing_rate_treatment"]


def test_tp_critical_diff_missingness_binary_metric() -> None:
    df = _make_missing_df(500, 500, 5, 60, binary=True)  # 1% vs 12%
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert rep.metric_spec.kind is MetricKind.BINARY


def test_tp_critical_diff_missingness_ratio_numerator_only() -> None:
    df = _make_ratio_missing_df(400, 400, 8, 60, 0, 0)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].dimension == "orders"


def test_tp_critical_diff_missingness_ratio_denominator_only() -> None:
    df = _make_ratio_missing_df(400, 400, 0, 0, 4, 48)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].dimension == "visits"


def test_tp_critical_diff_missingness_ratio_both_num_and_den() -> None:
    df = _make_ratio_missing_df(400, 400, 4, 52, 48, 4)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 2
    assert {h.dimension for h in hits} == {"orders", "visits"}
    assert all(h.severity is Severity.CRITICAL for h in hits)


def test_tp_critical_exact_threshold_5pp_large_n() -> None:
    df = _make_missing_df(1000, 1000, 50, 100)  # exactly 5.0% vs 10.0% -> diff = 0.05
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert pytest.approx(hits[0].details["abs_diff"], abs=1e-12) == 0.05


def test_tp_critical_survivorship_bias_selective_low_value_dropout() -> None:
    rng = np.random.default_rng(303)
    yc = rng.normal(50.0, 10.0, size=600)
    yt = rng.normal(50.0, 10.0, size=600)
    # MNAR: bottom 20% of treatment rows drop out, creating fake positive lift
    cutoff = float(np.quantile(yt, 0.20))
    yt[yt <= cutoff] = np.nan
    df = pd.DataFrame({"variant": ["control"] * 600 + ["treatment"] * 600, "metric": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.abs_diff > 2.0
    assert rep.overall.p_value < 0.001
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1 and hits[0].severity is Severity.CRITICAL
    assert rep.verdict == "DO_NOT_TRUST_YET"


def test_tp_critical_complete_zero_vs_50pct_dropout() -> None:
    df = _make_missing_df(200, 200, 0, 100)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["missing_rate_control"] == 0.0
    assert hits[0].details["missing_rate_treatment"] == 0.5


def test_tp_critical_extreme_attrition_90pct_vs_10pct() -> None:
    df = _make_missing_df(200, 200, 20, 180)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert pytest.approx(hits[0].details["abs_diff"], abs=1e-12) == 0.80


def test_tp_warning_diff_missingness_moderate_2_5pp_large_n() -> None:
    df = _make_missing_df(2000, 2000, 40, 90)  # 2.0% vs 4.5% -> diff=2.5pp, p<0.0001
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].details["p_value"] < 0.01


def test_tp_warning_diff_missingness_just_below_5pp_cutoff() -> None:
    df = _make_missing_df(1000, 1000, 50, 98)  # 5.0% vs 9.8% -> diff=4.8pp < 5pp
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING


def test_tp_warning_diff_missingness_just_above_1pp_huge_n() -> None:
    df = _make_missing_df(5000, 5000, 50, 110)  # 1.0% vs 2.2% -> diff=1.2pp, p<1e-5
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING


def test_tp_warning_diff_missingness_control_higher_3pp() -> None:
    df = _make_missing_df(1500, 1500, 90, 45)  # 6% vs 3%
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert pytest.approx(hits[0].details["abs_diff"], abs=1e-12) == 0.03


def test_tp_warning_diff_missingness_binary_metric() -> None:
    df = _make_missing_df(1500, 1500, 30, 75, binary=True)  # 2% vs 5% -> diff=3pp
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING


def test_tp_warning_diff_missingness_ratio_numerator() -> None:
    df = _make_ratio_missing_df(1500, 1500, 45, 90, 0, 0)  # 3% vs 6%
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].dimension == "orders"


def test_tp_warning_diff_missingness_ratio_denominator() -> None:
    df = _make_ratio_missing_df(1500, 1500, 0, 0, 30, 75)  # 2% vs 5%
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].dimension == "visits"


def test_tp_high_missingness_balanced_25pct_continuous() -> None:
    df = _make_missing_df(400, 400, 100, 100)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    hits = findings_by_code(rep, "HIGH_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert pytest.approx(hits[0].details["overall_missing_rate"], abs=1e-12) == 0.25


def test_tp_high_missingness_balanced_50pct_binary() -> None:
    df = _make_missing_df(300, 300, 150, 150, binary=True)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "HIGH_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert pytest.approx(hits[0].details["overall_missing_rate"], abs=1e-12) == 0.50


def test_tp_high_missingness_exact_20pct_boundary() -> None:
    df = _make_missing_df(250, 250, 50, 50)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "HIGH_MISSINGNESS")
    assert len(hits) == 1
    assert pytest.approx(hits[0].details["overall_missing_rate"], abs=1e-12) == 0.20


def test_tp_high_missingness_ratio_numerator_only() -> None:
    df = _make_ratio_missing_df(300, 300, 90, 90, 0, 0)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "HIGH_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].dimension == "orders"


def test_tp_high_missingness_ratio_denominator_only() -> None:
    df = _make_ratio_missing_df(300, 300, 0, 0, 90, 90)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "HIGH_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].dimension == "visits"


def test_tp_ratio_mixed_diff_missingness_on_num_and_high_missingness_on_den() -> None:
    df = _make_ratio_missing_df(400, 400, 4, 60, 120, 120)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    diff_hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    high_hits = findings_by_code(rep, "HIGH_MISSINGNESS")
    assert len(diff_hits) == 1 and diff_hits[0].dimension == "orders"
    assert len(high_hits) == 1 and high_hits[0].dimension == "visits"


def test_tp_high_missingness_small_n_under_10_per_arm_skips_diff_emits_high() -> None:
    df = _make_missing_df(8, 8, 0, 6)  # 0% vs 75%, overall=37.5%, n<10
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    hits = findings_by_code(rep, "HIGH_MISSINGNESS")
    assert len(hits) == 1
    assert pytest.approx(hits[0].details["overall_missing_rate"], abs=1e-12) == 0.375


def test_tp_critical_diff_missingness_suppresses_high_missingness_same_col() -> None:
    df = _make_missing_df(400, 400, 40, 160)  # 10% vs 40%, overall=25%
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tp_warning_diff_missingness_suppresses_high_missingness_same_col() -> None:
    df = _make_missing_df(3000, 3000, 660, 780)  # 22% vs 26%, diff=4pp, p<0.001, overall=24%
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1 and hits[0].severity is Severity.WARNING
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


# =============================================================================
# Section 2: True-Negative & Boundary Anti-False-Positive Regimes (20 tests)
# =============================================================================


def test_tn_zero_missing_continuous_clean() -> None:
    df = _make_missing_df(300, 300, 0, 0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)
    assert "missing" in rep.passed_checks


def test_tn_zero_missing_binary_clean() -> None:
    df = _make_missing_df(300, 300, 0, 0, binary=True)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)
    assert "missing" in rep.passed_checks


def test_tn_zero_missing_ratio_clean() -> None:
    df = _make_ratio_missing_df(300, 300, 0, 0, 0, 0)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_balanced_5pct_missing_no_alarm() -> None:
    df = _make_missing_df(400, 400, 20, 20)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)
    assert "missing" in rep.passed_checks


def test_tn_balanced_19_5pct_just_below_20pct_threshold() -> None:
    df = _make_missing_df(200, 200, 39, 39)  # 19.5%
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)


def test_tn_tiny_diff_below_1pp_ignored_even_with_huge_n_tiny_p() -> None:
    # 1.0% vs 1.8% -> diff = 0.008 < 0.01 even though p < 1e-4 with n=8000/arm
    df = _make_missing_df(8000, 8000, 80, 144)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "missing" in rep.passed_checks


def test_tn_diff_above_5pp_but_p_above_001_small_n() -> None:
    # 3/30 (10%) vs 5/30 (16.7%) -> diff=6.7pp, but z-test p ≈ 0.45 >= 0.01
    df = _make_missing_df(30, 30, 3, 5)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_p_between_001_and_005_not_flagged_because_cutoff_is_001() -> None:
    # 10/200 (5.0%) vs 21/200 (10.5%) -> p ≈ 0.0398 (in [0.01, 0.05))
    df = _make_missing_df(200, 200, 10, 21)
    p_check = two_proportion_z_test(
        df.loc[df["variant"] == "control", "metric"].isna().to_numpy(dtype=float),
        df.loc[df["variant"] == "treatment", "metric"].isna().to_numpy(dtype=float),
    ).p_value
    assert 0.01 < p_check < 0.05
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)


def test_tn_small_n_9_per_arm_low_overall_skips_diff_and_no_high() -> None:
    df = _make_missing_df(9, 9, 0, 2)  # 0% vs 22.2%, overall=11.1%
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_asymmetric_n_9_vs_100_skips_diff_check() -> None:
    df = _make_missing_df(9, 100, 0, 15)  # len(miss_c) < 10, overall=15/109=13.8%
    rep = check(df, group="variant", metric="metric", mode="observational", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_missing_in_covariate_column_not_target_metric() -> None:
    df = _make_missing_df(300, 300, 0, 0)
    cov = np.array(["A", "B"] * 300, dtype=object)
    cov[300:450] = None  # 50% missing in covariate for treatment only
    df["region"] = cov
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_missing_in_unused_extra_column_ignored() -> None:
    df = _make_missing_df(200, 200, 0, 0)
    df["notes"] = [np.nan] * 360 + ["ok"] * 40
    rep = check(df, group="variant", metric="metric", dims=[], mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_missing_in_unit_column_only_metric_complete() -> None:
    df = _make_missing_df(200, 200, 0, 0)
    uids = [f"u_{i}" for i in range(400)]
    for i in range(200, 260):
        uids[i] = None  # type: ignore[assignment]
    df["user_id"] = uids
    rep = check(df, group="variant", metric="metric", unit="user_id", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_missing_in_pre_metric_not_target() -> None:
    df = _make_missing_df(250, 250, 0, 0)
    rng = np.random.default_rng(14)
    pre = rng.normal(45.0, 5.0, size=500)
    pre[250:375] = np.nan
    df["pre_y"] = pre
    rep = check(df, group="variant", metric="metric", pre_metric="pre_y", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_unequal_arm_sizes_same_missing_rate_observational() -> None:
    df = _make_missing_df(200, 800, 20, 80)  # both 10%
    rep = check(df, group="variant", metric="metric", mode="observational", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_zero_values_not_confused_with_missing() -> None:
    yc = np.array([0.0] * 180 + [10.0] * 20)
    yt = np.array([0.0] * 180 + [10.0] * 20)
    df = pd.DataFrame({"variant": ["control"] * 200 + ["treatment"] * 200, "metric": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_empty_dataframe_direct_probe_safe() -> None:
    empty = pd.DataFrame({"metric": pd.Series([], dtype=float)})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="metric")
    assert run_missingness_check(empty, empty, spec) == []


def test_tn_mcar_random_missingness_10pct_clean_seed() -> None:
    rng = np.random.default_rng(77)
    n = 400
    yc = rng.normal(10.0, 2.0, size=n)
    yt = rng.normal(10.0, 2.0, size=n)
    yc[rng.random(n) < 0.10] = np.nan
    yt[rng.random(n) < 0.10] = np.nan
    df = pd.DataFrame({"variant": ["control"] * n + ["treatment"] * n, "metric": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_ratio_balanced_15pct_missing_both_cols() -> None:
    df = _make_ratio_missing_df(300, 300, 45, 45, 45, 45)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_tn_exact_10_rows_per_arm_balanced_clean() -> None:
    df = _make_missing_df(10, 10, 1, 1)  # 10% vs 10%
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


# =============================================================================
# Section 3: Mathematical Invariants & Exact Numerical Cross-Checks (20 tests)
# =============================================================================


def test_math_exact_missing_rates_and_abs_diff_in_details() -> None:
    df = _make_missing_df(400, 500, 12, 95)  # 0.03 vs 0.19
    rep = check(df, group="variant", metric="metric", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "DIFF_MISSINGNESS")[0].details
    assert pytest.approx(d["missing_rate_control"], abs=1e-12) == 12 / 400
    assert pytest.approx(d["missing_rate_treatment"], abs=1e-12) == 95 / 500
    assert pytest.approx(d["abs_diff"], abs=1e-12) == abs(95 / 500 - 12 / 400)


def test_math_p_value_matches_analytical_two_proportion_z_test() -> None:
    nc, nt, kc, kt = 400, 500, 16, 75
    df = _make_missing_df(nc, nt, kc, kt)
    rep = check(df, group="variant", metric="metric", mode="observational", n_permutations=0)
    p_obs = findings_by_code(rep, "DIFF_MISSINGNESS")[0].details["p_value"]

    pc, pt = kc / nc, kt / nt
    p_pool = (kc + kt) / (nc + nt)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / nc + 1.0 / nt))
    p_expected = float(2.0 * stats.norm.sf(abs(pt - pc) / se_pool))
    assert pytest.approx(p_obs, rel=1e-9, abs=1e-12) == p_expected


def test_math_p_value_matches_stats_two_proportion_z_test_directly() -> None:
    df = _make_missing_df(350, 450, 7, 54)
    rep = check(df, group="variant", metric="metric", mode="observational", n_permutations=0)
    p_obs = findings_by_code(rep, "DIFF_MISSINGNESS")[0].details["p_value"]
    ref = two_proportion_z_test(
        df.loc[df["variant"] == "control", "metric"].isna().to_numpy(dtype=float),
        df.loc[df["variant"] == "treatment", "metric"].isna().to_numpy(dtype=float),
    )
    assert pytest.approx(p_obs, abs=1e-15) == ref.p_value


def test_math_high_missingness_exact_pooled_rate_unequal_arms() -> None:
    # Control: 100 rows, 20 missing (20%); Treatment: 300 rows, 72 missing (24%) -> diff=4pp, p≈0.41 >= 0.01
    # Pooled overall = 92/400 = 0.23 (unweighted avg would be 0.22)
    df = _make_missing_df(100, 300, 20, 72)
    rep = check(df, group="variant", metric="metric", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "HIGH_MISSINGNESS")
    assert len(hits) == 1
    assert pytest.approx(hits[0].details["overall_missing_rate"], abs=1e-12) == 92 / 400


def test_math_arm_swap_symmetry_preserves_diff_pvalue_severity() -> None:
    df = _make_missing_df(400, 500, 12, 85)
    r1 = check(df, group="variant", metric="metric", control="control", treatment="treatment", mode="observational", n_permutations=0)
    r2 = check(df, group="variant", metric="metric", control="treatment", treatment="control", mode="observational", n_permutations=0)
    f1 = findings_by_code(r1, "DIFF_MISSINGNESS")[0]
    f2 = findings_by_code(r2, "DIFF_MISSINGNESS")[0]
    assert f1.severity is f2.severity
    assert pytest.approx(f1.details["abs_diff"], abs=1e-12) == f2.details["abs_diff"]
    assert pytest.approx(f1.details["p_value"], abs=1e-12) == f2.details["p_value"]
    assert pytest.approx(f1.details["missing_rate_control"], abs=1e-12) == f2.details["missing_rate_treatment"]
    assert pytest.approx(f1.details["missing_rate_treatment"], abs=1e-12) == f2.details["missing_rate_control"]


def test_math_row_shuffle_invariance() -> None:
    df = _make_missing_df(300, 300, 9, 51)
    df_shuf = df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    r1 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    r2 = check(df_shuf, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert findings_by_code(r1, "DIFF_MISSINGNESS")[0].details == findings_by_code(r2, "DIFF_MISSINGNESS")[0].details


def test_math_metric_scale_invariance() -> None:
    df = _make_missing_df(300, 300, 6, 48)
    df_scaled = df.copy()
    df_scaled["metric"] = df_scaled["metric"] * 1e5
    r1 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    r2 = check(df_scaled, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert findings_by_code(r1, "DIFF_MISSINGNESS")[0].details == findings_by_code(r2, "DIFF_MISSINGNESS")[0].details


def test_math_metric_shift_invariance() -> None:
    df = _make_missing_df(300, 300, 6, 48)
    df_shifted = df.copy()
    df_shifted["metric"] = df_shifted["metric"] - 1000.0
    r1 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    r2 = check(df_shifted, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert findings_by_code(r1, "DIFF_MISSINGNESS")[0].details == findings_by_code(r2, "DIFF_MISSINGNESS")[0].details


def test_math_monotonicity_increasing_gap_decreases_p_value() -> None:
    p_vals = []
    for k_t in (40, 60, 90, 140):
        df = _make_missing_df(500, 500, 10, k_t)
        rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
        p_vals.append(findings_by_code(rep, "DIFF_MISSINGNESS")[0].details["p_value"])
    assert p_vals[0] > p_vals[1] > p_vals[2] > p_vals[3]


def test_math_monotonicity_increasing_n_decreases_p_value() -> None:
    p_vals = []
    for n_arm in (500, 1000, 2500):
        df = _make_missing_df(n_arm, n_arm, int(0.02 * n_arm), int(0.06 * n_arm))
        rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
        p_vals.append(findings_by_code(rep, "DIFF_MISSINGNESS")[0].details["p_value"])
    assert p_vals[0] > p_vals[1] > p_vals[2]


def test_math_monotonicity_severity_escalation_none_warn_crit() -> None:
    r_none = check(_make_missing_df(2000, 2000, 40, 50), group="variant", metric="metric", mode="ab", n_permutations=0)
    r_warn = check(_make_missing_df(2000, 2000, 40, 100), group="variant", metric="metric", mode="ab", n_permutations=0)
    r_crit = check(_make_missing_df(2000, 2000, 40, 160), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert not findings_by_code(r_none, "DIFF_MISSINGNESS")
    assert findings_by_code(r_warn, "DIFF_MISSINGNESS")[0].severity is Severity.WARNING
    assert findings_by_code(r_crit, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_math_details_bounds_rates_and_p_in_unit_interval() -> None:
    df = _make_missing_df(400, 400, 12, 80)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "DIFF_MISSINGNESS")[0].details
    for key in ("missing_rate_control", "missing_rate_treatment", "abs_diff", "p_value"):
        val = d[key]
        assert np.isfinite(val)
        assert 0.0 <= val <= 1.0


def test_math_determinism_repeated_calls_identical_json() -> None:
    df = _make_missing_df(300, 300, 9, 45)
    j1 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0).to_json()
    assert j1 == j2


def test_math_complete_case_overall_n_matches_non_missing_count() -> None:
    df = _make_missing_df(300, 300, 15, 60)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.n_control == 285
    assert rep.overall.n_treatment == 240


def test_math_ratio_marginal_missing_rates_exact_with_overlapping_nans() -> None:
    df = _make_ratio_missing_df(200, 200, 10, 40, 10, 50)
    # Force partial overlap in treatment rows 0..9
    df.loc[df.index[200:210], "visits"] = np.nan
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    by_dim = {f.dimension: f for f in findings_by_code(rep, "DIFF_MISSINGNESS")}
    assert pytest.approx(by_dim["orders"].details["missing_rate_treatment"], abs=1e-12) == 40 / 200
    assert pytest.approx(by_dim["visits"].details["missing_rate_treatment"], abs=1e-12) == 60 / 200


def test_math_direct_probe_single_vs_ratio_spec() -> None:
    df = _make_ratio_missing_df(200, 200, 5, 40, 5, 40)
    df_c = df.loc[df["variant"] == "control"]
    df_t = df.loc[df["variant"] == "treatment"]
    f_cont = run_missingness_check(df_c, df_t, MetricSpec(kind=MetricKind.CONTINUOUS, metric="orders"))
    f_rat = run_missingness_check(df_c, df_t, MetricSpec(kind=MetricKind.RATIO, numerator="orders", denominator="visits"))
    assert len(f_cont) == 1
    assert len(f_rat) == 2


def test_math_direct_probe_n_exact_10_vs_9_boundary() -> None:
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="metric")
    df10 = _make_missing_df(10, 10, 0, 8)
    f10 = run_missingness_check(df10.iloc[:10], df10.iloc[10:], spec)
    assert len(f10) == 1 and f10[0].code == "DIFF_MISSINGNESS" and f10[0].severity is Severity.CRITICAL

    df9 = _make_missing_df(9, 9, 0, 8)
    f9 = run_missingness_check(df9.iloc[:9], df9.iloc[9:], spec)
    assert len(f9) == 1 and f9[0].code == "HIGH_MISSINGNESS"


def test_math_overall_miss_exact_20pct_vs_19_5pct_direct() -> None:
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="metric")
    df20 = _make_missing_df(100, 100, 20, 20)
    df195 = _make_missing_df(100, 100, 19, 20)
    assert [f.code for f in run_missingness_check(df20.iloc[:100], df20.iloc[100:], spec)] == ["HIGH_MISSINGNESS"]
    assert run_missingness_check(df195.iloc[:100], df195.iloc[100:], spec) == []


def test_math_ratio_overall_n_drops_union_of_num_den_nans() -> None:
    df = _make_ratio_missing_df(200, 200, 10, 10, 10, 10)  # disjoint: first 10 num, last 10 den
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    assert rep.overall.n_control == 180
    assert rep.overall.n_treatment == 180


def test_math_check_field_and_dimension_contract() -> None:
    df = _make_missing_df(300, 300, 6, 48, metric_col="rev_usd")
    rep = check(df, group="variant", metric="rev_usd", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "DIFF_MISSINGNESS")[0]
    assert f.check == "missing"
    assert f.dimension == "rev_usd"
    assert f.details["column"] == "rev_usd"


# =============================================================================
# Section 4: Dirty / Hostile Data Resilience (20 tests)
# =============================================================================


def test_dirty_inf_and_neg_inf_cleaned_to_nan_trigger_diff_missingness() -> None:
    df = _make_missing_df(300, 300, 0, 0)
    df.loc[df.index[300:325], "metric"] = np.inf
    df.loc[df.index[325:350], "metric"] = -np.inf
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert any("infinite" in w.lower() for w in rep.warnings_meta)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1 and hits[0].severity is Severity.CRITICAL


def test_dirty_string_na_tokens_trigger_diff_missingness() -> None:
    rng = np.random.default_rng(404)
    yc = [f"{v:.2f}" for v in rng.normal(20.0, 3.0, size=250)]
    yt = [f"{v:.2f}" for v in rng.normal(20.0, 3.0, size=250)]
    tokens = ["NA", "N/A", "null", "None", "-", ""]
    for i in range(42):
        yt[i] = tokens[i % len(tokens)]
    df = pd.DataFrame({"variant": ["control"] * 250 + ["treatment"] * 250, "metric": yc + yt})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1 and hits[0].severity is Severity.CRITICAL


def test_dirty_unparseable_garbage_strings_coerced_to_nan_trigger_diff_missingness() -> None:
    rng = np.random.default_rng(405)
    yc = [f"{v:.2f}" for v in rng.normal(20.0, 3.0, size=250)]
    yt = [f"{v:.2f}" for v in rng.normal(20.0, 3.0, size=250)]
    for i in range(40):
        yt[i] = "ERR_TIMEOUT" if i % 2 == 0 else "unknown"
    df = pd.DataFrame({"variant": ["control"] * 250 + ["treatment"] * 250, "metric": yc + yt})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert any("coerced" in w.lower() for w in rep.warnings_meta)
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_currency_strings_with_diff_missingness() -> None:
    yc = ["$1,234.50"] * 200
    yt = ["$1,234.50"] * 160 + ["N/A"] * 40
    df = pd.DataFrame({"variant": ["control"] * 200 + ["treatment"] * 200, "spend": yc + yt})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert pytest.approx(rep.overall.control_value, abs=1e-6) == 1234.50
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_percentage_strings_with_diff_missingness() -> None:
    yc = ["12.5%"] * 200
    yt = ["12.5%"] * 165 + [""] * 35
    df = pd.DataFrame({"variant": ["control"] * 200 + ["treatment"] * 200, "ctr": yc + yt})
    rep = check(df, group="variant", metric="ctr", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert pytest.approx(rep.overall.control_value, abs=1e-6) == 0.125
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_utf8_bom_csv_missingness(tmp_path: Path) -> None:
    df = _make_missing_df(250, 250, 5, 45)
    p = write_csv_tmp(df, tmp_path, name="bom.csv", bom=True)
    rep = check(p, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_gbk_encoded_csv_with_chinese_cols(tmp_path: Path) -> None:
    df = _make_missing_df(250, 250, 5, 45, group_col="分组", metric_col="收入", c_label="对照组", t_label="实验组")
    p = write_csv_tmp(df, tmp_path, name="gbk.csv", encoding="gbk")
    rep = check(p, group="分组", metric="收入", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].dimension == "收入"


def test_dirty_semicolon_delimiter_csv_missingness(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_missing_df(250, 250, 5, 45), tmp_path, name="semi.csv", sep=";")
    rep = check(p, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_tab_delimiter_tsv_missingness(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_missing_df(250, 250, 5, 45), tmp_path, name="tab.tsv", sep="\t")
    rep = check(p, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_pipe_delimiter_csv_missingness(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_missing_df(250, 250, 5, 45), tmp_path, name="pipe.csv", sep="|")
    rep = check(p, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_at_delimiter_csv_missingness(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_missing_df(250, 250, 5, 45), tmp_path, name="at.csv", sep="@")
    rep = check(p, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_whitespace_headers_and_group_values(tmp_path: Path) -> None:
    lines = [" variant , metric "]
    for i in range(200):
        lines.append(f" control , {10.0 + (i % 5)} ")
    for i in range(200):
        val = "" if i < 40 else f"{10.0 + (i % 5)}"
        lines.append(f" treatment , {val} ")
    p = tmp_path / "ws.csv"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = check(p, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_boolean_group_column_missingness() -> None:
    rng = np.random.default_rng(412)
    yc = rng.normal(10.0, 2.0, size=250)
    yt = rng.normal(10.0, 2.0, size=250)
    yt[:45] = np.nan
    df = pd.DataFrame({"is_treated": [False] * 250 + [True] * 250, "metric": np.concatenate([yc, yt])})
    rep = check(df, group="is_treated", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_float_group_column_missingness() -> None:
    rng = np.random.default_rng(413)
    yc = rng.normal(10.0, 2.0, size=250)
    yt = rng.normal(10.0, 2.0, size=250)
    yt[:45] = np.nan
    df = pd.DataFrame({"arm": [0.0] * 250 + [1.0] * 250, "metric": np.concatenate([yc, yt])})
    rep = check(df, group="arm", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_multi_arm_explicit_control_treatment_ignores_third_arm() -> None:
    rng = np.random.default_rng(414)
    ya = rng.normal(10.0, 2.0, size=200)
    yb = rng.normal(10.0, 2.0, size=200)
    yb[:180] = np.nan  # 90% missing in unselected arm_b
    yc = rng.normal(10.0, 2.0, size=200)
    df = pd.DataFrame(
        {"arm": ["arm_a"] * 200 + ["arm_b"] * 200 + ["arm_c"] * 200, "metric": np.concatenate([ya, yb, yc])}
    )
    r_clean = check(df, group="arm", metric="metric", control="arm_a", treatment="arm_c", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(r_clean)

    r_bad = check(df, group="arm", metric="metric", control="arm_a", treatment="arm_b", mode="ab", n_permutations=0)
    assert findings_by_code(r_bad, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_null_group_rows_dropped_before_missingness() -> None:
    df = _make_missing_df(200, 200, 4, 4)
    extra = pd.DataFrame({"variant": [None] * 150, "metric": [np.nan] * 150})
    df_full = pd.concat([df, extra], ignore_index=True)
    rep = check(df_full, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "DIFF_MISSINGNESS" not in finding_codes(rep)
    assert "HIGH_MISSINGNESS" not in finding_codes(rep)


def test_dirty_all_nan_metric_both_arms_high_missingness_no_crash() -> None:
    df = pd.DataFrame({"variant": ["control"] * 100 + ["treatment"] * 100, "metric": [np.nan] * 200})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    assert parsed["overall"]["control_value"] is None
    hits = findings_by_code(rep, "HIGH_MISSINGNESS")
    assert len(hits) == 1
    assert hits[0].details["overall_missing_rate"] == 1.0


def test_dirty_all_nan_treatment_only_critical_diff_no_crash() -> None:
    df = _make_missing_df(100, 100, 0, 100)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    assert parsed["overall"]["treatment_value"] is None
    hits = findings_by_code(rep, "DIFF_MISSINGNESS")
    assert len(hits) == 1 and hits[0].severity is Severity.CRITICAL


def test_dirty_negative_metric_values_with_diff_missingness() -> None:
    df = _make_missing_df(250, 250, 5, 45)
    df["metric"] = -abs(df["metric"]) - 100.0
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert rep.overall.control_value < -100.0
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


def test_dirty_exact_zero_control_mean_with_diff_missingness() -> None:
    yc = np.array([-1.0, 1.0] * 100)
    yt = np.array([-1.0, 1.0] * 100)
    yt[:40] = np.nan
    df = pd.DataFrame({"variant": ["control"] * 200 + ["treatment"] * 200, "metric": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    assert parsed["overall"]["rel_diff"] is None
    assert findings_by_code(rep, "DIFF_MISSINGNESS")[0].severity is Severity.CRITICAL


# =============================================================================
# Section 5: API / CLI / Formatter / Catalog / Config Contracts (19 tests)
# =============================================================================


def test_contract_critical_verdict_and_has_critical_true() -> None:
    rep = check(_make_missing_df(400, 400, 4, 60), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert rep.has_critical is True
    assert "missing" not in rep.passed_checks


def test_contract_warning_diff_missingness_verdict_proceed_with_caution() -> None:
    rep = check(_make_missing_df(2000, 2000, 40, 100), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.verdict == "PROCEED_WITH_CAUTION"
    assert rep.has_critical is False
    assert "missing" not in rep.passed_checks


def test_contract_high_missingness_verdict_proceed_with_caution() -> None:
    rep = check(_make_missing_df(400, 400, 100, 100), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.verdict == "PROCEED_WITH_CAUTION"
    assert rep.has_critical is False
    assert "missing" not in rep.passed_checks


def test_contract_clean_passed_checks_contains_missing() -> None:
    rep = check(_make_missing_df(300, 300, 6, 6), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "missing" in rep.passed_checks
    assert rep.verdict == "LOOKS_SOUND"


def test_contract_next_question_and_guardrails_present() -> None:
    r_diff = check(_make_missing_df(400, 400, 4, 60), group="variant", metric="metric", mode="ab", n_permutations=0)
    r_high = check(_make_missing_df(400, 400, 100, 100), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert findings_by_code(r_diff, "DIFF_MISSINGNESS")[0].next_question
    assert findings_by_code(r_high, "HIGH_MISSINGNESS")[0].next_question
    assert len(r_diff.interpretation_guardrails) >= 2
    assert len(r_high.interpretation_guardrails) >= 2


def test_contract_to_dict_and_strict_json_roundtrip() -> None:
    rep = check(_make_missing_df(400, 400, 8, 68), group="variant", metric="metric", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    d_dict = rep.to_dict()
    assert d_dict["verdict"] == parsed["verdict"]
    hit_json = next(f for f in parsed["findings"] if f["code"] == "DIFF_MISSINGNESS")
    assert hit_json["severity"] == "CRITICAL"
    assert hit_json["details"]["column"] == "metric"


def test_contract_to_text_compact_and_verbose() -> None:
    rep = check(_make_missing_df(400, 400, 8, 68), group="variant", metric="metric", mode="ab", n_permutations=0)
    compact = rep.to_text(verbose=False)
    verbose = rep.to_text(verbose=True)
    assert "DIFF_MISSINGNESS" in compact
    assert "Next question:" in compact
    assert "DIFF_MISSINGNESS" in verbose
    assert "Passed check groups:" in verbose


def test_contract_to_markdown_contains_code_and_summary() -> None:
    rep = check(_make_missing_df(400, 400, 8, 68), group="variant", metric="metric", mode="ab", n_permutations=0)
    md = rep.to_markdown()
    assert "### causallint Verdict: `DO_NOT_TRUST_YET`" in md
    assert "**CRITICAL `DIFF_MISSINGNESS`** (`metric`)" in md


def test_contract_cli_exit_0_non_strict_even_on_critical(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_missing_df(400, 400, 8, 68), tmp_path, name="crit.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "metric", "--mode", "ab", "--permutations", "0"])
    assert rc == 0
    assert "DIFF_MISSINGNESS" in capsys.readouterr().out


def test_contract_cli_exit_2_strict_on_critical(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_missing_df(400, 400, 8, 68), tmp_path, name="crit_strict.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "metric", "--mode", "ab", "--permutations", "0", "--strict"])
    assert rc == 2
    assert "DO_NOT_TRUST_YET" in capsys.readouterr().out


def test_contract_cli_exit_0_strict_on_warning_only(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_missing_df(400, 400, 100, 100), tmp_path, name="high_warn.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "metric", "--mode", "ab", "--permutations", "0", "--strict"])
    assert rc == 0
    assert "HIGH_MISSINGNESS" in capsys.readouterr().out


def test_contract_cli_exit_1_on_missing_column(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_missing_df(100, 100, 0, 0), tmp_path, name="badcol.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "metrc", "--permutations", "0"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "Hint:" in err
    with pytest.raises(InputValidationError):
        check(p, group="variant", metric="metrc", n_permutations=0)


def test_contract_cli_format_json_and_md(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_missing_df(400, 400, 8, 68), tmp_path, name="fmt.csv")
    assert main(["check", str(p), "--group", "variant", "--metric", "metric", "--format", "json", "--permutations", "0"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "DIFF_MISSINGNESS" for f in payload["findings"])

    assert main(["check", str(p), "--group", "variant", "--metric", "metric", "--format", "md", "--permutations", "0"]) == 0
    assert "DIFF_MISSINGNESS" in capsys.readouterr().out


def test_contract_cli_explain_diff_missingness_text_and_json(capsys) -> None:
    assert main(["explain", "diff_missingness"]) == 0
    out_txt = capsys.readouterr().out
    assert "DIFF_MISSINGNESS" in out_txt
    assert "probe: missing" in out_txt

    assert main(["explain", "DIFF_MISSINGNESS", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["code"] == "DIFF_MISSINGNESS"
    assert payload["probe"] == "missing"


def test_contract_cli_explain_high_missingness_text_and_json(capsys) -> None:
    assert main(["explain", "HIGH_MISSINGNESS"]) == 0
    assert "HIGH_MISSINGNESS" in capsys.readouterr().out

    assert main(["explain", "HIGH_MISSINGNESS", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["code"] == "HIGH_MISSINGNESS"
    assert payload["probe"] == "missing"


def test_contract_cli_list_checks_includes_missingness_codes(capsys) -> None:
    assert main(["list-checks"]) == 0
    out_txt = capsys.readouterr().out
    assert "DIFF_MISSINGNESS" in out_txt
    assert "HIGH_MISSINGNESS" in out_txt

    assert main(["list-checks", "--format", "json"]) == 0
    items = {d["code"]: d for d in json.loads(capsys.readouterr().out)}
    assert items["DIFF_MISSINGNESS"]["probe"] == "missing"
    assert items["HIGH_MISSINGNESS"]["probe"] == "missing"


def test_contract_catalog_entries_complete() -> None:
    for code in ("DIFF_MISSINGNESS", "HIGH_MISSINGNESS"):
        doc = CHECK_CATALOG[code]
        assert doc.code == code
        assert doc.probe == "missing"
        assert doc.what_it_checks and doc.false_positive_boundary and doc.agent_guidance


def test_contract_check_path_matches_check_dataframe(tmp_path: Path) -> None:
    df = _make_missing_df(300, 300, 6, 48)
    p = write_csv_tmp(df, tmp_path, name="parity.csv")
    r_df = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    r_path = check(p, group="variant", metric="metric", mode="ab", n_permutations=0)
    f_df = findings_by_code(r_df, "DIFF_MISSINGNESS")[0]
    f_path = findings_by_code(r_path, "DIFF_MISSINGNESS")[0]
    assert f_df.severity is f_path.severity
    assert f_df.details == f_path.details


def test_contract_mode_and_alpha_independence_for_missingness() -> None:
    df = _make_missing_df(400, 400, 8, 60)
    r_ab = check(df, group="variant", metric="metric", mode="ab", alpha=0.001, seed=1, n_permutations=0)
    r_obs = check(df, group="variant", metric="metric", mode="observational", alpha=0.10, seed=99, n_permutations=0)
    f_ab = findings_by_code(r_ab, "DIFF_MISSINGNESS")[0]
    f_obs = findings_by_code(r_obs, "DIFF_MISSINGNESS")[0]
    assert f_ab.severity is f_obs.severity is Severity.CRITICAL
    assert f_ab.details == f_obs.details
