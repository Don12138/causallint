"""Problem P20: Immortal Time Bias, Ecological Fallacy & Measurement-Error Attenuation unit test suite.

Covers `src/causallint/checks/structural_bias.py` across true-positive detection regimes,
true-negative / boundary anti-false-positive regimes, exact mathematical invariants,
dirty/hostile data resilience, and API/CLI/Formatter/Catalog contracts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causallint import InputValidationError, Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.cli import main as cli_main
from causallint.stats import compute_smd, welch_t_test
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_immortal_df(
    *,
    n_per_arm: int = 150,
    delayed_share: float = 0.65,
    delay_days: float = 45.0,
    ctrl_followup_mean: float = 80.0,
    trt_followup_mean: float = 130.0,
    followup_sd: float = 25.0,
    min_trt_followup: float | None = None,
    seed: int = 2001,
) -> pd.DataFrame:
    """Create cohort dataset with exposure initiation delay and observation follow-up time."""
    rng = np.random.default_rng(seed)
    n_delayed = int(round(n_per_arm * delayed_share))
    exp_c = np.zeros(n_per_arm, dtype=float)
    exp_t = np.concatenate(
        [
            np.zeros(n_per_arm - n_delayed, dtype=float),
            rng.uniform(delay_days * 0.5, delay_days * 1.5, size=n_delayed),
        ]
    )
    f_c = np.clip(rng.normal(ctrl_followup_mean, followup_sd, size=n_per_arm), 1.0, None)
    f_t = np.clip(rng.normal(trt_followup_mean, followup_sd, size=n_per_arm), 1.0, None)
    if min_trt_followup is not None:
        f_t = np.maximum(f_t, min_trt_followup)
    y_c = 10.0 + rng.normal(0.0, 2.0, size=n_per_arm)
    y_t = 12.0 + rng.normal(0.0, 2.0, size=n_per_arm)
    return pd.DataFrame(
        {
            "group": ["control"] * n_per_arm + ["treatment"] * n_per_arm,
            "exp_time": np.concatenate([exp_c, exp_t]),
            "followup_days": np.concatenate([f_c, f_t]),
            "outcome": np.concatenate([y_c, y_t]),
        }
    )


def _make_ecological_df(
    *,
    n_rows: int = 24,
    count_col: str = "Freq",
    median_val: float = 120.0,
    seed: int = 2002,
) -> pd.DataFrame:
    """Create small pre-aggregated cell/region table with an aggregate count column."""
    rng = np.random.default_rng(seed)
    half = n_rows // 2
    counts = np.clip(rng.normal(median_val, median_val * 0.25, size=n_rows), 10.0, None).round()
    y = 50.0 + np.array([0.0] * half + [4.0] * (n_rows - half)) + rng.normal(0.0, 2.0, size=n_rows)
    return pd.DataFrame(
        {
            "group": ["control"] * half + ["treatment"] * (n_rows - half),
            count_col: counts,
            "outcome": y,
        }
    )


def _make_proxy_df(
    *,
    n_per_arm: int = 150,
    target_corr: float = 0.50,
    true_diff: float = 4.0,
    seed: int = 2003,
) -> pd.DataFrame:
    """Create dataset with outcome and replicate proxy_col having exact target Pearson correlation."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_arm
    grp = np.array(["control"] * n_per_arm + ["treatment"] * n_per_arm)
    y = 20.0 + np.where(grp == "treatment", true_diff, 0.0) + rng.normal(0.0, 5.0, size=n)
    yz = (y - y.mean()) / y.std()
    orth = rng.normal(0.0, 1.0, size=n)
    orth = orth - (np.dot(orth, yz) / np.dot(yz, yz)) * yz
    orth = orth / orth.std()
    proxy = 20.0 + 5.0 * (target_corr * yz + np.sqrt(max(1.0 - target_corr**2, 0.0)) * orth)
    return pd.DataFrame({"variant": grp, "outcome": y, "proxy_y": proxy})


# =============================================================================
# Section A: True-Positive Detection Regimes (28 tests)
# =============================================================================


def test_tp_immortal_exposure_only_ge_50pct_critical() -> None:
    df = _make_immortal_df(delayed_share=0.60, seed=101)
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.dimension == "exp_time"
    assert abs(f.details["treated_delayed_share"] - 0.60) < 0.02


def test_tp_immortal_exposure_only_20_to_49pct_warning() -> None:
    df = _make_immortal_df(delayed_share=0.35, seed=102)
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0]
    assert f.severity is Severity.WARNING
    assert 0.20 <= f.details["treated_delayed_share"] < 0.50


def test_tp_immortal_exposure_30pct_plus_ctrl_early_exit_escalates_critical() -> None:
    # 30% delayed (< 50%), balanced follow-up means (f_smd ~ 0), yet >= 10% controls exit before median delay -> CRITICAL
    df = _make_immortal_df(
        n_per_arm=150,
        delayed_share=0.30,
        delay_days=60.0,
        ctrl_followup_mean=75.0,
        trt_followup_mean=75.0,
        followup_sd=30.0,
        seed=103,
    )
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["control_exit_before_median_delay_share"] >= 0.10


def test_tp_immortal_exposure_30pct_plus_followup_smd_escalates_critical() -> None:
    # 30% delayed, tiny delay_days=2 so ctrl_early_exit == 0, yet followup_smd > 0.30 & p < 0.01 -> CRITICAL
    df = _make_immortal_df(
        n_per_arm=150,
        delayed_share=0.30,
        delay_days=2.0,
        ctrl_followup_mean=100.0,
        trt_followup_mean=130.0,
        followup_sd=20.0,
        seed=104,
    )
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["control_exit_before_median_delay_share"] < 0.10
    assert f.details["followup_smd"] > 0.30


def test_tp_immortal_exposure_30pct_plus_balanced_followup_stays_warning() -> None:
    # 30% delayed, small delay (ctrl_early_exit == 0), balanced follow-up (f_smd ~ 0) -> stays WARNING
    df = _make_immortal_df(
        n_per_arm=150,
        delayed_share=0.30,
        delay_days=5.0,
        ctrl_followup_mean=100.0,
        trt_followup_mean=100.0,
        followup_sd=10.0,
        seed=105,
    )
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0]
    assert f.severity is Severity.WARNING


def test_tp_immortal_followup_only_guaranteed_window_critical() -> None:
    # Follow-up only: f_smd >= 0.50, f_p < 0.001, and min(ft) > q25(fc) -> CRITICAL
    df = _make_immortal_df(
        n_per_arm=150,
        ctrl_followup_mean=80.0,
        trt_followup_mean=130.0,
        followup_sd=25.0,
        min_trt_followup=90.0,
        seed=106,
    )
    rep = check(df, group="group", metric="outcome", followup_time_col="followup_days", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.dimension == "followup_days"
    assert f.details["min_followup_treatment"] > f.details["q25_followup_control"]


def test_tp_immortal_followup_only_high_smd_no_guaranteed_window_warning() -> None:
    # f_smd >= 0.50 and f_p < 0.001, yet min(ft) <= q25(fc) -> WARNING (not CRITICAL)
    df = _make_immortal_df(
        n_per_arm=150,
        ctrl_followup_mean=80.0,
        trt_followup_mean=120.0,
        followup_sd=25.0,
        seed=107,
    )
    # Plant a single early treated observation below control's q25
    df.loc[df["group"] == "treatment", "followup_days"] = df.loc[df["group"] == "treatment", "followup_days"].to_numpy()
    trt_first = df.index[df["group"] == "treatment"][0]
    df.loc[trt_first, "followup_days"] = 2.0
    rep = check(df, group="group", metric="outcome", followup_time_col="followup_days", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["followup_smd"] >= 0.50
    assert f.details["min_followup_treatment"] <= f.details["q25_followup_control"]


def test_tp_immortal_followup_only_moderate_smd_025_to_050_warning() -> None:
    df = _make_immortal_df(
        n_per_arm=300,
        ctrl_followup_mean=100.0,
        trt_followup_mean=109.0,
        followup_sd=25.0,
        seed=108,
    )
    rep = check(df, group="group", metric="outcome", followup_time_col="followup_days", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0]
    assert f.severity is Severity.WARNING
    assert 0.25 <= f.details["followup_smd"] < 0.50


def test_tp_immortal_exposure_below_20pct_falls_through_to_followup() -> None:
    # Only 10% delayed (< 0.20), so Branch 1a skips and falls through to Branch 1b (followup_days)!
    df = _make_immortal_df(
        n_per_arm=150,
        delayed_share=0.10,
        ctrl_followup_mean=70.0,
        trt_followup_mean=130.0,
        followup_sd=20.0,
        min_trt_followup=85.0,
        seed=109,
    )
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0]
    assert f.dimension == "followup_days"
    assert f.severity is Severity.CRITICAL


def test_tp_immortal_ratio_metric_supported() -> None:
    df = _make_immortal_df(delayed_share=0.70, seed=110)
    df["events"] = np.clip(df["outcome"], 1.0, None)
    df["person_yrs"] = 10.0
    rep = check(df, group="group", num="events", den="person_yrs", exposure_time_col="exp_time", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0].severity is Severity.CRITICAL


def test_tp_immortal_binary_survival_outcome() -> None:
    rng = np.random.default_rng(111)
    df = _make_immortal_df(delayed_share=0.75, seed=111)
    df["survived"] = rng.binomial(1, np.where(df["group"] == "treatment", 0.85, 0.55))
    rep = check(df, group="group", metric="survived", exposure_time_col="exp_time", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0].severity is Severity.CRITICAL


def test_tp_ecological_small_table_freq_column_warning() -> None:
    df = _make_ecological_df(n_rows=20, count_col="Freq", median_val=150.0, seed=112)
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "ECOLOGICAL_FALLACY_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.dimension == "Freq"


def test_tp_ecological_case_insensitive_count_column_names() -> None:
    for col in ("Population", "SAMPLE_SIZE", "Weights", "N", "total", "counts", "frequency", "pop"):
        df = _make_ecological_df(n_rows=16, count_col=col, median_val=80.0, seed=113)
        rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
        f = findings_by_code(rep, "ECOLOGICAL_FALLACY_RISK")[0]
        assert f.dimension == col


def test_tp_ecological_exact_boundary_100_rows_median_20() -> None:
    rng = np.random.default_rng(114)
    df = pd.DataFrame(
        {
            "group": ["control"] * 50 + ["treatment"] * 50,
            "count": np.full(100, 20.0),
            "outcome": rng.normal(10.0, 2.0, size=100),
        }
    )
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "ECOLOGICAL_FALLACY_RISK")[0]
    assert f.details["n_rows"] == 100
    assert f.details["median_count"] == 20.0


def test_tp_ecological_binary_metric_with_population_column() -> None:
    df = _make_ecological_df(n_rows=30, count_col="population", median_val=200.0, seed=115)
    df["outcome"] = [0, 1] * 15
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" in finding_codes(rep)


def test_tp_ecological_breaks_after_first_matching_count_column() -> None:
    df = _make_ecological_df(n_rows=20, count_col="count", median_val=100.0, seed=116)
    df["population"] = 500.0
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "ECOLOGICAL_FALLACY_RISK")
    assert len(hits) == 1
    assert hits[0].dimension == "count"


def test_tp_ecological_zero_min_value_still_triggers() -> None:
    df = _make_ecological_df(n_rows=20, count_col="Freq", median_val=100.0, seed=117)
    df.loc[0, "Freq"] = 0.0
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" in finding_codes(rep)


def test_tp_ecological_float_weight_column_triggers() -> None:
    df = _make_ecological_df(n_rows=24, count_col="weight", median_val=55.5, seed=118)
    df["weight"] = df["weight"] + 0.37
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" in finding_codes(rep)


def test_tp_measurement_reliability_lt_060_critical() -> None:
    df = _make_proxy_df(seed=119)
    rep = check(df, group="variant", metric="outcome", reliability=0.45, mode="ab", n_permutations=0)
    f = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["source"] == "user_specified"
    assert abs(f.details["reliability"] - 0.45) < 1e-12


def test_tp_measurement_reliability_060_to_084_warning() -> None:
    df = _make_proxy_df(seed=120)
    rep = check(df, group="variant", metric="outcome", reliability=0.75, mode="ab", n_permutations=0)
    f = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0]
    assert f.severity is Severity.WARNING


def test_tp_measurement_reliability_exact_060_is_warning() -> None:
    df = _make_proxy_df(seed=121)
    rep = check(df, group="variant", metric="outcome", reliability=0.60, mode="ab", n_permutations=0)
    f = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0]
    assert f.severity is Severity.WARNING


def test_tp_measurement_proxy_col_low_corr_critical() -> None:
    df = _make_proxy_df(target_corr=0.40, seed=122)
    rep = check(df, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0]
    assert f.severity is Severity.CRITICAL
    assert f.dimension == "proxy_y"
    assert f.details["source"] == "proxy_corr(proxy_y)"


def test_tp_measurement_proxy_col_moderate_corr_warning() -> None:
    df = _make_proxy_df(target_corr=0.72, seed=123)
    rep = check(df, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0]
    assert f.severity is Severity.WARNING
    assert abs(f.details["reliability"] - 0.72) < 1e-10


def test_tp_measurement_proxy_col_negative_corr_clamped_to_001_critical() -> None:
    df = _make_proxy_df(target_corr=-0.50, seed=124)
    rep = check(df, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0]
    assert f.severity is Severity.CRITICAL
    assert abs(f.details["reliability"] - 0.01) < 1e-12
    assert abs(f.details["attenuation_pct"] - 99.0) < 1e-12


def test_tp_measurement_reliability_works_on_ratio_metric() -> None:
    df = _make_proxy_df(seed=125)
    df["orders"] = np.clip(df["outcome"], 1.0, None)
    df["visits"] = 10.0
    rep = check(df, group="variant", num="orders", den="visits", reliability=0.50, mode="ab", n_permutations=0)
    f = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0]
    assert f.severity is Severity.CRITICAL
    assert f.dimension is None


def test_tp_measurement_reliability_overrides_proxy_col() -> None:
    # Proxy has r=0.98 (clean), yet explicit reliability=0.50 takes precedence and emits CRITICAL!
    df = _make_proxy_df(target_corr=0.98, seed=126)
    rep = check(df, group="variant", metric="outcome", reliability=0.50, proxy_col="proxy_y", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["source"] == "user_specified"
    assert abs(f.details["reliability"] - 0.50) < 1e-12


def test_tp_all_three_structural_biases_fire_together() -> None:
    df = _make_immortal_df(n_per_arm=30, delayed_share=0.65, seed=127)
    df["population"] = 250.0  # 60 rows <= 100 -> Ecological Fallacy
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", reliability=0.50, mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert {"IMMORTAL_TIME_BIAS_RISK", "ECOLOGICAL_FALLACY_RISK", "MEASUREMENT_ERROR_ATTENUATION"}.issubset(codes)


def test_tp_immortal_and_proxy_col_co_occur_without_ecological() -> None:
    df = _make_immortal_df(n_per_arm=120, delayed_share=0.70, seed=128)
    rng = np.random.default_rng(128)
    df["proxy_y"] = 0.4 * df["outcome"] + rng.normal(0.0, 5.0, size=len(df))
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", proxy_col="proxy_y", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "IMMORTAL_TIME_BIAS_RISK" in codes
    assert "MEASUREMENT_ERROR_ATTENUATION" in codes
    assert "ECOLOGICAL_FALLACY_RISK" not in codes


# =============================================================================
# Section B: True-Negative & Boundary Anti-False-Positive Regimes (22 tests)
# =============================================================================


def test_tn_immortal_baseline_initiation_all_zero_exposure() -> None:
    df = _make_immortal_df(delayed_share=0.0, ctrl_followup_mean=100.0, trt_followup_mean=100.0, seed=201)
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" not in finding_codes(rep)


def test_tn_immortal_exposure_just_below_20pct() -> None:
    df = _make_immortal_df(n_per_arm=100, delayed_share=0.19, ctrl_followup_mean=100.0, trt_followup_mean=100.0, seed=202)
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" not in finding_codes(rep)


def test_tn_immortal_exposure_fewer_than_5_treated_rows() -> None:
    df = _make_immortal_df(n_per_arm=10, delayed_share=1.0, seed=203)
    trt_idx = df.index[df["group"] == "treatment"]
    df.loc[trt_idx[:6], "exp_time"] = np.nan  # leaves only 4 non-NaN treated (< 5)
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" not in finding_codes(rep)


def test_tn_immortal_balanced_followup_no_risk() -> None:
    df = _make_immortal_df(n_per_arm=150, ctrl_followup_mean=100.0, trt_followup_mean=100.0, followup_sd=20.0, seed=204)
    rep = check(df, group="group", metric="outcome", followup_time_col="followup_days", mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" not in finding_codes(rep)


def test_tn_immortal_followup_control_longer_than_treated_no_risk() -> None:
    # Control has MUCH longer follow-up (f_smd < 0) -> signed check f_smd >= 0.25 does not fire
    df = _make_immortal_df(n_per_arm=150, ctrl_followup_mean=150.0, trt_followup_mean=80.0, followup_sd=20.0, seed=205)
    rep = check(df, group="group", metric="outcome", followup_time_col="followup_days", mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" not in finding_codes(rep)


def test_tn_immortal_followup_small_smd_below_025_despite_tiny_p() -> None:
    # Large N makes SMD ~ 0.15 have p < 0.0001, yet SMD < 0.25 suppresses alarm
    df = _make_immortal_df(n_per_arm=1500, ctrl_followup_mean=100.0, trt_followup_mean=103.5, followup_sd=25.0, seed=206)
    rep = check(df, group="group", metric="outcome", followup_time_col="followup_days", mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" not in finding_codes(rep)


def test_tn_immortal_followup_smd_high_but_p_ge_0001() -> None:
    # Small N=15/arm with moderate SMD ~ 0.45 -> p ~ 0.22 >= 0.001 -> does NOT fire
    rng = np.random.default_rng(207)
    fc = rng.normal(100.0, 20.0, size=15)
    ft = rng.normal(109.0, 20.0, size=15)
    assert welch_t_test(fc, ft).p_value >= 0.001
    df = pd.DataFrame(
        {
            "group": ["control"] * 15 + ["treatment"] * 15,
            "followup_days": np.concatenate([fc, ft]),
            "outcome": rng.normal(10.0, 2.0, size=30),
        }
    )
    rep = check(df, group="group", metric="outcome", followup_time_col="followup_days", mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" not in finding_codes(rep)


def test_tn_immortal_followup_fewer_than_5_per_arm() -> None:
    df = _make_immortal_df(n_per_arm=10, ctrl_followup_mean=20.0, trt_followup_mean=200.0, followup_sd=5.0, seed=208)
    ctrl_idx = df.index[df["group"] == "control"]
    df.loc[ctrl_idx[:6], "followup_days"] = np.nan  # leaves 4 valid control (< 5)
    rep = check(df, group="group", metric="outcome", followup_time_col="followup_days", mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" not in finding_codes(rep)


def test_tn_ecological_large_table_101_rows_no_risk() -> None:
    df = _make_ecological_df(n_rows=101, count_col="Freq", median_val=200.0, seed=209)
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" not in finding_codes(rep)


def test_tn_ecological_small_median_below_20_no_risk() -> None:
    df = _make_ecological_df(n_rows=30, count_col="count", median_val=15.0, seed=210)
    df["count"] = 19.0
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" not in finding_codes(rep)


def test_tn_ecological_unit_specified_disables_ecological() -> None:
    df = _make_ecological_df(n_rows=30, count_col="population", median_val=200.0, seed=211)
    df["region_id"] = [f"R{i:02d}" for i in range(len(df))]
    rep = check(df, group="group", metric="outcome", unit="region_id", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" not in finding_codes(rep)


def test_tn_ecological_ratio_metric_disables_ecological() -> None:
    df = _make_ecological_df(n_rows=30, count_col="count", median_val=200.0, seed=212)
    df["orders"] = np.clip(df["outcome"], 1.0, None)
    df["visits"] = 10.0
    rep = check(df, group="group", num="orders", den="visits", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" not in finding_codes(rep)


def test_tn_ecological_count_col_is_target_metric_no_risk() -> None:
    rng = np.random.default_rng(213)
    df = pd.DataFrame({"group": ["control"] * 20 + ["treatment"] * 20, "count": rng.normal(100.0, 10.0, size=40)})
    rep = check(df, group="group", metric="count", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" not in finding_codes(rep)


def test_tn_ecological_negative_values_in_count_col_no_risk() -> None:
    df = _make_ecological_df(n_rows=24, count_col="total", median_val=100.0, seed=214)
    df.loc[0, "total"] = -5.0
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" not in finding_codes(rep)


def test_tn_ecological_non_matching_column_name_no_risk() -> None:
    df = _make_ecological_df(n_rows=24, count_col="revenue_index", median_val=500.0, seed=215)
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" not in finding_codes(rep)


def test_tn_ecological_string_count_column_no_risk() -> None:
    df = _make_ecological_df(n_rows=24, count_col="count", median_val=100.0, seed=216)
    df["count"] = ["low", "high"] * 12
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" not in finding_codes(rep)


def test_tn_measurement_reliability_exact_085_no_risk() -> None:
    df = _make_proxy_df(seed=217)
    rep = check(df, group="variant", metric="outcome", reliability=0.85, mode="ab", n_permutations=0)
    assert "MEASUREMENT_ERROR_ATTENUATION" not in finding_codes(rep)


def test_tn_measurement_reliability_100_perfect_no_risk() -> None:
    df = _make_proxy_df(seed=218)
    rep = check(df, group="variant", metric="outcome", reliability=1.0, mode="ab", n_permutations=0)
    assert "MEASUREMENT_ERROR_ATTENUATION" not in finding_codes(rep)


def test_tn_measurement_proxy_col_high_corr_ge_085_no_risk() -> None:
    df = _make_proxy_df(target_corr=0.94, seed=219)
    rep = check(df, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0)
    assert "MEASUREMENT_ERROR_ATTENUATION" not in finding_codes(rep)


def test_tn_measurement_proxy_col_fewer_than_20_pairs_no_risk() -> None:
    df = _make_proxy_df(n_per_arm=9, target_corr=0.30, seed=220)  # 18 rows < 20
    rep = check(df, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0)
    assert "MEASUREMENT_ERROR_ATTENUATION" not in finding_codes(rep)


def test_tn_measurement_proxy_col_constant_proxy_no_risk() -> None:
    df = _make_proxy_df(seed=221)
    df["proxy_y"] = 7.0
    rep = check(df, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0)
    assert "MEASUREMENT_ERROR_ATTENUATION" not in finding_codes(rep)


def test_tn_measurement_proxy_col_ignored_for_ratio_metric() -> None:
    df = _make_proxy_df(target_corr=0.30, seed=222)
    df["orders"] = np.clip(df["outcome"], 1.0, None)
    df["visits"] = 10.0
    rep = check(df, group="variant", num="orders", den="visits", proxy_col="proxy_y", mode="ab", n_permutations=0)
    assert "MEASUREMENT_ERROR_ATTENUATION" not in finding_codes(rep)


# =============================================================================
# Section C: Mathematical Invariants & Exact Numerical Cross-Checks (20 tests)
# =============================================================================


def test_math_exact_disattenuated_diff_and_attenuation_pct() -> None:
    df = _make_proxy_df(true_diff=4.0, seed=301)
    lam = 0.64
    rep = check(df, group="variant", metric="outcome", reliability=lam, mode="ab", n_permutations=0)
    d = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0].details
    assert abs(d["observed_diff"] - rep.overall.abs_diff) < 1e-12
    assert abs(d["disattenuated_diff"] - rep.overall.abs_diff / lam) < 1e-12
    assert abs(d["attenuation_pct"] - (1.0 - lam) * 100.0) < 1e-12


def test_math_disattenuation_recovers_true_effect_under_classical_noise() -> None:
    # Classical attenuation with lambda = 0.50 halves observed slope -> disattenuation doubles it back
    df = _make_proxy_df(n_per_arm=200, true_diff=3.0, seed=302)
    rep = check(df, group="variant", metric="outcome", reliability=0.50, mode="ab", n_permutations=0)
    d = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0].details
    assert abs(d["disattenuated_diff"] - 2.0 * d["observed_diff"]) < 1e-12


def test_math_proxy_col_reliability_exact_pearson_corr() -> None:
    df = _make_proxy_df(target_corr=0.63, seed=303)
    rep = check(df, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0].details
    corr_ref = float(np.corrcoef(df["outcome"], df["proxy_y"])[0, 1])
    assert abs(d["reliability"] - corr_ref) < 1e-12


def test_math_proxy_col_affine_invariance() -> None:
    df1 = _make_proxy_df(target_corr=0.55, seed=304)
    df2 = df1.copy()
    df2["proxy_y"] = 5.0 * df2["proxy_y"] + 100.0
    d1 = findings_by_code(check(df1, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0), "MEASUREMENT_ERROR_ATTENUATION")[0].details
    d2 = findings_by_code(check(df2, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0), "MEASUREMENT_ERROR_ATTENUATION")[0].details
    for k in ("reliability", "attenuation_pct", "observed_diff", "disattenuated_diff"):
        assert abs(d1[k] - d2[k]) < 1e-10


def test_math_measurement_metric_scale_homogeneity() -> None:
    df1 = _make_proxy_df(target_corr=0.55, seed=305)
    k_scale = 3.0
    df2 = df1.copy()
    df2["outcome"] *= k_scale
    df2["proxy_y"] *= k_scale
    d1 = findings_by_code(check(df1, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0), "MEASUREMENT_ERROR_ATTENUATION")[0].details
    d2 = findings_by_code(check(df2, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0), "MEASUREMENT_ERROR_ATTENUATION")[0].details
    assert abs(d1["reliability"] - d2["reliability"]) < 1e-10
    assert abs(d2["observed_diff"] - k_scale * d1["observed_diff"]) < 1e-9
    assert abs(d2["disattenuated_diff"] - k_scale * d1["disattenuated_diff"]) < 1e-9


def test_math_measurement_metric_shift_invariance() -> None:
    df1 = _make_proxy_df(target_corr=0.55, seed=306)
    df2 = df1.copy()
    df2["outcome"] += 500.0
    d1 = findings_by_code(check(df1, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0), "MEASUREMENT_ERROR_ATTENUATION")[0].details
    d2 = findings_by_code(check(df2, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0), "MEASUREMENT_ERROR_ATTENUATION")[0].details
    for k in ("reliability", "attenuation_pct", "observed_diff", "disattenuated_diff"):
        assert abs(d1[k] - d2[k]) < 1e-9


def test_math_measurement_zero_observed_diff_disattenuated_zero() -> None:
    df = pd.DataFrame({"variant": ["control"] * 30 + ["treatment"] * 30, "outcome": list(range(30)) + list(range(30))})
    rep = check(df, group="variant", metric="outcome", reliability=0.50, mode="ab", n_permutations=0)
    d = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0].details
    assert abs(d["observed_diff"]) < 1e-12
    assert abs(d["disattenuated_diff"]) < 1e-12


def test_math_measurement_negative_observed_diff_preserves_sign() -> None:
    df = pd.DataFrame({"variant": ["control"] * 30 + ["treatment"] * 30, "outcome": [14.0] * 30 + [10.0] * 30})
    rep = check(df, group="variant", metric="outcome", reliability=0.50, mode="ab", n_permutations=0)
    d = findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0].details
    assert abs(d["observed_diff"] + 4.0) < 1e-12
    assert abs(d["disattenuated_diff"] + 8.0) < 1e-12


def test_math_immortal_exposure_exact_share_and_median_delay() -> None:
    df = _make_immortal_df(n_per_arm=120, delayed_share=0.65, delay_days=40.0, seed=309)
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0].details
    et_t = df.loc[df["group"] == "treatment", "exp_time"].to_numpy(dtype=float)
    assert abs(d["treated_delayed_share"] - float(np.mean(et_t > 1e-12))) < 1e-12
    assert abs(d["median_treatment_delay"] - float(np.median(et_t[et_t > 1e-12]))) < 1e-12


def test_math_immortal_control_early_exit_exact_share() -> None:
    df = _make_immortal_df(n_per_arm=120, delayed_share=0.60, delay_days=50.0, ctrl_followup_mean=70.0, seed=310)
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0].details
    et_t = df.loc[df["group"] == "treatment", "exp_time"].to_numpy(dtype=float)
    med = float(np.median(et_t[et_t > 1e-12]))
    fc = df.loc[df["group"] == "control", "followup_days"].to_numpy(dtype=float)
    assert abs(d["control_exit_before_median_delay_share"] - float(np.mean(fc < med))) < 1e-12


def test_math_immortal_followup_exact_smd_p_min_q25() -> None:
    df = _make_immortal_df(n_per_arm=120, ctrl_followup_mean=70.0, trt_followup_mean=130.0, min_trt_followup=85.0, seed=311)
    rep = check(df, group="group", metric="outcome", followup_time_col="followup_days", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0].details
    fc = df.loc[df["group"] == "control", "followup_days"].to_numpy(dtype=float)
    ft = df.loc[df["group"] == "treatment", "followup_days"].to_numpy(dtype=float)
    assert abs(d["followup_smd"] - compute_smd(fc, ft)) < 1e-12
    assert abs(d["followup_p"] - welch_t_test(fc, ft).p_value) < 1e-12
    assert abs(d["min_followup_treatment"] - float(np.min(ft))) < 1e-12
    assert abs(d["q25_followup_control"] - float(np.quantile(fc, 0.25))) < 1e-12


def test_math_immortal_positive_time_unit_scaling_invariance() -> None:
    df1 = _make_immortal_df(n_per_arm=120, delayed_share=0.60, delay_days=40.0, seed=312)
    df2 = df1.copy()
    df2["exp_time"] *= 24.0
    df2["followup_days"] *= 24.0
    f1 = findings_by_code(check(df1, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", mode="observational", n_permutations=0), "IMMORTAL_TIME_BIAS_RISK")[0]
    f2 = findings_by_code(check(df2, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", mode="observational", n_permutations=0), "IMMORTAL_TIME_BIAS_RISK")[0]
    assert f1.severity is f2.severity
    for k in ("treated_delayed_share", "control_exit_before_median_delay_share", "followup_smd", "followup_p"):
        assert abs(f1.details[k] - f2.details[k]) < 1e-10
    assert abs(f2.details["median_treatment_delay"] - 24.0 * f1.details["median_treatment_delay"]) < 1e-9


def test_math_immortal_exposure_ignores_control_exposure_values() -> None:
    df1 = _make_immortal_df(n_per_arm=100, delayed_share=0.60, seed=313)
    df2 = df1.copy()
    df2.loc[df2["group"] == "control", "exp_time"] = 999.0
    d1 = findings_by_code(check(df1, group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0), "IMMORTAL_TIME_BIAS_RISK")[0].details
    d2 = findings_by_code(check(df2, group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0), "IMMORTAL_TIME_BIAS_RISK")[0].details
    assert abs(d1["treated_delayed_share"] - d2["treated_delayed_share"]) < 1e-12
    assert abs(d1["median_treatment_delay"] - d2["median_treatment_delay"]) < 1e-12


def test_math_ecological_exact_n_rows_and_median_count() -> None:
    df = _make_ecological_df(n_rows=28, count_col="Freq", median_val=135.0, seed=314)
    d = findings_by_code(check(df, group="group", metric="outcome", mode="observational", n_permutations=0), "ECOLOGICAL_FALLACY_RISK")[0].details
    assert d["n_rows"] == 28
    assert abs(d["median_count"] - float(np.median(df["Freq"]))) < 1e-12


def test_math_row_shuffle_invariance_all_three_probes() -> None:
    df1 = _make_immortal_df(n_per_arm=30, delayed_share=0.65, seed=315)
    df1["population"] = 250.0
    df2 = df1.sample(frac=1.0, random_state=55).reset_index(drop=True)
    r1 = check(df1, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", reliability=0.50, mode="observational", n_permutations=0)
    r2 = check(df2, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", reliability=0.50, mode="observational", n_permutations=0)
    for code in ("IMMORTAL_TIME_BIAS_RISK", "ECOLOGICAL_FALLACY_RISK", "MEASUREMENT_ERROR_ATTENUATION"):
        d1 = findings_by_code(r1, code)[0].details
        d2 = findings_by_code(r2, code)[0].details
        for k, v in d1.items():
            if isinstance(v, float):
                assert abs(v - d2[k]) < 1e-10
            else:
                assert v == d2[k]


def test_math_determinism_across_repeated_calls() -> None:
    df = _make_immortal_df(n_per_arm=40, delayed_share=0.65, seed=316)
    j1 = check(df, group="group", metric="outcome", exposure_time_col="exp_time", reliability=0.55, mode="observational", n_permutations=0).to_json()
    j2 = check(df, group="group", metric="outcome", exposure_time_col="exp_time", reliability=0.55, mode="observational", n_permutations=0).to_json()
    assert j1 == j2


def test_math_details_schema_immortal_exposure_branch() -> None:
    df = _make_immortal_df(delayed_share=0.60, seed=317)
    d = findings_by_code(check(df, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", mode="observational", n_permutations=0), "IMMORTAL_TIME_BIAS_RISK")[0].details
    assert set(d.keys()) == {
        "exposure_time_col",
        "followup_time_col",
        "treated_delayed_share",
        "median_treatment_delay",
        "control_exit_before_median_delay_share",
        "followup_smd",
        "followup_p",
    }


def test_math_details_schema_immortal_followup_branch() -> None:
    df = _make_immortal_df(ctrl_followup_mean=70.0, trt_followup_mean=130.0, min_trt_followup=85.0, seed=318)
    d = findings_by_code(check(df, group="group", metric="outcome", followup_time_col="followup_days", mode="observational", n_permutations=0), "IMMORTAL_TIME_BIAS_RISK")[0].details
    assert set(d.keys()) == {
        "followup_time_col",
        "followup_smd",
        "followup_p",
        "min_followup_treatment",
        "q25_followup_control",
    }


def test_math_details_schema_ecological_and_measurement() -> None:
    d_eco = findings_by_code(check(_make_ecological_df(seed=319), group="group", metric="outcome", mode="observational", n_permutations=0), "ECOLOGICAL_FALLACY_RISK")[0].details
    assert set(d_eco.keys()) == {"count_col", "n_rows", "median_count"}

    d_meas = findings_by_code(check(_make_proxy_df(seed=319), group="variant", metric="outcome", reliability=0.50, mode="ab", n_permutations=0), "MEASUREMENT_ERROR_ATTENUATION")[0].details
    assert set(d_meas.keys()) == {"reliability", "source", "attenuation_pct", "observed_diff", "disattenuated_diff"}


def test_math_measurement_arm_swap_flips_observed_and_disattenuated_signs() -> None:
    df = _make_proxy_df(target_corr=0.55, true_diff=4.0, seed=320)
    d1 = findings_by_code(check(df, group="variant", control="control", treatment="treatment", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0), "MEASUREMENT_ERROR_ATTENUATION")[0].details
    d2 = findings_by_code(check(df, group="variant", control="treatment", treatment="control", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0), "MEASUREMENT_ERROR_ATTENUATION")[0].details
    assert abs(d1["reliability"] - d2["reliability"]) < 1e-12
    assert abs(d1["observed_diff"] + d2["observed_diff"]) < 1e-12
    assert abs(d1["disattenuated_diff"] + d2["disattenuated_diff"]) < 1e-12


# =============================================================================
# Section D: Dirty / Hostile Data Resilience (19 tests)
# =============================================================================


def test_dirty_reliability_zero_raises_validation_error() -> None:
    df = _make_proxy_df(seed=401)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="variant", metric="outcome", reliability=0.0, n_permutations=0)
    assert "--reliability" in exc_info.value.message


def test_dirty_reliability_negative_raises_validation_error() -> None:
    df = _make_proxy_df(seed=402)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="variant", metric="outcome", reliability=-0.25, n_permutations=0)
    assert "--reliability" in exc_info.value.message


def test_dirty_reliability_above_one_raises_validation_error() -> None:
    df = _make_proxy_df(seed=403)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="variant", metric="outcome", reliability=1.05, n_permutations=0)
    assert "--reliability" in exc_info.value.message


def test_dirty_reliability_nan_and_inf_raises_validation_error() -> None:
    df = _make_proxy_df(seed=404)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(InputValidationError):
            check(df, group="variant", metric="outcome", reliability=bad, n_permutations=0)


def test_dirty_missing_exposure_followup_proxy_columns_raise_validation_error() -> None:
    df = _make_immortal_df(seed=405)
    df["proxy_y"] = df["outcome"]
    with pytest.raises(InputValidationError) as e1:
        check(df, group="group", metric="outcome", exposure_time_col="exp_tim", n_permutations=0)
    assert "--exposure-time" in e1.value.message and "exp_time" in (e1.value.hint or "")

    with pytest.raises(InputValidationError) as e2:
        check(df, group="group", metric="outcome", followup_time_col="followup_day", n_permutations=0)
    assert "--followup-time" in e2.value.message and "followup_days" in (e2.value.hint or "")

    with pytest.raises(InputValidationError) as e3:
        check(df, group="group", metric="outcome", proxy_col="proxy_x", n_permutations=0)
    assert "--proxy-col" in e3.value.message and "proxy_y" in (e3.value.hint or "")


def test_dirty_nan_in_exposure_and_followup_time() -> None:
    df = _make_immortal_df(n_per_arm=120, delayed_share=0.70, seed=406)
    df.loc[df.index[::5], "exp_time"] = np.nan
    df.loc[df.index[::6], "followup_days"] = np.nan
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" in finding_codes(rep)


def test_dirty_nan_in_proxy_col() -> None:
    df = _make_proxy_df(n_per_arm=120, target_corr=0.45, seed=407)
    df.loc[df.index[::4], "proxy_y"] = np.nan
    rep = check(df, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0)
    assert findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0].severity is Severity.CRITICAL


def test_dirty_pos_neg_inf_in_exposure_followup_proxy() -> None:
    df = _make_immortal_df(n_per_arm=120, delayed_share=0.65, seed=408)
    rng = np.random.default_rng(408)
    df["proxy_y"] = 0.4 * df["outcome"] + rng.normal(0.0, 5.0, size=len(df))
    df.loc[0, "exp_time"] = np.inf
    df.loc[1, "followup_days"] = -np.inf
    df.loc[2, "proxy_y"] = np.inf
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", proxy_col="proxy_y", mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" in finding_codes(rep)
    assert "MEASUREMENT_ERROR_ATTENUATION" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_currency_commas_in_proxy_col() -> None:
    df = _make_proxy_df(n_per_arm=120, target_corr=0.50, seed=409)
    df["proxy_y"] = (df["proxy_y"] * 100.0).map(lambda v: f"${v:,.2f}")
    rep = check(df, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0)
    assert findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0].severity is Severity.CRITICAL


def test_dirty_percentage_strings_in_exposure_and_followup() -> None:
    df = _make_immortal_df(n_per_arm=100, delayed_share=0.65, seed=410)
    df["exp_time"] = df["exp_time"].map(lambda v: f"{v:.1f}%")
    df["followup_days"] = df["followup_days"].map(lambda v: f"{v:.1f}%")
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "IMMORTAL_TIME_BIAS_RISK")[0].severity is Severity.CRITICAL


def test_dirty_negative_exposure_time_treated_as_not_delayed() -> None:
    # Negative exposure_time (treated BEFORE baseline) is <= EPS, NOT counted as post-baseline delay
    df = _make_immortal_df(n_per_arm=100, delayed_share=0.0, ctrl_followup_mean=100.0, trt_followup_mean=100.0, seed=411)
    df.loc[df["group"] == "treatment", "exp_time"] = -10.0
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" not in finding_codes(rep)


def test_dirty_nan_in_ecological_count_col() -> None:
    df = _make_ecological_df(n_rows=20, count_col="Freq", median_val=150.0, seed=412)
    df.loc[:3, "Freq"] = np.nan
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" in finding_codes(rep)


def test_dirty_utf8_bom_csv_structural_bias(tmp_path: Path) -> None:
    df = _make_immortal_df(n_per_arm=80, delayed_share=0.70, seed=413)
    path = write_csv_tmp(df, tmp_path, name="sb_bom.csv", bom=True)
    rep = check(path, group="group", metric="outcome", exposure_time_col="exp_time", reliability=0.50, mode="observational", n_permutations=0)
    assert "IMMORTAL_TIME_BIAS_RISK" in finding_codes(rep)
    assert "MEASUREMENT_ERROR_ATTENUATION" in finding_codes(rep)


def test_dirty_gbk_chinese_csv_structural_bias(tmp_path: Path) -> None:
    df = _make_immortal_df(n_per_arm=80, delayed_share=0.70, seed=414)
    rng = np.random.default_rng(414)
    df["代理指标"] = 0.4 * df["outcome"] + rng.normal(0.0, 5.0, size=len(df))
    df = df.rename(columns={"group": "分组", "exp_time": "暴露延迟", "followup_days": "随访时长", "outcome": "结果"})
    df["分组"] = np.where(df["分组"] == "treatment", "治疗组", "对照组")
    path = write_csv_tmp(df, tmp_path, name="sb_gbk.csv", encoding="gbk")
    rep = check(
        path,
        group="分组",
        control="对照组",
        treatment="治疗组",
        metric="结果",
        exposure_time_col="暴露延迟",
        followup_time_col="随访时长",
        proxy_col="代理指标",
        mode="observational",
        n_permutations=0,
    )
    assert "IMMORTAL_TIME_BIAS_RISK" in finding_codes(rep)
    assert "MEASUREMENT_ERROR_ATTENUATION" in finding_codes(rep)


def test_dirty_semicolon_delimiter_csv_structural_bias(tmp_path: Path) -> None:
    path = write_csv_tmp(_make_ecological_df(seed=415), tmp_path, name="sb_semi.csv", sep=";")
    rep = check(path, group="group", metric="outcome", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" in finding_codes(rep)


def test_dirty_tab_pipe_at_delimiters_csv_structural_bias(tmp_path: Path) -> None:
    df = _make_proxy_df(target_corr=0.45, seed=416)
    for sep, fname in (("\t", "sb.tsv"), ("|", "sb_pipe.csv"), ("@", "sb_at.csv")):
        path = write_csv_tmp(df, tmp_path, name=fname, sep=sep)
        rep = check(path, group="variant", metric="outcome", proxy_col="proxy_y", mode="ab", n_permutations=0)
        assert findings_by_code(rep, "MEASUREMENT_ERROR_ATTENUATION")[0].severity is Severity.CRITICAL


def test_dirty_multi_arm_group_with_control_treatment_structural_bias() -> None:
    df = _make_immortal_df(n_per_arm=80, delayed_share=0.70, seed=417)
    extra = pd.DataFrame({"group": ["arm_other"] * 20, "exp_time": np.zeros(20), "followup_days": np.full(20, 100.0), "outcome": np.full(20, 10.0)})
    full = pd.concat([df, extra], ignore_index=True)
    rep = check(
        full,
        group="group",
        control="control",
        treatment="treatment",
        metric="outcome",
        exposure_time_col="exp_time",
        followup_time_col="followup_days",
        mode="observational",
        n_permutations=0,
    )
    assert "IMMORTAL_TIME_BIAS_RISK" in finding_codes(rep)


def test_dirty_boolean_and_float_group_labels_structural_bias() -> None:
    df_b = _make_immortal_df(n_per_arm=80, delayed_share=0.70, seed=418)
    df_b["group"] = df_b["group"] == "treatment"
    assert "IMMORTAL_TIME_BIAS_RISK" in finding_codes(check(df_b, group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0))

    df_f = _make_proxy_df(target_corr=0.45, seed=418)
    df_f["variant"] = np.where(df_f["variant"] == "treatment", 1.0, 0.0)
    assert "MEASUREMENT_ERROR_ATTENUATION" in finding_codes(check(df_f, group="variant", metric="outcome", proxy_col="proxy_y", mode="observational", n_permutations=0))


def test_dirty_exposure_followup_proxy_excluded_from_candidate_dims() -> None:
    df = _make_immortal_df(n_per_arm=80, delayed_share=0.65, seed=419)
    df["proxy_y"] = df["outcome"] * 0.5
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", proxy_col="proxy_y", mode="observational", n_permutations=0)
    dims_seen = {bd.dimension for bd in rep.mix_shifts}
    assert not (dims_seen & {"exp_time", "followup_days", "proxy_y"})


# =============================================================================
# Section E: API / CLI / Formatter / Catalog / Config Contracts (19 tests)
# =============================================================================


def test_contract_critical_immortal_sets_verdict_and_has_critical() -> None:
    rep = check(_make_immortal_df(delayed_share=0.70, seed=501), group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert rep.has_critical is True


def test_contract_critical_measurement_sets_verdict_and_has_critical() -> None:
    rep = check(_make_proxy_df(seed=502), group="variant", metric="outcome", reliability=0.45, mode="ab", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert rep.has_critical is True


def test_contract_warning_ecological_only_verdict() -> None:
    # Construct small clean table where Freq has identical distribution in both arms -> only WARNING
    df = pd.DataFrame(
        {
            "group": ["control"] * 12 + ["treatment"] * 12,
            "Freq": [100.0] * 12 + [100.0] * 12,
            "outcome": [10.0, 12.0, 11.0, 9.0, 10.5, 11.5] * 4,
        }
    )
    rep = check(df, group="group", metric="outcome", mode="observational", n_permutations=0)
    assert "ECOLOGICAL_FALLACY_RISK" in finding_codes(rep)
    assert rep.has_critical is False
    assert rep.verdict == "PROCEED_WITH_CAUTION"


def test_contract_structural_bias_always_runs_never_in_skipped_checks() -> None:
    df = _make_proxy_df(target_corr=0.95, seed=504)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "structural_bias" in rep.passed_checks
    assert all(sk.check != "structural_bias" for sk in rep.skipped_checks)


def test_contract_passed_checks_excludes_structural_bias_when_flagged() -> None:
    for rep in (
        check(_make_immortal_df(delayed_share=0.60, seed=505), group="group", metric="outcome", exposure_time_col="exp_time", mode="observational", n_permutations=0),
        check(_make_ecological_df(seed=505), group="group", metric="outcome", mode="observational", n_permutations=0),
        check(_make_proxy_df(seed=505), group="variant", metric="outcome", reliability=0.70, mode="ab", n_permutations=0),
    ):
        assert "structural_bias" not in rep.passed_checks


def test_contract_next_question_and_guardrails_all_three_codes() -> None:
    df = _make_immortal_df(n_per_arm=30, delayed_share=0.70, seed=506)
    df["Freq"] = 120.0
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", reliability=0.50, mode="observational", n_permutations=0)
    for code in ("IMMORTAL_TIME_BIAS_RISK", "ECOLOGICAL_FALLACY_RISK", "MEASUREMENT_ERROR_ATTENUATION"):
        assert findings_by_code(rep, code)[0].next_question
    assert len(rep.interpretation_guardrails) >= 2


def test_contract_to_dict_and_strict_json_all_three_codes() -> None:
    df = _make_immortal_df(n_per_arm=30, delayed_share=0.70, seed=507)
    df["Freq"] = 120.0
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", followup_time_col="followup_days", reliability=0.50, mode="observational", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    assert parsed == rep.to_dict()


def test_contract_to_text_compact_and_verbose() -> None:
    df = _make_immortal_df(n_per_arm=30, delayed_share=0.70, seed=508)
    df["Freq"] = 120.0
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", reliability=0.50, mode="observational", n_permutations=0)
    txt_v = rep.to_text(verbose=True)
    for code in ("IMMORTAL_TIME_BIAS_RISK", "ECOLOGICAL_FALLACY_RISK", "MEASUREMENT_ERROR_ATTENUATION"):
        assert code in txt_v
    assert "VERDICT: DO_NOT_TRUST_YET" in rep.to_text(verbose=False)


def test_contract_to_markdown_renders_structural_bias_findings() -> None:
    df = _make_immortal_df(n_per_arm=30, delayed_share=0.70, seed=509)
    df["Freq"] = 120.0
    rep = check(df, group="group", metric="outcome", exposure_time_col="exp_time", reliability=0.50, mode="observational", n_permutations=0)
    md = rep.to_markdown()
    assert "**CRITICAL `IMMORTAL_TIME_BIAS_RISK`**" in md
    assert "**WARNING `ECOLOGICAL_FALLACY_RISK`**" in md
    assert "**CRITICAL `MEASUREMENT_ERROR_ATTENUATION`**" in md


def test_contract_check_path_matches_check_dataframe(tmp_path: Path) -> None:
    df = _make_immortal_df(n_per_arm=30, delayed_share=0.70, seed=510)
    df["Freq"] = 120.0
    path = write_csv_tmp(df, tmp_path, name="sb_eq.csv")
    r_df = check(df, group="group", metric="outcome", exposure_time_col="exp_time", reliability=0.50, mode="observational", n_permutations=0)
    r_p = check(path, group="group", metric="outcome", exposure_time_col="exp_time", reliability=0.50, mode="observational", n_permutations=0)
    for code in ("IMMORTAL_TIME_BIAS_RISK", "ECOLOGICAL_FALLACY_RISK", "MEASUREMENT_ERROR_ATTENUATION"):
        assert findings_by_code(r_df, code)[0].severity is findings_by_code(r_p, code)[0].severity


def test_contract_cli_exposure_and_followup_flags_all_formats(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_immortal_df(n_per_arm=80, delayed_share=0.70, seed=511), tmp_path, name="cli_imm.csv")
    for fmt, needle in (("text", "IMMORTAL_TIME_BIAS_RISK"), ("json", '"IMMORTAL_TIME_BIAS_RISK"'), ("md", "`IMMORTAL_TIME_BIAS_RISK`")):
        rc = cli_main(["check", str(path), "--group", "group", "--metric", "outcome", "--exposure-time", "exp_time", "--followup-time", "followup_days", "--mode", "observational", "--permutations", "0", "--format", fmt])
        assert rc == 0
        assert needle in capsys.readouterr().out


def test_contract_cli_reliability_and_proxy_col_flags_all_formats(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_proxy_df(target_corr=0.45, seed=512), tmp_path, name="cli_meas.csv")
    for extra in (["--reliability", "0.5"], ["--proxy-col", "proxy_y"]):
        for fmt, needle in (("text", "MEASUREMENT_ERROR_ATTENUATION"), ("json", '"MEASUREMENT_ERROR_ATTENUATION"'), ("md", "`MEASUREMENT_ERROR_ATTENUATION`")):
            rc = cli_main(["check", str(path), "--group", "variant", "--metric", "outcome", *extra, "--mode", "ab", "--permutations", "0", "--format", fmt])
            assert rc == 0
            assert needle in capsys.readouterr().out


def test_contract_cli_invalid_reliability_exits_1(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_proxy_df(seed=513), tmp_path, name="bad_rel.csv")
    for bad in ("0", "1.5", "-0.2"):
        rc = cli_main(["check", str(path), "--group", "variant", "--metric", "outcome", "--reliability", bad, "--permutations", "0"])
        assert rc == 1
        err = capsys.readouterr().err
        assert "Error:" in err and "Hint:" in err and "Traceback" not in err


def test_contract_cli_strict_exit_code_2_on_critical_structural_bias(tmp_path: Path, capsys) -> None:
    p_imm = write_csv_tmp(_make_immortal_df(n_per_arm=80, delayed_share=0.70, seed=514), tmp_path, name="strict_imm.csv")
    assert cli_main(["check", str(p_imm), "--group", "group", "--metric", "outcome", "--exposure-time", "exp_time", "--mode", "observational", "--permutations", "0", "--strict"]) == 2
    capsys.readouterr()

    p_meas = write_csv_tmp(_make_proxy_df(seed=514), tmp_path, name="strict_meas.csv")
    assert cli_main(["check", str(p_meas), "--group", "variant", "--metric", "outcome", "--reliability", "0.4", "--mode", "ab", "--permutations", "0", "--strict"]) == 2
    capsys.readouterr()


def test_contract_cli_strict_exit_code_0_on_clean_high_reliability(tmp_path: Path, capsys) -> None:
    df = _make_proxy_df(target_corr=0.95, seed=515).drop(columns=["proxy_y"])
    path = write_csv_tmp(df, tmp_path, name="strict_clean_rel.csv")
    rc = cli_main(["check", str(path), "--group", "variant", "--metric", "outcome", "--reliability", "0.95", "--mode", "ab", "--permutations", "0", "--strict"])
    assert rc == 0
    capsys.readouterr()


def test_contract_cli_explain_immortal_time_text_and_json(capsys) -> None:
    assert cli_main(["explain", "immortal_time_bias_risk"]) == 0
    assert "Code: IMMORTAL_TIME_BIAS_RISK (probe: structural_bias)" in capsys.readouterr().out
    assert cli_main(["explain", "IMMORTAL_TIME_BIAS_RISK", "--format", "json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["code"] == "IMMORTAL_TIME_BIAS_RISK" and doc["probe"] == "structural_bias"


def test_contract_cli_explain_ecological_and_measurement_text_and_json(capsys) -> None:
    for code in ("ECOLOGICAL_FALLACY_RISK", "MEASUREMENT_ERROR_ATTENUATION"):
        assert cli_main(["explain", code.lower()]) == 0
        assert f"Code: {code} (probe: structural_bias)" in capsys.readouterr().out
        assert cli_main(["explain", code, "--format", "json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["code"] == code and doc["probe"] == "structural_bias"


def test_contract_cli_list_checks_includes_all_three_structural_codes(capsys) -> None:
    assert cli_main(["list-checks"]) == 0
    txt = capsys.readouterr().out
    expected = {"IMMORTAL_TIME_BIAS_RISK", "ECOLOGICAL_FALLACY_RISK", "MEASUREMENT_ERROR_ATTENUATION"}
    for code in expected:
        assert code in txt

    assert cli_main(["list-checks", "--format", "json"]) == 0
    found = {r["code"] for r in json.loads(capsys.readouterr().out) if r["probe"] == "structural_bias"}
    assert found == expected


def test_contract_catalog_entries_complete() -> None:
    for code in ("IMMORTAL_TIME_BIAS_RISK", "ECOLOGICAL_FALLACY_RISK", "MEASUREMENT_ERROR_ATTENUATION"):
        doc = CHECK_CATALOG[code]
        assert doc.probe == "structural_bias"
        assert doc.activation and doc.what_it_checks and doc.false_positive_boundary and doc.agent_guidance
