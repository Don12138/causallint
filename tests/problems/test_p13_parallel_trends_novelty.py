"""P13 dedicated test suite: DiD Parallel Pre-Trends (WLS / panel_ols) & Novelty/Primacy Time Instability."""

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
from causallint.checks.temporal import (
    _parse_event_threshold,
    _to_numeric_time,
    run_temporal_checks,
)
from causallint.cli import main
from causallint.stats import evaluate_metric
from causallint.types import MetricKind, MetricSpec
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_panel_df(
    pre_periods: list[int] | None = None,
    post_periods: list[int] | None = None,
    n_per_arm_period: int = 40,
    pre_slope: float = 0.0,
    pre_level_offset: float = 0.0,
    early_post_effect: float = 2.0,
    late_post_effect: float = 2.0,
    noise_sd: float = 2.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a multi-period two-arm panel with controllable pre-trend and early/late post effects."""
    if pre_periods is None:
        pre_periods = list(range(1, 7))
    if post_periods is None:
        post_periods = list(range(7, 13))
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    mid_post = post_periods[len(post_periods) // 2] if post_periods else 0
    for p in pre_periods + post_periods:
        common_t = 20.0 + 0.5 * p
        for arm in ("control", "treatment"):
            if arm == "control":
                gap = 0.0
            elif p in pre_periods:
                gap = pre_level_offset + pre_slope * (p - pre_periods[0])
            else:
                gap = early_post_effect if p < mid_post else late_post_effect
            vals = common_t + gap + rng.normal(0.0, noise_sd, size=n_per_arm_period)
            for v in vals:
                rows.append({"period": p, "variant": arm, "kpi": float(v)})
    return pd.DataFrame(rows)


def _make_post_only_df(
    periods: list[int] | None = None,
    n_per_arm_period: int = 40,
    early_effect: float = 5.0,
    late_effect: float = 0.2,
    noise_sd: float = 2.0,
    seed: int = 42,
) -> pd.DataFrame:
    if periods is None:
        periods = list(range(1, 11))
    return _make_panel_df(
        pre_periods=[],
        post_periods=periods,
        n_per_arm_period=n_per_arm_period,
        early_post_effect=early_effect,
        late_post_effect=late_effect,
        noise_sd=noise_sd,
        seed=seed,
    )


# =============================================================================
# 1. TRUE-POSITIVE DETECTION REGIMES (26 tests)
# =============================================================================


def test_tp_positive_pre_trend_drift_wls_critical() -> None:
    df = _make_panel_df(pre_slope=0.9, early_post_effect=2.0, late_post_effect=2.0, noise_sd=2.0, seed=1)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0]
    assert hit.severity is Severity.CRITICAL
    assert hit.details["method"] == "wls"
    assert hit.details["pre_window_drift"] > 0
    assert hit.details["p_value"] < 0.01
    assert report.verdict == "DO_NOT_TRUST_YET"


def test_tp_negative_pre_trend_drift_wls_critical() -> None:
    df = _make_panel_df(pre_slope=-0.9, early_post_effect=2.0, late_post_effect=2.0, noise_sd=2.0, seed=2)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0]
    assert hit.severity is Severity.CRITICAL
    assert hit.details["method"] == "wls"
    assert hit.details["pre_window_drift"] < 0


def test_tp_borderline_pre_trend_drift_001_to_005_is_warning() -> None:
    # Construct deterministic per-period samples with exact known SE and linear drift giving z ~ 2.25 (p ~ 0.024)
    rng = np.random.default_rng(3)
    rows = []
    # 5 pre periods: x_scaled = [0, 0.25, 0.5, 0.75, 1.0], sum((x - 0.5)^2) = 0.625
    # With n=20 per arm, sd=2.0 -> per-period SE = sqrt(4/20 + 4/20) = sqrt(0.4), w = 2.5
    # s_xx = 2.5 * 0.625 = 1.5625, se_slope = 1 / sqrt(1.5625) = 0.80 (when disp=1)
    # slope = 1.80 -> z = 2.25 -> p = 0.0244 (0.01 <= p < 0.05 -> WARNING!)
    base_noise = rng.normal(0.0, 1.0, size=20)
    base_noise = (base_noise - base_noise.mean()) / base_noise.std(ddof=1) * 2.0
    for idx, p in enumerate(range(1, 6)):
        x_s = idx / 4.0
        gap = 1.80 * x_s
        for v in 10.0 + base_noise:
            rows.append({"period": p, "variant": "control", "kpi": float(v)})
        for v in 10.0 + gap + base_noise:
            rows.append({"period": p, "variant": "treatment", "kpi": float(v)})
    for p in range(6, 10):
        for v in 10.0 + base_noise:
            rows.append({"period": p, "variant": "control", "kpi": float(v)})
        for v in 12.0 + base_noise:
            rows.append({"period": p, "variant": "treatment", "kpi": float(v)})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="6", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0]
    assert hit.severity is Severity.WARNING
    assert 0.01 <= hit.details["p_value"] < 0.05


def test_tp_single_treated_unit_panel_uses_panel_ols_fallback() -> None:
    # Classic Prop 99 structure: 1 treated state + 10 control states per year across 10 pre-years
    rng = np.random.default_rng(4)
    rows = []
    for yr in range(1980, 1995):
        for _s in range(10):
            rows.append({"year": yr, "treated": "control", "sales": 100.0 + 0.2 * (yr - 1980) + float(rng.normal(0.0, 1.0))})
        drift = -2.5 * (yr - 1980) if yr < 1990 else -30.0
        rows.append({"year": yr, "treated": "treatment", "sales": 100.0 + drift + float(rng.normal(0.0, 0.5))})
    df = pd.DataFrame(rows)
    report = check(df, group="treated", metric="sales", time_col="year", event_time="1990", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0]
    assert hit.severity is Severity.CRITICAL
    assert hit.details["method"] == "panel_ols"
    assert hit.details["n_pre_periods"] == 10
    assert hit.details["pre_window_drift"] < 0


def test_tp_small_per_period_panel_triggers_panel_ols() -> None:
    # 3 rows per arm per period (< 5 -> skips WLS, uses panel_ols across 6 pre periods)
    rng = np.random.default_rng(5)
    rows = []
    for p in range(1, 10):
        for _ in range(3):
            rows.append({"period": p, "variant": "control", "kpi": 10.0 + float(rng.normal(0.0, 0.3))})
            gap = 1.5 * p if p < 7 else 10.0
            rows.append({"period": p, "variant": "treatment", "kpi": 10.0 + gap + float(rng.normal(0.0, 0.3))})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0]
    assert hit.details["method"] == "panel_ols"
    assert hit.details["n_pre_periods"] == 6


def test_tp_pre_trend_violation_datetime64_ns_with_event_time() -> None:
    df = _make_panel_df(pre_slope=1.0, noise_sd=1.8, seed=6)
    dates = pd.Series(pd.date_range("2025-01-01", periods=12, freq="D")).astype("datetime64[ns]")
    df["dt"] = df["period"].map({i + 1: dates.iloc[i] for i in range(12)}).astype("datetime64[ns]")
    report = check(
        df.drop(columns=["period"]),
        group="variant",
        metric="kpi",
        time_col="dt",
        event_time="2025-01-07",
        mode="observational",
        n_permutations=0,
    )
    hit = findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0]
    assert hit.severity is Severity.CRITICAL
    assert hit.details["n_pre_periods"] == 6


def test_tp_iso_date_strings_with_event_time_alignment_bug_repro() -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=6.0, late_post_effect=0.1, noise_sd=1.5, seed=60)
    date_map = {i + 1: f"2025-01-{i + 1:02d}" for i in range(12)}
    df["date_str"] = df["period"].map(date_map)
    report = check(
        df.drop(columns=["period"]),
        group="variant",
        metric="kpi",
        time_col="date_str",
        event_time="2025-01-07",
        mode="observational",
        n_permutations=0,
    )
    hit = findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0]
    assert hit.details["n_pre_periods"] == 6


def test_tp_pre_trend_violation_negative_to_positive_integer_periods() -> None:
    df = _make_panel_df(pre_periods=[-6, -5, -4, -3, -2, -1], post_periods=[0, 1, 2, 3, 4, 5], pre_slope=0.8, seed=7)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="0", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0]
    assert hit.severity is Severity.CRITICAL
    assert hit.details["n_pre_periods"] == 6


def test_tp_pre_trend_violation_float_timestamps() -> None:
    df = _make_panel_df(pre_periods=[1, 2, 3, 4, 5], post_periods=[6, 7, 8, 9, 10], pre_slope=1.0, seed=8)
    df["t_float"] = df["period"].astype(float) * 0.5
    report = check(df.drop(columns=["period"]), group="variant", metric="kpi", time_col="t_float", event_time="3.0", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0]
    assert hit.details["n_pre_periods"] == 5
    assert hit.severity is Severity.CRITICAL


def test_tp_pre_trend_violation_on_binary_metric() -> None:
    rng = np.random.default_rng(9)
    rows = []
    for p in range(1, 11):
        for _ in range(120):
            rows.append({"period": p, "variant": "control", "conv": int(rng.binomial(1, 0.25))})
            p_t = min(0.95, 0.10 + 0.10 * p) if p < 7 else 0.70
            rows.append({"period": p, "variant": "treatment", "conv": int(rng.binomial(1, p_t))})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="conv", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0].severity is Severity.CRITICAL


def test_tp_pre_trend_violation_on_ratio_metric() -> None:
    rng = np.random.default_rng(10)
    rows = []
    for p in range(1, 11):
        for _ in range(40):
            vis_c = int(rng.integers(10, 30))
            rows.append({"period": p, "variant": "control", "orders": int(rng.binomial(vis_c, 0.20)), "visits": vis_c})
            vis_t = int(rng.integers(10, 30))
            rate_t = 0.15 + 0.04 * p if p < 7 else 0.35
            rows.append({"period": p, "variant": "treatment", "orders": int(rng.binomial(vis_t, rate_t)), "visits": vis_t})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", num="orders", den="visits", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0].severity is Severity.CRITICAL


def test_tp_pre_trend_violation_with_unit_clustering() -> None:
    rng = np.random.default_rng(11)
    rows = []
    for p in range(1, 11):
        for u in range(25):
            for _ in range(2):
                rows.append({"period": p, "variant": "control", "uid": f"c_{u}", "kpi": 10.0 + float(rng.normal(0.0, 1.0))})
                gap = 1.0 * p if p < 7 else 7.0
                rows.append({"period": p, "variant": "treatment", "uid": f"t_{u}", "kpi": 10.0 + gap + float(rng.normal(0.0, 1.0))})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", unit="uid", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" in finding_codes(report)


def test_tp_novelty_decay_early_positive_decays_to_near_zero() -> None:
    df = _make_post_only_df(early_effect=5.0, late_effect=0.2, noise_sd=2.0, seed=12)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "TIME_INSTABILITY")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["early_diff"] > 3.5
    assert abs(hit.details["late_diff"]) < 1.5
    assert hit.details["diff_p_value"] < 0.001


def test_tp_primacy_learning_rampup_late_doubles_early() -> None:
    df = _make_post_only_df(early_effect=1.0, late_effect=5.0, noise_sd=1.8, seed=13)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "TIME_INSTABILITY")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["late_diff"] > 2.0 * hit.details["early_diff"]
    assert bool(hit.details["sign_flip"]) is False


def test_tp_time_instability_positive_to_negative_sign_flip() -> None:
    df = _make_post_only_df(early_effect=3.5, late_effect=-3.5, noise_sd=2.0, seed=14)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "TIME_INSTABILITY")[0]
    assert bool(hit.details["sign_flip"]) is True
    assert hit.details["early_diff"] > 0 and hit.details["late_diff"] < 0


def test_tp_time_instability_negative_to_positive_sign_flip() -> None:
    df = _make_post_only_df(early_effect=-3.5, late_effect=3.5, noise_sd=2.0, seed=15)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "TIME_INSTABILITY")[0]
    assert bool(hit.details["sign_flip"]) is True
    assert hit.details["early_diff"] < 0 and hit.details["late_diff"] > 0


def test_tp_time_instability_negative_effect_strengthens_2x() -> None:
    df = _make_post_only_df(early_effect=-1.0, late_effect=-4.5, noise_sd=1.8, seed=16)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "TIME_INSTABILITY")[0]
    assert bool(hit.details["sign_flip"]) is False
    assert hit.details["late_diff"] < 2.0 * hit.details["early_diff"]


def test_tp_time_instability_negative_effect_decays_to_half() -> None:
    df = _make_post_only_df(early_effect=-4.5, late_effect=-0.5, noise_sd=1.8, seed=17)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "TIME_INSTABILITY")[0]
    assert bool(hit.details["sign_flip"]) is False
    assert abs(hit.details["late_diff"]) <= 0.5 * abs(hit.details["early_diff"])


def test_tp_discrete_two_period_fallback_split_triggers_instability() -> None:
    # 70% rows in period 1, 30% in period 2 -> median is 1; <=med puts 0 rows in late? Wait: >med has period 2!
    # Reverse: 30% rows in period 1, 70% in period 2 -> median is 2 -> <=med has ALL rows, >med has 0 rows!
    # That triggers the fallback split (< med_t vs >= med_t)!
    rng = np.random.default_rng(18)
    rows = []
    for _ in range(30):
        rows.append({"period": 1, "variant": "control", "kpi": float(rng.normal(10.0, 1.5))})
        rows.append({"period": 1, "variant": "treatment", "kpi": float(rng.normal(16.0, 1.5))})
    for _ in range(70):
        rows.append({"period": 2, "variant": "control", "kpi": float(rng.normal(10.0, 1.5))})
        rows.append({"period": 2, "variant": "treatment", "kpi": float(rng.normal(10.2, 1.5))})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "TIME_INSTABILITY")[0]
    assert hit.details["early_diff"] > 4.0 and abs(hit.details["late_diff"]) < 1.5


def test_tp_post_event_decay_only_passes_parallel_trends_and_flags_instability() -> None:
    df = _make_panel_df(pre_slope=0.0, pre_level_offset=1.0, early_post_effect=6.0, late_post_effect=0.2, noise_sd=2.0, seed=31)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    codes = finding_codes(report)
    assert "PARALLEL_TRENDS_VIOLATION" not in codes
    assert "TIME_INSTABILITY" in codes


def test_tp_simultaneous_parallel_trends_and_post_time_instability() -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=7.0, late_post_effect=0.0, noise_sd=2.0, seed=20)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    codes = finding_codes(report)
    assert "PARALLEL_TRENDS_VIOLATION" in codes
    assert "TIME_INSTABILITY" in codes
    assert report.verdict == "DO_NOT_TRUST_YET"


def test_tp_time_instability_on_binary_metric() -> None:
    rng = np.random.default_rng(21)
    rows = []
    for p in range(1, 11):
        for _ in range(80):
            rows.append({"period": p, "variant": "control", "conv": int(rng.binomial(1, 0.20))})
            p_t = 0.45 if p <= 5 else 0.21
            rows.append({"period": p, "variant": "treatment", "conv": int(rng.binomial(1, p_t))})
    report = check(pd.DataFrame(rows), group="variant", metric="conv", time_col="period", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" in finding_codes(report)


def test_tp_time_instability_on_ratio_metric() -> None:
    rng = np.random.default_rng(22)
    rows = []
    for p in range(1, 11):
        for _ in range(40):
            vc = int(rng.integers(10, 25))
            vt = int(rng.integers(10, 25))
            rows.append({"period": p, "variant": "control", "orders": int(rng.binomial(vc, 0.20)), "visits": vc})
            rt = 0.45 if p <= 5 else 0.20
            rows.append({"period": p, "variant": "treatment", "orders": int(rng.binomial(vt, rt)), "visits": vt})
    report = check(pd.DataFrame(rows), group="variant", num="orders", den="visits", time_col="period", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" in finding_codes(report)


def test_tp_time_instability_with_iso_date_strings_no_event_time() -> None:
    df = _make_post_only_df(early_effect=5.5, late_effect=0.1, noise_sd=2.0, seed=23)
    df["date"] = df["period"].map({i: f"2025-03-{i:02d}" for i in range(1, 11)})
    report = check(df.drop(columns=["period"]), group="variant", metric="kpi", time_col="date", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" in finding_codes(report)


def test_tp_time_instability_with_unit_clustering() -> None:
    rng = np.random.default_rng(24)
    rows = []
    for p in range(1, 11):
        for u in range(30):
            for _ in range(2):
                rows.append({"period": p, "variant": "control", "uid": f"c_{u}", "kpi": 10.0 + float(rng.normal(0.0, 1.5))})
                eff = 5.0 if p <= 5 else 0.0
                rows.append({"period": p, "variant": "treatment", "uid": f"t_{u}", "kpi": 10.0 + eff + float(rng.normal(0.0, 1.5))})
    report = check(pd.DataFrame(rows), group="variant", metric="kpi", unit="uid", time_col="period", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" in finding_codes(report)


def test_tp_unevenly_spaced_pre_periods_detects_linear_drift() -> None:
    df = _make_panel_df(pre_periods=[0, 1, 2, 10], post_periods=[12, 14, 16, 18], pre_slope=0.6, noise_sd=1.8, seed=25)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="12", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0]
    assert hit.details["n_pre_periods"] == 4
    assert hit.details["pre_window_drift"] > 4.0


def test_tp_custom_alpha_010_catches_moderate_time_instability() -> None:
    # Construct early=+1.2, late=+0.1 with SE_diff ~ 0.65 -> z ~ 1.70 (0.05 < p < 0.10)
    rng = np.random.default_rng(26)
    base = rng.normal(0.0, 1.0, size=50)
    base = (base - base.mean()) / base.std(ddof=1) * 3.2
    rows = []
    for p in (1, 2):
        eff = 1.6 if p == 1 else 0.0
        for v in 10.0 + base:
            rows.append({"period": p, "variant": "control", "kpi": float(v)})
        for v in 10.0 + eff + base:
            rows.append({"period": p, "variant": "treatment", "kpi": float(v)})
    df = pd.DataFrame(rows)
    r_005 = check(df, group="variant", metric="kpi", time_col="period", alpha=0.05, mode="ab", n_permutations=0)
    r_010 = check(df, group="variant", metric="kpi", time_col="period", alpha=0.10, mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" not in finding_codes(r_005)
    assert "TIME_INSTABILITY" in finding_codes(r_010)


# =============================================================================
# 2. TRUE-NEGATIVE & BOUNDARY ANTI-FALSE-POSITIVE REGIMES (20 tests)
# =============================================================================


def test_tn_parallel_pre_trends_with_constant_nonzero_level_offset_passes() -> None:
    # Constant +5.0 level gap across all pre-periods satisfies DiD parallel trends (slope == 0)!
    df = _make_panel_df(pre_slope=0.0, pre_level_offset=5.0, early_post_effect=7.0, late_post_effect=7.0, noise_sd=2.0, seed=31)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" not in finding_codes(report)
    assert "TIME_INSTABILITY" not in finding_codes(report)
    assert "temporal" in report.passed_checks


def test_tn_parallel_pre_trends_with_shared_nonlinear_time_shock_passes() -> None:
    df = _make_panel_df(pre_slope=0.0, pre_level_offset=2.0, early_post_effect=4.0, late_post_effect=4.0, noise_sd=1.5, seed=32)
    # Add huge nonlinear common shock (+30 in period 3, -25 in period 5) to BOTH arms
    df.loc[df["period"] == 3, "kpi"] += 30.0
    df.loc[df["period"] == 5, "kpi"] -= 25.0
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" not in finding_codes(report)


def test_tn_constant_steady_state_effect_no_time_instability() -> None:
    df = _make_post_only_df(early_effect=3.0, late_effect=3.0, noise_sd=2.0, seed=33)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" not in finding_codes(report)
    assert "temporal" in report.passed_checks


def test_tn_null_effect_throughout_no_time_instability() -> None:
    df = _make_post_only_df(early_effect=0.0, late_effect=0.0, noise_sd=2.0, seed=34)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" not in finding_codes(report)


def test_tn_mild_change_below_2x_or_half_ratio_no_time_instability() -> None:
    # Early = +4.0, Late = +3.0 -> 0.5*4 < 3.0 < 2*4, same sign -> even though p_hl < 0.001, NOT strong_decay!
    df = _make_post_only_df(n_per_arm_period=80, early_effect=4.0, late_effect=3.0, noise_sd=1.0, seed=35)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" not in finding_codes(report)


def test_tn_large_decay_ratio_with_high_noise_nonsignificant_no_instability() -> None:
    # Early = +1.5, Late = +0.2, but huge noise_sd=15 -> p_hl >> 0.05 -> no trigger
    df = _make_post_only_df(n_per_arm_period=20, early_effect=1.5, late_effect=0.2, noise_sd=15.0, seed=36)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" not in finding_codes(report)


def test_tn_no_event_time_never_emits_parallel_trends_violation() -> None:
    df = _make_panel_df(pre_slope=2.0, early_post_effect=10.0, late_post_effect=10.0, noise_sd=1.0, seed=37)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time=None, mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" not in finding_codes(report)


def test_tn_only_two_pre_periods_skips_parallel_trends() -> None:
    df = _make_panel_df(pre_periods=[1, 2], post_periods=[3, 4, 5, 6], pre_slope=5.0, early_post_effect=2.0, late_post_effect=2.0, seed=38)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="3", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" not in finding_codes(report)


def test_tn_three_small_pre_periods_below_panel_ols_min_4_skipped() -> None:
    # 3 rows per arm per period (<5 so WLS skipped) and only 3 pre-periods (<4 so panel_ols skipped)
    rng = np.random.default_rng(39)
    rows = []
    for p in range(1, 8):
        for _ in range(3):
            rows.append({"period": p, "variant": "control", "kpi": 10.0 + float(rng.normal(0.0, 0.2))})
            rows.append({"period": p, "variant": "treatment", "kpi": 10.0 + 3.0 * p + float(rng.normal(0.0, 0.2))})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    hits = run_temporal_checks(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "period", spec, event_time="4")
    assert all(h.code != "PARALLEL_TRENDS_VIOLATION" for h in hits)


def test_tn_event_time_before_all_rows_skips_parallel_trends_runs_instability() -> None:
    df = _make_post_only_df(periods=[10, 11, 12, 13, 14, 15], early_effect=5.0, late_effect=0.0, seed=40)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="1", mode="ab", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" not in finding_codes(report)
    assert "TIME_INSTABILITY" in finding_codes(report)


def test_tn_event_time_after_all_rows_runs_parallel_trends_on_full_data() -> None:
    df = _make_panel_df(pre_periods=[1, 2, 3, 4, 5, 6], post_periods=[], pre_slope=1.2, noise_sd=1.5, seed=41)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="999", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0]
    assert hit.details["n_pre_periods"] == 6


def test_tn_unparseable_event_time_ignored_gracefully() -> None:
    df = _make_panel_df(pre_slope=1.2, early_post_effect=2.0, late_post_effect=2.0, seed=42)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="not_a_number", mode="observational", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PARALLEL_TRENDS_VIOLATION" not in finding_codes(report)


def test_tn_disjoint_pre_periods_between_arms_skips_parallel_trends() -> None:
    rng = np.random.default_rng(43)
    rows = []
    for p in (1, 3, 5, 7):
        for _ in range(20):
            rows.append({"period": p, "variant": "control", "kpi": float(rng.normal(10.0, 1.0))})
    for p in (2, 4, 6, 8):
        for _ in range(20):
            rows.append({"period": p, "variant": "treatment", "kpi": float(rng.normal(10.0 + p, 1.0))})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    hits = run_temporal_checks(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "period", spec, event_time="9")
    assert all(h.code != "PARALLEL_TRENDS_VIOLATION" for h in hits)


def test_tn_single_unique_time_point_returns_empty() -> None:
    rng = np.random.default_rng(44)
    df = pd.DataFrame({"period": [1] * 100, "variant": ["control"] * 50 + ["treatment"] * 50, "kpi": rng.normal(10.0, 2.0, 100)})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    assert run_temporal_checks(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "period", spec, event_time="2") == []


def test_tn_fewer_than_6_valid_rows_returns_empty() -> None:
    df = pd.DataFrame({"period": [1, 2, 3, 4, 5] * 2, "variant": ["control"] * 5 + ["treatment"] * 5, "kpi": np.arange(10, dtype=float)})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    assert run_temporal_checks(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "period", spec, event_time="4") == []


def test_tn_fewer_than_5_rows_in_late_half_skips_time_instability() -> None:
    # 20 rows in period 1, only 3 rows per arm in period 2 -> late half has 3 < 5 rows -> skipped
    rng = np.random.default_rng(46)
    rows = []
    for _ in range(20):
        rows.append({"period": 1, "variant": "control", "kpi": float(rng.normal(10.0, 1.0))})
        rows.append({"period": 1, "variant": "treatment", "kpi": float(rng.normal(20.0, 1.0))})
    for _ in range(3):
        rows.append({"period": 2, "variant": "control", "kpi": float(rng.normal(10.0, 1.0))})
        rows.append({"period": 2, "variant": "treatment", "kpi": float(rng.normal(10.0, 1.0))})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    assert run_temporal_checks(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "period", spec) == []


def test_tn_garbage_non_date_time_column_returns_empty() -> None:
    rng = np.random.default_rng(47)
    df = pd.DataFrame(
        {
            "period": rng.choice(["foo", "bar", "baz", "qux"], size=100),
            "variant": ["control"] * 50 + ["treatment"] * 50,
            "kpi": rng.normal(10.0, 2.0, size=100),
        }
    )
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "temporal" in report.passed_checks


def test_tn_panel_ols_zero_variance_diffs_no_runtime_warning() -> None:
    # Identical diff (+5.0) across 6 single-unit pre-periods -> std(y_arr) == 0 -> skipped safely
    rows = []
    for p in range(1, 10):
        rows.append({"period": p, "variant": "control", "kpi": 10.0})
        rows.append({"period": p, "variant": "treatment", "kpi": 15.0})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    hits = run_temporal_checks(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "period", spec, event_time="7")
    assert all(h.code != "PARALLEL_TRENDS_VIOLATION" for h in hits)


def test_tn_exact_zero_early_diff_guard_prevents_strong_decay_false_trigger() -> None:
    # Exact zero early_diff (0.0) fails abs(r_early.abs_diff) > EPS guard in both sign_flip and strong_decay
    vals = np.linspace(-2.0, 2.0, 30)
    rows = []
    for v in vals:
        rows.append({"period": 1, "variant": "control", "kpi": float(v)})
        rows.append({"period": 1, "variant": "treatment", "kpi": float(v)})
        rows.append({"period": 2, "variant": "control", "kpi": float(v)})
        rows.append({"period": 2, "variant": "treatment", "kpi": float(v + 5.0)})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    hits = run_temporal_checks(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "period", spec)
    assert hits == []


def test_tn_strict_alpha_0001_suppresses_borderline_temporal_alert() -> None:
    rng = np.random.default_rng(50)
    base = rng.normal(0.0, 1.0, size=40)
    base = (base - base.mean()) / base.std(ddof=1) * 3.0
    rows = []
    for p in (1, 2):
        eff = 2.2 if p == 1 else 0.0  # SE_diff ~ 0.95, z ~ 2.32, p ~ 0.02
        for v in 10.0 + base:
            rows.append({"period": p, "variant": "control", "kpi": float(v)})
        for v in 10.0 + eff + base:
            rows.append({"period": p, "variant": "treatment", "kpi": float(v)})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", time_col="period", alpha=0.001, mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" not in finding_codes(report)


# =============================================================================
# 3. MATHEMATICAL INVARIANTS & EXACT NUMERICAL CROSS-CHECKS (20 tests)
# =============================================================================


def test_math_wls_pre_trend_matches_manual_reference_exact() -> None:
    df = _make_panel_df(pre_periods=[1, 2, 3, 4, 5, 6], post_periods=[7, 8], pre_slope=0.9, noise_sd=2.0, seed=101)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hit = [h for h in run_temporal_checks(dc, dt, "period", spec, event_time="7") if h.code == "PARALLEL_TRENDS_VIOLATION"][0]

    # Independent manual WLS
    xs, ys, ws = [], [], []
    for p in range(1, 7):
        res = evaluate_metric(dc[dc["period"] == p], dt[dt["period"] == p], spec)
        xs.append(float(p))
        ys.append(res.abs_diff)
        ws.append(1.0 / (res.se**2))
    x_arr = np.asarray(xs)
    x_s = (x_arr - x_arr.min()) / (x_arr.max() - x_arr.min())
    y_arr, w_arr = np.asarray(ys), np.asarray(ws)
    x_bar = np.sum(w_arr * x_s) / np.sum(w_arr)
    y_bar = np.sum(w_arr * y_arr) / np.sum(w_arr)
    s_xx = float(np.sum(w_arr * (x_s - x_bar) ** 2))
    slope = float(np.sum(w_arr * (x_s - x_bar) * (y_arr - y_bar)) / s_xx)
    chi2 = float(np.sum(w_arr * (y_arr - (y_bar + slope * (x_s - x_bar))) ** 2))
    disp = max(1.0, chi2 / (len(xs) - 2))
    se_slope = math.sqrt(disp / s_xx)
    p_slope = float(2.0 * stats.norm.sf(abs(slope / se_slope)))

    assert hit.details["pre_window_drift"] == pytest.approx(slope, rel=1e-12)
    assert hit.details["se_drift"] == pytest.approx(se_slope, rel=1e-12)
    assert hit.details["p_value"] == pytest.approx(p_slope, rel=1e-12)


def test_math_wls_overdispersion_inflates_se_when_nonlinear_residuals() -> None:
    # Add deterministic huge zigzag residual around linear trend so chi2_resid / (k-2) >> 1
    rng = np.random.default_rng(102)
    noise = rng.normal(0.0, 1.0, size=30)
    noise = (noise - noise.mean()) / noise.std(ddof=1) * 1.0
    zig = [0.0, 3.0, -3.0, 3.0, -3.0, 0.0]
    rows = []
    for idx, p in enumerate(range(1, 7)):
        gap = 2.0 * idx + zig[idx]
        for v in 10.0 + noise:
            rows.append({"period": p, "variant": "control", "kpi": float(v)})
        for v in 10.0 + gap + noise:
            rows.append({"period": p, "variant": "treatment", "kpi": float(v)})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hit = [h for h in run_temporal_checks(dc, dt, "period", spec, event_time="7") if h.code == "PARALLEL_TRENDS_VIOLATION"][0]
    # Pure inverse-variance SE without overdispersion:
    se_per = evaluate_metric(dc[dc["period"] == 1], dt[dt["period"] == 1], spec).se
    x_s = np.linspace(0.0, 1.0, 6)
    s_xx = float(np.sum((x_s - 0.5) ** 2) / (se_per**2))
    pure_se = math.sqrt(1.0 / s_xx)
    assert hit.details["se_drift"] > pure_se * 3.0


def test_math_wls_underdispersed_residuals_floor_dispersion_at_one() -> None:
    # Exact linear gap across all 6 pre-periods -> chi2_resid == 0 -> disp floors at 1.0 -> se_drift == sqrt(1/s_xx)
    rng = np.random.default_rng(103)
    noise = rng.normal(0.0, 1.0, size=30)
    noise = (noise - noise.mean()) / noise.std(ddof=1) * 2.0
    rows = []
    for idx, p in enumerate(range(1, 7)):
        for v in 10.0 + noise:
            rows.append({"period": p, "variant": "control", "kpi": float(v)})
        for v in 10.0 + 1.5 * idx + noise:
            rows.append({"period": p, "variant": "treatment", "kpi": float(v)})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hit = [h for h in run_temporal_checks(dc, dt, "period", spec, event_time="7") if h.code == "PARALLEL_TRENDS_VIOLATION"][0]
    se_per = evaluate_metric(dc[dc["period"] == 1], dt[dt["period"] == 1], spec).se
    x_s = np.linspace(0.0, 1.0, 6)
    s_xx = float(np.sum((x_s - 0.5) ** 2) / (se_per**2))
    assert hit.details["se_drift"] == pytest.approx(math.sqrt(1.0 / s_xx), rel=1e-12)


def test_math_panel_ols_matches_scipy_linregress_exact() -> None:
    rng = np.random.default_rng(104)
    rows = []
    diffs = []
    for p in range(1, 9):
        vc = 10.0 + float(rng.normal(0.0, 0.3))
        vt = 10.0 + 1.2 * p + float(rng.normal(0.0, 0.4))
        diffs.append(vt - vc)
        rows.append({"period": p, "variant": "control", "kpi": vc})
        rows.append({"period": p, "variant": "treatment", "kpi": vt})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    hit = [h for h in run_temporal_checks(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "period", spec, event_time="9") if h.code == "PARALLEL_TRENDS_VIOLATION"][0]
    lr = stats.linregress(np.linspace(0.0, 1.0, 8), np.asarray(diffs))
    assert hit.details["method"] == "panel_ols"
    assert hit.details["pre_window_drift"] == pytest.approx(float(lr.slope), rel=1e-12)
    assert hit.details["se_drift"] == pytest.approx(float(lr.stderr), rel=1e-12)
    assert hit.details["p_value"] == pytest.approx(float(lr.pvalue), rel=1e-12)


def test_math_time_instability_diff_p_value_exact_formula() -> None:
    df = _make_post_only_df(periods=list(range(1, 11)), early_effect=5.0, late_effect=0.5, noise_sd=2.0, seed=105)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hit = [h for h in run_temporal_checks(dc, dt, "period", spec) if h.code == "TIME_INSTABILITY"][0]
    r_e = evaluate_metric(dc[dc["period"] <= 5], dt[dt["period"] <= 5], spec)
    r_l = evaluate_metric(dc[dc["period"] > 5], dt[dt["period"] > 5], spec)
    expected_p = float(2.0 * stats.norm.sf(abs(r_l.abs_diff - r_e.abs_diff) / math.sqrt(r_e.se**2 + r_l.se**2)))
    assert hit.details["early_diff"] == pytest.approx(r_e.abs_diff, rel=1e-12)
    assert hit.details["late_diff"] == pytest.approx(r_l.abs_diff, rel=1e-12)
    assert hit.details["diff_p_value"] == pytest.approx(expected_p, rel=1e-12)


def test_math_pre_window_drift_equals_slope_times_span_exact() -> None:
    # Exact linear gap beta=0.75 across periods 1..9 (span=8) -> drift == 0.75 * 8 == 6.0!
    rng = np.random.default_rng(106)
    noise = rng.normal(0.0, 1.0, size=20)
    noise = (noise - noise.mean()) / noise.std(ddof=1) * 1.0
    rows = []
    for p in range(1, 10):
        for v in 10.0 + noise:
            rows.append({"period": p, "variant": "control", "kpi": float(v)})
        for v in 10.0 + 0.75 * (p - 1) + noise:
            rows.append({"period": p, "variant": "treatment", "kpi": float(v)})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    hit = [h for h in run_temporal_checks(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "period", spec, event_time="10") if h.code == "PARALLEL_TRENDS_VIOLATION"][0]
    assert hit.details["pre_window_drift"] == pytest.approx(6.0, abs=1e-12)


def test_math_time_origin_shift_invariance() -> None:
    df = _make_panel_df(pre_slope=0.9, early_post_effect=6.0, late_post_effect=0.2, noise_sd=2.0, seed=107)
    df_shift = df.assign(period=df["period"] + 2000)
    r1 = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    r2 = check(df_shift, group="variant", metric="kpi", time_col="period", event_time="2007", mode="observational", n_permutations=0)
    for code in ("PARALLEL_TRENDS_VIOLATION", "TIME_INSTABILITY"):
        d1, d2 = findings_by_code(r1, code)[0].details, findings_by_code(r2, code)[0].details
        for k, v in d1.items():
            if isinstance(v, float):
                assert d2[k] == pytest.approx(v, rel=1e-12, abs=1e-12)


def test_math_time_positive_scale_invariance() -> None:
    df = _make_panel_df(pre_slope=0.9, early_post_effect=6.0, late_post_effect=0.2, noise_sd=2.0, seed=108)
    df_scaled = df.assign(period=df["period"] * 24)
    r1 = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    r2 = check(df_scaled, group="variant", metric="kpi", time_col="period", event_time="168", mode="observational", n_permutations=0)
    p1 = findings_by_code(r1, "PARALLEL_TRENDS_VIOLATION")[0].details
    p2 = findings_by_code(r2, "PARALLEL_TRENDS_VIOLATION")[0].details
    assert p1["pre_window_drift"] == pytest.approx(p2["pre_window_drift"], rel=1e-12)
    assert p1["se_drift"] == pytest.approx(p2["se_drift"], rel=1e-12)
    assert p1["p_value"] == pytest.approx(p2["p_value"], rel=1e-12)


def test_math_outcome_shift_invariance() -> None:
    df = _make_panel_df(pre_slope=0.9, early_post_effect=6.0, late_post_effect=0.2, noise_sd=2.0, seed=109)
    df_s = df.assign(kpi=df["kpi"] + 500.0)
    r1 = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    r2 = check(df_s, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert findings_by_code(r1, "PARALLEL_TRENDS_VIOLATION")[0].details["pre_window_drift"] == pytest.approx(
        findings_by_code(r2, "PARALLEL_TRENDS_VIOLATION")[0].details["pre_window_drift"], abs=1e-10
    )
    assert findings_by_code(r1, "TIME_INSTABILITY")[0].details["early_diff"] == pytest.approx(
        findings_by_code(r2, "TIME_INSTABILITY")[0].details["early_diff"], abs=1e-10
    )


def test_math_outcome_positive_scale_equivariance() -> None:
    k = 12.5
    df = _make_panel_df(pre_slope=0.9, early_post_effect=6.0, late_post_effect=0.2, noise_sd=2.0, seed=110)
    df_s = df.assign(kpi=df["kpi"] * k)
    r1 = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    r2 = check(df_s, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    p1, p2 = findings_by_code(r1, "PARALLEL_TRENDS_VIOLATION")[0].details, findings_by_code(r2, "PARALLEL_TRENDS_VIOLATION")[0].details
    assert p2["pre_window_drift"] == pytest.approx(k * p1["pre_window_drift"], rel=1e-10)
    assert p2["se_drift"] == pytest.approx(k * p1["se_drift"], rel=1e-10)
    assert p2["p_value"] == pytest.approx(p1["p_value"], rel=1e-10)


def test_math_common_period_fixed_effect_invariance() -> None:
    # Adding arbitrary period-specific time shock f(t) to BOTH arms must not affect parallel trends!
    df = _make_panel_df(pre_slope=0.9, early_post_effect=6.0, late_post_effect=0.2, noise_sd=2.0, seed=111)
    df_fe = df.assign(kpi=df["kpi"] + 15.0 * np.sin(df["period"] * 1.7) + 2.0 * (df["period"] ** 2))
    r1 = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    r2 = check(df_fe, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    p1, p2 = findings_by_code(r1, "PARALLEL_TRENDS_VIOLATION")[0].details, findings_by_code(r2, "PARALLEL_TRENDS_VIOLATION")[0].details
    assert p1["pre_window_drift"] == pytest.approx(p2["pre_window_drift"], rel=1e-10, abs=1e-10)
    assert p1["p_value"] == pytest.approx(p2["p_value"], rel=1e-10)


def test_math_arm_swap_antisymmetry() -> None:
    df = _make_panel_df(pre_slope=0.9, early_post_effect=6.0, late_post_effect=0.2, noise_sd=2.0, seed=112)
    r1 = check(df, group="variant", control="control", treatment="treatment", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    r2 = check(df, group="variant", control="treatment", treatment="control", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    p1, p2 = findings_by_code(r1, "PARALLEL_TRENDS_VIOLATION")[0].details, findings_by_code(r2, "PARALLEL_TRENDS_VIOLATION")[0].details
    assert p1["pre_window_drift"] == pytest.approx(-p2["pre_window_drift"], abs=1e-12)
    assert p1["p_value"] == pytest.approx(p2["p_value"], rel=1e-12)
    t1, t2 = findings_by_code(r1, "TIME_INSTABILITY")[0].details, findings_by_code(r2, "TIME_INSTABILITY")[0].details
    assert t1["early_diff"] == pytest.approx(-t2["early_diff"], abs=1e-12)
    assert t1["late_diff"] == pytest.approx(-t2["late_diff"], abs=1e-12)
    assert t1["diff_p_value"] == pytest.approx(t2["diff_p_value"], rel=1e-12)


def test_math_row_shuffle_invariance() -> None:
    df = _make_panel_df(pre_slope=0.9, early_post_effect=6.0, late_post_effect=0.2, noise_sd=2.0, seed=113)
    df_shuf = df.sample(frac=1.0, random_state=321).reset_index(drop=True)
    r1 = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    r2 = check(df_shuf, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    for code in ("PARALLEL_TRENDS_VIOLATION", "TIME_INSTABILITY"):
        d1, d2 = findings_by_code(r1, code)[0].details, findings_by_code(r2, code)[0].details
        for k, v in d1.items():
            if isinstance(v, float):
                assert d2[k] == pytest.approx(v, rel=1e-12, abs=1e-12)


def test_math_determinism_repeated_runs() -> None:
    df = _make_panel_df(pre_slope=0.9, early_post_effect=2.0, late_post_effect=2.0, noise_sd=2.0, seed=114)
    j1 = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0).to_json()
    assert j1 == j2


def test_math_to_numeric_time_preserves_ordering_numeric_and_iso() -> None:
    num_s, is_dt_n = _to_numeric_time(pd.Series([10, 20, 30, 40]))
    assert is_dt_n is False
    assert list(num_s) == [10.0, 20.0, 30.0, 40.0]

    dt_s, is_dt_d = _to_numeric_time(pd.Series(["2025-01-01", "2025-01-05", "2025-01-10"]))
    assert is_dt_d is True
    assert dt_s.iloc[0] < dt_s.iloc[1] < dt_s.iloc[2]
    # Exact relative spacing preserved: (5-1)/(10-1) = 4/9
    assert (dt_s.iloc[1] - dt_s.iloc[0]) / (dt_s.iloc[2] - dt_s.iloc[0]) == pytest.approx(4.0 / 9.0, rel=1e-12)


def test_math_parse_event_threshold_matches_datetime64_ns_units() -> None:
    s = pd.Series(pd.date_range("2025-06-01", periods=5, freq="D")).astype("datetime64[ns]")
    t_num, is_dt = _to_numeric_time(s)
    ev = _parse_event_threshold("2025-06-03", is_dt)
    assert is_dt is True and ev is not None
    assert ev == pytest.approx(t_num.iloc[2], abs=1e-12)


def test_math_boundary_t_equals_event_time_belongs_to_post_period() -> None:
    # Periods 1..4 are strictly < 5 (pre), period 5..8 are >= 5 (post).
    # Put huge jump ONLY at period 5: if 5 were in pre, pre-trend would fire; since 5 is post, pre-trend is clean!
    df = _make_panel_df(pre_periods=[1, 2, 3, 4], post_periods=[5, 6, 7, 8], pre_slope=0.0, early_post_effect=15.0, late_post_effect=15.0, noise_sd=1.0, seed=117)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="5", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" not in finding_codes(report)


def test_math_n_pre_periods_counts_exact_qualifying_periods() -> None:
    df = _make_panel_df(pre_periods=[1, 2, 3, 4, 5, 6, 7], post_periods=[8, 9], pre_slope=0.8, noise_sd=1.5, seed=118)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="8", mode="observational", n_permutations=0)
    assert findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0].details["n_pre_periods"] == 7


def test_math_sign_flip_flag_matches_early_and_late_signs() -> None:
    df_flip = _make_post_only_df(early_effect=4.0, late_effect=-4.0, noise_sd=1.5, seed=119)
    df_decay = _make_post_only_df(early_effect=5.0, late_effect=1.0, noise_sd=1.5, seed=119)
    d_flip = findings_by_code(check(df_flip, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0), "TIME_INSTABILITY")[0].details
    d_decay = findings_by_code(check(df_decay, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0), "TIME_INSTABILITY")[0].details
    assert bool(d_flip["sign_flip"]) is True
    assert bool(d_decay["sign_flip"]) is False


def test_math_exact_details_schemas_both_temporal_codes() -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=7.0, late_post_effect=0.0, noise_sd=1.8, seed=120)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert set(findings_by_code(report, "PARALLEL_TRENDS_VIOLATION")[0].details.keys()) == {
        "time_col",
        "event_time",
        "n_pre_periods",
        "pre_window_drift",
        "se_drift",
        "p_value",
        "method",
    }
    assert set(findings_by_code(report, "TIME_INSTABILITY")[0].details.keys()) == {
        "time_col",
        "early_diff",
        "early_p",
        "late_diff",
        "late_p",
        "diff_p_value",
        "sign_flip",
    }


# =============================================================================
# 4. DIRTY / HOSTILE DATA RESILIENCE (18 tests)
# =============================================================================


def test_dirty_partial_nan_in_numeric_time_col() -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=2.0, late_post_effect=2.0, noise_sd=1.8, seed=301)
    df["period"] = df["period"].astype(float)
    df.loc[df.index[::10], "period"] = np.nan
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PARALLEL_TRENDS_VIOLATION" in finding_codes(report)


def test_dirty_mixed_datetime_string_formats_parsed() -> None:
    df = _make_post_only_df(periods=list(range(1, 9)), early_effect=6.0, late_effect=0.1, noise_sd=1.8, seed=302)
    fmt_map = {
        1: "2025-01-01",
        2: "2025/01/02",
        3: "2025-01-03 08:30:00",
        4: "Jan 4, 2025",
        5: "2025-01-05",
        6: "2025/01/06",
        7: "2025-01-07 14:00:00",
        8: "Jan 8, 2025",
    }
    df["ts"] = df["period"].map(fmt_map)
    report = check(df.drop(columns=["period"]), group="variant", metric="kpi", time_col="ts", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" in finding_codes(report)
    assert "TIME_INSTABILITY" in report.to_text(verbose=True)


def test_dirty_native_pandas_datetime_column_no_event_time() -> None:
    df = _make_post_only_df(periods=list(range(1, 11)), early_effect=5.5, late_effect=0.1, noise_sd=1.8, seed=303)
    dates = pd.date_range("2025-04-01", periods=10, freq="D")
    df["dt"] = df["period"].map({i + 1: dates[i] for i in range(10)})
    report = check(df.drop(columns=["period"]), group="variant", metric="kpi", time_col="dt", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" in finding_codes(report)


def test_dirty_ten_percent_corrupt_date_strings_still_parses_90_percent() -> None:
    df = _make_post_only_df(periods=list(range(1, 11)), early_effect=6.0, late_effect=0.1, noise_sd=1.8, seed=304)
    df["dt"] = df["period"].map({i: f"2025-05-{i:02d}" for i in range(1, 11)})
    df.loc[df.index[::10], "dt"] = "corrupt_timestamp"
    report = check(df.drop(columns=["period"]), group="variant", metric="kpi", time_col="dt", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" in finding_codes(report)
    assert "TIME_INSTABILITY" in report.to_markdown()


def test_dirty_over_20_percent_corrupt_date_strings_falls_back_safely() -> None:
    df = _make_post_only_df(periods=list(range(1, 11)), early_effect=6.0, late_effect=0.1, noise_sd=1.8, seed=305)
    df["dt"] = df["period"].map({i: f"2025-05-{i:02d}" for i in range(1, 11)})
    df.loc[df.index[::3], "dt"] = "bad_date"  # 33% bad -> below 0.8 threshold -> safely skipped
    report = check(df.drop(columns=["period"]), group="variant", metric="kpi", time_col="dt", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "TIME_INSTABILITY" not in finding_codes(report)


def test_dirty_boolean_time_column_returns_empty_safely() -> None:
    df = _make_post_only_df(periods=[1, 2], early_effect=5.0, late_effect=0.0, seed=306)
    df["is_late"] = df["period"] == 2
    report = check(df.drop(columns=["period"]), group="variant", metric="kpi", time_col="is_late", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "TIME_INSTABILITY" not in finding_codes(report)


def test_dirty_inf_in_metric_with_time_col_cleaned() -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=2.0, late_post_effect=2.0, noise_sd=1.8, seed=307)
    df.loc[0, "kpi"] = float("inf")
    df.loc[1, "kpi"] = float("-inf")
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PARALLEL_TRENDS_VIOLATION" in finding_codes(report)


def test_dirty_currency_and_commas_in_metric_with_time_col() -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=6.0, late_post_effect=0.1, noise_sd=1.8, seed=308)
    df["kpi"] = (df["kpi"] * 100.0).map(lambda v: f"${v:,.2f}" if v >= 0 else f"-${abs(v):,.2f}")
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" in finding_codes(report)


def test_dirty_percentage_metric_with_time_col() -> None:
    df = _make_post_only_df(early_effect=6.0, late_effect=0.1, noise_sd=1.8, seed=309)
    df["kpi"] = df["kpi"].map(lambda v: f"{v:.2f}%")
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" in finding_codes(report)


def test_dirty_utf8_bom_csv_with_time_col_and_event_time(tmp_path: Path) -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=6.0, late_post_effect=0.1, noise_sd=1.8, seed=310)
    p = write_csv_tmp(df, tmp_path, name="bom_time.csv", bom=True)
    report = check(p, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" in finding_codes(report)


def test_dirty_gbk_csv_chinese_columns_with_time_col(tmp_path: Path) -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=6.0, late_post_effect=0.1, noise_sd=1.8, seed=311)
    df = df.rename(columns={"period": "周次", "variant": "分组", "kpi": "营收"})
    p = write_csv_tmp(df, tmp_path, name="gbk_time.csv", encoding="gbk")
    report = check(p, group="分组", metric="营收", time_col="周次", event_time="7", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" in finding_codes(report)


def test_dirty_semicolon_csv_with_time_col(tmp_path: Path) -> None:
    df = _make_panel_df(pre_slope=1.0, noise_sd=1.8, seed=312)
    p = write_csv_tmp(df, tmp_path, name="semi_time.csv", sep=";")
    report = check(p, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" in finding_codes(report)


def test_dirty_tab_tsv_with_time_col(tmp_path: Path) -> None:
    df = _make_post_only_df(early_effect=6.0, late_effect=0.1, noise_sd=1.8, seed=313)
    p = write_csv_tmp(df, tmp_path, name="tab_time.tsv", sep="\t")
    report = check(p, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" in finding_codes(report)


def test_dirty_pipe_csv_with_time_col(tmp_path: Path) -> None:
    df = _make_panel_df(pre_slope=1.0, noise_sd=1.8, seed=314)
    p = write_csv_tmp(df, tmp_path, name="pipe_time.csv", sep="|")
    report = check(p, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" in finding_codes(report)


def test_dirty_at_csv_with_time_col(tmp_path: Path) -> None:
    df = _make_post_only_df(early_effect=6.0, late_effect=0.1, noise_sd=1.8, seed=315)
    p = write_csv_tmp(df, tmp_path, name="at_time.csv", sep="@")
    report = check(p, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" in finding_codes(report)


def test_dirty_multi_arm_selects_only_requested_arms_for_temporal() -> None:
    df_ab = _make_panel_df(pre_slope=0.0, early_post_effect=2.0, late_post_effect=2.0, noise_sd=1.5, seed=316)
    df_ab["arm"] = np.where(df_ab["variant"] == "control", "A", "B")
    # Arm C has crazy drift; must NOT affect A vs B
    df_c = df_ab[df_ab["arm"] == "B"].copy()
    df_c["arm"] = "C"
    df_c["kpi"] = df_c["kpi"] + 50.0 * df_c["period"]
    df_all = pd.concat([df_ab.drop(columns=["variant"]), df_c.drop(columns=["variant"])], ignore_index=True)
    report = check(df_all, group="arm", control="A", treatment="B", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" not in finding_codes(report)
    assert "TIME_INSTABILITY" not in finding_codes(report)


def test_dirty_boolean_group_labels_with_time_col() -> None:
    df = _make_post_only_df(early_effect=6.0, late_effect=0.1, noise_sd=1.8, seed=317)
    df["treated"] = df["variant"] == "treatment"
    report = check(df.drop(columns=["variant"]), group="treated", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    assert "TIME_INSTABILITY" in finding_codes(report)


def test_dirty_float_group_labels_with_time_col() -> None:
    df = _make_panel_df(pre_slope=1.0, noise_sd=1.8, seed=318)
    df["arm_f"] = np.where(df["variant"] == "treatment", 1.0, 0.0)
    report = check(df.drop(columns=["variant"]), group="arm_f", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" in finding_codes(report)


# =============================================================================
# 5. API / CLI / FORMATTER / CATALOG / CONFIG CONTRACTS (17 tests)
# =============================================================================


def test_contract_omitting_time_col_adds_skipped_check_with_unlock_hint() -> None:
    df = _make_post_only_df(early_effect=2.0, late_effect=2.0, seed=401)
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    sk = [s for s in report.skipped_checks if s.check == "temporal_parallel_trends_peeking"]
    assert len(sk) == 1
    assert sk[0].unlock_hint is not None and "--time" in sk[0].unlock_hint and "--event-time" in sk[0].unlock_hint


def test_contract_providing_time_col_removes_skipped_and_passes_when_clean() -> None:
    df = _make_panel_df(pre_slope=0.0, early_post_effect=3.0, late_post_effect=3.0, noise_sd=2.0, seed=402)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert all(s.check != "temporal_parallel_trends_peeking" for s in report.skipped_checks)
    assert "temporal" in report.passed_checks


def test_contract_critical_parallel_trends_sets_verdict_and_has_critical() -> None:
    df = _make_panel_df(pre_slope=1.0, noise_sd=1.8, seed=403)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert report.has_critical
    assert report.verdict == "DO_NOT_TRUST_YET"
    assert "temporal" not in report.passed_checks


def test_contract_warning_only_time_instability_sets_proceed_with_caution() -> None:
    df = _make_post_only_df(early_effect=5.5, late_effect=0.1, noise_sd=1.8, seed=404)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    assert not report.has_critical
    assert report.verdict == "PROCEED_WITH_CAUTION"
    assert "temporal" not in report.passed_checks


def test_contract_next_question_populated_on_both_temporal_findings() -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=7.0, late_post_effect=0.0, noise_sd=1.8, seed=405)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    for code in ("PARALLEL_TRENDS_VIOLATION", "TIME_INSTABILITY"):
        hit = findings_by_code(report, code)[0]
        assert hit.next_question is not None and len(hit.next_question) > 20


def test_contract_strict_report_invariants_and_json_serialization() -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=2.0, late_post_effect=2.0, noise_sd=1.8, seed=406)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    parsed = assert_strict_report_invariants(report)
    codes = {f["code"] for f in parsed["findings"]}
    assert "PARALLEL_TRENDS_VIOLATION" in codes


def test_contract_time_instability_json_serialization_numpy_bool_bug_repro() -> None:
    df = _make_post_only_df(early_effect=5.5, late_effect=0.1, noise_sd=1.8, seed=406)
    report = check(df, group="variant", metric="kpi", time_col="period", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "TIME_INSTABILITY")[0]
    assert type(hit.details["sign_flip"]) is bool
    assert_strict_report_invariants(report)


def test_contract_text_formatter_compact_and_verbose() -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=7.0, late_post_effect=0.0, noise_sd=1.8, seed=407)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert "PARALLEL_TRENDS_VIOLATION" in report.to_text(verbose=False)
    assert "TIME_INSTABILITY" in report.to_text(verbose=True)


def test_contract_markdown_formatter_renders_temporal_findings() -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=7.0, late_post_effect=0.0, noise_sd=1.8, seed=408)
    report = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    md = report.to_markdown()
    assert "PARALLEL_TRENDS_VIOLATION" in md
    assert "TIME_INSTABILITY" in md


def test_contract_cli_check_time_and_event_time_formats(tmp_path: Path, capsys) -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=2.0, late_post_effect=2.0, noise_sd=1.8, seed=409)
    p = write_csv_tmp(df, tmp_path, name="cli_time.csv")
    base = [
        "check",
        str(p),
        "--group",
        "variant",
        "--metric",
        "kpi",
        "--time",
        "period",
        "--event-time",
        "7",
        "--mode",
        "observational",
        "--permutations",
        "0",
    ]
    assert main(base) == 0
    assert "PARALLEL_TRENDS_VIOLATION" in capsys.readouterr().out

    assert main([*base, "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "PARALLEL_TRENDS_VIOLATION" for f in payload["findings"])

    assert main([*base, "--format", "md"]) == 0
    assert "PARALLEL_TRENDS_VIOLATION" in capsys.readouterr().out


def test_contract_cli_strict_exits_2_on_critical_parallel_trends(tmp_path: Path, capsys) -> None:
    df = _make_panel_df(pre_slope=1.0, noise_sd=1.8, seed=410)
    p = write_csv_tmp(df, tmp_path, name="strict_pt_crit.csv")
    rc = main(
        [
            "check",
            str(p),
            "--group",
            "variant",
            "--metric",
            "kpi",
            "--time",
            "period",
            "--event-time",
            "7",
            "--mode",
            "observational",
            "--permutations",
            "0",
            "--strict",
        ]
    )
    capsys.readouterr()
    assert rc == 2


def test_contract_cli_strict_exits_0_on_warning_only_time_instability(tmp_path: Path, capsys) -> None:
    df = _make_post_only_df(early_effect=5.5, late_effect=0.1, noise_sd=1.8, seed=411)
    p = write_csv_tmp(df, tmp_path, name="strict_ti_warn.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "kpi", "--time", "period", "--mode", "ab", "--permutations", "0", "--strict"])
    capsys.readouterr()
    assert rc == 0


def test_contract_cli_explain_temporal_codes(capsys) -> None:
    for code in ("PARALLEL_TRENDS_VIOLATION", "TIME_INSTABILITY"):
        assert main(["explain", code]) == 0
        assert f"Code: {code}" in capsys.readouterr().out
        assert main(["explain", code, "--format", "json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["code"] == code
        assert payload["probe"] == "temporal"


def test_contract_cli_list_checks_includes_temporal_codes(capsys) -> None:
    assert main(["list-checks", "--format", "json"]) == 0
    items = {d["code"]: d for d in json.loads(capsys.readouterr().out)}
    for code in ("PARALLEL_TRENDS_VIOLATION", "TIME_INSTABILITY"):
        assert code in items and items[code]["probe"] == "temporal"


def test_contract_missing_time_col_raises_validation_error_with_typo_hint() -> None:
    df = _make_post_only_df(seed=414)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="variant", metric="kpi", time_col="perid", n_permutations=0)
    assert exc_info.value.hint is not None and "period" in exc_info.value.hint


def test_contract_check_path_vs_dataframe_parity(tmp_path: Path) -> None:
    df = _make_panel_df(pre_slope=1.0, early_post_effect=7.0, late_post_effect=0.0, noise_sd=1.8, seed=415)
    p = write_csv_tmp(df, tmp_path, name="parity_time.csv")
    r_df = check(df, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    r_path = check(p, group="variant", metric="kpi", time_col="period", event_time="7", mode="observational", n_permutations=0)
    assert r_df.verdict == r_path.verdict
    assert finding_codes(r_df) == finding_codes(r_path)
    assert findings_by_code(r_df, "PARALLEL_TRENDS_VIOLATION")[0].details["pre_window_drift"] == pytest.approx(
        findings_by_code(r_path, "PARALLEL_TRENDS_VIOLATION")[0].details["pre_window_drift"], rel=1e-10
    )


def test_contract_zero_arg_guide_autodetects_time_column(tmp_path: Path, capsys) -> None:
    df = _make_post_only_df(seed=416).rename(columns={"period": "week"})
    p = write_csv_tmp(df, tmp_path, name="guide_time.csv")
    assert main([str(p), "--format", "json"]) == 0
    guide = json.loads(capsys.readouterr().out)
    assert guide["time_col"] == "week"
    assert any("--time week" in cmd for cmd in guide["commands"])


def test_contract_catalog_entries_complete_for_temporal_codes() -> None:
    for code in ("PARALLEL_TRENDS_VIOLATION", "TIME_INSTABILITY"):
        doc = CHECK_CATALOG[code]
        assert doc.probe == "temporal"
        assert "--time" in doc.activation
        assert len(doc.what_it_checks) > 20
        assert len(doc.agent_guidance) > 20
