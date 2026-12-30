"""P15 dedicated test suite: Peeking / Optional Stopping & Always-Valid mSPRT Sequential Check."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causallint import InputValidationError, Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks.peeking import _msprt_always_valid_p, run_peeking_check
from causallint.cli import main
from causallint.stats import evaluate_metric
from causallint.types import MetricKind, MetricSpec, OverallEffect
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_trajectory_df(
    period_effects: list[float],
    n_per_arm_period: int = 20,
    noise_sd: float = 2.0,
    start_period: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a chronological two-arm dataset with exact standardized per-period noise and effects."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for idx, eff in enumerate(period_effects):
        p = start_period + idx
        zc = rng.normal(0.0, 1.0, size=n_per_arm_period)
        zc = (zc - zc.mean()) / zc.std(ddof=1) * noise_sd
        zt = rng.normal(0.0, 1.0, size=n_per_arm_period)
        zt = (zt - zt.mean()) / zt.std(ddof=1) * noise_sd
        for v in 10.0 + zc:
            rows.append({"day": p, "variant": "control", "kpi": float(v)})
        for v in 10.0 + eff + zt:
            rows.append({"day": p, "variant": "treatment", "kpi": float(v)})
    return pd.DataFrame(rows)


def _make_overall(df_c: pd.DataFrame, df_t: pd.DataFrame, spec: MetricSpec, alpha: float = 0.05) -> OverallEffect:
    st = evaluate_metric(df_c, df_t, spec, alpha=alpha)
    return OverallEffect(
        control_label="control",
        treatment_label="treatment",
        n_control=st.n_control,
        n_treatment=st.n_treatment,
        control_value=st.control_value,
        treatment_value=st.treatment_value,
        abs_diff=st.abs_diff,
        rel_diff=st.rel_diff,
        se=st.se,
        p_value=st.p_value,
        ci_low=st.ci_low,
        ci_high=st.ci_high,
        test_name=st.test_name,
        robust_p_value=st.robust_p_value,
        n_units_control=st.n_units_control,
        n_units_treatment=st.n_units_treatment,
    )


# =============================================================================
# 1. TRUE-POSITIVE DETECTION REGIMES (26 tests)
# =============================================================================


def test_tp_branch1_borderline_positive_effect_emits_warning_peeking_risk() -> None:
    # 10 days x 20/arm -> N=200/arm, sd=2.0 -> final SE = sqrt(4/200 + 4/200) = 0.20
    # diff = +0.44 -> z = 2.20 -> fixed p ~ 0.028 (< 0.05), mSPRT p_av ~ 0.36 (>= 0.05) -> WARNING!
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=1)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["final_fixed_p"] < 0.05
    assert hit.details["always_valid_p"] >= 0.05
    assert report.verdict == "PROCEED_WITH_CAUTION"


def test_tp_branch1_borderline_negative_effect_emits_warning_peeking_risk() -> None:
    df = _make_trajectory_df([-0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=2)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["final_fixed_p"] < 0.05 <= hit.details["always_valid_p"]


def test_tp_branch1_classic_optional_stopping_on_first_crossing() -> None:
    # Null for days 1..7, slight positive run on days 8..10 so final cumulative z ~ 2.15 (stopped right on p<0.05!)
    df = _make_trajectory_df([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.3, 1.5, 1.6], n_per_arm_period=20, noise_sd=2.0, seed=3)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["alpha_crossings"] >= 1
    assert hit.details["final_fixed_p"] < 0.05 <= hit.details["always_valid_p"]


def test_tp_branch1_near_msprt_cutoff_z_275_still_warning() -> None:
    # At |z| = 2.75, fixed p = 0.006 << 0.05, yet mSPRT (cutoff |z| ~ 3.04) still has p_av > 0.05!
    df = _make_trajectory_df([0.55] * 10, n_per_arm_period=20, noise_sd=2.0, seed=4)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["final_fixed_p"] < 0.01
    assert hit.details["always_valid_p"] >= 0.05


def test_tp_branch1_binary_metric_borderline_peeking_risk() -> None:
    # 10 days x 40/arm -> N=400/arm, p_c=0.20, p_t=0.265 -> diff=0.065, SE~0.030, z~2.17 -> fixed p~0.03, p_av>0.3
    rows = []
    for d in range(1, 11):
        # Exact deterministic counts per day: 8/40 in control (0.20), 10 or 11/40 in treatment (avg 10.6/40 = 0.265)
        n_t_pos = 11 if d % 5 != 0 else 9
        for i in range(40):
            rows.append({"day": d, "variant": "control", "conv": 1 if i < 8 else 0})
            rows.append({"day": d, "variant": "treatment", "conv": 1 if i < n_t_pos else 0})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="conv", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING


def test_tp_branch1_ratio_metric_borderline_peeking_risk() -> None:
    # 10 days x 20/arm, den=10 constant, num = 20 + kpi -> exact ratio diff with z ~ 2.2
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=6)
    df["num"] = df["kpi"] + 10.0
    df["den"] = 10.0
    report = check(df.drop(columns=["kpi"]), group="variant", num="num", den="den", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING


def test_tp_branch1_with_unit_clustering() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=7)
    df["uid"] = [f"u_{i}" for i in range(len(df))]
    report = check(df, group="variant", metric="kpi", unit="uid", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING


def test_tp_branch1_with_iso_date_strings() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=8)
    df["ds"] = df["day"].map({i: f"2025-05-{i:02d}" for i in range(1, 11)})
    report = check(df.drop(columns=["day"]), group="variant", metric="kpi", time_col="ds", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING


def test_tp_branch1_post_event_window_with_event_time() -> None:
    # Pre days 1..5 null, post days 6..15 borderline (+0.44) -> event_time="6" restricts peeking check to post days!
    df = _make_trajectory_df([0.0] * 5 + [0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=9)
    report = check(df, group="variant", metric="kpi", time_col="day", event_time="6", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["n_checkpoints"] == 10


def test_tp_branch2_early_positive_transient_dip_reverts_to_null_is_info() -> None:
    # Days 1..2 strong positive (+2.5, p < 0.001), days 3..10 negative/zero offsetting to overall null -> INFO PEEKING_RISK!
    df = _make_trajectory_df([2.5, 2.5, -1.5, -1.5, -1.0, -0.5, -0.2, -0.1, -0.1, -0.1], n_per_arm_period=20, noise_sd=2.0, seed=10)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.INFO
    assert hit.details["final_fixed_p"] >= 0.05
    assert hit.details["ever_fixed_significant"] is True
    assert hit.details["min_fixed_p"] < 0.05


def test_tp_branch2_early_negative_transient_dip_reverts_to_null_is_info() -> None:
    df = _make_trajectory_df([-2.5, -2.5, 1.5, 1.5, 1.0, 0.5, 0.2, 0.1, 0.1, 0.1], n_per_arm_period=20, noise_sd=2.0, seed=11)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.INFO
    assert hit.details["ever_fixed_significant"] is True
    assert hit.details["final_fixed_p"] >= 0.05


def test_tp_branch2_mid_experiment_transient_dip_two_crossings() -> None:
    # Null on day 1 -> sig on days 2..3 -> null by days 4..8 (2 crossings: F -> T -> F)
    df = _make_trajectory_df([0.0, 3.0, 3.0, -2.0, -2.0, -1.0, -0.5, -0.5], n_per_arm_period=20, noise_sd=2.0, seed=12)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hit = run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec))[0]
    assert hit.code == "PEEKING_RISK"
    assert hit.severity is Severity.INFO
    assert hit.details["alpha_crossings"] == 2


def test_tp_branch2_binary_metric_transient_dip() -> None:
    rows = []
    # Days 1..2 strong positive (22/40 vs 8/40), days 3..8 reversed so final is balanced (80/320 vs 80/320)
    t_pos = [22, 22, 6, 6, 6, 6, 6, 6]
    for idx, tp in enumerate(t_pos, start=1):
        for i in range(40):
            rows.append({"day": idx, "variant": "control", "conv": 1 if i < 10 else 0})
            rows.append({"day": idx, "variant": "treatment", "conv": 1 if i < tp else 0})
    report = check(pd.DataFrame(rows), group="variant", metric="conv", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.INFO
    assert hit.details["ever_fixed_significant"] is True


def test_tp_branch2_ratio_metric_transient_dip() -> None:
    df = _make_trajectory_df([2.5, 2.5, -1.5, -1.5, -1.0, -0.5, -0.5, 0.0], n_per_arm_period=20, noise_sd=2.0, seed=14)
    df["num"] = df["kpi"] + 10.0
    df["den"] = 10.0
    report = check(df.drop(columns=["kpi"]), group="variant", num="num", den="den", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.INFO


def test_tp_branch3_oscillating_three_crossings_with_msprt_pass_is_info() -> None:
    # 4 periods: F (0.0) -> T (+3.0) -> F (-2.2) -> T (+12.0, huge final z > 5, p_av < 0.001) => crossings == 3!
    df = _make_trajectory_df([0.0, 3.0, -2.2, 12.0], n_per_arm_period=20, noise_sd=2.0, seed=15)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hit = run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec))[0]
    assert hit.code == "PEEKING_RISK"
    assert hit.severity is Severity.INFO
    assert hit.details["alpha_crossings"] == 3
    assert hit.details["final_fixed_p"] < 0.05
    assert hit.details["always_valid_p"] < 0.05


def test_tp_branch3_oscillating_five_crossings_is_info() -> None:
    # 6 periods: F -> T -> F -> T -> F -> T (5 crossings, strong final evidence)
    df = _make_trajectory_df([0.0, 3.0, -2.2, 4.0, -3.8, 15.0], n_per_arm_period=20, noise_sd=2.0, seed=16)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hit = run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec))[0]
    assert hit.code == "PEEKING_RISK"
    assert hit.severity is Severity.INFO
    assert hit.details["alpha_crossings"] == 5
    assert hit.details["always_valid_p"] < 0.05


def test_tp_branch4_strong_positive_effect_emits_sequential_confirmed() -> None:
    df = _make_trajectory_df([3.0] * 10, n_per_arm_period=20, noise_sd=2.0, seed=17)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "SEQUENTIAL_CONFIRMED")[0]
    assert hit.severity is Severity.INFO
    assert hit.details["always_valid_p"] < 0.001
    assert hit.details["max_bayes_factor"] > 1000.0
    assert report.verdict == "LOOKS_SOUND"


def test_tp_branch4_strong_negative_effect_emits_sequential_confirmed() -> None:
    df = _make_trajectory_df([-3.0] * 10, n_per_arm_period=20, noise_sd=2.0, seed=18)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "SEQUENTIAL_CONFIRMED")[0]
    assert hit.severity is Severity.INFO
    assert hit.details["always_valid_p"] < 0.001


def test_tp_branch4_strong_binary_metric_sequential_confirmed() -> None:
    rows = []
    for d in range(1, 11):
        for i in range(40):
            rows.append({"day": d, "variant": "control", "conv": 1 if i < 8 else 0})
            rows.append({"day": d, "variant": "treatment", "conv": 1 if i < 20 else 0})
    report = check(pd.DataFrame(rows), group="variant", metric="conv", time_col="day", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_tp_branch4_strong_ratio_metric_sequential_confirmed() -> None:
    df = _make_trajectory_df([3.0] * 10, n_per_arm_period=20, noise_sd=2.0, seed=20)
    df["num"] = df["kpi"] + 10.0
    df["den"] = 10.0
    report = check(df.drop(columns=["kpi"]), group="variant", num="num", den="den", time_col="day", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_tp_branch4_strong_effect_with_unit_clustering_sequential_confirmed() -> None:
    df = _make_trajectory_df([3.0] * 10, n_per_arm_period=20, noise_sd=2.0, seed=21)
    df["uid"] = [f"u_{i}" for i in range(len(df))]
    report = check(df, group="variant", metric="kpi", unit="uid", time_col="day", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_tp_branch4_iso_date_strings_sequential_confirmed() -> None:
    df = _make_trajectory_df([3.0] * 10, n_per_arm_period=20, noise_sd=2.0, seed=22)
    df["ds"] = df["day"].map({i: f"2025-06-{i:02d}" for i in range(1, 11)})
    report = check(df.drop(columns=["day"]), group="variant", metric="kpi", time_col="ds", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_tp_branch4_with_event_time_when_both_post_and_overall_significant() -> None:
    df = _make_trajectory_df([0.0] * 4 + [4.0] * 6, n_per_arm_period=20, noise_sd=2.0, seed=23)
    report = check(df, group="variant", metric="kpi", time_col="day", event_time="5", mode="observational", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_tp_custom_alpha_001_flags_warning_peeking_risk_at_z_32() -> None:
    # At z=3.15: fixed p ~ 0.0016 < 0.01, while mSPRT bf = sqrt(1/11)*exp(10*3.15^2/22) ~ 27.5 -> p_av ~ 0.036 >= 0.01!
    df = _make_trajectory_df([0.63] * 10, n_per_arm_period=20, noise_sd=2.0, seed=24)
    report = check(df, group="variant", metric="kpi", time_col="day", alpha=0.01, mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["final_fixed_p"] < 0.01 <= hit.details["always_valid_p"]


def test_tp_custom_alpha_010_flags_warning_peeking_risk_at_z_18() -> None:
    # At z=1.80: fixed p ~ 0.072 < 0.10, while p_av ~ 0.76 >= 0.10 -> WARNING at alpha=0.10!
    df = _make_trajectory_df([0.36] * 10, n_per_arm_period=20, noise_sd=2.0, seed=25)
    report = check(df, group="variant", metric="kpi", time_col="day", alpha=0.10, mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["final_fixed_p"] < 0.10 <= hit.details["always_valid_p"]


def test_tp_long_60_day_series_downsampled_to_max_20_checkpoints() -> None:
    df = _make_trajectory_df([3.0] * 60, n_per_arm_period=5, noise_sd=2.0, seed=26)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "SEQUENTIAL_CONFIRMED")[0]
    assert hit.details["n_checkpoints"] <= 20


# =============================================================================
# 2. TRUE-NEGATIVE & BOUNDARY ANTI-FALSE-POSITIVE REGIMES (20 tests)
# =============================================================================


def test_tn_clean_null_never_crossing_alpha_returns_empty() -> None:
    df = _make_trajectory_df([0.0] * 10, n_per_arm_period=20, noise_sd=2.0, seed=31)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "PEEKING_RISK" not in finding_codes(report)
    assert "SEQUENTIAL_CONFIRMED" not in finding_codes(report)
    assert "peeking" in report.passed_checks
    assert report.verdict == "LOOKS_SOUND"


def test_tn_clean_null_binary_never_crossing_alpha() -> None:
    rows = []
    for d in range(1, 11):
        for i in range(40):
            rows.append({"day": d, "variant": "control", "conv": 1 if i < 10 else 0})
            rows.append({"day": d, "variant": "treatment", "conv": 1 if i < 10 else 0})
    report = check(pd.DataFrame(rows), group="variant", metric="conv", time_col="day", mode="ab", n_permutations=0)
    assert "PEEKING_RISK" not in finding_codes(report)
    assert "SEQUENTIAL_CONFIRMED" not in finding_codes(report)


def test_tn_clean_null_ratio_never_crossing_alpha() -> None:
    df = _make_trajectory_df([0.0] * 10, n_per_arm_period=20, noise_sd=2.0, seed=33)
    df["num"] = df["kpi"] + 10.0
    df["den"] = 10.0
    report = check(df.drop(columns=["kpi"]), group="variant", num="num", den="den", time_col="day", mode="ab", n_permutations=0)
    assert "PEEKING_RISK" not in finding_codes(report)
    assert "SEQUENTIAL_CONFIRMED" not in finding_codes(report)


def test_tn_fewer_than_20_control_rows_returns_empty() -> None:
    df = _make_trajectory_df([3.0] * 5, n_per_arm_period=3, noise_sd=1.0, seed=34)  # 15 per arm < 20
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    assert run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec)) == []


def test_tn_fewer_than_20_treatment_rows_returns_empty() -> None:
    df = _make_trajectory_df([3.0] * 5, n_per_arm_period=10, noise_sd=1.0, seed=35)
    dc = df[df["variant"] == "control"]
    dt = df[df["variant"] == "treatment"].iloc[:19]  # 19 < 20
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    assert run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec)) == []


def test_tn_fewer_than_4_unique_time_points_returns_empty() -> None:
    df = _make_trajectory_df([3.0] * 3, n_per_arm_period=30, noise_sd=1.0, seed=36)  # 3 unique days < 4
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    assert run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec)) == []


def test_tn_4_unique_times_but_fewer_than_3_valid_cumulative_checkpoints_returns_empty() -> None:
    # Days 1..2 have only 4 rows/arm each (cum=4, 8 < 10 -> skipped!), days 3..4 have 10 rows/arm (only 2 valid < 3)
    rng = np.random.default_rng(37)
    rows = []
    for d, n in ((1, 4), (2, 4), (3, 10), (4, 10)):
        for _ in range(n):
            rows.append({"day": d, "variant": "control", "kpi": float(rng.normal(10.0, 1.0))})
            rows.append({"day": d, "variant": "treatment", "kpi": float(rng.normal(15.0, 1.0))})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    assert run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec)) == []


def test_tn_exact_4_unique_times_with_3_valid_checkpoints_runs() -> None:
    rng = np.random.default_rng(38)
    rows = []
    for d, n in ((1, 5), (2, 10), (3, 10), (4, 10)):  # cum = 5 (skip), 15, 25, 35 -> 3 valid checkpoints!
        for _ in range(n):
            rows.append({"day": d, "variant": "control", "kpi": float(rng.normal(10.0, 1.0))})
            rows.append({"day": d, "variant": "treatment", "kpi": float(rng.normal(15.0, 1.0))})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hits = run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec))
    assert len(hits) == 1 and hits[0].code == "SEQUENTIAL_CONFIRMED"
    assert hits[0].details["n_checkpoints"] == 3


def test_tn_constant_metric_zero_se_returns_empty_without_warning() -> None:
    df = pd.DataFrame({"day": np.tile(np.arange(1, 11), 20), "variant": ["control"] * 100 + ["treatment"] * 100, "kpi": np.full(200, 5.0)})
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PEEKING_RISK" not in finding_codes(report)
    assert "SEQUENTIAL_CONFIRMED" not in finding_codes(report)


def test_tn_branch5_post_strong_while_overall_null_returns_empty() -> None:
    # Pre days 1..5 have -3.0, post days 6..10 have +3.0 -> overall diff == 0 (overall.p_value = 1.0 >= 0.05)
    # Post-event peeking has final_fixed_p < 0.001, p_av < 0.001, crossings == 0, but overall.p_value >= alpha -> returns []!
    df = _make_trajectory_df([-3.0] * 5 + [3.0] * 5, n_per_arm_period=20, noise_sd=1.5, seed=40)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    ov = _make_overall(dc, dt, spec)
    assert ov.p_value >= 0.05
    assert run_peeking_check(dc, dt, "day", spec, ov, event_time="6") == []


def test_tn_event_time_after_all_rows_falls_back_to_full_window() -> None:
    df = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=1.5, seed=41)
    report = check(df, group="variant", metric="kpi", time_col="day", event_time="999", mode="observational", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_tn_unparseable_event_time_falls_back_to_full_window() -> None:
    df = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=1.5, seed=42)
    report = check(df, group="variant", metric="kpi", time_col="day", event_time="not_a_number", mode="observational", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_tn_garbage_time_column_returns_empty() -> None:
    rng = np.random.default_rng(43)
    df = pd.DataFrame({"day": rng.choice(["a", "b", "c", "d", "e"], size=200), "variant": ["control"] * 100 + ["treatment"] * 100, "kpi": rng.normal(10.0, 2.0, 200)})
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "PEEKING_RISK" not in finding_codes(report)
    assert "SEQUENTIAL_CONFIRMED" not in finding_codes(report)


def test_tn_exact_two_crossings_with_strong_finish_is_sequential_confirmed_not_oscillating() -> None:
    # T (+2.2) -> F (-2.0) -> F (0.0) -> T (+10.0) => crossings == 2 (< 3) -> SEQUENTIAL_CONFIRMED!
    df = _make_trajectory_df([2.2, -2.0, 0.0, 10.0], n_per_arm_period=20, noise_sd=2.0, seed=44)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hit = run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec))[0]
    assert hit.code == "SEQUENTIAL_CONFIRMED"
    assert hit.details["alpha_crossings"] == 2


def test_tn_exact_three_crossings_switches_to_oscillating_peeking_risk_info() -> None:
    # F (0.0) -> T (+3.0) -> F (-2.2) -> T (+12.0) => crossings == 3 -> Branch 3 INFO PEEKING_RISK!
    df = _make_trajectory_df([0.0, 3.0, -2.2, 12.0], n_per_arm_period=20, noise_sd=2.0, seed=45)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hit = run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec))[0]
    assert hit.code == "PEEKING_RISK"
    assert hit.severity is Severity.INFO
    assert hit.details["alpha_crossings"] == 3


def test_tn_info_peeking_risk_does_not_downgrade_verdict_from_looks_sound() -> None:
    df = _make_trajectory_df([2.5, 2.5, -1.5, -1.5, -1.0, -0.5, -0.2, -0.1, -0.1, -0.1], n_per_arm_period=20, noise_sd=2.0, seed=46)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert findings_by_code(report, "PEEKING_RISK")[0].severity is Severity.INFO
    assert "peeking" in report.passed_checks


def test_tn_sequential_confirmed_keeps_looks_sound_and_peeking_passed() -> None:
    df = _make_trajectory_df([3.0] * 10, n_per_arm_period=20, noise_sd=2.0, seed=47)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert report.verdict == "LOOKS_SOUND"
    assert "peeking" in report.passed_checks


def test_tn_just_above_msprt_threshold_z_35_is_sequential_confirmed() -> None:
    # Final SE = 0.20; diff = 0.70 -> z = 3.50 > 3.04 -> p_av < 0.05 -> SEQUENTIAL_CONFIRMED!
    df = _make_trajectory_df([0.70] * 10, n_per_arm_period=20, noise_sd=2.0, seed=48)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)
    assert "PEEKING_RISK" not in finding_codes(report)


def test_tn_msprt_helper_empty_inputs_returns_one_one() -> None:
    assert _msprt_always_valid_p([], [], tau_sq=1.0) == (1.0, 1.0)


def test_tn_msprt_helper_skips_nan_inf_and_zero_se_safely() -> None:
    p_av, max_bf = _msprt_always_valid_p(
        [float("nan"), float("inf"), 5.0, 0.0],
        [1.0, 1.0, 0.0, float("nan")],
        tau_sq=10.0,
    )
    assert p_av == 1.0
    assert max_bf == 1.0


# =============================================================================
# 3. MATHEMATICAL INVARIANTS & EXACT NUMERICAL CROSS-CHECKS (20 tests)
# =============================================================================


def test_math_msprt_single_checkpoint_exact_johari_formula() -> None:
    d, se, tau_sq = 2.4, 0.75, 5.625
    v = se * se
    expected_bf = math.sqrt(v / (v + tau_sq)) * math.exp((tau_sq * d * d) / (2.0 * v * (v + tau_sq)))
    expected_p = min(1.0, 1.0 / max(expected_bf, 1.0))
    p_av, max_bf = _msprt_always_valid_p([d], [se], tau_sq=tau_sq)
    assert max_bf == pytest.approx(expected_bf, rel=1e-12)
    assert p_av == pytest.approx(expected_p, rel=1e-12)


def test_math_msprt_p_av_equals_reciprocal_of_max_bf_and_bounds() -> None:
    p_av, max_bf = _msprt_always_valid_p([0.5, 1.2, 2.5, 3.8], [1.0, 0.8, 0.6, 0.5], tau_sq=2.5)
    assert max_bf >= 1.0
    assert 0.0 < p_av <= 1.0
    assert p_av == pytest.approx(1.0 / max_bf, rel=1e-12)


def test_math_msprt_exact_analytical_z_cutoff_at_tau_sq_10_v() -> None:
    # For tau_sq = 10 * v: bf(z) = sqrt(1/11) * exp(5/11 * z^2)
    # bf > 20 <=> |z| > sqrt(11/5 * ln(20 * sqrt(11))) ~ 3.0378
    v = 1.0
    tau_sq = 10.0 * v
    p_z20, _ = _msprt_always_valid_p([2.0], [1.0], tau_sq=tau_sq)
    p_z30, _ = _msprt_always_valid_p([3.0], [1.0], tau_sq=tau_sq)
    p_z31, _ = _msprt_always_valid_p([3.1], [1.0], tau_sq=tau_sq)
    assert p_z20 > 0.50  # far larger than fixed p = 0.0455
    assert p_z30 >= 0.05  # just below cutoff
    assert p_z31 < 0.05  # just above cutoff


def test_math_msprt_anytime_valid_prefix_monotonicity() -> None:
    diffs = [0.2, 0.8, 1.5, 0.4, 2.8, 1.9, 3.5]
    ses = [1.2, 1.0, 0.9, 0.8, 0.7, 0.65, 0.6]
    tau_sq = 10.0 * (ses[-1] ** 2)
    prev_p, prev_bf = 1.0, 1.0
    for k in range(1, len(diffs) + 1):
        p_k, bf_k = _msprt_always_valid_p(diffs[:k], ses[:k], tau_sq=tau_sq)
        assert p_k <= prev_p + 1e-15
        assert bf_k >= prev_bf - 1e-15
        prev_p, prev_bf = p_k, bf_k


def test_math_msprt_zero_diffs_always_returns_one_one() -> None:
    p_av, max_bf = _msprt_always_valid_p([0.0, 0.0, 0.0, 0.0], [2.0, 1.5, 1.0, 0.5], tau_sq=2.5)
    assert max_bf == 1.0
    assert p_av == 1.0


def test_math_msprt_sign_invariance() -> None:
    diffs = [0.5, -1.2, 2.3, -3.1]
    ses = [1.0, 0.9, 0.8, 0.7]
    r_pos = _msprt_always_valid_p(diffs, ses, tau_sq=4.9)
    r_neg = _msprt_always_valid_p([-d for d in diffs], ses, tau_sq=4.9)
    assert r_pos[0] == pytest.approx(r_neg[0], rel=1e-15)
    assert r_pos[1] == pytest.approx(r_neg[1], rel=1e-15)


def test_math_msprt_dimensionless_scale_invariance() -> None:
    c = 17.3
    diffs = [0.4, 1.1, 2.2]
    ses = [1.0, 0.8, 0.6]
    tau_sq = 3.6
    r1 = _msprt_always_valid_p(diffs, ses, tau_sq=tau_sq)
    r2 = _msprt_always_valid_p([d * c for d in diffs], [s * c for s in ses], tau_sq=tau_sq * (c**2))
    assert r1[0] == pytest.approx(r2[0], rel=1e-12)
    assert r1[1] == pytest.approx(r2[1], rel=1e-12)


def test_math_msprt_exponent_cap_prevents_overflow_at_extreme_z() -> None:
    p_av, max_bf = _msprt_always_valid_p([1e6], [1.0], tau_sq=10.0)
    assert np.isfinite(max_bf) and max_bf > 1e100
    assert np.isfinite(p_av) and p_av > 0.0
    expected_bf = math.sqrt(1.0 / 11.0) * math.exp(500.0)
    assert max_bf == pytest.approx(expected_bf, rel=1e-12)


def test_math_checkpoint_count_capped_at_20() -> None:
    df = _make_trajectory_df([2.5] * 50, n_per_arm_period=5, noise_sd=2.0, seed=109)
    hit = findings_by_code(check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "SEQUENTIAL_CONFIRMED")[0]
    assert hit.details["n_checkpoints"] <= 20


def test_math_min_fixed_p_le_final_fixed_p_invariant() -> None:
    for effs in ([0.44] * 10, [3.0] * 10, [2.5, 2.5, -1.5, -1.5, -1.0, -0.5, -0.2, -0.1]):
        df = _make_trajectory_df(effs, n_per_arm_period=20, noise_sd=2.0, seed=110)
        spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
        dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
        hit = run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec))[0]
        assert hit.details["min_fixed_p"] <= hit.details["final_fixed_p"] + 1e-15


def test_math_ever_fixed_significant_iff_min_fixed_p_lt_alpha() -> None:
    df = _make_trajectory_df([2.5, 2.5, -1.5, -1.5, -1.0, -0.5, -0.2, -0.1], n_per_arm_period=20, noise_sd=2.0, seed=111)
    hit = findings_by_code(check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0]
    assert hit.details["ever_fixed_significant"] == (hit.details["min_fixed_p"] < 0.05)


def test_math_alpha_crossings_within_valid_bounds() -> None:
    df = _make_trajectory_df([0.0, 3.0, -2.2, 4.0, -3.8, 15.0], n_per_arm_period=20, noise_sd=2.0, seed=112)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    d = run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec))[0].details
    assert 0 <= d["alpha_crossings"] <= d["n_checkpoints"] - 1


def test_math_final_fixed_p_equals_overall_p_value_when_no_event_time() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=113)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    d = findings_by_code(report, "PEEKING_RISK")[0].details
    assert d["final_fixed_p"] == pytest.approx(report.overall.p_value, rel=1e-12)


def test_math_strict_monotone_time_transform_invariance() -> None:
    # Monotone transform t -> exp(t/5) + 100 preserves chronological order & checkpoint set (<=20 unique times)!
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=114)
    df_t = df.assign(day=np.exp(df["day"] / 5.0) + 100.0)
    d1 = findings_by_code(check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0].details
    d2 = findings_by_code(check(df_t, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0].details
    assert d1["always_valid_p"] == pytest.approx(d2["always_valid_p"], rel=1e-12)
    assert d1["max_bayes_factor"] == pytest.approx(d2["max_bayes_factor"], rel=1e-12)
    assert d1["alpha_crossings"] == d2["alpha_crossings"]


def test_math_outcome_shift_invariance() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=115)
    d1 = findings_by_code(check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0].details
    d2 = findings_by_code(check(df.assign(kpi=df["kpi"] + 5000.0), group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0].details
    assert d1["always_valid_p"] == pytest.approx(d2["always_valid_p"], rel=1e-10)
    assert d1["final_fixed_p"] == pytest.approx(d2["final_fixed_p"], rel=1e-10)


def test_math_outcome_positive_scale_invariance() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=116)
    d1 = findings_by_code(check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0].details
    d2 = findings_by_code(check(df.assign(kpi=df["kpi"] * 50.0), group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0].details
    assert d1["always_valid_p"] == pytest.approx(d2["always_valid_p"], rel=1e-12)
    assert d1["max_bayes_factor"] == pytest.approx(d2["max_bayes_factor"], rel=1e-12)
    assert d1["final_fixed_p"] == pytest.approx(d2["final_fixed_p"], rel=1e-12)


def test_math_arm_swap_invariance() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=117)
    d1 = findings_by_code(check(df, group="variant", control="control", treatment="treatment", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0].details
    d2 = findings_by_code(check(df, group="variant", control="treatment", treatment="control", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0].details
    assert d1["always_valid_p"] == pytest.approx(d2["always_valid_p"], rel=1e-12)
    assert d1["final_fixed_p"] == pytest.approx(d2["final_fixed_p"], rel=1e-12)
    assert d1["alpha_crossings"] == d2["alpha_crossings"]


def test_math_row_shuffle_invariance() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=118)
    d1 = findings_by_code(check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0].details
    d2 = findings_by_code(check(df.sample(frac=1.0, random_state=555).reset_index(drop=True), group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0].details
    for k, v in d1.items():
        if isinstance(v, float):
            assert d2[k] == pytest.approx(v, rel=1e-12, abs=1e-12)
        else:
            assert d2[k] == v


def test_math_determinism_repeated_runs() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=119)
    j1 = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0).to_json()
    assert j1 == j2


def test_math_exact_details_schemas_both_peeking_codes() -> None:
    expected_keys = {
        "time_col",
        "n_checkpoints",
        "final_fixed_p",
        "always_valid_p",
        "max_bayes_factor",
        "alpha_crossings",
        "ever_fixed_significant",
        "min_fixed_p",
    }
    df_p = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=120)
    df_s = _make_trajectory_df([3.0] * 10, n_per_arm_period=20, noise_sd=2.0, seed=120)
    assert set(findings_by_code(check(df_p, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "PEEKING_RISK")[0].details.keys()) == expected_keys
    assert set(findings_by_code(check(df_s, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0), "SEQUENTIAL_CONFIRMED")[0].details.keys()) == expected_keys


# =============================================================================
# 4. DIRTY / HOSTILE DATA RESILIENCE (18 tests)
# =============================================================================


def test_dirty_partial_nan_in_time_col_handled() -> None:
    df = _make_trajectory_df([3.0] * 10, n_per_arm_period=20, noise_sd=2.0, seed=301)
    df["day"] = df["day"].astype(float)
    df.loc[df.index[::10], "day"] = np.nan
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_dirty_all_nan_time_col_returns_empty_safely() -> None:
    df = _make_trajectory_df([3.0] * 6, n_per_arm_period=20, noise_sd=2.0, seed=302)
    df["day"] = np.nan
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PEEKING_RISK" not in finding_codes(report)
    assert "SEQUENTIAL_CONFIRMED" not in finding_codes(report)


def test_dirty_inf_in_metric_with_time_col_cleaned() -> None:
    df = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=303)
    df.loc[0, "kpi"] = float("inf")
    df.loc[1, "kpi"] = float("-inf")
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_dirty_mixed_datetime_string_formats_in_peeking() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=304)
    fmt = {i: (f"2025-07-{i:02d}" if i % 2 == 0 else f"2025/07/{i:02d} 09:00:00") for i in range(1, 11)}
    df["ts"] = df["day"].map(fmt)
    report = check(df.drop(columns=["day"]), group="variant", metric="kpi", time_col="ts", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PEEKING_RISK" in finding_codes(report)


def test_dirty_native_datetime64_ns_column_with_event_time() -> None:
    df = _make_trajectory_df([0.0] * 4 + [0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=305)
    dates = pd.Series(pd.date_range("2025-08-01", periods=14, freq="D")).astype("datetime64[ns]")
    df["dt"] = df["day"].map({i + 1: dates.iloc[i] for i in range(14)}).astype("datetime64[ns]")
    report = check(df.drop(columns=["day"]), group="variant", metric="kpi", time_col="dt", event_time="2025-08-05", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "PEEKING_RISK")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["n_checkpoints"] == 10


def test_dirty_currency_formatted_metric_with_peeking() -> None:
    df = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=306)
    df["kpi"] = df["kpi"].map(lambda v: f"${v:.2f}")
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_dirty_percentage_formatted_metric_with_peeking() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=307)
    df["kpi"] = df["kpi"].map(lambda v: f"{v:.2f}%")
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "PEEKING_RISK" in finding_codes(report)


def test_dirty_thousands_commas_metric_with_peeking() -> None:
    df = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=308)
    df["kpi"] = (df["kpi"] * 1000.0).map(lambda v: f"{v:,.2f}")
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_dirty_utf8_bom_csv_with_peeking(tmp_path: Path) -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=309)
    p = write_csv_tmp(df, tmp_path, name="bom_peek.csv", bom=True)
    report = check(p, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "PEEKING_RISK" in finding_codes(report)


def test_dirty_gbk_csv_chinese_columns_with_peeking(tmp_path: Path) -> None:
    df = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=310)
    df = df.rename(columns={"day": "日期序号", "variant": "实验组", "kpi": "成交额"})
    p = write_csv_tmp(df, tmp_path, name="gbk_peek.csv", encoding="gbk")
    report = check(p, group="实验组", metric="成交额", time_col="日期序号", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_dirty_semicolon_csv_with_peeking(tmp_path: Path) -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=311)
    p = write_csv_tmp(df, tmp_path, name="semi_peek.csv", sep=";")
    report = check(p, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "PEEKING_RISK" in finding_codes(report)


def test_dirty_tab_tsv_with_peeking(tmp_path: Path) -> None:
    df = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=312)
    p = write_csv_tmp(df, tmp_path, name="tab_peek.tsv", sep="\t")
    report = check(p, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_dirty_pipe_csv_with_peeking(tmp_path: Path) -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=313)
    p = write_csv_tmp(df, tmp_path, name="pipe_peek.csv", sep="|")
    report = check(p, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "PEEKING_RISK" in finding_codes(report)


def test_dirty_at_csv_with_peeking(tmp_path: Path) -> None:
    df = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=314)
    p = write_csv_tmp(df, tmp_path, name="at_peek.csv", sep="@")
    report = check(p, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_dirty_multi_arm_selects_requested_arms_for_peeking() -> None:
    df_ab = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=315)
    df_ab["arm"] = np.where(df_ab["variant"] == "control", "A", "B")
    df_c = df_ab[df_ab["arm"] == "B"].copy()
    df_c["arm"] = "C"
    df_c["kpi"] = 500.0
    df_all = pd.concat([df_ab.drop(columns=["variant"]), df_c.drop(columns=["variant"])], ignore_index=True)
    report = check(df_all, group="arm", control="A", treatment="B", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert findings_by_code(report, "PEEKING_RISK")[0].severity is Severity.WARNING


def test_dirty_boolean_group_labels_with_peeking() -> None:
    df = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=316)
    df["treated"] = df["variant"] == "treatment"
    report = check(df.drop(columns=["variant"]), group="treated", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_dirty_float_group_labels_with_peeking() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=317)
    df["arm_f"] = np.where(df["variant"] == "treatment", 1.0, 0.0)
    report = check(df.drop(columns=["variant"]), group="arm_f", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "PEEKING_RISK" in finding_codes(report)


def test_dirty_staggered_arm_arrivals_across_days_handled_cleanly() -> None:
    # Control arrives on days 1,2,4,6,8,10; treatment arrives on days 1,3,5,7,9,10 -> cumulative slices stay valid!
    rng = np.random.default_rng(318)
    rows = []
    for d in (1, 2, 4, 6, 8, 10):
        for _ in range(25):
            rows.append({"day": d, "variant": "control", "kpi": float(rng.normal(10.0, 1.5))})
    for d in (1, 3, 5, 7, 9, 10):
        for _ in range(25):
            rows.append({"day": d, "variant": "treatment", "kpi": float(rng.normal(13.0, 1.5))})
    report = check(pd.DataFrame(rows), group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


# =============================================================================
# 5. API / CLI / FORMATTER / CATALOG / CONFIG CONTRACTS (17 tests)
# =============================================================================


def test_contract_omitting_time_col_adds_skipped_check_mentioning_peeking_msprt() -> None:
    df = _make_trajectory_df([3.0] * 6, n_per_arm_period=20, noise_sd=2.0, seed=401)
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    sk = [s for s in report.skipped_checks if s.check == "temporal_parallel_trends_peeking"]
    assert len(sk) == 1
    assert sk[0].unlock_hint is not None and "peeking/mSPRT" in sk[0].unlock_hint


def test_contract_providing_time_col_removes_skipped_and_passes_peeking_when_clean() -> None:
    df = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=402)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert all(s.check != "temporal_parallel_trends_peeking" for s in report.skipped_checks)
    assert "peeking" in report.passed_checks


def test_contract_warning_peeking_risk_excludes_peeking_from_passed_and_sets_caution() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=403)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "peeking" not in report.passed_checks
    assert not report.has_critical
    assert report.verdict == "PROCEED_WITH_CAUTION"


def test_contract_sequential_confirmed_keeps_looks_sound() -> None:
    df = _make_trajectory_df([3.0] * 10, n_per_arm_period=20, noise_sd=2.0, seed=404)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert report.verdict == "LOOKS_SOUND"
    assert not report.has_critical
    assert "SEQUENTIAL_CONFIRMED" in finding_codes(report)


def test_contract_next_question_populated_on_peeking_risk_and_none_on_sequential_confirmed() -> None:
    df_w = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=405)
    df_i = _make_trajectory_df([2.5, 2.5, -1.5, -1.5, -1.0, -0.5, -0.2, -0.1], n_per_arm_period=20, noise_sd=2.0, seed=405)
    df_o = _make_trajectory_df([0.0, 3.0, -2.2, 12.0], n_per_arm_period=20, noise_sd=2.0, seed=405)
    df_s = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=405)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")

    for df_case in (df_w, df_i, df_o):
        dc, dt = df_case[df_case["variant"] == "control"], df_case[df_case["variant"] == "treatment"]
        hit = run_peeking_check(dc, dt, "day", spec, _make_overall(dc, dt, spec))[0]
        assert hit.code == "PEEKING_RISK"
        assert hit.next_question is not None and len(hit.next_question) > 15

    dc_s, dt_s = df_s[df_s["variant"] == "control"], df_s[df_s["variant"] == "treatment"]
    hit_s = run_peeking_check(dc_s, dt_s, "day", spec, _make_overall(dc_s, dt_s, spec))[0]
    assert hit_s.code == "SEQUENTIAL_CONFIRMED"
    assert hit_s.next_question is None


def test_contract_strict_report_invariants_across_peeking_branches() -> None:
    for effs in ([0.44] * 10, [2.5, 2.5, -1.5, -1.5, -1.0, -0.5, -0.2, -0.1], [3.0] * 8):
        df = _make_trajectory_df(effs, n_per_arm_period=20, noise_sd=2.0, seed=406)
        report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
        assert_strict_report_invariants(report)


def test_contract_text_formatter_compact_and_verbose_for_peeking_and_confirmed() -> None:
    df_p = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=407)
    r_p = check(df_p, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "PEEKING_RISK" in r_p.to_text(verbose=False)
    assert "PEEKING_RISK" in r_p.to_text(verbose=True)

    df_s = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=407)
    r_s = check(df_s, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert "SEQUENTIAL_CONFIRMED" in r_s.to_text(verbose=False)
    assert "SEQUENTIAL_CONFIRMED" in r_s.to_text(verbose=True)


def test_contract_markdown_formatter_for_peeking_and_confirmed() -> None:
    df_p = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=408)
    assert "PEEKING_RISK" in check(df_p, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0).to_markdown()

    df_s = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=408)
    assert "SEQUENTIAL_CONFIRMED" in check(df_s, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0).to_markdown()


def test_contract_cli_check_time_peeking_text_json_md(tmp_path: Path, capsys) -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=409)
    p = write_csv_tmp(df, tmp_path, name="cli_peek.csv")
    base = ["check", str(p), "--group", "variant", "--metric", "kpi", "--time", "day", "--mode", "ab", "--permutations", "0"]

    assert main(base) == 0
    assert "PEEKING_RISK" in capsys.readouterr().out

    assert main([*base, "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "PEEKING_RISK" for f in payload["findings"])

    assert main([*base, "--format", "md"]) == 0
    assert "PEEKING_RISK" in capsys.readouterr().out


def test_contract_cli_strict_exits_0_on_warning_peeking_risk(tmp_path: Path, capsys) -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=410)
    p = write_csv_tmp(df, tmp_path, name="strict_peek_warn.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "kpi", "--time", "day", "--mode", "ab", "--permutations", "0", "--strict"])
    capsys.readouterr()
    assert rc == 0


def test_contract_cli_strict_exits_0_on_sequential_confirmed(tmp_path: Path, capsys) -> None:
    df = _make_trajectory_df([3.0] * 8, n_per_arm_period=20, noise_sd=2.0, seed=411)
    p = write_csv_tmp(df, tmp_path, name="strict_seq_ok.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "kpi", "--time", "day", "--mode", "ab", "--permutations", "0", "--strict"])
    capsys.readouterr()
    assert rc == 0


def test_contract_cli_explain_peeking_and_sequential_confirmed(capsys) -> None:
    for code in ("PEEKING_RISK", "SEQUENTIAL_CONFIRMED"):
        assert main(["explain", code]) == 0
        assert f"Code: {code}" in capsys.readouterr().out
        assert main(["explain", code, "--format", "json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["code"] == code and payload["probe"] == "peeking"


def test_contract_cli_list_checks_includes_peeking_codes(capsys) -> None:
    assert main(["list-checks", "--format", "json"]) == 0
    items = {d["code"]: d for d in json.loads(capsys.readouterr().out)}
    for code in ("PEEKING_RISK", "SEQUENTIAL_CONFIRMED"):
        assert code in items and items[code]["probe"] == "peeking"


def test_contract_missing_time_col_raises_validation_error() -> None:
    df = _make_trajectory_df([3.0] * 6, n_per_arm_period=20, noise_sd=2.0, seed=414)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="variant", metric="kpi", time_col="dayz", n_permutations=0)
    assert exc_info.value.hint is not None and "day" in exc_info.value.hint


def test_contract_check_path_vs_dataframe_parity(tmp_path: Path) -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=415)
    p = write_csv_tmp(df, tmp_path, name="parity_peek.csv")
    r_df = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    r_path = check(p, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert r_df.verdict == r_path.verdict
    assert finding_codes(r_df) == finding_codes(r_path)
    d1 = findings_by_code(r_df, "PEEKING_RISK")[0].details
    d2 = findings_by_code(r_path, "PEEKING_RISK")[0].details
    assert d1["always_valid_p"] == pytest.approx(d2["always_valid_p"], rel=1e-10)
    assert d1["max_bayes_factor"] == pytest.approx(d2["max_bayes_factor"], rel=1e-10)


def test_contract_catalog_entries_complete_for_peeking_codes() -> None:
    for code in ("PEEKING_RISK", "SEQUENTIAL_CONFIRMED"):
        doc = CHECK_CATALOG[code]
        assert doc.probe == "peeking"
        assert "--time" in doc.activation
        assert len(doc.what_it_checks) > 20
        assert len(doc.agent_guidance) > 20


def test_contract_interpretation_guardrails_present_on_peeking_report() -> None:
    df = _make_trajectory_df([0.44] * 10, n_per_arm_period=20, noise_sd=2.0, seed=417)
    report = check(df, group="variant", metric="kpi", time_col="day", mode="ab", n_permutations=0)
    assert len(report.interpretation_guardrails) >= 2
    assert all(isinstance(g, str) and len(g) > 20 for g in report.interpretation_guardrails)
