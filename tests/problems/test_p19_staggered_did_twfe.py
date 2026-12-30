"""Problem P19: Staggered DiD Adoption & Negative-Weight TWFE / Switching Off unit test suite.

Covers `src/causallint/checks/staggered.py` across true-positive detection regimes,
true-negative / boundary anti-false-positive regimes, exact mathematical invariants,
dirty/hostile data resilience, and API/CLI/Formatter/Catalog contracts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causallint import InputValidationError, MetricKind, MetricSpec, Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks.staggered import run_staggered_did_check
from causallint.cli import main as cli_main
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_cohort_df(
    *,
    cohorts: list[float | int | None],
    rows_per_cohort: int = 30,
    seed: int = 1901,
) -> pd.DataFrame:
    """Create a Mode A dataset with explicit adoption cohort column."""
    rng = np.random.default_rng(seed)
    rows = []
    for idx, c in enumerate(cohorts):
        for r in range(rows_per_cohort):
            is_never = c is None or (isinstance(c, (int, float)) and (np.isnan(c) or c <= 0))
            treated = 0 if is_never else (1 if r >= rows_per_cohort // 2 else 0)
            y = 50.0 + 3.0 * idx * treated + rng.normal(0.0, 2.0)
            rows.append({"treated": treated, "cohort_year": c, "outcome": y})
    return pd.DataFrame(rows)


def _make_staggered_panel_df(
    *,
    cohort_adopt_times: list[int],
    units_per_cohort: int = 10,
    n_never_units: int = 0,
    n_always_units: int = 0,
    periods: list[int] | None = None,
    dynamic_slope: float = 0.0,
    switch_off_units: int = 0,
    seed: int = 1902,
) -> pd.DataFrame:
    """Create a Mode B panel dataset with --unit and --time."""
    rng = np.random.default_rng(seed)
    if periods is None:
        periods = list(range(1, 9))
    rows = []
    uid = 0

    for _ in range(n_never_units):
        uid += 1
        u_fe = rng.normal(0.0, 1.0)
        for t in periods:
            rows.append({"unit_id": f"U{uid:03d}", "period": t, "treated": 0, "outcome": 20.0 + u_fe + rng.normal(0.0, 1.0)})

    for _ in range(n_always_units):
        uid += 1
        u_fe = rng.normal(0.0, 1.0)
        for t in periods:
            rows.append({"unit_id": f"U{uid:03d}", "period": t, "treated": 1, "outcome": 25.0 + u_fe + rng.normal(0.0, 1.0)})

    switched_done = 0
    for adopt_t in cohort_adopt_times:
        for _ in range(units_per_cohort):
            uid += 1
            u_fe = rng.normal(0.0, 1.0)
            do_switch_off = switched_done < switch_off_units
            if do_switch_off:
                switched_done += 1
            for t in periods:
                tr = 0 if (t < adopt_t or (do_switch_off and t >= adopt_t + 2)) else 1
                rel_t = max(t - adopt_t, 0)
                y = 20.0 + u_fe + tr * (3.0 + dynamic_slope * rel_t) + rng.normal(0.0, 1.0)
                rows.append({"unit_id": f"U{uid:03d}", "period": t, "treated": tr, "outcome": y})

    return pd.DataFrame(rows)


# =============================================================================
# Section A: True-Positive Detection Regimes (26 tests)
# =============================================================================


def test_tp_mode_a_three_cohorts_no_never_treated_critical() -> None:
    df = _make_cohort_df(cohorts=[2018, 2020, 2022], rows_per_cohort=30, seed=101)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["n_adoption_cohorts"] == 3
    assert f.details["never_treated_rows"] == 0


def test_tp_mode_a_four_cohorts_no_never_treated_critical() -> None:
    df = _make_cohort_df(cohorts=[1, 2, 3, 4], rows_per_cohort=25, seed=102)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["n_adoption_cohorts"] == 4


def test_tp_mode_a_two_cohorts_no_never_treated_warning() -> None:
    df = _make_cohort_df(cohorts=[2020, 2022], rows_per_cohort=30, seed=103)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["n_adoption_cohorts"] == 2
    assert f.details["never_treated_rows"] == 0


def test_tp_mode_a_three_cohorts_with_nan_never_treated_warning() -> None:
    df = _make_cohort_df(cohorts=[None, 2019, 2021, 2023], rows_per_cohort=30, seed=104)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["n_adoption_cohorts"] == 3
    assert f.details["never_treated_rows"] == 30


def test_tp_mode_a_three_cohorts_with_zero_sentinel_never_treated_warning() -> None:
    df = _make_cohort_df(cohorts=[0, 2019, 2021, 2023], rows_per_cohort=25, seed=105)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["n_adoption_cohorts"] == 3
    assert f.details["never_treated_rows"] == 25
    assert 0.0 not in f.details["cohorts"]


def test_tp_mode_a_three_cohorts_with_negative_sentinel_never_treated_warning() -> None:
    df = _make_cohort_df(cohorts=[-1, 2019, 2021, 2023], rows_per_cohort=25, seed=106)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["n_adoption_cohorts"] == 3
    assert f.details["never_treated_rows"] == 25


def test_tp_mode_a_two_cohorts_with_never_treated_warning() -> None:
    df = _make_cohort_df(cohorts=[None, 2020, 2022], rows_per_cohort=30, seed=107)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["n_adoption_cohorts"] == 2
    assert f.details["never_treated_rows"] == 30


def test_tp_mode_a_iso_date_cohorts_critical() -> None:
    rng = np.random.default_rng(108)
    dates = ["2022-01-01"] * 30 + ["2022-06-01"] * 30 + ["2023-01-01"] * 30
    treated = ([0] * 15 + [1] * 15) * 3
    df = pd.DataFrame({"treated": treated, "adopt_date": dates, "outcome": 10.0 + 2.0 * np.array(treated) + rng.normal(0, 1, 90)})
    rep = check(df, group="treated", metric="outcome", cohort_time_col="adopt_date", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["n_adoption_cohorts"] == 3
    assert f.details["never_treated_rows"] == 0


def test_tp_mode_a_iso_date_cohorts_with_nat_never_treated_warning() -> None:
    rng = np.random.default_rng(109)
    # >= 80% valid dates so _to_numeric_time parses as datetime (10% NaT never-treated)
    dates = ["2022-01-01"] * 30 + ["2022-06-01"] * 30 + ["2023-01-01"] * 30 + [None] * 10
    treated = ([0] * 15 + [1] * 15) * 3 + [0] * 10
    df = pd.DataFrame({"treated": treated, "adopt_date": dates, "outcome": 10.0 + rng.normal(0, 1, 100)})
    rep = check(df, group="treated", metric="outcome", cohort_time_col="adopt_date", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["n_adoption_cohorts"] == 3
    assert f.details["never_treated_rows"] == 10


def test_tp_mode_a_many_cohorts_over_15_caps_details_list() -> None:
    df = _make_cohort_df(cohorts=list(range(2001, 2021)), rows_per_cohort=12, seed=110)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.details["n_adoption_cohorts"] == 20
    assert len(f.details["cohorts"]) == 15
    assert len(f.details["treated_cohort_outcome_means"]) == 10


def test_tp_mode_a_float_period_cohorts() -> None:
    df = _make_cohort_df(cohorts=[1.5, 2.5, 3.5], rows_per_cohort=20, seed=111)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["cohorts"] == [1.5, 2.5, 3.5]


def test_tp_mode_a_negative_only_cohorts_no_positive() -> None:
    # When ALL cohorts are negative (no positive values exist), negative values are NOT treated as never-treated sentinel
    rng = np.random.default_rng(112)
    df = pd.DataFrame(
        {
            "treated": ([0] * 10 + [1] * 10) * 3,
            "rel_cohort": [-3] * 20 + [-2] * 20 + [-1] * 20,
            "outcome": 10.0 + rng.normal(0, 1, 60),
        }
    )
    rep = check(df, group="treated", metric="outcome", cohort_time_col="rel_cohort", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["n_adoption_cohorts"] == 3
    assert f.details["never_treated_rows"] == 0


def test_tp_mode_a_ratio_metric_staggered() -> None:
    df = _make_cohort_df(cohorts=[2019, 2021, 2023], rows_per_cohort=20, seed=113)
    df["orders"] = np.clip(df["outcome"], 1.0, None)
    df["visits"] = 10.0
    rep = check(df, group="treated", num="orders", den="visits", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["treated_cohort_outcome_means"] == []


def test_tp_mode_b_three_cohorts_no_never_treated_critical() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=8, n_never_units=0, seed=114)
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["n_adoption_cohorts"] == 3
    assert f.details["never_treated_units"] == 0


def test_tp_mode_b_three_cohorts_with_never_treated_dynamic_trend_critical() -> None:
    df = _make_staggered_panel_df(
        cohort_adopt_times=[2, 4, 6],
        units_per_cohort=8,
        n_never_units=10,
        dynamic_slope=2.5,
        seed=115,
    )
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["never_treated_units"] == 10
    assert f.details["dynamic_post_trend_p"] < 0.05


def test_tp_mode_b_three_cohorts_with_never_treated_static_effect_warning() -> None:
    df = _make_staggered_panel_df(
        cohort_adopt_times=[2, 4, 6],
        units_per_cohort=8,
        n_never_units=10,
        dynamic_slope=0.0,
        seed=116,
    )
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["never_treated_units"] == 10
    assert f.details["dynamic_post_trend_p"] >= 0.05


def test_tp_mode_b_two_cohorts_no_never_treated_warning() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[3, 6], units_per_cohort=8, n_never_units=0, dynamic_slope=2.0, seed=117)
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["n_adoption_cohorts"] == 2


def test_tp_mode_b_two_cohorts_with_never_and_always_treated_warning() -> None:
    df = _make_staggered_panel_df(
        cohort_adopt_times=[3, 6],
        units_per_cohort=6,
        n_never_units=5,
        n_always_units=4,
        seed=118,
    )
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["never_treated_units"] == 5
    assert f.details["always_treated_units"] == 4


def test_tp_mode_b_switching_off_only_single_cohort() -> None:
    df = _make_staggered_panel_df(
        cohort_adopt_times=[3],
        units_per_cohort=10,
        n_never_units=5,
        switch_off_units=4,
        seed=119,
    )
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "TREATMENT_SWITCHING_OFF" in codes
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in codes
    sw = findings_by_code(rep, "TREATMENT_SWITCHING_OFF")[0]
    assert sw.severity is Severity.WARNING
    assert sw.details["switched_off_units"] == 4


def test_tp_mode_b_switching_off_single_unit_triggers() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[4], units_per_cohort=8, n_never_units=4, switch_off_units=1, seed=120)
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    sw = findings_by_code(rep, "TREATMENT_SWITCHING_OFF")[0]
    assert sw.details["switched_off_units"] == 1


def test_tp_mode_b_switching_off_multiple_toggles_counted_once_per_unit() -> None:
    # Single unit oscillating 0->1->0->1->0 across 8 periods counts as 1 switched_off_unit
    rows = []
    for t in range(1, 9):
        rows.append({"unit_id": "U_OSC", "period": t, "treated": t % 2, "outcome": 10.0 + t})
        rows.append({"unit_id": "U_N1", "period": t, "treated": 0, "outcome": 10.0})
        rows.append({"unit_id": "U_A1", "period": t, "treated": 1, "outcome": 12.0})
    df = pd.DataFrame(rows)
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    sw = findings_by_code(rep, "TREATMENT_SWITCHING_OFF")[0]
    assert sw.details["switched_off_units"] == 1


def test_tp_mode_b_co_occurrence_staggered_and_switching_off() -> None:
    df = _make_staggered_panel_df(
        cohort_adopt_times=[2, 4, 6],
        units_per_cohort=6,
        n_never_units=0,
        switch_off_units=3,
        seed=122,
    )
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "TREATMENT_SWITCHING_OFF")[0].severity is Severity.WARNING
    assert findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0].severity is Severity.CRITICAL


def test_tp_mode_b_iso_date_panel_staggered() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, n_never_units=0, seed=123)
    df["date"] = df["period"].map(lambda p: f"2023-0{p}-01")
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="date", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["n_adoption_cohorts"] == 3


def test_tp_mode_b_unsorted_panel_rows_sorted_before_detection() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, switch_off_units=2, seed=124)
    # Reverse sort completely to verify internal sorting by [unit, _cl_time]
    df_rev = df.iloc[::-1].reset_index(drop=True)
    rep = check(df_rev, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0].details["cohorts"] == [2.0, 4.0, 6.0]
    assert findings_by_code(rep, "TREATMENT_SWITCHING_OFF")[0].details["switched_off_units"] == 2


def test_tp_mode_b_ratio_metric_staggered_no_dynamic_p() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, n_never_units=0, seed=125)
    df["orders"] = np.clip(df["outcome"], 1.0, None)
    df["visits"] = 10.0
    rep = check(df, group="treated", num="orders", den="visits", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["dynamic_post_trend_p"] is None


def test_tp_mode_b_binary_outcome_staggered_dynamic_decay() -> None:
    rng = np.random.default_rng(126)
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=12, n_never_units=10, periods=list(range(1, 11)), seed=126)
    # Compute adoption time per unit and make binary conversion decay strongly with exposure duration
    adopt = df.loc[df["treated"] == 1].groupby("unit_id")["period"].min()
    rel = df["period"] - df["unit_id"].map(adopt).fillna(999)
    p_conv = np.where(df["treated"] == 1, np.clip(0.85 - 0.12 * np.maximum(rel, 0), 0.05, 0.95), 0.25)
    df["converted"] = rng.binomial(1, p_conv)
    rep = check(df, group="treated", metric="converted", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["dynamic_post_trend_p"] < 0.05


# =============================================================================
# Section B: True-Negative & Boundary Anti-False-Positive Regimes (20 tests)
# =============================================================================


def test_tn_mode_a_single_cohort_no_never_treated_no_risk() -> None:
    df = _make_cohort_df(cohorts=[2020], rows_per_cohort=60, seed=201)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)


def test_tn_mode_a_single_cohort_with_nan_never_treated_standard_2x2_did() -> None:
    df = _make_cohort_df(cohorts=[None, 2020], rows_per_cohort=50, seed=202)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)


def test_tn_mode_a_single_cohort_with_zero_sentinel_standard_2x2_did() -> None:
    df = _make_cohort_df(cohorts=[0, 2020], rows_per_cohort=50, seed=203)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)


def test_tn_mode_a_single_cohort_with_negative_sentinel_no_risk() -> None:
    df = _make_cohort_df(cohorts=[-1, 2020], rows_per_cohort=50, seed=204)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)


def test_tn_mode_a_all_nan_cohort_time_no_risk() -> None:
    rng = np.random.default_rng(205)
    df = pd.DataFrame({"treated": [0] * 30 + [1] * 30, "cohort_year": [np.nan] * 60, "outcome": rng.normal(0, 1, 60)})
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)


def test_tn_mode_a_all_zero_cohort_time_no_risk() -> None:
    rng = np.random.default_rng(206)
    df = pd.DataFrame({"treated": [0] * 30 + [1] * 30, "cohort_year": [0] * 60, "outcome": rng.normal(0, 1, 60)})
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)


def test_tn_mode_b_simultaneous_rollout_single_adoption_time_no_risk() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[4], units_per_cohort=10, n_never_units=10, seed=207)
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)
    assert "TREATMENT_SWITCHING_OFF" not in finding_codes(rep)


def test_tn_mode_b_static_ab_panel_never_and_always_treated_only() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[], units_per_cohort=0, n_never_units=15, n_always_units=15, seed=208)
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)
    assert "TREATMENT_SWITCHING_OFF" not in finding_codes(rep)
    assert "staggered_did" in rep.passed_checks


def test_tn_mode_b_single_period_cross_section_no_risk() -> None:
    rng = np.random.default_rng(209)
    df = pd.DataFrame(
        {
            "unit_id": [f"U{i}" for i in range(60)],
            "period": [2023] * 60,
            "treated": [0] * 30 + [1] * 30,
            "outcome": rng.normal(10.0, 2.0, size=60),
        }
    )
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)
    assert "TREATMENT_SWITCHING_OFF" not in finding_codes(rep)


def test_tn_mode_b_panel_fewer_than_20_rows_skipped() -> None:
    # 18 rows total (< 20 gate) across 2 staggered cohorts
    rows = []
    for t in (1, 2, 3):
        rows.append({"unit_id": "U1", "period": t, "treated": int(t >= 2), "outcome": 10.0 + t})
        rows.append({"unit_id": "U2", "period": t, "treated": int(t >= 3), "outcome": 10.0 + t})
        rows.append({"unit_id": "U3", "period": t, "treated": int(t >= 2), "outcome": 11.0 + t})
        rows.append({"unit_id": "U4", "period": t, "treated": int(t >= 3), "outcome": 11.0 + t})
        rows.append({"unit_id": "U5", "period": t, "treated": 0, "outcome": 10.0})
        rows.append({"unit_id": "U6", "period": t, "treated": 1, "outcome": 12.0})
    df = pd.DataFrame(rows)
    assert len(df) == 18
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)


def test_tn_mode_b_exact_20_rows_eligible() -> None:
    rows = []
    for t in (1, 2, 3, 4):
        rows.append({"unit_id": "U1", "period": t, "treated": int(t >= 2), "outcome": 10.0 + t})
        rows.append({"unit_id": "U2", "period": t, "treated": int(t >= 3), "outcome": 10.0 + t})
        rows.append({"unit_id": "U3", "period": t, "treated": int(t >= 2), "outcome": 11.0 + t})
        rows.append({"unit_id": "U4", "period": t, "treated": int(t >= 3), "outcome": 11.0 + t})
        rows.append({"unit_id": "U5", "period": t, "treated": 0, "outcome": 10.0})
    df = pd.DataFrame(rows)
    assert len(df) == 20
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(rep)


def test_tn_mode_b_monotone_absorbing_treatment_no_switch_off() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, switch_off_units=0, seed=212)
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(rep)
    assert "TREATMENT_SWITCHING_OFF" not in finding_codes(rep)


def test_tn_mode_a_takes_precedence_over_mode_b_no_switch_off() -> None:
    # Panel has switching off in Mode B, yet passing single-cohort cohort_time_col takes Mode A early return
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, switch_off_units=3, seed=213)
    df["cohort_year"] = 2020
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)
    assert "TREATMENT_SWITCHING_OFF" not in finding_codes(rep)


def test_tn_neither_cohort_nor_panel_skips_probe() -> None:
    df = _make_cohort_df(cohorts=[2019, 2021, 2023], seed=214)
    rep = check(df, group="treated", metric="outcome", mode="observational", n_permutations=0)
    assert any(sk.check == "staggered_did" for sk in rep.skipped_checks)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)


def test_tn_unit_without_time_skips_staggered() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, seed=215)
    rep = check(df, group="treated", metric="outcome", unit="unit_id", mode="observational", n_permutations=0)
    assert any(sk.check == "staggered_did" for sk in rep.skipped_checks)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)


def test_tn_time_without_unit_skips_staggered() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, seed=216)
    rep = check(df, group="treated", metric="outcome", time_col="period", mode="observational", n_permutations=0)
    assert any(sk.check == "staggered_did" for sk in rep.skipped_checks)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)


def test_tn_mode_b_dynamic_trend_fewer_than_20_post_rows_no_escalation() -> None:
    # 3 cohorts + never-treated, total post-adoption rows among adopters < 20 -> dynamic_post_trend_p is None -> WARNING
    rows = []
    for t in (1, 2, 3, 4):
        rows.append({"unit_id": "U_A", "period": t, "treated": int(t >= 2), "outcome": 10.0 + 5.0 * t})
        rows.append({"unit_id": "U_B", "period": t, "treated": int(t >= 3), "outcome": 10.0 + 5.0 * t})
        rows.append({"unit_id": "U_C", "period": t, "treated": int(t >= 4), "outcome": 10.0 + 5.0 * t})
        for j in range(4):
            rows.append({"unit_id": f"U_N{j}", "period": t, "treated": 0, "outcome": 10.0})
    df = pd.DataFrame(rows)  # 6 post-adoption rows (< 20)
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["dynamic_post_trend_p"] is None


def test_tn_mode_b_dynamic_trend_constant_post_outcome_no_escalation() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, n_never_units=6, seed=218)
    df.loc[df["treated"] == 1, "outcome"] = 42.0
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["dynamic_post_trend_p"] is None


def test_tn_mode_b_dynamic_trend_single_rel_time_zero_std_no_escalation() -> None:
    # Every adopting unit is observed only at pre-period and at rel_t == 0 (std(_rel_t) == 0)
    rows = []
    for u_i, adopt_t in enumerate([2, 4, 6] * 8):
        uid = f"U{u_i}"
        rows.append({"unit_id": uid, "period": adopt_t - 1, "treated": 0, "outcome": 10.0})
        rows.append({"unit_id": uid, "period": adopt_t, "treated": 1, "outcome": 15.0 + u_i * 0.1})
    for j in range(6):
        for t in (1, 2, 4, 6):
            rows.append({"unit_id": f"N{j}", "period": t, "treated": 0, "outcome": 10.0})
    df = pd.DataFrame(rows)
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.details["dynamic_post_trend_p"] is None


def test_tn_mode_a_treated_cohort_means_skips_tiny_cohorts_lt_5() -> None:
    # Cohort 2022 has only 3 treated rows (< 5), while 2020 has 15 treated rows
    rng = np.random.default_rng(220)
    df = pd.DataFrame(
        {
            "treated": [0] * 15 + [1] * 15 + [0] * 10 + [1] * 3,
            "cohort_year": [2020] * 30 + [2022] * 13,
            "outcome": rng.normal(10.0, 1.0, size=43),
        }
    )
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.details["n_adoption_cohorts"] == 2
    assert len(f.details["treated_cohort_outcome_means"]) == 1


# =============================================================================
# Section C: Mathematical Invariants & Exact Numerical Cross-Checks (20 tests)
# =============================================================================


def test_math_mode_a_exact_cohort_set_and_sorted_order() -> None:
    df = _make_cohort_df(cohorts=[2024, 2018, 2021, 2019], rows_per_cohort=20, seed=301)
    d = findings_by_code(
        check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0),
        "STAGGERED_ADOPTION_TWFE_RISK",
    )[0].details
    assert d["cohorts"] == [2018.0, 2019.0, 2021.0, 2024.0]
    assert d["n_adoption_cohorts"] == 4


def test_math_mode_a_exact_never_treated_row_count_mixed_nan_and_zero() -> None:
    rng = np.random.default_rng(302)
    df = pd.DataFrame(
        {
            "treated": [0] * 35 + [1] * 30,
            "cohort_year": [np.nan] * 12 + [0] * 13 + [-5] * 10 + [2020] * 15 + [2022] * 15,
            "outcome": rng.normal(20.0, 1.0, size=65),
        }
    )
    d = findings_by_code(
        check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0),
        "STAGGERED_ADOPTION_TWFE_RISK",
    )[0].details
    assert d["never_treated_rows"] == 12 + 13 + 10
    assert d["cohorts"] == [2020.0, 2022.0]


def test_math_mode_a_exact_treated_cohort_outcome_means() -> None:
    df = _make_cohort_df(cohorts=[2019, 2021, 2023], rows_per_cohort=20, seed=303)
    d = findings_by_code(
        check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0),
        "STAGGERED_ADOPTION_TWFE_RISK",
    )[0].details
    expected = [
        float(df.loc[(df["treated"] == 1) & (df["cohort_year"] == c), "outcome"].mean())
        for c in (2019, 2021, 2023)
    ]
    assert len(d["treated_cohort_outcome_means"]) == 3
    for got, ref in zip(d["treated_cohort_outcome_means"], expected, strict=True):
        assert abs(got - ref) < 1e-12


def test_math_mode_a_cohort_means_excludes_control_rows() -> None:
    df = pd.DataFrame(
        {
            "treated": [0] * 10 + [1] * 10 + [0] * 10 + [1] * 10,
            "cohort_year": [2020] * 20 + [2022] * 20,
            "outcome": [999.0] * 10 + [10.0] * 10 + [888.0] * 10 + [20.0] * 10,
        }
    )
    d = findings_by_code(
        check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0),
        "STAGGERED_ADOPTION_TWFE_RISK",
    )[0].details
    assert d["treated_cohort_outcome_means"] == [10.0, 20.0]


def test_math_mode_b_exact_unit_partition_accounting() -> None:
    df = _make_staggered_panel_df(
        cohort_adopt_times=[2, 4, 6],
        units_per_cohort=5,
        n_never_units=7,
        n_always_units=3,
        seed=305,
    )
    d = findings_by_code(
        check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0),
        "STAGGERED_ADOPTION_TWFE_RISK",
    )[0].details
    assert d["never_treated_units"] == 7
    assert d["always_treated_units"] == 3
    assert d["never_treated_units"] + d["always_treated_units"] + 15 == df["unit_id"].nunique()


def test_math_mode_b_exact_first_adoption_time_per_unit() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[3, 5, 7], units_per_cohort=5, n_never_units=4, n_always_units=4, seed=306)
    d = findings_by_code(
        check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0),
        "STAGGERED_ADOPTION_TWFE_RISK",
    )[0].details
    assert d["cohorts"] == [3.0, 5.0, 7.0]


def test_math_mode_b_always_treated_units_excluded_from_adoption_cohorts() -> None:
    # Always-treated units have treated==1 at t=1, yet t=1 must NOT appear as an adoption cohort!
    df = _make_staggered_panel_df(cohort_adopt_times=[4, 6], units_per_cohort=5, n_always_units=10, periods=[1, 2, 3, 4, 5, 6, 7], seed=307)
    d = findings_by_code(
        check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0),
        "STAGGERED_ADOPTION_TWFE_RISK",
    )[0].details
    assert d["cohorts"] == [4.0, 6.0]
    assert 1.0 not in d["cohorts"]


def test_math_mode_b_exact_switched_off_unit_count() -> None:
    # Construct exact unit classes: 2 pure switchers (0->1->0), 1 start-high dropper (1->0), 3 monotonic adopters, 2 never, 2 always
    rows = []
    trajs = {
        "SW1": [0, 1, 1, 0, 0],
        "SW2": [0, 0, 1, 0, 1],
        "DROP1": [1, 1, 0, 0, 0],
        "MONO1": [0, 1, 1, 1, 1],
        "MONO2": [0, 0, 1, 1, 1],
        "MONO3": [0, 0, 0, 1, 1],
        "NEV1": [0, 0, 0, 0, 0],
        "NEV2": [0, 0, 0, 0, 0],
        "ALW1": [1, 1, 1, 1, 1],
        "ALW2": [1, 1, 1, 1, 1],
    }
    for uid, seq in trajs.items():
        for t, tr in enumerate(seq, start=1):
            rows.append({"unit_id": uid, "period": t, "treated": tr, "outcome": 10.0 + tr})
    df = pd.DataFrame(rows)
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "TREATMENT_SWITCHING_OFF")[0].details["switched_off_units"] == 3
    st = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0].details
    assert st["never_treated_units"] == 2
    assert st["always_treated_units"] == 2


def test_math_mode_b_exact_dynamic_post_trend_p_matches_linregress() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=8, n_never_units=5, n_always_units=3, dynamic_slope=1.2, seed=309)
    d = findings_by_code(
        check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0),
        "STAGGERED_ADOPTION_TWFE_RISK",
    )[0].details

    # Manual reference calculation matching staggered.py
    adopt_map = {}
    for uid, grp in df.sort_values(["unit_id", "period"]).groupby("unit_id"):
        tr = grp["treated"].to_numpy()
        ts = grp["period"].to_numpy(dtype=float)
        if np.any(tr == 1) and not np.all(tr == 1):
            adopt_map[uid] = float(ts[int(np.argmax(tr == 1))])
    post = df.loc[df["unit_id"].isin(adopt_map) & (df["treated"] == 1)].copy()
    rel_t = (post["period"] - post["unit_id"].map(adopt_map)).to_numpy(dtype=float)
    p_ref = float(stats.linregress(rel_t, post["outcome"].to_numpy(dtype=float)).pvalue)
    assert abs(d["dynamic_post_trend_p"] - p_ref) < 1e-12


def test_math_mode_b_time_shift_invariance() -> None:
    df1 = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, n_never_units=5, dynamic_slope=1.5, switch_off_units=2, seed=310)
    df2 = df1.copy()
    df2["period"] += 100
    r1 = check(df1, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    r2 = check(df2, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    s1 = findings_by_code(r1, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    s2 = findings_by_code(r2, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert s1.severity is s2.severity
    assert [c + 100.0 for c in s1.details["cohorts"]] == s2.details["cohorts"]
    assert abs(s1.details["dynamic_post_trend_p"] - s2.details["dynamic_post_trend_p"]) < 1e-12
    assert findings_by_code(r1, "TREATMENT_SWITCHING_OFF")[0].details["switched_off_units"] == findings_by_code(r2, "TREATMENT_SWITCHING_OFF")[0].details["switched_off_units"]


def test_math_mode_b_time_positive_scale_invariance() -> None:
    df1 = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, n_never_units=5, dynamic_slope=1.5, seed=311)
    df2 = df1.copy()
    df2["period"] = df2["period"] * 7.0
    s1 = findings_by_code(check(df1, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0), "STAGGERED_ADOPTION_TWFE_RISK")[0]
    s2 = findings_by_code(check(df2, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0), "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert [c * 7.0 for c in s1.details["cohorts"]] == s2.details["cohorts"]
    assert abs(s1.details["dynamic_post_trend_p"] - s2.details["dynamic_post_trend_p"]) < 1e-12


def test_math_mode_a_cohort_time_shift_invariance() -> None:
    df1 = _make_cohort_df(cohorts=[2018, 2020, 2022], rows_per_cohort=20, seed=312)
    df2 = df1.copy()
    df2["cohort_year"] += 10
    d1 = findings_by_code(check(df1, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0), "STAGGERED_ADOPTION_TWFE_RISK")[0].details
    d2 = findings_by_code(check(df2, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0), "STAGGERED_ADOPTION_TWFE_RISK")[0].details
    assert [c + 10.0 for c in d1["cohorts"]] == d2["cohorts"]
    assert d1["never_treated_rows"] == d2["never_treated_rows"]
    assert d1["treated_cohort_outcome_means"] == d2["treated_cohort_outcome_means"]


def test_math_mode_b_outcome_affine_invariance() -> None:
    df1 = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, n_never_units=5, dynamic_slope=1.5, seed=313)
    df2 = df1.copy()
    df2["outcome"] = 3.0 * df2["outcome"] + 50.0
    d1 = findings_by_code(check(df1, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0), "STAGGERED_ADOPTION_TWFE_RISK")[0].details
    d2 = findings_by_code(check(df2, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0), "STAGGERED_ADOPTION_TWFE_RISK")[0].details
    assert abs(d1["dynamic_post_trend_p"] - d2["dynamic_post_trend_p"]) < 1e-11


def test_math_mode_a_row_shuffle_invariance() -> None:
    df1 = _make_cohort_df(cohorts=[None, 2019, 2021, 2023], rows_per_cohort=20, seed=314)
    df2 = df1.sample(frac=1.0, random_state=19).reset_index(drop=True)
    d1 = findings_by_code(check(df1, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0), "STAGGERED_ADOPTION_TWFE_RISK")[0].details
    d2 = findings_by_code(check(df2, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0), "STAGGERED_ADOPTION_TWFE_RISK")[0].details
    assert d1["cohorts"] == d2["cohorts"]
    assert d1["never_treated_rows"] == d2["never_treated_rows"]
    for a, b in zip(d1["treated_cohort_outcome_means"], d2["treated_cohort_outcome_means"], strict=True):
        assert abs(a - b) < 1e-10


def test_math_mode_b_row_shuffle_invariance() -> None:
    df1 = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, n_never_units=4, dynamic_slope=1.5, switch_off_units=2, seed=315)
    df2 = df1.sample(frac=1.0, random_state=29).reset_index(drop=True)
    r1 = check(df1, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    r2 = check(df2, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    d1 = findings_by_code(r1, "STAGGERED_ADOPTION_TWFE_RISK")[0].details
    d2 = findings_by_code(r2, "STAGGERED_ADOPTION_TWFE_RISK")[0].details
    assert d1["cohorts"] == d2["cohorts"]
    assert d1["never_treated_units"] == d2["never_treated_units"]
    assert abs(d1["dynamic_post_trend_p"] - d2["dynamic_post_trend_p"]) < 1e-12


def test_math_determinism_across_repeated_calls() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, seed=316)
    j1 = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0).to_json()
    j2 = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0).to_json()
    assert j1 == j2


def test_math_negative_weight_twfe_classic_goodman_bacon_dgp() -> None:
    # Classic Goodman-Bacon / de Chaisemartin-D'Haultfoeuille sign-reversal DGP:
    # Every unit-period ATT > 0, early adopters grow steeply (+1, +5, +9, +13...), late adopters get +1 -> pooled TWFE beta < 0!
    df = _make_staggered_panel_df(
        cohort_adopt_times=[2, 4, 6],
        units_per_cohort=10,
        n_never_units=0,
        periods=list(range(1, 9)),
        dynamic_slope=4.0,
        seed=317,
    )
    # Verify pooled TWFE (within-unit and within-period demeaned) actually assigns negative estimate
    y_dm = df["outcome"] - df.groupby("unit_id")["outcome"].transform("mean") - df.groupby("period")["outcome"].transform("mean") + df["outcome"].mean()
    d_dm = df["treated"] - df.groupby("unit_id")["treated"].transform("mean") - df.groupby("period")["treated"].transform("mean") + df["treated"].mean()
    twfe_beta = float(np.dot(d_dm, y_dm) / np.dot(d_dm, d_dm))
    assert twfe_beta < 0.0  # naive TWFE reverses sign despite strictly positive ATT everywhere!
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0].severity is Severity.CRITICAL


def test_math_mode_a_details_schema_exact_keys() -> None:
    df = _make_cohort_df(cohorts=[2019, 2021, 2023], seed=318)
    d = findings_by_code(
        check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0),
        "STAGGERED_ADOPTION_TWFE_RISK",
    )[0].details
    assert set(d.keys()) == {
        "cohort_time_col",
        "n_adoption_cohorts",
        "cohorts",
        "never_treated_rows",
        "treated_cohort_outcome_means",
    }


def test_math_mode_b_staggered_details_schema_exact_keys() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, seed=319)
    d = findings_by_code(
        check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0),
        "STAGGERED_ADOPTION_TWFE_RISK",
    )[0].details
    assert set(d.keys()) == {
        "n_adoption_cohorts",
        "cohorts",
        "never_treated_units",
        "always_treated_units",
        "dynamic_post_trend_p",
    }


def test_math_mode_b_switch_off_details_schema_exact_keys() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[3], units_per_cohort=6, switch_off_units=2, seed=320)
    d = findings_by_code(
        check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0),
        "TREATMENT_SWITCHING_OFF",
    )[0].details
    assert set(d.keys()) == {"switched_off_units", "unit_col", "time_col"}


# =============================================================================
# Section D: Dirty / Hostile Data Resilience (19 tests)
# =============================================================================


def test_dirty_missing_cohort_time_column_raises_validation_error() -> None:
    df = _make_cohort_df(cohorts=[2019, 2021], seed=401)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="treated", metric="outcome", cohort_time_col="cohort_yr", n_permutations=0)
    assert "--cohort-time" in exc_info.value.message
    assert "cohort_year" in (exc_info.value.hint or "")


def test_dirty_non_date_gibberish_cohort_time_no_crash() -> None:
    rng = np.random.default_rng(402)
    df = pd.DataFrame({"treated": [0] * 30 + [1] * 30, "cohort_year": ["foo", "bar", "baz"] * 20, "outcome": rng.normal(0, 1, 60)})
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_mixed_iso_dates_and_na_strings_in_cohort_time(tmp_path: Path) -> None:
    rng = np.random.default_rng(403)
    dates = ["2022-01-01"] * 30 + ["2022-06-01"] * 30 + ["2023-01-01"] * 30 + ["NA"] * 10
    treated = ([0] * 15 + [1] * 15) * 3 + [0] * 10
    df = pd.DataFrame({"treated": treated, "adopt_date": dates, "outcome": rng.normal(10, 1, 100)})
    path = write_csv_tmp(df, tmp_path, name="dates_na.csv")
    rep = check(path, group="treated", metric="outcome", cohort_time_col="adopt_date", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.details["n_adoption_cohorts"] == 3
    assert f.details["never_treated_rows"] == 10


def test_dirty_inf_in_cohort_time_does_not_crash_strict_json() -> None:
    df = _make_cohort_df(cohorts=[2019, 2021, 2023], rows_per_cohort=20, seed=404)
    df["cohort_year"] = df["cohort_year"].astype(float)
    df.loc[df.index[:5], "cohort_year"] = np.inf
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_nan_in_unit_and_time_mode_b() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, seed=405)
    df["period"] = df["period"].astype(float)
    df.loc[df.index[:5], "unit_id"] = None
    df.loc[df.index[5:10], "period"] = np.nan
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(rep)


def test_dirty_nan_in_metric_mode_a_and_b() -> None:
    df_a = _make_cohort_df(cohorts=[2019, 2021, 2023], rows_per_cohort=25, seed=406)
    df_a.loc[df_a.index[::5], "outcome"] = np.nan
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(check(df_a, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0))

    df_b = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, dynamic_slope=1.5, seed=406)
    df_b.loc[df_b.index[::6], "outcome"] = np.nan
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(check(df_b, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0))


def test_dirty_unbalanced_panel_missing_periods() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=6, switch_off_units=2, seed=407)
    # Drop random non-boundary periods so every unit has an unbalanced panel with gaps
    rng = np.random.default_rng(407)
    keep = rng.uniform(size=len(df)) > 0.20
    df_unbal = df.loc[keep].reset_index(drop=True)
    rep = check(df_unbal, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(rep)


def test_dirty_duplicate_unit_time_observations() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, seed=408)
    df_dup = pd.concat([df, df.head(15)], ignore_index=True)
    rep = check(df_dup, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(rep)


def test_dirty_boolean_cohort_time_handled_gracefully() -> None:
    rng = np.random.default_rng(409)
    df = pd.DataFrame({"treated": [0] * 30 + [1] * 30, "flag_cohort": [False] * 30 + [True] * 30, "outcome": rng.normal(0, 1, 60)})
    rep = check(df, group="treated", metric="outcome", cohort_time_col="flag_cohort", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in finding_codes(rep)


def test_dirty_utf8_bom_csv_cohort_time(tmp_path: Path) -> None:
    path = write_csv_tmp(_make_cohort_df(cohorts=[2019, 2021, 2023], seed=410), tmp_path, name="stag_bom.csv", bom=True)
    rep = check(path, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0].severity is Severity.CRITICAL


def test_dirty_gbk_chinese_csv_staggered_panel(tmp_path: Path) -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, seed=411).rename(
        columns={"unit_id": "门店", "period": "月份", "treated": "策略", "outcome": "营收"}
    )
    df["策略"] = np.where(df["策略"] == 1, "上线", "未上线")
    path = write_csv_tmp(df, tmp_path, name="stag_gbk.csv", encoding="gbk")
    rep = check(
        path,
        group="策略",
        control="未上线",
        treatment="上线",
        metric="营收",
        unit="门店",
        time_col="月份",
        mode="observational",
        n_permutations=0,
    )
    assert findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0].severity is Severity.CRITICAL


def test_dirty_semicolon_delimiter_csv_staggered(tmp_path: Path) -> None:
    path = write_csv_tmp(_make_cohort_df(cohorts=[2019, 2021, 2023], seed=412), tmp_path, name="stag_semi.csv", sep=";")
    rep = check(path, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(rep)


def test_dirty_tab_delimiter_tsv_staggered(tmp_path: Path) -> None:
    path = write_csv_tmp(_make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, seed=413), tmp_path, name="stag.tsv", sep="\t")
    rep = check(path, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(rep)


def test_dirty_pipe_delimiter_csv_staggered(tmp_path: Path) -> None:
    path = write_csv_tmp(_make_cohort_df(cohorts=[2019, 2021, 2023], seed=414), tmp_path, name="stag_pipe.csv", sep="|")
    rep = check(path, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(rep)


def test_dirty_at_delimiter_csv_staggered(tmp_path: Path) -> None:
    path = write_csv_tmp(_make_cohort_df(cohorts=[2019, 2021, 2023], seed=415), tmp_path, name="stag_at.csv", sep="@")
    rep = check(path, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(rep)


def test_dirty_multi_arm_group_with_control_treatment_staggered() -> None:
    df = _make_cohort_df(cohorts=[2019, 2021, 2023], rows_per_cohort=20, seed=416)
    df["treated"] = np.where(df["treated"] == 1, "adopted", "baseline")
    extra = pd.DataFrame({"treated": ["pilot"] * 15, "cohort_year": [2018] * 15, "outcome": np.full(15, 50.0)})
    full = pd.concat([df, extra], ignore_index=True)
    rep = check(
        full,
        group="treated",
        control="baseline",
        treatment="adopted",
        metric="outcome",
        cohort_time_col="cohort_year",
        mode="observational",
        n_permutations=0,
    )
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.details["cohorts"] == [2019.0, 2021.0, 2023.0]


def test_dirty_boolean_and_float_group_labels_staggered() -> None:
    df_b = _make_cohort_df(cohorts=[2019, 2021, 2023], seed=417)
    df_b["treated"] = df_b["treated"] == 1
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(check(df_b, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0))

    df_f = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, seed=417)
    df_f["treated"] = df_f["treated"].astype(float)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in finding_codes(check(df_f, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0))


def test_dirty_cohort_time_excluded_from_candidate_dims() -> None:
    df = _make_cohort_df(cohorts=[2019, 2021, 2023], seed=418)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert all(bd.dimension != "cohort_year" for bd in rep.mix_shifts)


def test_dirty_currency_metric_with_staggered_panel() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, dynamic_slope=2.0, seed=419)
    df["outcome"] = df["outcome"].map(lambda v: f"${v:,.2f}")
    rep = check(df, group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0].severity is Severity.CRITICAL


# =============================================================================
# Section E: API / CLI / Formatter / Catalog / Config Contracts (20 tests)
# =============================================================================


def test_contract_critical_staggered_sets_verdict_and_has_critical() -> None:
    df = _make_cohort_df(cohorts=[2019, 2021, 2023], seed=501)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert rep.has_critical is True


def test_contract_warning_staggered_only_verdict() -> None:
    df = _make_cohort_df(cohorts=[2020, 2022], rows_per_cohort=30, seed=502)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "STAGGERED_ADOPTION_TWFE_RISK")[0]
    assert f.severity is Severity.WARNING
    assert f.dimension == "cohort_year"
    assert f.check == "staggered"


def test_contract_warning_switching_off_direct_attributes() -> None:
    df = _make_staggered_panel_df(cohort_adopt_times=[3], units_per_cohort=6, switch_off_units=2, seed=503)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome", unit="unit_id")
    findings = run_staggered_did_check(df.loc[df["treated"] == 0], df.loc[df["treated"] == 1], spec, time_col="period")
    assert len(findings) == 1
    assert findings[0].code == "TREATMENT_SWITCHING_OFF"
    assert findings[0].severity is Severity.WARNING
    assert findings[0].dimension == "unit_id"


def test_contract_passed_checks_includes_staggered_did_when_clean() -> None:
    df = _make_cohort_df(cohorts=[None, 2020], rows_per_cohort=30, seed=504)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "staggered_did" in rep.passed_checks


def test_contract_passed_checks_excludes_staggered_did_when_flagged() -> None:
    df = _make_cohort_df(cohorts=[2020, 2022], rows_per_cohort=30, seed=505)
    rep = check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "staggered_did" not in rep.passed_checks


def test_contract_skipped_checks_unlock_hint_without_flags() -> None:
    df = _make_cohort_df(cohorts=[2020, 2022], seed=506)
    rep = check(df, group="treated", metric="outcome", mode="observational", n_permutations=0)
    sk = next(s for s in rep.skipped_checks if s.check == "staggered_did")
    assert sk.unlock_hint is not None
    assert "--cohort-time" in sk.unlock_hint and "--unit" in sk.unlock_hint and "--time" in sk.unlock_hint


def test_contract_next_question_mentions_callaway_and_carryover() -> None:
    r_a = check(_make_cohort_df(cohorts=[2019, 2021, 2023], seed=507), group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    r_b = check(_make_staggered_panel_df(cohort_adopt_times=[3], units_per_cohort=6, switch_off_units=2, seed=507), group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    assert "Callaway" in (findings_by_code(r_a, "STAGGERED_ADOPTION_TWFE_RISK")[0].next_question or "")
    assert "carryover" in (findings_by_code(r_b, "TREATMENT_SWITCHING_OFF")[0].next_question or "").lower()


def test_contract_summary_mentions_no_never_treated_vs_count() -> None:
    r_none = check(_make_cohort_df(cohorts=[2019, 2021, 2023], seed=508), group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    r_some = check(_make_cohort_df(cohorts=[None, 2019, 2021, 2023], seed=508), group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "No never-treated" in findings_by_code(r_none, "STAGGERED_ADOPTION_TWFE_RISK")[0].summary
    assert "Never-treated rows=" in findings_by_code(r_some, "STAGGERED_ADOPTION_TWFE_RISK")[0].summary


def test_contract_to_dict_and_strict_json_mode_a_and_b() -> None:
    for rep in (
        check(_make_cohort_df(cohorts=[2019, 2021, 2023], seed=509), group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0),
        check(_make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, switch_off_units=2, seed=509), group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0),
    ):
        parsed = assert_strict_report_invariants(rep)
        assert parsed == rep.to_dict()


def test_contract_to_text_compact_and_verbose() -> None:
    rep = check(_make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, switch_off_units=2, seed=510), group="treated", metric="outcome", unit="unit_id", time_col="period", mode="observational", n_permutations=0)
    txt_v = rep.to_text(verbose=True)
    assert "STAGGERED_ADOPTION_TWFE_RISK" in txt_v
    assert "TREATMENT_SWITCHING_OFF" in txt_v
    assert "STAGGERED_ADOPTION_TWFE_RISK" in rep.to_text(verbose=False)


def test_contract_to_markdown_renders_staggered_findings() -> None:
    rep = check(_make_cohort_df(cohorts=[2019, 2021, 2023], seed=511), group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    md = rep.to_markdown()
    assert "**CRITICAL `STAGGERED_ADOPTION_TWFE_RISK`** (`cohort_year`)" in md
    assert "*Next question*:" in md


def test_contract_check_path_matches_check_dataframe(tmp_path: Path) -> None:
    df = _make_cohort_df(cohorts=[2019, 2021, 2023], seed=512)
    path = write_csv_tmp(df, tmp_path, name="stag_eq.csv")
    d_df = findings_by_code(check(df, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0), "STAGGERED_ADOPTION_TWFE_RISK")[0].details
    d_path = findings_by_code(check(path, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0), "STAGGERED_ADOPTION_TWFE_RISK")[0].details
    assert d_df["cohorts"] == d_path["cohorts"]
    assert d_df["never_treated_rows"] == d_path["never_treated_rows"]


def test_contract_cli_cohort_time_flag_all_formats(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_cohort_df(cohorts=[2019, 2021, 2023], seed=513), tmp_path, name="cli_stag.csv")
    for fmt, needle in (("text", "STAGGERED_ADOPTION_TWFE_RISK"), ("json", '"STAGGERED_ADOPTION_TWFE_RISK"'), ("md", "`STAGGERED_ADOPTION_TWFE_RISK`")):
        rc = cli_main(["check", str(path), "--group", "treated", "--metric", "outcome", "--cohort-time", "cohort_year", "--mode", "observational", "--permutations", "0", "--format", fmt])
        assert rc == 0
        assert needle in capsys.readouterr().out


def test_contract_cli_unit_and_time_panel_auto_detects_staggered(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_staggered_panel_df(cohort_adopt_times=[2, 4, 6], units_per_cohort=5, switch_off_units=2, seed=514), tmp_path, name="cli_panel.csv")
    rc = cli_main(["check", str(path), "--group", "treated", "--metric", "outcome", "--unit", "unit_id", "--time", "period", "--mode", "observational", "--permutations", "0", "--format", "json"])
    assert rc == 0
    codes = {f["code"] for f in json.loads(capsys.readouterr().out)["findings"]}
    assert "STAGGERED_ADOPTION_TWFE_RISK" in codes
    assert "TREATMENT_SWITCHING_OFF" in codes


def test_contract_cli_strict_exit_code_2_on_critical_staggered(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_cohort_df(cohorts=[2019, 2021, 2023], seed=515), tmp_path, name="strict_stag.csv")
    rc = cli_main(["check", str(path), "--group", "treated", "--metric", "outcome", "--cohort-time", "cohort_year", "--mode", "observational", "--permutations", "0", "--strict"])
    assert rc == 2
    capsys.readouterr()


def test_contract_cli_strict_exit_code_0_on_clean_single_cohort(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_cohort_df(cohorts=[None, 2020], rows_per_cohort=40, seed=516), tmp_path, name="strict_clean_stag.csv")
    rc = cli_main(["check", str(path), "--group", "treated", "--metric", "outcome", "--cohort-time", "cohort_year", "--mode", "observational", "--permutations", "0", "--strict"])
    assert rc == 0
    capsys.readouterr()


def test_contract_cli_explain_staggered_twfe_text_and_json(capsys) -> None:
    assert cli_main(["explain", "staggered_adoption_twfe_risk"]) == 0
    assert "Code: STAGGERED_ADOPTION_TWFE_RISK (probe: staggered)" in capsys.readouterr().out
    assert cli_main(["explain", "STAGGERED_ADOPTION_TWFE_RISK", "--format", "json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["code"] == "STAGGERED_ADOPTION_TWFE_RISK" and doc["probe"] == "staggered"


def test_contract_cli_explain_switching_off_text_and_json(capsys) -> None:
    assert cli_main(["explain", "treatment_switching_off"]) == 0
    assert "Code: TREATMENT_SWITCHING_OFF (probe: staggered)" in capsys.readouterr().out
    assert cli_main(["explain", "TREATMENT_SWITCHING_OFF", "--format", "json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["code"] == "TREATMENT_SWITCHING_OFF" and doc["probe"] == "staggered"


def test_contract_cli_list_checks_includes_both_staggered_codes(capsys) -> None:
    assert cli_main(["list-checks"]) == 0
    txt = capsys.readouterr().out
    assert "STAGGERED_ADOPTION_TWFE_RISK" in txt
    assert "TREATMENT_SWITCHING_OFF" in txt

    assert cli_main(["list-checks", "--format", "json"]) == 0
    codes = {r["code"] for r in json.loads(capsys.readouterr().out) if r["probe"] == "staggered"}
    assert codes == {"STAGGERED_ADOPTION_TWFE_RISK", "TREATMENT_SWITCHING_OFF"}


def test_contract_catalog_entries_complete() -> None:
    for code in ("STAGGERED_ADOPTION_TWFE_RISK", "TREATMENT_SWITCHING_OFF"):
        doc = CHECK_CATALOG[code]
        assert doc.probe == "staggered"
        assert doc.activation and doc.what_it_checks and doc.false_positive_boundary and doc.agent_guidance
