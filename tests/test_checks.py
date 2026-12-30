"""Synthetic trap tests covering every causal and statistical diagnostic probe."""

from __future__ import annotations

import pytest

from causallint import Severity, check
from tests.fixtures import (
    make_clean_binary_ab,
    make_clean_continuous_ab,
    make_clean_ratio_ab,
    make_diff_missingness_trap,
    make_fdr_noise_trap,
    make_fragile_observational_trap,
    make_outlier_whale_trap,
    make_overlap_violation_trap,
    make_panel_parallel_trends_and_decay_trap,
    make_pre_metric_trap,
    make_preaggregated_ratio_trap,
    make_simpson_mean_trap,
    make_simpson_ratio_trap,
    make_srm_trap,
    make_suspected_post_treatment_trap,
    make_unit_flickering_and_cluster_trap,
    make_uplift_traps,
    make_zero_inflated_clean,
    make_zero_support_trap,
)


def _codes(report) -> set[str]:
    return {f.code for f in report.findings}


def test_clean_randomized_ab_continuous_binary_ratio_no_false_criticals() -> None:
    r_cont = check(make_clean_continuous_ab(), group="variant", metric="revenue", mode="ab")
    assert not r_cont.has_critical
    assert r_cont.verdict == "LOOKS_SOUND"

    r_bin = check(make_clean_binary_ab(), group="variant", metric="converted", mode="ab")
    assert not r_bin.has_critical
    assert r_bin.verdict == "LOOKS_SOUND"

    r_rat = check(make_clean_ratio_ab(), group="variant", num="orders", den="visits", unit="user_id", mode="ab")
    assert not r_rat.has_critical
    assert r_rat.verdict == "LOOKS_SOUND"
    assert r_rat.overall.test_name == "delta_method_ratio"
    assert r_rat.overall.n_units_control == 400
    assert r_rat.overall.n_units_treatment == 400


def test_simpson_mean_trap_and_kitagawa_identity() -> None:
    df = make_simpson_mean_trap()
    report = check(df, group="variant", metric="converted", mode="ab")
    assert report.verdict == "DO_NOT_TRUST_YET"
    assert "SIMPSON_REVERSAL" in _codes(report)
    assert "MIX_SHIFT_DOMINANT" in _codes(report)

    bd = next(b for b in report.mix_shifts if b.dimension == "plan_tier")
    assert bd.support_gap_effect == 0.0
    assert abs((bd.rate_effect + bd.mix_effect) - bd.total_delta) < 1e-9
    assert bd.total_delta > 0
    assert bd.rate_effect < 0


def test_simpson_ratio_trap_and_kitagawa_identity() -> None:
    df = make_simpson_ratio_trap()
    report = check(df, group="variant", num="orders", den="visits", mode="ab")
    assert report.verdict == "DO_NOT_TRUST_YET"
    assert "SIMPSON_REVERSAL" in _codes(report)

    bd = next(b for b in report.mix_shifts if b.dimension == "region")
    assert bd.support_gap_effect == 0.0
    assert abs((bd.rate_effect + bd.mix_effect) - bd.total_delta) < 1e-9
    assert bd.total_delta > 0
    assert bd.rate_effect < 0


def test_zero_support_preserves_exact_kitagawa_identity() -> None:
    df = make_zero_support_trap()
    report = check(df, group="group", metric="score_y", mode="observational")
    assert "SUPPORT_GAP" in _codes(report)
    bd = next(b for b in report.mix_shifts if b.dimension == "channel")
    assert bd.support_gap_effect != 0.0
    assert abs((bd.rate_effect + bd.mix_effect + bd.support_gap_effect) - bd.total_delta) < 1e-9


def test_srm_mode_aware() -> None:
    df = make_srm_trap()
    r_ab = check(df, group="variant", metric="metric", mode="ab")
    assert "SRM_DETECTED" in _codes(r_ab)
    assert any(f.code == "SRM_DETECTED" and f.severity is Severity.CRITICAL for f in r_ab.findings)

    # In observational mode, unequal group sizes must NOT raise CRITICAL SRM
    r_obs = check(df, group="variant", metric="metric", mode="observational")
    assert "SRM_DETECTED" not in _codes(r_obs)
    assert not r_obs.has_critical


def test_diff_missingness_trap() -> None:
    report = check(make_diff_missingness_trap(), group="variant", metric="metric", mode="ab")
    assert "DIFF_MISSINGNESS" in _codes(report)
    assert any(f.code == "DIFF_MISSINGNESS" and f.severity is Severity.CRITICAL for f in report.findings)


def test_outlier_whale_trap_and_zero_inflated_guard() -> None:
    r_whale = check(make_outlier_whale_trap(), group="variant", metric="spend", mode="ab")
    assert "OUTLIER_FLIP" in _codes(r_whale)

    r_zero = check(make_zero_inflated_clean(), group="variant", metric="spend", mode="ab")
    assert "OUTLIER_FLIP" not in _codes(r_zero)
    assert "ZERO_INFLATED_METRIC" in _codes(r_zero)


def test_fdr_noise_subgroups_trap() -> None:
    report = check(make_fdr_noise_trap(), group="variant", metric="outcome", mode="ab")
    assert "FDR_NOISE_SUBGROUPS" in _codes(report)
    # Every valid tested stratum should have q_value populated
    tested_strata = [s for bd in report.mix_shifts for s in bd.strata if s.p_value is not None]
    assert tested_strata
    assert all(s.q_value is not None for s in tested_strata)


def test_overlap_violation_trap() -> None:
    report = check(make_overlap_violation_trap(), group="group", metric="revenue", mode="observational")
    assert "OVERLAP_VIOLATION" in _codes(report)
    assert report.has_critical


def test_unmeasured_confounding_fragile_observational() -> None:
    report = check(make_fragile_observational_trap(), group="period", metric="revenue", mode="observational")
    assert "UNMEASURED_CONFOUNDING_FRAGILE" in _codes(report)
    f = next(x for x in report.findings if x.code == "UNMEASURED_CONFOUNDING_FRAGILE")
    assert f.details["e_value"] is not None and f.details["e_value"] < 1.5
    assert f.details["robustness_value_rv"] is not None and f.details["robustness_value_rv"] < 0.05


def test_unit_flickering_and_pseudo_replication_trap() -> None:
    report = check(make_unit_flickering_and_cluster_trap(), group="variant", metric="y", unit="user_id", mode="ab")
    codes = _codes(report)
    assert "UNIT_FLICKERING" in codes
    assert "PSEUDO_REPLICATION" in codes
    assert any(f.code == "UNIT_FLICKERING" and f.severity is Severity.CRITICAL for f in report.findings)


def test_pre_metric_placebo_and_cuped_flip() -> None:
    report = check(make_pre_metric_trap(), group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab")
    codes = _codes(report)
    assert "PRE_PERIOD_IMBALANCE" in codes
    assert "CUPED_CONCLUSION_FLIP" in codes


def test_panel_parallel_trends_and_time_instability() -> None:
    report = check(
        make_panel_parallel_trends_and_decay_trap(),
        group="group",
        metric="kpi",
        time_col="week",
        event_time="7",
        mode="observational",
    )
    codes = _codes(report)
    assert "PARALLEL_TRENDS_VIOLATION" in codes
    assert "TIME_INSTABILITY" in codes


def test_uplift_score_sleeping_dogs_and_noise_score() -> None:
    df_good, df_noise = make_uplift_traps()

    r_good = check(df_good, group="variant", metric="outcome", score_col="pred_uplift", mode="ab")
    codes_good = _codes(r_good)
    assert "UPLIFT_NO_SIGNAL" not in codes_good
    assert "SLEEPING_DOGS_DETECTED" in codes_good

    r_noise = check(df_noise, group="variant", metric="outcome", score_col="pred_uplift", mode="ab")
    assert "UPLIFT_NO_SIGNAL" in _codes(r_noise)


def test_suspected_post_treatment_and_bad_control_exclusion() -> None:
    df = make_suspected_post_treatment_trap()
    r1 = check(df, group="variant", metric="revenue", mode="ab")
    assert "SUSPECTED_POST_TREATMENT" in _codes(r1)

    r2 = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"])
    assert "SUSPECTED_POST_TREATMENT" not in _codes(r2)
    assert "BAD_CONTROL_RISK" in _codes(r2)


def test_preaggregated_ratio_warning() -> None:
    report = check(make_preaggregated_ratio_trap(), group="variant", num="conversions", den="visits", mode="ab")
    assert "SUSPECTED_PREAGGREGATED_TABLE" in _codes(report)


def test_duplicate_rows_detected_on_continuous_table() -> None:
    df = make_clean_continuous_ab(n_per_arm=200)
    # Duplicate 10% of rows to simulate an accidental SQL join blowup
    idx = list(range(len(df))) + list(range(40))
    dup_df = df.iloc[idx].reset_index(drop=True)
    report = check(dup_df, group="variant", metric="revenue", mode="ab")
    assert "DUPLICATE_ROWS" in _codes(report)


def test_single_treated_unit_panel_parallel_trends() -> None:
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    rows = []
    for year in range(1970, 2001):
        # 1 treated unit vs 20 control units per year, with strong diverging pre-trend before 1989
        for unit_i in range(21):
            is_treated = unit_i == 0
            gap = -1.5 * (year - 1970) if is_treated else 0.0
            rows.append(
                {
                    "year": year,
                    "treated": is_treated,
                    "outcome": 100.0 + 0.5 * (year - 1970) + gap + float(rng.normal(0.0, 1.5)),
                }
            )
    df = pd.DataFrame(rows)
    report = check(df, group="treated", metric="outcome", time_col="year", event_time="1989", mode="observational")
    assert "PARALLEL_TRENDS_VIOLATION" in _codes(report)


def test_expected_ratio_validation() -> None:
    df = make_clean_binary_ab()
    with pytest.raises(Exception) as exc_info:
        check(df, group="variant", metric="converted", expected_ratio=1.5)
    assert "between 0 and 1" in str(exc_info.value)
