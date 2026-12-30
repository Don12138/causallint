"""Problem P10: Underpowered Nulls, MDE & Winner's Curse Type-M Risk test suite.

Covers ``UNDERPOWERED_NULL`` and ``WINNERS_CURSE_RISK`` in
``src/causallint/checks/sensitivity.py`` and ``compute_mde`` in ``src/causallint/stats.py``,
exact asymptotic power/MDE formulas, boundary conditions, dirty-data resilience,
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

from causallint import Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks.sensitivity import run_sensitivity_checks
from causallint.cli import main
from causallint.stats import (
    compute_mde,
    delta_method_ratio_test,
    two_proportion_z_test,
    welch_t_test,
)
from causallint.types import MetricKind, MetricSpec, OverallEffect
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_exact_z_df(
    n_c: int,
    n_t: int,
    *,
    target_z: float,
    mean_c: float = 50.0,
    sd: float = 10.0,
    seed: int = 1001,
    group_col: str = "variant",
    c_lbl: str = "control",
    t_lbl: str = "treatment",
) -> pd.DataFrame:
    """Construct continuous two-arm data with exact Welch |t| == |target_z|."""
    rng = np.random.default_rng(seed)
    yc = rng.normal(0.0, 1.0, size=n_c)
    yt = rng.normal(0.0, 1.0, size=n_t)
    # Standardize to exact sample mean 0 and sample SD == sd
    yc = (yc - np.mean(yc)) / np.std(yc, ddof=1) * sd + mean_c
    yt = (yt - np.mean(yt)) / np.std(yt, ddof=1) * sd
    se = math.sqrt((sd**2) / n_c + (sd**2) / n_t)
    yt = yt + mean_c + target_z * se
    return pd.DataFrame(
        {
            group_col: [c_lbl] * n_c + [t_lbl] * n_t,
            "metric": np.concatenate([yc, yt]),
        }
    )


def _make_ratio_z_df(
    n_c: int,
    n_t: int,
    *,
    target_z: float,
    base_rate: float = 2.0,
    sd: float = 1.0,
    seed: int = 1002,
) -> pd.DataFrame:
    """Construct ratio data (den=10 everywhere) with exact Delta-Method z == target_z."""
    rng = np.random.default_rng(seed)
    yc = rng.normal(0.0, 1.0, size=n_c)
    yt = rng.normal(0.0, 1.0, size=n_t)
    yc = (yc - np.mean(yc)) / np.std(yc, ddof=1) * (10.0 * sd) + 10.0 * base_rate
    yt = (yt - np.mean(yt)) / np.std(yt, ddof=1) * (10.0 * sd)
    se = math.sqrt((sd**2) / n_c + (sd**2) / n_t)
    yt = yt + 10.0 * (base_rate + target_z * se)
    return pd.DataFrame(
        {
            "variant": ["control"] * n_c + ["treatment"] * n_t,
            "revenue": np.concatenate([yc, yt]),
            "visits": np.full(n_c + n_t, 10.0),
        }
    )


# =============================================================================
# Section 1: True-Positive Detection Regimes (25 tests)
# =============================================================================


def test_tp_underpowered_null_small_n_continuous() -> None:
    df = _make_exact_z_df(40, 40, target_z=0.5)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "UNDERPOWERED_NULL")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert hits[0].details["n_control"] == 40 and hits[0].details["n_treatment"] == 40


def test_tp_underpowered_null_small_n_binary() -> None:
    df = pd.DataFrame(
        {
            "variant": ["control"] * 50 + ["treatment"] * 50,
            "conv": [1] * 10 + [0] * 40 + [1] * 12 + [0] * 38,
        }
    )
    rep = check(df, group="variant", metric="conv", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "UNDERPOWERED_NULL")
    assert len(hits) == 1 and hits[0].severity is Severity.INFO


def test_tp_underpowered_null_small_n_ratio() -> None:
    df = _make_ratio_z_df(40, 40, target_z=0.3)
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "UNDERPOWERED_NULL")
    assert len(hits) == 1 and hits[0].severity is Severity.INFO


def test_tp_underpowered_null_large_n_high_mde_rel_continuous() -> None:
    # n=500/arm (>= 200), but high SD/mean ratio yields mde_rel > 0.15 -> triggers UNDERPOWERED_NULL!
    df = _make_exact_z_df(500, 500, target_z=0.4, mean_c=10.0, sd=10.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.mde_rel is not None and abs(rep.overall.mde_rel) >= 0.15
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_tp_underpowered_null_large_n_high_mde_rel_binary_rare_event() -> None:
    # n=1000/arm (>= 200), rare 1% conversion -> relative MDE >> 15%
    df = pd.DataFrame(
        {
            "variant": ["control"] * 1000 + ["treatment"] * 1000,
            "conv": [1] * 10 + [0] * 990 + [1] * 12 + [0] * 988,
        }
    )
    rep = check(df, group="variant", metric="conv", mode="ab", n_permutations=0)
    assert rep.overall.mde_rel is not None and abs(rep.overall.mde_rel) >= 0.15
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_tp_underpowered_null_large_n_high_mde_rel_ratio() -> None:
    df = _make_ratio_z_df(400, 400, target_z=0.2, base_rate=1.0, sd=1.0)
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    assert rep.overall.mde_rel is not None and abs(rep.overall.mde_rel) >= 0.15
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_tp_underpowered_null_asymmetric_n_one_arm_below_200() -> None:
    # n_c=500, n_t=100 with tiny mde_rel (< 0.15) -> min(500, 100) < 200 still triggers!
    df = _make_exact_z_df(500, 100, target_z=0.3, mean_c=100.0, sd=5.0)
    rep = check(df, group="variant", metric="metric", mode="observational", n_permutations=0)
    assert rep.overall.mde_rel is not None and abs(rep.overall.mde_rel) < 0.15
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_tp_underpowered_null_unit_clustered_small_units_many_rows() -> None:
    # 600 rows/arm across 60 units/arm -> n_eff=60 < 200 triggers UNDERPOWERED_NULL with unit counts!
    base = _make_exact_z_df(60, 60, target_z=0.4, mean_c=100.0, sd=5.0)
    base["uid"] = [f"u_{i}" for i in range(len(base))]
    df = pd.concat([base] * 10, ignore_index=True)
    rep = check(df, group="variant", metric="metric", unit="uid", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "UNDERPOWERED_NULL")
    assert len(hits) == 1
    assert hits[0].details["n_control"] == 60 and hits[0].details["n_treatment"] == 60


def test_tp_underpowered_null_unit_clustered_ratio_small_units() -> None:
    base = _make_ratio_z_df(50, 50, target_z=0.2, base_rate=20.0, sd=1.0)
    base["uid"] = [f"u_{i}" for i in range(len(base))]
    df = pd.concat([base] * 6, ignore_index=True)
    rep = check(df, group="variant", num="revenue", den="visits", unit="uid", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "UNDERPOWERED_NULL")
    assert len(hits) == 1
    assert hits[0].details["n_control"] == 50


def test_tp_underpowered_null_negative_control_mean_large_abs_mde_rel() -> None:
    df = _make_exact_z_df(400, 400, target_z=0.2, mean_c=-10.0, sd=10.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.mde_rel is not None and rep.overall.mde_rel < -0.15
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_tp_underpowered_null_zero_control_mean_small_n_summary_no_rel() -> None:
    df = _make_exact_z_df(50, 50, target_z=0.3, mean_c=0.0, sd=5.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "UNDERPOWERED_NULL")
    assert len(hits) == 1
    assert hits[0].details["mde_abs"] is not None
    assert hits[0].details["mde_rel"] is None
    assert "MDE(80% power)=" in hits[0].summary and "% relative" not in hits[0].summary


def test_tp_underpowered_null_zero_variance_small_n_mde_unavailable() -> None:
    df = pd.DataFrame({"variant": ["control"] * 50 + ["treatment"] * 50, "metric": [10.0] * 100})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "UNDERPOWERED_NULL")
    assert len(hits) == 1
    assert hits[0].details["mde_abs"] is None
    assert "MDE unavailable" in hits[0].summary


def test_tp_underpowered_null_exact_boundary_n_199_triggers() -> None:
    df = _make_exact_z_df(199, 199, target_z=0.2, mean_c=1000.0, sd=5.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.mde_rel is not None and abs(rep.overall.mde_rel) < 0.01
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_tp_underpowered_null_exact_boundary_mde_rel_0_16_large_n_triggers() -> None:
    # n=400/arm, mean_c=10, se = sqrt(2*sd^2/400) = sd/sqrt(200), mde_rel = 2.8016*sd/(10*14.142) = 0.01981*sd
    # sd=8.1 -> mde_rel ≈ 0.1605 >= 0.15
    df = _make_exact_z_df(400, 400, target_z=0.2, mean_c=10.0, sd=8.1)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert 0.15 <= abs(rep.overall.mde_rel) <= 0.17
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_tp_underpowered_null_emits_in_both_ab_and_observational() -> None:
    df = _make_exact_z_df(40, 40, target_z=0.3)
    assert "UNDERPOWERED_NULL" in finding_codes(check(df, group="variant", metric="metric", mode="ab", n_permutations=0))
    assert "UNDERPOWERED_NULL" in finding_codes(check(df, group="variant", metric="metric", mode="observational", n_permutations=0))


def test_tp_winners_curse_continuous_small_n_borderline_positive() -> None:
    df = _make_exact_z_df(60, 60, target_z=2.10)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.p_value < 0.05
    hits = findings_by_code(rep, "WINNERS_CURSE_RISK")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert pytest.approx(hits[0].details["z_stat"], abs=1e-9) == 2.10


def test_tp_winners_curse_continuous_small_n_borderline_negative() -> None:
    df = _make_exact_z_df(60, 60, target_z=-2.12)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.abs_diff < 0 and rep.overall.p_value < 0.05
    hits = findings_by_code(rep, "WINNERS_CURSE_RISK")
    assert len(hits) == 1
    assert pytest.approx(hits[0].details["z_stat"], abs=1e-9) == 2.12


def test_tp_winners_curse_binary_small_n_borderline() -> None:
    # n=80/arm: 20/80 (25%) vs 33/80 (41.25%) -> z_unpooled ≈ 2.22, p ≈ 0.029 < 0.05
    df = pd.DataFrame(
        {
            "variant": ["control"] * 80 + ["treatment"] * 80,
            "conv": [1] * 20 + [0] * 60 + [1] * 33 + [0] * 47,
        }
    )
    rep = check(df, group="variant", metric="conv", mode="ab", n_permutations=0)
    assert rep.overall.p_value < 0.05
    hits = findings_by_code(rep, "WINNERS_CURSE_RISK")
    assert len(hits) == 1
    assert hits[0].details["z_stat"] < 2.3


def test_tp_winners_curse_ratio_small_n_borderline() -> None:
    df = _make_ratio_z_df(60, 60, target_z=2.10)
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    assert rep.overall.p_value < 0.05
    hits = findings_by_code(rep, "WINNERS_CURSE_RISK")
    assert len(hits) == 1
    assert pytest.approx(hits[0].details["z_stat"], abs=1e-9) == 2.10


def test_tp_winners_curse_unit_clustered_small_units_borderline() -> None:
    base = _make_exact_z_df(60, 60, target_z=2.10)
    base["uid"] = [f"u_{i}" for i in range(len(base))]
    df = pd.concat([base] * 10, ignore_index=True)
    rep = check(df, group="variant", metric="metric", unit="uid", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "WINNERS_CURSE_RISK")
    assert len(hits) == 1
    assert hits[0].details["n_control"] == 60 and hits[0].details["n_treatment"] == 60


def test_tp_winners_curse_asymmetric_n_one_arm_below_200() -> None:
    df = _make_exact_z_df(500, 100, target_z=2.10)
    rep = check(df, group="variant", metric="metric", mode="observational", n_permutations=0)
    assert "WINNERS_CURSE_RISK" in finding_codes(rep)


def test_tp_winners_curse_exact_boundary_n_199_triggers() -> None:
    df = _make_exact_z_df(199, 199, target_z=2.10)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "WINNERS_CURSE_RISK" in finding_codes(rep)


def test_tp_winners_curse_custom_alpha_010_wider_z_window() -> None:
    df = _make_exact_z_df(80, 80, target_z=1.80)
    r05 = check(df, group="variant", metric="metric", mode="ab", alpha=0.05, n_permutations=0)
    assert "UNDERPOWERED_NULL" in finding_codes(r05)
    assert "WINNERS_CURSE_RISK" not in finding_codes(r05)

    r10 = check(df, group="variant", metric="metric", mode="ab", alpha=0.10, n_permutations=0)
    assert "WINNERS_CURSE_RISK" in finding_codes(r10)
    assert "UNDERPOWERED_NULL" not in finding_codes(r10)


def test_tp_winners_curse_coexists_with_unmeasured_bound_in_observational() -> None:
    df = _make_exact_z_df(80, 80, target_z=2.10, group_col="period", c_lbl="before", t_lbl="after")
    rep = check(df, group="period", metric="metric", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "WINNERS_CURSE_RISK" in codes
    assert "UNMEASURED_CONFOUNDING_BOUND" in codes or "UNMEASURED_CONFOUNDING_FRAGILE" in codes


def test_tp_winners_curse_boundary_z_2_25_triggers() -> None:
    df = _make_exact_z_df(100, 100, target_z=2.25)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "WINNERS_CURSE_RISK" in finding_codes(rep)


# =============================================================================
# Section 2: True-Negative & Boundary Anti-False-Positive Regimes (20 tests)
# =============================================================================


def test_tn_well_powered_null_continuous_no_underpowered_finding() -> None:
    df = _make_exact_z_df(500, 500, target_z=0.3, mean_c=100.0, sd=10.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.p_value >= 0.05
    assert rep.overall.mde_rel is not None and abs(rep.overall.mde_rel) < 0.15
    assert "UNDERPOWERED_NULL" not in finding_codes(rep)


def test_tn_well_powered_null_binary_no_underpowered_finding() -> None:
    df = pd.DataFrame(
        {
            "variant": ["control"] * 2000 + ["treatment"] * 2000,
            "conv": [1] * 800 + [0] * 1200 + [1] * 808 + [0] * 1192,
        }
    )
    rep = check(df, group="variant", metric="conv", mode="ab", n_permutations=0)
    assert rep.overall.p_value >= 0.05 and abs(rep.overall.mde_rel) < 0.15
    assert "UNDERPOWERED_NULL" not in finding_codes(rep)


def test_tn_well_powered_null_ratio_no_underpowered_finding() -> None:
    df = _make_ratio_z_df(500, 500, target_z=0.2, base_rate=20.0, sd=2.0)
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    assert rep.overall.p_value >= 0.05 and abs(rep.overall.mde_rel) < 0.15
    assert "UNDERPOWERED_NULL" not in finding_codes(rep)


def test_tn_well_powered_null_exact_boundary_n_200_small_mde_no_finding() -> None:
    df = _make_exact_z_df(200, 200, target_z=0.2, mean_c=1000.0, sd=5.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "UNDERPOWERED_NULL" not in finding_codes(rep)


def test_tn_well_powered_null_exact_boundary_mde_rel_0_14_large_n_no_finding() -> None:
    # sd=7.0 at n=400, mean_c=10.0 -> mde_rel ≈ 0.1387 < 0.15
    df = _make_exact_z_df(400, 400, target_z=0.2, mean_c=10.0, sd=7.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert 0.13 < abs(rep.overall.mde_rel) < 0.15
    assert "UNDERPOWERED_NULL" not in finding_codes(rep)


def test_tn_well_powered_null_zero_control_mean_large_n_no_finding() -> None:
    df = _make_exact_z_df(300, 300, target_z=0.2, mean_c=0.0, sd=10.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.mde_rel is None
    assert "UNDERPOWERED_NULL" not in finding_codes(rep)


def test_tn_well_powered_null_zero_variance_large_n_no_finding() -> None:
    df = pd.DataFrame({"variant": ["control"] * 250 + ["treatment"] * 250, "metric": [10.0] * 500})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "UNDERPOWERED_NULL" not in finding_codes(rep)


def test_tn_significant_small_n_large_mde_never_underpowered_null() -> None:
    df = _make_exact_z_df(40, 40, target_z=5.0, mean_c=10.0, sd=10.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "UNDERPOWERED_NULL" not in finding_codes(rep)
    assert "WINNERS_CURSE_RISK" not in finding_codes(rep)


def test_tn_winners_curse_not_emitted_when_z_ge_2_3_small_n() -> None:
    df = _make_exact_z_df(60, 60, target_z=2.35)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.p_value < 0.05
    assert "WINNERS_CURSE_RISK" not in finding_codes(rep)


def test_tn_winners_curse_not_emitted_when_n_ge_200_borderline_z() -> None:
    df = _make_exact_z_df(200, 200, target_z=2.10)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert rep.overall.p_value < 0.05
    assert "WINNERS_CURSE_RISK" not in finding_codes(rep)


def test_tn_winners_curse_not_emitted_when_not_significant() -> None:
    df = _make_exact_z_df(60, 60, target_z=1.50)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "WINNERS_CURSE_RISK" not in finding_codes(rep)
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_tn_winners_curse_impossible_at_alpha_001() -> None:
    # At alpha=0.01, p < 0.01 implies |z| >= 2.576 > 2.3 -> WINNERS_CURSE_RISK cannot fire
    for target_z in (2.10, 2.29, 2.80):
        df = _make_exact_z_df(60, 60, target_z=target_z)
        rep = check(df, group="variant", metric="metric", mode="ab", alpha=0.01, n_permutations=0)
        assert "WINNERS_CURSE_RISK" not in finding_codes(rep)


def test_tn_winners_curse_not_emitted_when_se_is_zero() -> None:
    df = pd.DataFrame({"variant": ["control"] * 30 + ["treatment"] * 30, "metric": [1.0] * 30 + [2.0] * 30})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "WINNERS_CURSE_RISK" not in finding_codes(rep)


def test_tn_winners_curse_not_emitted_when_se_is_nan() -> None:
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")
    ov = OverallEffect(
        control_label="c",
        treatment_label="t",
        n_control=20,
        n_treatment=20,
        control_value=1.0,
        treatment_value=2.0,
        abs_diff=1.0,
        rel_diff=1.0,
        se=float("nan"),
        p_value=0.02,
        ci_low=float("nan"),
        ci_high=float("nan"),
        test_name="welch_t",
    )
    hits = run_sensitivity_checks(pd.DataFrame({"y": [1.0] * 20}), pd.DataFrame({"y": [2.0] * 20}), spec, ov, "ab", n_permutations=0)
    assert all(h.code != "WINNERS_CURSE_RISK" for h in hits)


def test_tn_mutual_exclusivity_underpowered_and_winners_curse() -> None:
    for z in (0.0, 1.5, 2.1, 3.0):
        rep = check(_make_exact_z_df(60, 60, target_z=z), group="variant", metric="metric", mode="ab", n_permutations=0)
        codes = finding_codes(rep)
        assert not ("UNDERPOWERED_NULL" in codes and "WINNERS_CURSE_RISK" in codes)


def test_tn_large_n_strong_lift_neither_p10_finding() -> None:
    df = _make_exact_z_df(600, 600, target_z=5.0, mean_c=50.0, sd=10.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "UNDERPOWERED_NULL" not in codes and "WINNERS_CURSE_RISK" not in codes


def test_tn_compute_mde_zero_se_returns_none_pair() -> None:
    assert compute_mde(0.0, 10.0) == (None, None)
    assert compute_mde(1e-15, 10.0) == (None, None)


def test_tn_compute_mde_negative_se_returns_none_pair() -> None:
    assert compute_mde(-0.5, 10.0) == (None, None)


def test_tn_compute_mde_nan_and_inf_se_returns_none_pair() -> None:
    assert compute_mde(float("nan"), 10.0) == (None, None)
    assert compute_mde(float("inf"), 10.0) == (None, None)
    assert compute_mde(float("-inf"), 10.0) == (None, None)


def test_tn_compute_mde_zero_control_value_gives_none_rel() -> None:
    m_abs, m_rel = compute_mde(0.5, 0.0)
    assert m_abs is not None and m_abs > 0.0
    assert m_rel is None


# =============================================================================
# Section 3: Mathematical Invariants & Exact Numerical Cross-Checks (23 tests)
# =============================================================================


def test_math_compute_mde_exact_formula_default_alpha_005_power_080() -> None:
    se = 1.75
    m_abs, m_rel = compute_mde(se, 25.0, alpha=0.05, power=0.80)
    expected = (float(stats.norm.ppf(0.975)) + float(stats.norm.ppf(0.80))) * se
    assert pytest.approx(m_abs, abs=1e-12) == expected
    assert pytest.approx(m_rel, abs=1e-12) == expected / 25.0


def test_math_compute_mde_exact_formula_custom_alpha_001_power_090() -> None:
    se = 0.42
    m_abs, _ = compute_mde(se, 10.0, alpha=0.01, power=0.90)
    expected = (float(stats.norm.ppf(0.995)) + float(stats.norm.ppf(0.90))) * se
    assert pytest.approx(m_abs, abs=1e-12) == expected


def test_math_compute_mde_exact_formula_alpha_010_power_080() -> None:
    se = 2.0
    m_abs, _ = compute_mde(se, 100.0, alpha=0.10, power=0.80)
    expected = (float(stats.norm.ppf(0.95)) + float(stats.norm.ppf(0.80))) * se
    assert pytest.approx(m_abs, abs=1e-12) == expected


def test_math_compute_mde_rel_equals_abs_over_control_value_signed() -> None:
    m_abs_pos, m_rel_pos = compute_mde(0.5, 20.0)
    m_abs_neg, m_rel_neg = compute_mde(0.5, -20.0)
    assert pytest.approx(m_rel_pos, abs=1e-12) == m_abs_pos / 20.0
    assert pytest.approx(m_rel_neg, abs=1e-12) == -m_abs_neg / 20.0


def test_math_compute_mde_linear_homogeneity_in_se() -> None:
    m1, r1 = compute_mde(0.8, 10.0)
    m2, r2 = compute_mde(4.0, 10.0)
    assert pytest.approx(m2, abs=1e-12) == 5.0 * m1
    assert pytest.approx(r2, abs=1e-12) == 5.0 * r1


def test_math_compute_mde_strictly_monotone_in_alpha() -> None:
    mdes = [compute_mde(1.0, 10.0, alpha=a, power=0.80)[0] for a in (0.10, 0.05, 0.01, 0.001)]
    assert mdes[0] < mdes[1] < mdes[2] < mdes[3]


def test_math_compute_mde_strictly_monotone_in_power() -> None:
    mdes = [compute_mde(1.0, 10.0, alpha=0.05, power=p)[0] for p in (0.50, 0.80, 0.90, 0.99)]
    assert mdes[0] < mdes[1] < mdes[2] < mdes[3]


def test_math_compute_mde_at_power_50pct_equals_z_alpha_times_se() -> None:
    se = 1.23
    m_abs, _ = compute_mde(se, 10.0, alpha=0.05, power=0.50)
    assert pytest.approx(m_abs, abs=1e-12) == float(stats.norm.ppf(0.975)) * se


def test_math_overall_mde_continuous_matches_compute_mde() -> None:
    df = _make_exact_z_df(80, 80, target_z=0.5, mean_c=40.0, sd=8.0)
    rep = check(df, group="variant", metric="metric", mode="ab", alpha=0.05, n_permutations=0)
    exp_abs, exp_rel = compute_mde(rep.overall.se, rep.overall.control_value, alpha=0.05)
    assert pytest.approx(rep.overall.mde_abs, abs=1e-12) == exp_abs
    assert pytest.approx(rep.overall.mde_rel, abs=1e-12) == exp_rel


def test_math_overall_mde_binary_matches_compute_mde() -> None:
    xc = np.array([1] * 30 + [0] * 120, dtype=float)
    xt = np.array([1] * 36 + [0] * 114, dtype=float)
    st = two_proportion_z_test(xc, xt, alpha=0.05)
    exp_abs, exp_rel = compute_mde(st.se, st.control_value, alpha=0.05)
    assert pytest.approx(st.mde_abs, abs=1e-12) == exp_abs
    assert pytest.approx(st.mde_rel, abs=1e-12) == exp_rel


def test_math_overall_mde_ratio_matches_compute_mde() -> None:
    df = _make_ratio_z_df(80, 80, target_z=0.5)
    c = df.loc[df["variant"] == "control"]
    t = df.loc[df["variant"] == "treatment"]
    st = delta_method_ratio_test(c["revenue"].to_numpy(), c["visits"].to_numpy(), t["revenue"].to_numpy(), t["visits"].to_numpy())
    exp_abs, exp_rel = compute_mde(st.se, st.control_value, alpha=0.05)
    assert pytest.approx(st.mde_abs, abs=1e-12) == exp_abs
    assert pytest.approx(st.mde_rel, abs=1e-12) == exp_rel


def test_math_overall_mde_cluster_welch_matches_compute_mde() -> None:
    base = _make_exact_z_df(70, 70, target_z=0.4)
    base["uid"] = [f"u_{i}" for i in range(len(base))]
    df = pd.concat([base] * 4, ignore_index=True)
    rep = check(df, group="variant", metric="metric", unit="uid", mode="ab", n_permutations=0)
    exp_abs, exp_rel = compute_mde(rep.overall.se, rep.overall.control_value, alpha=0.05)
    assert pytest.approx(rep.overall.mde_abs, abs=1e-12) == exp_abs
    assert pytest.approx(rep.overall.mde_rel, abs=1e-12) == exp_rel


def test_math_mde_scales_as_inv_sqrt_n() -> None:
    df1 = _make_exact_z_df(100, 100, target_z=0.0, mean_c=50.0, sd=10.0)
    df4 = _make_exact_z_df(400, 400, target_z=0.0, mean_c=50.0, sd=10.0)
    m1 = check(df1, group="variant", metric="metric", mode="ab", n_permutations=0).overall.mde_abs
    m4 = check(df4, group="variant", metric="metric", mode="ab", n_permutations=0).overall.mde_abs
    assert pytest.approx(m1 / m4, abs=1e-12) == 2.0


def test_math_mde_scales_linearly_with_metric_scale_and_rel_invariant() -> None:
    df = _make_exact_z_df(80, 80, target_z=0.3, mean_c=50.0, sd=10.0)
    k = 15.0
    df_s = df.copy()
    df_s["metric"] = df_s["metric"] * k
    r1 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    r2 = check(df_s, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert pytest.approx(r2.overall.mde_abs, rel=1e-10) == k * r1.overall.mde_abs
    assert pytest.approx(r2.overall.mde_rel, rel=1e-10) == r1.overall.mde_rel


def test_math_mde_abs_shift_invariant_while_mde_rel_shrinks() -> None:
    df = _make_exact_z_df(80, 80, target_z=0.3, mean_c=10.0, sd=5.0)
    df_sh = df.copy()
    df_sh["metric"] = df_sh["metric"] + 90.0
    r1 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    r2 = check(df_sh, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert pytest.approx(r2.overall.mde_abs, rel=1e-10) == r1.overall.mde_abs
    assert pytest.approx(r2.overall.mde_rel, rel=1e-10) == r1.overall.mde_rel / 10.0


def test_math_mde_abs_positive_under_negation_mde_rel_flips_sign() -> None:
    df = _make_exact_z_df(80, 80, target_z=0.3, mean_c=20.0, sd=5.0)
    df_n = df.copy()
    df_n["metric"] = -df_n["metric"]
    r1 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    r2 = check(df_n, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert pytest.approx(r2.overall.mde_abs, rel=1e-10) == r1.overall.mde_abs
    assert pytest.approx(r2.overall.mde_rel, rel=1e-10) == -r1.overall.mde_rel


def test_math_winners_curse_z_stat_equals_abs_diff_over_se() -> None:
    df = _make_exact_z_df(75, 75, target_z=2.14)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    z_obs = findings_by_code(rep, "WINNERS_CURSE_RISK")[0].details["z_stat"]
    assert pytest.approx(z_obs, abs=1e-12) == abs(rep.overall.abs_diff) / rep.overall.se


def test_math_winners_curse_scale_and_shift_invariance() -> None:
    df = _make_exact_z_df(75, 75, target_z=2.14)
    df2 = df.copy()
    df2["metric"] = df2["metric"] * 7.5 + 300.0
    d1 = findings_by_code(check(df, group="variant", metric="metric", mode="ab", n_permutations=0), "WINNERS_CURSE_RISK")[0].details
    d2 = findings_by_code(check(df2, group="variant", metric="metric", mode="ab", n_permutations=0), "WINNERS_CURSE_RISK")[0].details
    assert pytest.approx(d1["z_stat"], rel=1e-10) == d2["z_stat"]
    assert pytest.approx(d1["p_value"], rel=1e-10) == d2["p_value"]


def test_math_winners_curse_arm_swap_invariance() -> None:
    df = _make_exact_z_df(75, 75, target_z=2.14)
    d1 = findings_by_code(
        check(df, group="variant", metric="metric", control="control", treatment="treatment", mode="ab", n_permutations=0),
        "WINNERS_CURSE_RISK",
    )[0].details
    d2 = findings_by_code(
        check(df, group="variant", metric="metric", control="treatment", treatment="control", mode="ab", n_permutations=0),
        "WINNERS_CURSE_RISK",
    )[0].details
    assert pytest.approx(d1["z_stat"], abs=1e-12) == d2["z_stat"]
    assert pytest.approx(d1["p_value"], abs=1e-12) == d2["p_value"]


def test_math_underpowered_null_row_shuffle_invariance() -> None:
    df = _make_exact_z_df(70, 70, target_z=0.4)
    df_shuf = df.sample(frac=1.0, random_state=55).reset_index(drop=True)
    d1 = findings_by_code(check(df, group="variant", metric="metric", mode="ab", n_permutations=0), "UNDERPOWERED_NULL")[0].details
    d2 = findings_by_code(check(df_shuf, group="variant", metric="metric", mode="ab", n_permutations=0), "UNDERPOWERED_NULL")[0].details
    for k in ("p_value", "mde_abs", "mde_rel"):
        assert pytest.approx(d1[k], rel=1e-12) == d2[k]


def test_math_underpowered_null_details_match_overall() -> None:
    df = _make_exact_z_df(70, 70, target_z=0.4)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "UNDERPOWERED_NULL")[0].details
    assert d["mde_abs"] == rep.overall.mde_abs
    assert d["mde_rel"] == rep.overall.mde_rel
    assert d["p_value"] == rep.overall.p_value


def test_math_mde_abs_exceeds_ci_half_width_for_z_tests() -> None:
    st_bin = two_proportion_z_test(np.array([1] * 40 + [0] * 160, dtype=float), np.array([1] * 45 + [0] * 155, dtype=float))
    half_w = 0.5 * (st_bin.ci_high - st_bin.ci_low)
    assert st_bin.mde_abs is not None and st_bin.mde_abs > half_w

    st_t = welch_t_test(np.linspace(1.0, 20.0, 200), np.linspace(1.5, 20.5, 200))
    half_w_t = 0.5 * (st_t.ci_high - st_t.ci_low)
    assert st_t.mde_abs is not None and st_t.mde_abs > half_w_t


def test_math_determinism_repeated_p10_runs() -> None:
    df = _make_exact_z_df(70, 70, target_z=2.12)
    j1 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="metric", mode="ab", n_permutations=0).to_json()
    assert j1 == j2


# =============================================================================
# Section 4: Dirty / Hostile Data Resilience (19 tests)
# =============================================================================


def test_dirty_nans_reduce_effective_n_below_200_triggering_underpowered() -> None:
    # 250 rows/arm, 30% balanced NaNs -> 175 valid/arm (< 200) triggers UNDERPOWERED_NULL!
    df_valid = _make_exact_z_df(175, 175, target_z=0.2, mean_c=1000.0, sd=5.0)
    pad = pd.DataFrame({"variant": ["control"] * 75 + ["treatment"] * 75, "metric": [np.nan] * 150})
    df = pd.concat([df_valid, pad], ignore_index=True)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "UNDERPOWERED_NULL")
    assert len(hits) == 1
    assert hits[0].details["n_control"] == 175 and hits[0].details["n_treatment"] == 175


def test_dirty_nans_reduce_effective_n_below_200_triggering_winners_curse() -> None:
    df_valid = _make_exact_z_df(180, 180, target_z=2.12)
    pad = pd.DataFrame({"variant": ["control"] * 60 + ["treatment"] * 60, "metric": [np.nan] * 120})
    df = pd.concat([df_valid, pad], ignore_index=True)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "WINNERS_CURSE_RISK")
    assert len(hits) == 1
    assert hits[0].details["n_control"] == 180


def test_dirty_inf_cleaned_before_mde_no_runtime_warning() -> None:
    df = _make_exact_z_df(60, 60, target_z=0.4)
    df.loc[df.index[0], "metric"] = np.inf
    df.loc[df.index[60], "metric"] = -np.inf
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert rep.overall.mde_abs is not None and np.isfinite(rep.overall.mde_abs)


def test_dirty_currency_strings_underpowered_null() -> None:
    df = _make_exact_z_df(50, 50, target_z=0.3, mean_c=1200.0, sd=80.0)
    df["metric"] = df["metric"].map(lambda v: f"${v:,.2f}")
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_dirty_percentage_strings_winners_curse() -> None:
    df = _make_exact_z_df(60, 60, target_z=2.12, mean_c=25.0, sd=4.0)
    df["metric"] = df["metric"].map(lambda v: f"{v:.3f}%")
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "WINNERS_CURSE_RISK" in finding_codes(rep)


def test_dirty_utf8_bom_csv_underpowered_null(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_exact_z_df(50, 50, target_z=0.4), tmp_path, name="bom_p10.csv", bom=True)
    rep = check(p, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_dirty_gbk_csv_chinese_cols_underpowered_null(tmp_path: Path) -> None:
    df = _make_exact_z_df(50, 50, target_z=0.4, group_col="分组", c_lbl="对照组", t_lbl="实验组").rename(columns={"metric": "转化值"})
    p = write_csv_tmp(df, tmp_path, name="gbk_p10.csv", encoding="gbk")
    rep = check(p, group="分组", metric="转化值", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_dirty_semicolon_sep_underpowered_null(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_exact_z_df(50, 50, target_z=0.4), tmp_path, name="semi_p10.csv", sep=";")
    assert "UNDERPOWERED_NULL" in finding_codes(check(p, group="variant", metric="metric", mode="ab", n_permutations=0))


def test_dirty_tab_sep_underpowered_null(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_exact_z_df(50, 50, target_z=0.4), tmp_path, name="tab_p10.tsv", sep="\t")
    assert "UNDERPOWERED_NULL" in finding_codes(check(p, group="variant", metric="metric", mode="ab", n_permutations=0))


def test_dirty_pipe_sep_underpowered_null(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_exact_z_df(50, 50, target_z=0.4), tmp_path, name="pipe_p10.csv", sep="|")
    assert "UNDERPOWERED_NULL" in finding_codes(check(p, group="variant", metric="metric", mode="ab", n_permutations=0))


def test_dirty_at_sep_underpowered_null(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_exact_z_df(50, 50, target_z=0.4), tmp_path, name="at_p10.csv", sep="@")
    assert "UNDERPOWERED_NULL" in finding_codes(check(p, group="variant", metric="metric", mode="ab", n_permutations=0))


def test_dirty_whitespace_headers_and_groups_p10(tmp_path: Path) -> None:
    df = _make_exact_z_df(50, 50, target_z=2.12)
    lines = [" variant , metric "] + [f" {g} , {v:.6f} " for g, v in zip(df["variant"], df["metric"], strict=True)]
    p = tmp_path / "ws_p10.csv"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert "WINNERS_CURSE_RISK" in finding_codes(check(p, group="variant", metric="metric", mode="ab", n_permutations=0))


def test_dirty_boolean_and_float_groups_p10() -> None:
    df_b = _make_exact_z_df(50, 50, target_z=0.4)
    df_b["variant"] = df_b["variant"] == "treatment"
    assert "UNDERPOWERED_NULL" in finding_codes(check(df_b, group="variant", metric="metric", mode="ab", n_permutations=0))

    df_f = _make_exact_z_df(50, 50, target_z=2.12)
    df_f["variant"] = np.where(df_f["variant"] == "treatment", 1.0, 0.0)
    assert "WINNERS_CURSE_RISK" in finding_codes(check(df_f, group="variant", metric="metric", mode="ab", n_permutations=0))


def test_dirty_multi_arm_selected_pair_p10() -> None:
    df = _make_exact_z_df(50, 50, target_z=0.4)
    extra = pd.DataFrame({"variant": ["arm_big"] * 500, "metric": np.full(500, 100.0)})
    df3 = pd.concat([df, extra], ignore_index=True)
    rep = check(df3, group="variant", metric="metric", control="control", treatment="treatment", mode="ab", n_permutations=0)
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_dirty_minimal_n_2_vs_2_underpowered_null_no_crash() -> None:
    df = pd.DataFrame({"variant": ["control", "control", "treatment", "treatment"], "metric": [10.0, 12.0, 11.0, 13.0]})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_dirty_extreme_scales_1e12_and_1e_9_mde_accurate() -> None:
    base = _make_exact_z_df(60, 60, target_z=0.3, mean_c=10.0, sd=2.0)
    r_base = check(base, group="variant", metric="metric", mode="ab", n_permutations=0)
    for scale in (1e12, 1e-9):
        df = base.copy()
        df["metric"] = df["metric"] * scale
        rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
        assert_strict_report_invariants(rep)
        assert pytest.approx(rep.overall.mde_rel, rel=1e-9) == r_base.overall.mde_rel
        assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_dirty_zero_inflated_small_n_null_mde_clean() -> None:
    yc = np.array([0.0] * 76 + [20.0, 30.0, 40.0, 50.0])
    yt = np.array([0.0] * 75 + [15.0, 25.0, 35.0, 45.0, 55.0])
    df = pd.DataFrame({"variant": ["control"] * 80 + ["treatment"] * 80, "metric": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


def test_dirty_negative_metric_small_n_winners_curse() -> None:
    df = _make_exact_z_df(60, 60, target_z=2.12, mean_c=-50.0, sd=10.0)
    rep = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert rep.overall.mde_rel is not None and rep.overall.mde_rel < 0
    assert "WINNERS_CURSE_RISK" in finding_codes(rep)


def test_dirty_ratio_with_negative_denom_and_small_n_underpowered() -> None:
    df = _make_ratio_z_df(40, 40, target_z=0.2)
    df.loc[df.index[0], "visits"] = -2.0
    rep = check(df, group="variant", num="revenue", den="visits", mode="observational", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "NEGATIVE_DENOMINATOR" in finding_codes(rep)
    assert "UNDERPOWERED_NULL" in finding_codes(rep)


# =============================================================================
# Section 5: API / CLI / Formatter / Catalog / Config Contracts (18 tests)
# =============================================================================


def test_contract_underpowered_null_is_info_verdict_looks_sound() -> None:
    rep = check(_make_exact_z_df(50, 50, target_z=0.3), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "UNDERPOWERED_NULL" in finding_codes(rep)
    assert rep.verdict == "LOOKS_SOUND"
    assert rep.has_critical is False
    assert "sensitivity" in rep.passed_checks


def test_contract_winners_curse_is_info_verdict_looks_sound() -> None:
    rep = check(_make_exact_z_df(60, 60, target_z=2.12), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "WINNERS_CURSE_RISK" in finding_codes(rep)
    assert rep.verdict == "LOOKS_SOUND"
    assert rep.has_critical is False
    assert "sensitivity" in rep.passed_checks


def test_contract_next_question_and_guardrails_both_p10_codes() -> None:
    r_u = check(_make_exact_z_df(50, 50, target_z=0.3), group="variant", metric="metric", mode="ab", n_permutations=0)
    r_w = check(_make_exact_z_df(60, 60, target_z=2.12), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert findings_by_code(r_u, "UNDERPOWERED_NULL")[0].next_question
    assert findings_by_code(r_w, "WINNERS_CURSE_RISK")[0].next_question
    assert len(r_u.interpretation_guardrails) >= 2


def test_contract_overall_mde_serialized_in_to_dict_and_json() -> None:
    rep = check(_make_exact_z_df(60, 60, target_z=0.3), group="variant", metric="metric", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    assert pytest.approx(parsed["overall"]["mde_abs"], abs=1e-12) == rep.overall.mde_abs
    assert pytest.approx(parsed["overall"]["mde_rel"], abs=1e-12) == rep.overall.mde_rel


def test_contract_strict_json_when_mde_is_none() -> None:
    r_zero_mean = check(_make_exact_z_df(50, 50, target_z=0.3, mean_c=0.0), group="variant", metric="metric", mode="ab", n_permutations=0)
    p1 = assert_strict_report_invariants(r_zero_mean)
    assert p1["overall"]["mde_abs"] is not None and p1["overall"]["mde_rel"] is None

    r_const = check(pd.DataFrame({"variant": ["control"] * 50 + ["treatment"] * 50, "metric": [5.0] * 100}), group="variant", metric="metric", mode="ab", n_permutations=0)
    p2 = assert_strict_report_invariants(r_const)
    assert p2["overall"]["mde_abs"] is None and p2["overall"]["mde_rel"] is None


def test_contract_to_text_compact_and_verbose_underpowered_null() -> None:
    rep = check(_make_exact_z_df(50, 50, target_z=0.3), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "[INFO] UNDERPOWERED_NULL" in rep.to_text(verbose=False)
    assert "UNDERPOWERED_NULL" in rep.to_text(verbose=True)


def test_contract_to_text_compact_and_verbose_winners_curse() -> None:
    rep = check(_make_exact_z_df(60, 60, target_z=2.12), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "[INFO] WINNERS_CURSE_RISK" in rep.to_text(verbose=False)
    assert "WINNERS_CURSE_RISK" in rep.to_text(verbose=True)


def test_contract_to_markdown_displays_power_reference_mde() -> None:
    r_ok = check(_make_exact_z_df(50, 50, target_z=0.3), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "**Power Reference**: 80%-power MDE" in r_ok.to_markdown()

    r_const = check(pd.DataFrame({"variant": ["control"] * 50 + ["treatment"] * 50, "metric": [5.0] * 100}), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "**Power Reference**" not in r_const.to_markdown()


def test_contract_to_markdown_displays_p10_findings() -> None:
    r_u = check(_make_exact_z_df(50, 50, target_z=0.3), group="variant", metric="metric", mode="ab", n_permutations=0)
    r_w = check(_make_exact_z_df(60, 60, target_z=2.12), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "**INFO `UNDERPOWERED_NULL`**" in r_u.to_markdown()
    assert "**INFO `WINNERS_CURSE_RISK`**" in r_w.to_markdown()


def test_contract_cli_exit_0_normal_and_strict_on_p10_info(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_exact_z_df(50, 50, target_z=0.3), tmp_path, name="u.csv")
    assert main(["check", str(p), "--group", "variant", "--metric", "metric", "--mode", "ab", "--permutations", "0"]) == 0
    assert "UNDERPOWERED_NULL" in capsys.readouterr().out
    assert main(["check", str(p), "--group", "variant", "--metric", "metric", "--mode", "ab", "--permutations", "0", "--strict"]) == 0
    capsys.readouterr()


def test_contract_cli_format_json_and_md_p10(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_exact_z_df(60, 60, target_z=2.12), tmp_path, name="wc.csv")
    assert main(["check", str(p), "--group", "variant", "--metric", "metric", "--format", "json", "--permutations", "0"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "WINNERS_CURSE_RISK" for f in payload["findings"])
    assert payload["overall"]["mde_abs"] is not None

    assert main(["check", str(p), "--group", "variant", "--metric", "metric", "--format", "md", "--permutations", "0"]) == 0
    out_md = capsys.readouterr().out
    assert "WINNERS_CURSE_RISK" in out_md and "Power Reference" in out_md


def test_contract_cli_alpha_flag_updates_mde_and_thresholds(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_exact_z_df(80, 80, target_z=0.4), tmp_path, name="alpha_p10.csv")
    assert main(["check", str(p), "--group", "variant", "--metric", "metric", "--alpha", "0.10", "--format", "json", "--permutations", "0"]) == 0
    m10 = json.loads(capsys.readouterr().out)["overall"]["mde_abs"]
    assert main(["check", str(p), "--group", "variant", "--metric", "metric", "--alpha", "0.01", "--format", "json", "--permutations", "0"]) == 0
    m01 = json.loads(capsys.readouterr().out)["overall"]["mde_abs"]
    assert m01 > m10


def test_contract_cli_explain_underpowered_null_text_and_json(capsys) -> None:
    assert main(["explain", "UNDERPOWERED_NULL"]) == 0
    assert "UNDERPOWERED_NULL" in capsys.readouterr().out
    assert main(["explain", "UNDERPOWERED_NULL", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["code"] == "UNDERPOWERED_NULL" and payload["probe"] == "sensitivity"


def test_contract_cli_explain_winners_curse_text_and_json(capsys) -> None:
    assert main(["explain", "WINNERS_CURSE_RISK"]) == 0
    assert "WINNERS_CURSE_RISK" in capsys.readouterr().out
    assert main(["explain", "WINNERS_CURSE_RISK", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["code"] == "WINNERS_CURSE_RISK" and payload["probe"] == "sensitivity"


def test_contract_cli_list_checks_includes_both_p10_codes(capsys) -> None:
    assert main(["list-checks", "--format", "json"]) == 0
    items = {d["code"]: d for d in json.loads(capsys.readouterr().out)}
    assert items["UNDERPOWERED_NULL"]["probe"] == "sensitivity"
    assert items["WINNERS_CURSE_RISK"]["probe"] == "sensitivity"


def test_contract_catalog_entries_complete_p10() -> None:
    for code in ("UNDERPOWERED_NULL", "WINNERS_CURSE_RISK"):
        doc = CHECK_CATALOG[code]
        assert doc.code == code and doc.probe == "sensitivity"
        assert doc.what_it_checks and doc.false_positive_boundary and doc.agent_guidance


def test_contract_check_path_equals_check_dataframe_p10(tmp_path: Path) -> None:
    df = _make_exact_z_df(60, 60, target_z=0.3)
    p = write_csv_tmp(df, tmp_path, name="parity_p10.csv")
    r_df = check(df, group="variant", metric="metric", mode="ab", n_permutations=0)
    r_p = check(p, group="variant", metric="metric", mode="ab", n_permutations=0)
    assert pytest.approx(r_df.overall.mde_abs, rel=1e-9) == r_p.overall.mde_abs
    assert pytest.approx(r_df.overall.mde_rel, rel=1e-9) == r_p.overall.mde_rel
    assert finding_codes(r_df) == finding_codes(r_p)


def test_contract_n_permutations_zero_preserves_mde_and_p10_findings() -> None:
    r_u = check(_make_exact_z_df(50, 50, target_z=0.3), group="variant", metric="metric", mode="ab", n_permutations=0)
    r_w = check(_make_exact_z_df(60, 60, target_z=2.12), group="variant", metric="metric", mode="ab", n_permutations=0)
    assert "UNDERPOWERED_NULL" in finding_codes(r_u)
    assert "WINNERS_CURSE_RISK" in finding_codes(r_w)
