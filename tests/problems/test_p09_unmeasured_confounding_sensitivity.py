"""Problem P09: Unmeasured Confounding (E-value, Cinelli-Hazlett RV), Placebo Permutation
& Random Subset Stability test suite.

Covers ``src/causallint/checks/sensitivity.py`` (``UNMEASURED_CONFOUNDING_FRAGILE``,
``UNMEASURED_CONFOUNDING_BOUND``, ``PLACEBO_PERMUTATION_MISMATCH``, ``SUBSET_INSTABILITY``),
exact VanderWeele-Ding E-value and Cinelli-Hazlett eq. 12 RV cross-checks, dirty data,
and CLI/formatter/catalog contracts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causallint import Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks.sensitivity import (
    _compute_unmeasured_bounds,
    _e_value_from_rr,
    run_sensitivity_checks,
)
from causallint.cli import main
from causallint.types import MetricKind, MetricSpec, OverallEffect
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_obs_continuous(
    n_c: int = 3000,
    n_t: int = 3000,
    *,
    mean_c: float = 100.0,
    mean_t: float = 101.2,
    sd: float = 20.0,
    seed: int = 901,
    group_col: str = "period",
    c_lbl: str = "before",
    t_lbl: str = "after",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    yc = rng.normal(mean_c, sd, size=n_c)
    yt = rng.normal(mean_t, sd, size=n_t)
    # Exact sample means for deterministic non-flaky bounds
    yc = yc - np.mean(yc) + mean_c
    yt = yt - np.mean(yt) + mean_t
    return pd.DataFrame(
        {
            group_col: [c_lbl] * n_c + [t_lbl] * n_t,
            "revenue": np.concatenate([yc, yt]),
        }
    )


def _make_obs_binary(n_c: int, n_t: int, k_c: int, k_t: int, *, group_col: str = "period") -> pd.DataFrame:
    yc = np.array([1] * k_c + [0] * (n_c - k_c), dtype=int)
    yt = np.array([1] * k_t + [0] * (n_t - k_t), dtype=int)
    return pd.DataFrame({group_col: ["before"] * n_c + ["after"] * n_t, "converted": np.concatenate([yc, yt])})


def _make_obs_ratio(
    n_c: int,
    n_t: int,
    *,
    rate_c: float = 0.20,
    rate_t: float = 0.21,
    seed: int = 902,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dc = np.full(n_c, 10.0)
    dt = np.full(n_t, 10.0)
    nc = np.maximum(0.0, dc * rate_c + rng.normal(0.0, 0.3, size=n_c))
    nt = np.maximum(0.0, dt * rate_t + rng.normal(0.0, 0.3, size=n_t))
    nc = nc - np.mean(nc) + 10.0 * rate_c
    nt = nt - np.mean(nt) + 10.0 * rate_t
    return pd.DataFrame(
        {
            "period": ["before"] * n_c + ["after"] * n_t,
            "orders": np.concatenate([nc, nt]),
            "visits": np.concatenate([dc, dt]),
        }
    )


def _make_heteroskedastic_perm_mismatch_df(seed: int = 903) -> pd.DataFrame:
    """Large high-variance control vs small tight treatment: Welch p < 0.05, permutation p >= 0.10."""
    rng = np.random.default_rng(seed)
    yc = rng.normal(0.0, 12.0, size=250)
    yc -= np.mean(yc)
    yt = rng.normal(2.4, 0.05, size=20)
    yt = yt - np.mean(yt) + 2.4
    return pd.DataFrame({"period": ["before"] * 250 + ["after"] * 20, "revenue": np.concatenate([yc, yt])})


def _make_ratio_subset_instability_df(*, negative: bool = False) -> pd.DataFrame:
    """Ratio table where 1 mega-denominator row drives t >> 2 but dropping it in 80% subsamples flips sign."""
    rng = np.random.default_rng(904)
    n = 100
    dc = np.full(n, 10.0)
    nc = 10.0 + rng.normal(0.0, 0.05, size=n)  # control ratio = 1.0
    dt = np.ones(n, dtype=float)
    nt = np.zeros(n, dtype=float) + rng.normal(0.0, 0.01, size=n)  # body ratio ≈ 0.0 (< 1.0)
    dt[0] = 10000.0
    nt[0] = 20000.0  # giant row drives full ratio ≈ 1.98 (> 1.0), SE ≈ 0.02 -> p ≈ 0
    if negative:
        return pd.DataFrame(
            {
                "variant": ["control"] * n + ["treatment"] * n,
                "orders": np.concatenate([nt, nc]),
                "visits": np.concatenate([dt, dc]),
            }
        )
    return pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "orders": np.concatenate([nc, nt]),
            "visits": np.concatenate([dc, dt]),
        }
    )


# =============================================================================
# Section 1: True-Positive Detection Regimes (26 tests)
# =============================================================================


def test_tp_fragile_observational_continuous_small_effect_large_n() -> None:
    df = _make_obs_continuous(3500, 3500, mean_c=100.0, mean_t=101.2, sd=20.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_FRAGILE")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].details["e_value"] < 1.50
    assert hits[0].details["robustness_value_rv"] < 0.05


def test_tp_fragile_observational_binary_small_rr_large_n() -> None:
    df = _make_obs_binary(5000, 5000, 2000, 2120)  # 0.40 -> 0.424, RR=1.06
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_FRAGILE")
    assert len(hits) == 1
    assert hits[0].details["e_value"] < 1.50


def test_tp_fragile_observational_ratio_small_rr_large_n() -> None:
    df = _make_obs_ratio(2000, 2000, rate_c=0.40, rate_t=0.408)  # RR=1.02
    rep = check(df, group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_FRAGILE")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING


def test_tp_fragile_observational_negative_protective_effect() -> None:
    df = _make_obs_continuous(3500, 3500, mean_c=100.0, mean_t=98.8, sd=20.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert rep.overall.abs_diff < 0
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_FRAGILE")
    assert len(hits) == 1 and hits[0].details["e_value"] < 1.50


def test_tp_fragile_triggered_by_e_value_only_while_rv_above_5pct() -> None:
    # r0=0.85, r1=0.93, n=250/arm: RR=1.094 -> E=1.41 < 1.50, while t≈2.86, df=498, f≈0.128 -> RV≈0.12 >= 0.05!
    df = _make_obs_binary(250, 250, 212, 233)
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_FRAGILE")
    assert len(hits) == 1
    assert hits[0].details["e_value"] < 1.50
    assert hits[0].details["robustness_value_rv"] >= 0.05


def test_tp_fragile_triggered_by_rv_only_while_e_value_above_1_50() -> None:
    # r0=0.04, r1=0.05, n=6000/arm: RR=1.25 -> E=1.81 >= 1.50, while RV < 0.05!
    df = _make_obs_binary(6000, 6000, 240, 300)
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_FRAGILE")
    assert len(hits) == 1
    assert hits[0].details["e_value"] >= 1.50
    assert hits[0].details["robustness_value_rv"] < 0.05


def test_tp_fragile_unlocked_in_ab_mode_when_srm_flagged() -> None:
    # 45/55 SRM in AB mode unlocks sensitivity bounds even though mode == 'ab'
    df = _make_obs_continuous(2700, 3300, mean_c=100.0, mean_t=101.2, sd=20.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "SRM_DETECTED" in finding_codes(rep)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" in finding_codes(rep)


def test_tp_fragile_unlocked_in_ab_mode_when_covariate_imbalance_flagged() -> None:
    # Exact 50/50 split (no SRM), strong covariate imbalance unlocks sensitivity bounds in AB mode
    df = _make_obs_continuous(2500, 2500, mean_c=100.0, mean_t=101.3, sd=20.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    rng = np.random.default_rng(908)
    df["age"] = np.concatenate([rng.normal(25.0, 4.0, 2500), rng.normal(35.0, 4.0, 2500)])
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "SRM_DETECTED" not in finding_codes(rep)
    assert "COVARIATE_IMBALANCE" in finding_codes(rep)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" in finding_codes(rep)


def test_tp_fragile_auto_mode_infers_observational_from_before_after() -> None:
    df = _make_obs_continuous(3500, 3500, mean_c=100.0, mean_t=101.2, sd=20.0)
    rep = check(df, group="period", metric="revenue", mode="auto", n_permutations=0)
    assert rep.mode == "observational"
    assert "UNMEASURED_CONFOUNDING_FRAGILE" in finding_codes(rep)


def test_tp_fragile_unit_clustered_continuous_observational() -> None:
    rng = np.random.default_rng(910)
    rows = []
    for arm, mean in (("before", 100.0), ("after", 101.8)):
        u_vals = rng.normal(mean, 18.0, size=1500)
        u_vals = u_vals - np.mean(u_vals) + mean
        for u, uv in enumerate(u_vals):
            for _ in range(2):
                rows.append({"uid": f"{arm[0]}_{u}", "period": arm, "revenue": float(uv)})
    rep = check(pd.DataFrame(rows), group="period", metric="revenue", unit="uid", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_FRAGILE")
    assert len(hits) == 1
    assert rep.overall.n_units_control == 1500


def test_tp_fragile_unit_clustered_ratio_observational() -> None:
    df = _make_obs_ratio(1500, 1500, rate_c=0.40, rate_t=0.41)
    df["uid"] = [f"u_{i}" for i in range(len(df))]
    df2 = pd.concat([df, df.assign(orders=df["orders"], visits=df["visits"])], ignore_index=True)
    rep = check(df2, group="period", num="orders", den="visits", unit="uid", mode="observational", n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" in finding_codes(rep)


def test_tp_bound_info_observational_strong_continuous_effect() -> None:
    df = _make_obs_continuous(300, 300, mean_c=100.0, mean_t=120.0, sd=20.0)  # d=1.0
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" not in finding_codes(rep)
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert hits[0].details["e_value"] > 3.0 and hits[0].details["robustness_value_rv"] > 0.25


def test_tp_bound_info_observational_strong_binary_effect() -> None:
    df = _make_obs_binary(300, 300, 60, 150)  # 0.20 -> 0.50, RR=2.5
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")
    assert len(hits) == 1 and hits[0].severity is Severity.INFO
    assert hits[0].details["e_value"] > 4.0


def test_tp_bound_info_observational_strong_ratio_effect() -> None:
    df = _make_obs_ratio(300, 300, rate_c=0.15, rate_t=0.35)
    rep = check(df, group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")
    assert len(hits) == 1 and hits[0].severity is Severity.INFO


def test_tp_bound_info_in_ab_mode_with_srm_and_strong_effect() -> None:
    df = _make_obs_continuous(200, 350, mean_c=100.0, mean_t=120.0, sd=20.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "SRM_DETECTED" in finding_codes(rep)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_tp_bound_info_when_e_value_na_but_rv_strong() -> None:
    # Binary r0 = 0.0 -> E-value=N/A, while r1 = 0.25 at n=100 -> strong RV >= 0.05
    df = _make_obs_binary(100, 100, 0, 25)
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")
    assert len(hits) == 1
    assert hits[0].details["e_value"] is None
    assert "E-value=N/A" in hits[0].summary


def test_tp_fragile_when_e_value_na_and_rv_weak() -> None:
    # Negative ratio values -> e_value is None, large N + weak t -> rv < 0.05 -> FRAGILE with E-value=N/A
    df = _make_obs_ratio(3000, 3000, rate_c=0.40, rate_t=0.402)
    df["orders"] = -df["orders"]
    rep = check(df, group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "UNMEASURED_CONFOUNDING_FRAGILE")
    assert len(hits) == 1
    assert hits[0].details["e_value"] is None
    assert hits[0].details["robustness_value_rv"] < 0.05
    assert "E-value=N/A" in hits[0].summary


def test_tp_placebo_permutation_mismatch_heteroskedastic_unbalanced_continuous() -> None:
    df = _make_heteroskedastic_perm_mismatch_df(seed=903)
    rep = check(df, group="period", metric="revenue", mode="observational", seed=42, n_permutations=60)
    assert rep.overall.p_value < 0.05
    hits = findings_by_code(rep, "PLACEBO_PERMUTATION_MISMATCH")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].details["permutation_p"] >= 0.10


def test_tp_placebo_permutation_mismatch_ratio_metric() -> None:
    rng = np.random.default_rng(918)
    dc = np.full(250, 10.0)
    nc = rng.normal(0.0, 120.0, size=250)
    nc = nc - np.mean(nc) + 100.0
    dt = np.full(20, 10.0)
    nt = rng.normal(124.0, 0.5, size=20)
    nt = nt - np.mean(nt) + 124.0
    df = pd.DataFrame(
        {
            "period": ["before"] * 250 + ["after"] * 20,
            "orders": np.concatenate([nc, nt]),
            "visits": np.concatenate([dc, dt]),
        }
    )
    rep = check(df, group="period", num="orders", den="visits", mode="observational", seed=42, n_permutations=60)
    assert rep.overall.p_value < 0.05
    assert "PLACEBO_PERMUTATION_MISMATCH" in finding_codes(rep)


def test_tp_placebo_permutation_mismatch_unit_clustered() -> None:
    df = _make_heteroskedastic_perm_mismatch_df(seed=919)
    df["uid"] = [f"u_{i}" for i in range(len(df))]
    df2 = pd.concat([df, df], ignore_index=True)
    rep = check(df2, group="period", metric="revenue", unit="uid", mode="observational", seed=42, n_permutations=60)
    assert "PLACEBO_PERMUTATION_MISMATCH" in finding_codes(rep)


def test_tp_placebo_permutation_mismatch_tiny_n_permutations_floor() -> None:
    # With B=5, Phipson-Smyth min perm_p = 1/6 = 0.1667 >= 0.10 even for strong effect!
    df = _make_obs_continuous(100, 100, mean_c=10.0, mean_t=20.0, sd=2.0)
    rep = check(df, group="period", metric="revenue", mode="observational", seed=42, n_permutations=5)
    hits = findings_by_code(rep, "PLACEBO_PERMUTATION_MISMATCH")
    assert len(hits) == 1
    assert pytest.approx(hits[0].details["permutation_p"], abs=1e-12) == 1.0 / 6.0


def test_tp_subset_instability_ratio_mega_denominator_whale_positive() -> None:
    df = _make_ratio_subset_instability_df(negative=False)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", seed=42, n_permutations=40)
    assert rep.overall.p_value < 0.001
    hits = findings_by_code(rep, "SUBSET_INSTABILITY")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].details["flip_rate"] >= 0.12


def test_tp_subset_instability_ratio_mega_denominator_whale_negative() -> None:
    df = _make_ratio_subset_instability_df(negative=True)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", seed=7, n_permutations=40)
    assert rep.overall.abs_diff < 0 and rep.overall.p_value < 0.001
    hits = findings_by_code(rep, "SUBSET_INSTABILITY")
    assert len(hits) == 1 and hits[0].details["flip_rate"] >= 0.12


def test_tp_subset_instability_ratio_unit_clustered() -> None:
    df = _make_ratio_subset_instability_df(negative=False)
    df["uid"] = [f"u_{i}" for i in range(len(df))]
    df2 = pd.concat([df, df], ignore_index=True)
    rep = check(df2, group="variant", num="orders", den="visits", unit="uid", mode="ab", seed=42, n_permutations=40)
    assert "SUBSET_INSTABILITY" in finding_codes(rep)


def test_tp_subset_instability_continuous_direct_probe_under_misspecified_se() -> None:
    # Direct probe: noisy continuous arrays whose mean is slightly positive (+0.05) with large SD,
    # paired with an artificially optimistic parametric OverallEffect (p=0.01) -> 80% subsamples flip frequently!
    rng = np.random.default_rng(924)
    yc = rng.normal(0.0, 5.0, size=60)
    yt = rng.normal(0.0, 5.0, size=60)
    yc -= np.mean(yc)
    yt = yt - np.mean(yt) + 0.05
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")
    ov = OverallEffect(
        control_label="c",
        treatment_label="t",
        n_control=60,
        n_treatment=60,
        control_value=0.0,
        treatment_value=0.05,
        abs_diff=0.05,
        rel_diff=None,
        se=0.015,
        p_value=0.001,
        ci_low=0.02,
        ci_high=0.08,
        test_name="welch_t",
    )
    hits = run_sensitivity_checks(
        pd.DataFrame({"y": yc}),
        pd.DataFrame({"y": yt}),
        spec,
        ov,
        resolved_mode="ab",
        seed=42,
        n_permutations=40,
    )
    codes = {h.code for h in hits}
    assert "SUBSET_INSTABILITY" in codes
    assert "PLACEBO_PERMUTATION_MISMATCH" in codes


def test_tp_combined_fragile_and_placebo_mismatch() -> None:
    # Heteroskedastic unbalanced observational dataset with tiny E-value or RV triggers BOTH warnings
    rng = np.random.default_rng(925)
    yc = rng.normal(100.0, 15.0, size=500)
    yc = yc - np.mean(yc) + 100.0
    yt = rng.normal(101.6, 0.05, size=20)
    yt = yt - np.mean(yt) + 101.6
    df = pd.DataFrame({"period": ["before"] * 500 + ["after"] * 20, "revenue": np.concatenate([yc, yt])})
    rep = check(df, group="period", metric="revenue", mode="observational", seed=42, n_permutations=50)
    codes = finding_codes(rep)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" in codes
    assert "PLACEBO_PERMUTATION_MISMATCH" in codes


# =============================================================================
# Section 2: True-Negative & Boundary Anti-False-Positive Regimes (20 tests)
# =============================================================================


def test_tn_clean_ab_small_significant_effect_no_unmeasured_finding() -> None:
    df = _make_obs_continuous(3500, 3500, mean_c=100.0, mean_t=101.2, sd=20.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" not in codes
    assert "UNMEASURED_CONFOUNDING_BOUND" not in codes


def test_tn_clean_ab_large_significant_effect_no_unmeasured_finding() -> None:
    df = _make_obs_continuous(400, 400, mean_c=100.0, mean_t=120.0, sd=20.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" not in codes
    assert "UNMEASURED_CONFOUNDING_BOUND" not in codes


def test_tn_observational_null_result_no_unmeasured_finding() -> None:
    df = _make_obs_continuous(500, 500, mean_c=100.0, mean_t=100.05, sd=20.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert rep.overall.p_value >= 0.05
    codes = finding_codes(rep)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" not in codes
    assert "UNMEASURED_CONFOUNDING_BOUND" not in codes


def test_tn_observational_null_result_skips_permutation_and_subset() -> None:
    df = _make_obs_continuous(200, 200, mean_c=100.0, mean_t=100.05, sd=20.0)
    rep = check(df, group="period", metric="revenue", mode="observational", seed=42, n_permutations=50)
    codes = finding_codes(rep)
    assert "PLACEBO_PERMUTATION_MISMATCH" not in codes
    assert "SUBSET_INSTABILITY" not in codes


def test_tn_n_permutations_zero_disables_permutation_and_subset() -> None:
    df_perm = _make_heteroskedastic_perm_mismatch_df()
    r1 = check(df_perm, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "PLACEBO_PERMUTATION_MISMATCH" not in finding_codes(r1)

    df_sub = _make_ratio_subset_instability_df()
    r2 = check(df_sub, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    assert "SUBSET_INSTABILITY" not in finding_codes(r2)


def test_tn_small_n_14_per_arm_skips_permutation_and_subset() -> None:
    df = _make_obs_continuous(14, 14, mean_c=10.0, mean_t=25.0, sd=2.0)
    # Even with tiny n_permutations=5 (which would floor perm_p=1/6 >= 0.10), n=14 < 15 skips it!
    rep = check(df, group="period", metric="revenue", mode="observational", seed=42, n_permutations=5)
    assert "PLACEBO_PERMUTATION_MISMATCH" not in finding_codes(rep)
    assert "SUBSET_INSTABILITY" not in finding_codes(rep)


def test_tn_clean_strong_continuous_effect_passes_permutation_and_subset() -> None:
    df = _make_obs_continuous(200, 200, mean_c=10.0, mean_t=15.0, sd=3.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    rep = check(df, group="variant", metric="revenue", mode="ab", seed=42, n_permutations=60)
    codes = finding_codes(rep)
    assert "PLACEBO_PERMUTATION_MISMATCH" not in codes
    assert "SUBSET_INSTABILITY" not in codes
    assert "sensitivity" in rep.passed_checks


def test_tn_clean_binary_effect_passes_permutation_and_subset() -> None:
    df = _make_obs_binary(200, 200, 40, 90, group_col="variant")
    rep = check(df, group="variant", metric="converted", mode="ab", seed=42, n_permutations=60)
    codes = finding_codes(rep)
    assert "PLACEBO_PERMUTATION_MISMATCH" not in codes
    assert "SUBSET_INSTABILITY" not in codes


def test_tn_clean_ratio_effect_passes_permutation_and_subset() -> None:
    df = _make_obs_ratio(200, 200, rate_c=0.20, rate_t=0.35)
    rep = check(df, group="period", num="orders", den="visits", mode="observational", seed=42, n_permutations=60)
    codes = finding_codes(rep)
    assert "PLACEBO_PERMUTATION_MISMATCH" not in codes
    assert "SUBSET_INSTABILITY" not in codes


def test_tn_clean_unit_clustered_passes_permutation_and_subset() -> None:
    df = _make_obs_continuous(100, 100, mean_c=10.0, mean_t=15.0, sd=3.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    df["uid"] = [f"u_{i}" for i in range(len(df))]
    df2 = pd.concat([df, df], ignore_index=True)
    rep = check(df2, group="variant", metric="revenue", unit="uid", mode="ab", seed=42, n_permutations=60)
    assert "PLACEBO_PERMUTATION_MISMATCH" not in finding_codes(rep)
    assert "SUBSET_INSTABILITY" not in finding_codes(rep)


def test_tn_exact_boundary_above_e_1_50_and_rv_0_05_emits_bound_not_fragile() -> None:
    # r0=0.20, r1=0.26 (RR=1.30 -> E=1.92 >= 1.50), n=500/arm -> t≈2.26, df=998 -> RV≈0.069 >= 0.05
    df = _make_obs_binary(500, 500, 100, 130)
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" not in finding_codes(rep)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_tn_observational_custom_alpha_001_suppresses_p_003() -> None:
    df = _make_obs_continuous(500, 500, mean_c=100.0, mean_t=102.8, sd=20.0)
    r05 = check(df, group="period", metric="revenue", mode="observational", alpha=0.05, n_permutations=0)
    assert 0.01 <= r05.overall.p_value < 0.05
    assert "UNMEASURED_CONFOUNDING_FRAGILE" in finding_codes(r05) or "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(r05)

    r01 = check(df, group="period", metric="revenue", mode="observational", alpha=0.01, n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" not in finding_codes(r01)
    assert "UNMEASURED_CONFOUNDING_BOUND" not in finding_codes(r01)


def test_tn_ab_mode_expected_ratio_passes_srm_no_unmeasured() -> None:
    df = _make_obs_continuous(800, 200, mean_c=100.0, mean_t=104.0, sd=20.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    rep = check(df, group="variant", metric="revenue", mode="ab", expected_ratio=0.20, n_permutations=0)
    assert "SRM_DETECTED" not in finding_codes(rep)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" not in finding_codes(rep)
    assert "UNMEASURED_CONFOUNDING_BOUND" not in finding_codes(rep)


def test_tn_ab_mode_post_treatment_excluded_clears_imbalance_and_unmeasured() -> None:
    df = _make_obs_continuous(2000, 2000, mean_c=100.0, mean_t=101.5, sd=20.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    rng = np.random.default_rng(938)
    df["post_var"] = np.concatenate([rng.normal(0.0, 1.0, 2000), rng.normal(5.0, 1.0, 2000)])
    rep = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_var"], n_permutations=0)
    assert "COVARIATE_IMBALANCE" not in finding_codes(rep)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" not in finding_codes(rep)


def test_tn_subset_stability_below_12pct_flips_not_flagged() -> None:
    # Clean moderate effect (t ≈ 2.6) never flips >= 3/25 times
    df = _make_obs_continuous(200, 200, mean_c=10.0, mean_t=10.8, sd=3.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    rep = check(df, group="variant", metric="revenue", mode="ab", seed=42, n_permutations=40)
    assert "SUBSET_INSTABILITY" not in finding_codes(rep)


def test_tn_permutation_p_below_010_not_flagged() -> None:
    df = _make_obs_continuous(100, 100, mean_c=10.0, mean_t=11.5, sd=3.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    rep = check(df, group="variant", metric="revenue", mode="ab", seed=42, n_permutations=50)
    assert "PLACEBO_PERMUTATION_MISMATCH" not in finding_codes(rep)


def test_tn_zero_variance_equal_arms_no_sensitivity_warnings() -> None:
    df = pd.DataFrame({"period": ["before"] * 50 + ["after"] * 50, "revenue": [10.0] * 100})
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=40)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" not in finding_codes(rep)
    assert "PLACEBO_PERMUTATION_MISMATCH" not in finding_codes(rep)


def test_tn_e_value_from_rr_at_or_below_1_and_nonfinite_returns_1() -> None:
    assert _e_value_from_rr(1.0) == 1.0
    assert _e_value_from_rr(0.5) == 1.0
    assert _e_value_from_rr(-2.0) == 1.0
    assert _e_value_from_rr(float("nan")) == 1.0
    assert _e_value_from_rr(float("inf")) == 1.0


def test_tn_unit_clustered_fewer_than_15_units_skips_permutation() -> None:
    rows = []
    for arm, val in (("before", 10.0), ("after", 20.0)):
        for u in range(12):
            for _ in range(10):
                rows.append({"uid": f"{arm[0]}_{u}", "period": arm, "revenue": val + (u % 3)})
    rep = check(pd.DataFrame(rows), group="period", metric="revenue", unit="uid", mode="observational", n_permutations=5)
    assert "PLACEBO_PERMUTATION_MISMATCH" not in finding_codes(rep)


def test_tn_auto_mode_variant_control_treatment_inferred_ab_no_unmeasured() -> None:
    df = _make_obs_continuous(2000, 2000, mean_c=100.0, mean_t=101.5, sd=20.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    rep = check(df, group="variant", metric="revenue", mode="auto", n_permutations=0)
    assert rep.mode == "ab"
    assert "UNMEASURED_CONFOUNDING_FRAGILE" not in finding_codes(rep)


# =============================================================================
# Section 3: Mathematical Invariants & Exact Numerical Cross-Checks (22 tests)
# =============================================================================


def test_math_exact_vanderweele_ding_e_value_formula_known_values() -> None:
    assert pytest.approx(_e_value_from_rr(2.0), abs=1e-12) == 2.0 + math.sqrt(2.0)
    assert pytest.approx(_e_value_from_rr(3.0), abs=1e-12) == 3.0 + math.sqrt(6.0)
    assert pytest.approx(_e_value_from_rr(1.5), abs=1e-12) == 1.5 + math.sqrt(0.75)


def test_math_exact_e_value_binary_matches_closed_form() -> None:
    df = _make_obs_binary(400, 400, 80, 160)  # r0=0.20, r1=0.40 -> RR=2.0
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")[0].details
    assert pytest.approx(d["e_value"], abs=1e-12) == 2.0 + math.sqrt(2.0)
    r1_ci = rep.overall.control_value + rep.overall.ci_low
    rr_ci = r1_ci / rep.overall.control_value
    assert pytest.approx(d["e_value_ci"], abs=1e-12) == rr_ci + math.sqrt(rr_ci * (rr_ci - 1.0))


def test_math_exact_e_value_binary_protective_rr_less_than_1() -> None:
    df = _make_obs_binary(400, 400, 160, 80)  # r0=0.40, r1=0.20 -> inverted RR=2.0
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")[0].details
    assert pytest.approx(d["e_value"], abs=1e-12) == 2.0 + math.sqrt(2.0)
    r1_b = rep.overall.control_value + rep.overall.ci_high
    rr_ci = rep.overall.control_value / r1_b
    assert pytest.approx(d["e_value_ci"], abs=1e-12) == _e_value_from_rr(rr_ci)


def test_math_exact_e_value_ratio_matches_closed_form() -> None:
    df = _make_obs_ratio(300, 300, rate_c=0.20, rate_t=0.50)  # RR=2.5
    rep = check(df, group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")[0].details
    rr = rep.overall.treatment_value / rep.overall.control_value
    assert pytest.approx(d["e_value"], abs=1e-12) == _e_value_from_rr(rr)


def test_math_exact_e_value_continuous_chinn_cohen_d_formula() -> None:
    df = _make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")[0].details

    xc = df.loc[df["period"] == "before", "revenue"].to_numpy()
    xt = df.loc[df["period"] == "after", "revenue"].to_numpy()
    sp = math.sqrt(((len(xc) - 1) * np.var(xc, ddof=1) + (len(xt) - 1) * np.var(xt, ddof=1)) / (len(xc) + len(xt) - 2))
    cohen_d = abs(rep.overall.abs_diff) / sp
    rr_approx = math.exp(0.91 * cohen_d)
    assert pytest.approx(d["e_value"], rel=1e-10) == _e_value_from_rr(rr_approx)
    d_ci = rep.overall.ci_low / sp
    assert pytest.approx(d["e_value_ci"], rel=1e-10) == _e_value_from_rr(math.exp(0.91 * d_ci))


def test_math_exact_e_value_continuous_exp20_overflow_cap() -> None:
    # Cohen's d = 100 -> 0.91 * d = 91 > 20 -> capped at exp(20.0), no OverflowError
    df = _make_obs_continuous(100, 100, mean_c=0.0, mean_t=100.0, sd=1.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")[0].details
    expected = _e_value_from_rr(math.exp(20.0))
    assert np.isfinite(d["e_value"])
    assert pytest.approx(d["e_value"], rel=1e-12) == expected


def test_math_exact_cinelli_hazlett_rv_formula_eq12() -> None:
    df = _make_obs_continuous(400, 500, mean_c=100.0, mean_t=106.0, sd=15.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    f_hit = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND") or findings_by_code(rep, "UNMEASURED_CONFOUNDING_FRAGILE")
    rv_obs = f_hit[0].details["robustness_value_rv"]

    df_dof = 400 + 500 - 2
    f_stat = (abs(rep.overall.abs_diff) / rep.overall.se) / math.sqrt(df_dof)
    rv_expected = 0.5 * (math.sqrt(f_stat**4 + 4.0 * f_stat**2) - f_stat**2)
    assert pytest.approx(rv_obs, abs=1e-12) == rv_expected


def test_math_cinelli_hazlett_rv_quadratic_identity() -> None:
    # Cinelli & Hazlett (2020) eq. 12 satisfies RV^2 / (1 - RV) == f^2 identically
    df = _make_obs_continuous(350, 350, mean_c=50.0, mean_t=56.0, sd=12.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    rv = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")[0].details["robustness_value_rv"]
    f_stat = (abs(rep.overall.abs_diff) / rep.overall.se) / math.sqrt(700 - 2)
    assert pytest.approx((rv**2) / (1.0 - rv), rel=1e-10, abs=1e-12) == f_stat**2


def test_math_cinelli_hazlett_rv_dominates_partial_r2_and_in_unit_interval() -> None:
    df = _make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    rv = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")[0].details["robustness_value_rv"]
    t_abs = abs(rep.overall.abs_diff) / rep.overall.se
    partial_r2 = (t_abs**2) / (t_abs**2 + (600 - 2))
    assert 0.0 < partial_r2 < rv < 1.0


def test_math_e_value_ci_ordering_1_le_ci_le_point_all_metric_kinds() -> None:
    for rep in (
        check(_make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0), group="period", metric="revenue", mode="observational", n_permutations=0),
        check(_make_obs_continuous(300, 300, mean_c=58.0, mean_t=50.0, sd=10.0), group="period", metric="revenue", mode="observational", n_permutations=0),
        check(_make_obs_binary(300, 300, 60, 140), group="period", metric="converted", mode="observational", n_permutations=0),
        check(_make_obs_ratio(300, 300, rate_c=0.20, rate_t=0.45), group="period", num="orders", den="visits", mode="observational", n_permutations=0),
    ):
        d = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")[0].details
        assert 1.0 <= d["e_value_ci"] <= d["e_value"]


def test_math_e_value_ci_equals_1_when_ci_crosses_zero() -> None:
    df_c = pd.DataFrame({"y": [10.0, 12.0, 14.0, 16.0]})
    df_t = pd.DataFrame({"y": [11.0, 13.0, 15.0, 17.0]})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")
    ov = OverallEffect(
        control_label="c",
        treatment_label="t",
        n_control=4,
        n_treatment=4,
        control_value=13.0,
        treatment_value=14.0,
        abs_diff=1.0,
        rel_diff=1.0 / 13.0,
        se=2.0,
        p_value=0.60,
        ci_low=-3.0,
        ci_high=5.0,
        test_name="welch_t",
    )
    b = _compute_unmeasured_bounds(df_c, df_t, spec, ov)
    assert b["e_value"] > 1.0
    assert b["e_value_ci"] == 1.0


def test_math_e_value_strictly_monotone_in_effect_size() -> None:
    evals = []
    for delta in (2.0, 6.0, 15.0):
        df = _make_obs_continuous(300, 300, mean_c=50.0, mean_t=50.0 + delta, sd=10.0, seed=961)
        rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
        f = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND") or findings_by_code(rep, "UNMEASURED_CONFOUNDING_FRAGILE")
        evals.append(f[0].details["e_value"])
    assert evals[0] < evals[1] < evals[2]


def test_math_rv_strictly_monotone_in_t_statistic_fixed_df() -> None:
    rvs = []
    for delta in (3.0, 6.0, 12.0):
        df = _make_obs_continuous(300, 300, mean_c=50.0, mean_t=50.0 + delta, sd=10.0, seed=962)
        rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
        f = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND") or findings_by_code(rep, "UNMEASURED_CONFOUNDING_FRAGILE")
        rvs.append(f[0].details["robustness_value_rv"])
    assert rvs[0] < rvs[1] < rvs[2]


def test_math_rv_strictly_decreases_as_df_grows_at_fixed_t_statistic() -> None:
    spec = MetricSpec(kind=MetricKind.BINARY, metric="y")
    rvs = []
    for n_arm in (100, 1000, 10000):
        ov = OverallEffect(
            control_label="c",
            treatment_label="t",
            n_control=n_arm,
            n_treatment=n_arm,
            control_value=0.20,
            treatment_value=0.25,
            abs_diff=0.05,
            rel_diff=0.25,
            se=0.02,  # fixed t = 2.5
            p_value=0.012,
            ci_low=0.01,
            ci_high=0.09,
            test_name="two_proportion_z",
        )
        b = _compute_unmeasured_bounds(pd.DataFrame(), pd.DataFrame(), spec, ov)
        rvs.append(b["robustness_value_rv"])
    assert rvs[0] > rvs[1] > rvs[2]


def test_math_continuous_scale_invariance_e_value_and_rv() -> None:
    df = _make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0)
    df_s = df.copy()
    df_s["revenue"] = df_s["revenue"] * 42.0
    d1 = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_BOUND")[0].details
    d2 = findings_by_code(check(df_s, group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_BOUND")[0].details
    for k in ("e_value", "e_value_ci", "robustness_value_rv"):
        assert pytest.approx(d1[k], rel=1e-10) == d2[k]


def test_math_continuous_shift_invariance_e_value_and_rv() -> None:
    df = _make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0)
    df_sh = df.copy()
    df_sh["revenue"] = df_sh["revenue"] + 1000.0
    d1 = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_BOUND")[0].details
    d2 = findings_by_code(check(df_sh, group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_BOUND")[0].details
    for k in ("e_value", "e_value_ci", "robustness_value_rv"):
        assert pytest.approx(d1[k], rel=1e-10) == d2[k]


def test_math_continuous_sign_negation_invariance() -> None:
    df = _make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0)
    df_n = df.copy()
    df_n["revenue"] = -df_n["revenue"]
    d1 = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_BOUND")[0].details
    d2 = findings_by_code(check(df_n, group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_BOUND")[0].details
    for k in ("e_value", "e_value_ci", "robustness_value_rv"):
        assert pytest.approx(d1[k], rel=1e-10) == d2[k]


def test_math_arm_swap_invariance_e_value_and_rv() -> None:
    df_b = _make_obs_binary(300, 300, 60, 150)
    d1 = findings_by_code(
        check(df_b, group="period", metric="converted", control="before", treatment="after", mode="observational", n_permutations=0),
        "UNMEASURED_CONFOUNDING_BOUND",
    )[0].details
    d2 = findings_by_code(
        check(df_b, group="period", metric="converted", control="after", treatment="before", mode="observational", n_permutations=0),
        "UNMEASURED_CONFOUNDING_BOUND",
    )[0].details
    assert pytest.approx(d1["e_value"], abs=1e-12) == d2["e_value"]
    assert pytest.approx(d1["robustness_value_rv"], abs=1e-12) == d2["robustness_value_rv"]


def test_math_row_shuffle_invariance_bounds() -> None:
    df = _make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0)
    df_shuf = df.sample(frac=1.0, random_state=77).reset_index(drop=True)
    d1 = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_BOUND")[0].details
    d2 = findings_by_code(check(df_shuf, group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_BOUND")[0].details
    for k in ("e_value", "e_value_ci", "robustness_value_rv"):
        assert pytest.approx(d1[k], rel=1e-12) == d2[k]


def test_math_permutation_phipson_smyth_bounds_and_granularity() -> None:
    df = _make_heteroskedastic_perm_mismatch_df()
    b = 59
    rep = check(df, group="period", metric="revenue", mode="observational", seed=42, n_permutations=b)
    d = findings_by_code(rep, "PLACEBO_PERMUTATION_MISMATCH")[0].details
    perm_p = d["permutation_p"]
    assert 1.0 / (b + 1) <= perm_p <= 1.0
    assert d["n_permutations"] == b
    assert pytest.approx(perm_p * (b + 1), abs=1e-12) == round(perm_p * (b + 1))


def test_math_seed_determinism_permutation_and_subset() -> None:
    df_p = _make_heteroskedastic_perm_mismatch_df()
    j1 = check(df_p, group="period", metric="revenue", mode="observational", seed=123, n_permutations=40).to_json()
    j2 = check(df_p, group="period", metric="revenue", mode="observational", seed=123, n_permutations=40).to_json()
    assert j1 == j2

    df_s = _make_ratio_subset_instability_df()
    s1 = check(df_s, group="variant", num="orders", den="visits", mode="ab", seed=123, n_permutations=40).to_json()
    s2 = check(df_s, group="variant", num="orders", den="visits", mode="ab", seed=123, n_permutations=40).to_json()
    assert s1 == s2


def test_math_subset_flip_rate_equals_flips_over_25() -> None:
    df = _make_ratio_subset_instability_df()
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", seed=42, n_permutations=40)
    d = findings_by_code(rep, "SUBSET_INSTABILITY")[0].details
    assert d["n_subsamples"] == 25
    assert pytest.approx(d["flip_rate"], abs=1e-12) == d["sign_flips"] / 25


# =============================================================================
# Section 4: Dirty / Hostile Data Resilience (19 tests)
# =============================================================================


def test_dirty_nans_in_metric_bounds_and_permutation_clean() -> None:
    df = _make_obs_continuous(350, 350, mean_c=50.0, mean_t=58.0, sd=10.0)
    df.loc[df.index[:15], "revenue"] = np.nan
    df.loc[df.index[350:365], "revenue"] = np.nan
    rep = check(df, group="period", metric="revenue", mode="observational", seed=42, n_permutations=40)
    assert_strict_report_invariants(rep)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_dirty_inf_cleaned_before_sensitivity_no_warning() -> None:
    df = _make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0)
    df.loc[df.index[0], "revenue"] = np.inf
    df.loc[df.index[300], "revenue"] = -np.inf
    rep = check(df, group="period", metric="revenue", mode="observational", seed=42, n_permutations=40)
    assert_strict_report_invariants(rep)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_dirty_currency_strings_observational_fragile() -> None:
    df = _make_obs_continuous(2500, 2500, mean_c=100.0, mean_t=101.3, sd=20.0)
    df["revenue"] = df["revenue"].map(lambda v: f"${v:,.2f}")
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" in finding_codes(rep)


def test_dirty_percentage_strings_observational_bound() -> None:
    df = _make_obs_continuous(300, 300, mean_c=20.0, mean_t=30.0, sd=5.0)
    df["revenue"] = df["revenue"].map(lambda v: f"{v:.2f}%")
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_dirty_utf8_bom_csv_observational_sensitivity(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0), tmp_path, name="bom_s.csv", bom=True)
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_dirty_gbk_csv_observational_sensitivity(tmp_path: Path) -> None:
    df = _make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0, group_col="阶段", c_lbl="前期", t_lbl="后期")
    df = df.rename(columns={"revenue": "收益"})
    p = write_csv_tmp(df, tmp_path, name="gbk_s.csv", encoding="gbk")
    rep = check(p, group="阶段", metric="收益", mode="observational", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_dirty_semicolon_sep_observational_sensitivity(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0), tmp_path, name="semi_s.csv", sep=";")
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_dirty_tab_sep_observational_sensitivity(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0), tmp_path, name="tab_s.tsv", sep="\t")
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_dirty_pipe_sep_observational_sensitivity(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0), tmp_path, name="pipe_s.csv", sep="|")
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_dirty_at_sep_observational_sensitivity(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0), tmp_path, name="at_s.csv", sep="@")
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_dirty_whitespace_headers_and_group_labels(tmp_path: Path) -> None:
    df = _make_obs_continuous(200, 200, mean_c=50.0, mean_t=58.0, sd=10.0)
    lines = [" period , revenue "] + [f" {g} , {v:.4f} " for g, v in zip(df["period"], df["revenue"], strict=True)]
    p = tmp_path / "ws_s.csv"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_dirty_boolean_and_float_group_columns_sensitivity() -> None:
    df_b = _make_obs_continuous(200, 200, mean_c=50.0, mean_t=58.0, sd=10.0)
    df_b["period"] = df_b["period"] == "after"
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(check(df_b, group="period", metric="revenue", mode="observational", n_permutations=0))

    df_f = _make_obs_continuous(200, 200, mean_c=50.0, mean_t=58.0, sd=10.0)
    df_f["period"] = np.where(df_f["period"] == "after", 1.0, 0.0)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(check(df_f, group="period", metric="revenue", mode="observational", n_permutations=0))


def test_dirty_multi_arm_selected_pair_observational() -> None:
    df = _make_obs_continuous(250, 250, mean_c=50.0, mean_t=58.0, sd=10.0)
    extra = pd.DataFrame({"period": ["mid"] * 100, "revenue": np.full(100, 999.0)})
    df3 = pd.concat([df, extra], ignore_index=True)
    rep = check(df3, group="period", metric="revenue", control="before", treatment="after", mode="observational", n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)


def test_dirty_negative_continuous_metric_e_value_valid() -> None:
    df = _make_obs_continuous(300, 300, mean_c=-100.0, mean_t=-92.0, sd=10.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert_strict_report_invariants(rep)
    d = findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")[0].details
    assert d["e_value"] > 2.0 and d["robustness_value_rv"] > 0.1


def test_dirty_exact_zero_control_mean_continuous_e_value_valid() -> None:
    df = _make_obs_continuous(300, 300, mean_c=0.0, mean_t=8.0, sd=10.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    assert parsed["overall"]["rel_diff"] is None
    assert findings_by_code(rep, "UNMEASURED_CONFOUNDING_BOUND")[0].details["e_value"] > 2.0


def test_dirty_binary_zero_control_rate_e_value_none_strict_json() -> None:
    df = _make_obs_binary(100, 100, 0, 20)
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    hit = next(f for f in parsed["findings"] if f["code"] == "UNMEASURED_CONFOUNDING_BOUND")
    assert hit["details"]["e_value"] is None
    assert hit["details"]["e_value_ci"] is None


def test_dirty_negative_ratio_e_value_none_strict_json() -> None:
    df = _make_obs_ratio(200, 200, rate_c=0.20, rate_t=0.45)
    df["orders"] = -df["orders"]
    rep = check(df, group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    hit = next(f for f in parsed["findings"] if f["code"] == "UNMEASURED_CONFOUNDING_BOUND")
    assert hit["details"]["e_value"] is None
    assert hit["details"]["robustness_value_rv"] is not None


def test_dirty_zero_denominator_rows_in_ratio_permutation_safe() -> None:
    df = _make_obs_ratio(100, 100, rate_c=0.20, rate_t=0.45)
    df.loc[df.index[:5], "visits"] = 0.0
    df.loc[df.index[100:105], "visits"] = 0.0
    rep = check(df, group="period", num="orders", den="visits", mode="observational", seed=42, n_permutations=40)
    assert_strict_report_invariants(rep)


def test_dirty_constant_nonzero_diff_se_zero_bounds_safe() -> None:
    df = pd.DataFrame({"period": ["before"] * 30 + ["after"] * 30, "revenue": [1.0] * 30 + [2.0] * 30})
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    hit = next(f for f in parsed["findings"] if f["code"] == "UNMEASURED_CONFOUNDING_BOUND")
    assert hit["details"]["e_value"] is None
    assert hit["details"]["robustness_value_rv"] is None


# =============================================================================
# Section 5: API / CLI / Formatter / Catalog / Config Contracts (18 tests)
# =============================================================================


def test_contract_fragile_verdict_proceed_with_caution() -> None:
    rep = check(_make_obs_continuous(3500, 3500), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert rep.verdict == "PROCEED_WITH_CAUTION"
    assert rep.has_critical is False
    assert "sensitivity" not in rep.passed_checks


def test_contract_bound_info_verdict_looks_sound() -> None:
    rep = check(_make_obs_continuous(300, 300, mean_c=50.0, mean_t=62.0, sd=10.0), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_BOUND" in finding_codes(rep)
    assert rep.verdict == "LOOKS_SOUND"
    assert "sensitivity" in rep.passed_checks


def test_contract_placebo_mismatch_verdict_proceed_with_caution() -> None:
    rep = check(_make_heteroskedastic_perm_mismatch_df(), group="period", metric="revenue", mode="ab", seed=42, n_permutations=50)
    assert "PLACEBO_PERMUTATION_MISMATCH" in finding_codes(rep)
    assert "sensitivity" not in rep.passed_checks


def test_contract_subset_instability_verdict_proceed_with_caution() -> None:
    rep = check(_make_ratio_subset_instability_df(), group="variant", num="orders", den="visits", mode="ab", seed=42, n_permutations=40)
    assert "SUBSET_INSTABILITY" in finding_codes(rep)
    assert rep.verdict == "PROCEED_WITH_CAUTION"
    assert "sensitivity" not in rep.passed_checks


def test_contract_next_question_and_guardrails_all_four_codes() -> None:
    r_f = check(_make_obs_continuous(3500, 3500), group="period", metric="revenue", mode="observational", n_permutations=0)
    r_b = check(_make_obs_continuous(300, 300, mean_c=50.0, mean_t=62.0, sd=10.0), group="period", metric="revenue", mode="observational", n_permutations=0)
    r_p = check(_make_heteroskedastic_perm_mismatch_df(), group="period", metric="revenue", mode="observational", seed=42, n_permutations=50)
    r_s = check(_make_ratio_subset_instability_df(), group="variant", num="orders", den="visits", mode="ab", seed=42, n_permutations=40)
    assert findings_by_code(r_f, "UNMEASURED_CONFOUNDING_FRAGILE")[0].next_question
    assert findings_by_code(r_b, "UNMEASURED_CONFOUNDING_BOUND")[0].next_question
    assert findings_by_code(r_p, "PLACEBO_PERMUTATION_MISMATCH")[0].next_question
    assert findings_by_code(r_s, "SUBSET_INSTABILITY")[0].next_question
    assert any("E-value" in g for g in r_f.interpretation_guardrails)


def test_contract_to_dict_and_strict_json_all_four_codes() -> None:
    for rep, code in (
        (check(_make_obs_continuous(3500, 3500), group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_FRAGILE"),
        (check(_make_obs_continuous(300, 300, mean_c=50.0, mean_t=62.0, sd=10.0), group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_BOUND"),
        (check(_make_heteroskedastic_perm_mismatch_df(), group="period", metric="revenue", mode="observational", seed=42, n_permutations=50), "PLACEBO_PERMUTATION_MISMATCH"),
        (check(_make_ratio_subset_instability_df(), group="variant", num="orders", den="visits", mode="ab", seed=42, n_permutations=40), "SUBSET_INSTABILITY"),
    ):
        parsed = assert_strict_report_invariants(rep)
        assert any(f["code"] == code for f in parsed["findings"])


def test_contract_to_text_compact_and_verbose_fragile_and_bound() -> None:
    r_f = check(_make_obs_continuous(3500, 3500), group="period", metric="revenue", mode="observational", n_permutations=0)
    txt = r_f.to_text(verbose=False)
    assert "UNMEASURED_CONFOUNDING_FRAGILE" in txt and "E-value=" in txt and "RV=" in txt

    r_b = check(_make_obs_continuous(300, 300, mean_c=50.0, mean_t=62.0, sd=10.0), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "UNMEASURED_CONFOUNDING_BOUND" in r_b.to_text(verbose=True)


def test_contract_to_markdown_sensitivity_findings() -> None:
    r_f = check(_make_obs_continuous(3500, 3500), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "**WARNING `UNMEASURED_CONFOUNDING_FRAGILE`**" in r_f.to_markdown()


def test_contract_cli_mode_observational_vs_ab_flags(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_obs_continuous(3500, 3500), tmp_path, name="mode_s.csv")
    assert main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--format", "json", "--permutations", "0"]) == 0
    j_obs = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "UNMEASURED_CONFOUNDING_FRAGILE" for f in j_obs["findings"])

    assert main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "ab", "--format", "json", "--permutations", "0"]) == 0
    j_ab = json.loads(capsys.readouterr().out)
    assert not any(f["code"] == "UNMEASURED_CONFOUNDING_FRAGILE" for f in j_ab["findings"])


def test_contract_cli_permutations_and_seed_flags(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_heteroskedastic_perm_mismatch_df(), tmp_path, name="perm.csv")
    assert main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0", "--format", "json"]) == 0
    j0 = json.loads(capsys.readouterr().out)
    assert not any(f["code"] == "PLACEBO_PERMUTATION_MISMATCH" for f in j0["findings"])

    assert main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "50", "--seed", "7", "--format", "json"]) == 0
    j50 = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "PLACEBO_PERMUTATION_MISMATCH" for f in j50["findings"])


def test_contract_cli_strict_exit_0_on_sensitivity_warning(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_obs_continuous(3500, 3500), tmp_path, name="strict_s.csv")
    rc = main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0", "--strict"])
    assert rc == 0
    assert "UNMEASURED_CONFOUNDING_FRAGILE" in capsys.readouterr().out


def test_contract_cli_format_json_and_md_fragile(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_obs_continuous(3500, 3500), tmp_path, name="fmt_s.csv")
    assert main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--format", "json", "--permutations", "0"]) == 0
    payload = json.loads(capsys.readouterr().out)
    hit = next(f for f in payload["findings"] if f["code"] == "UNMEASURED_CONFOUNDING_FRAGILE")
    assert {"e_value", "e_value_ci", "robustness_value_rv"} <= set(hit["details"])

    assert main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--format", "md", "--permutations", "0"]) == 0
    assert "UNMEASURED_CONFOUNDING_FRAGILE" in capsys.readouterr().out


def test_contract_cli_explain_unmeasured_fragile_and_bound(capsys) -> None:
    for code in ("UNMEASURED_CONFOUNDING_FRAGILE", "UNMEASURED_CONFOUNDING_BOUND"):
        assert main(["explain", code]) == 0
        assert code in capsys.readouterr().out
        assert main(["explain", code, "--format", "json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["code"] == code and payload["probe"] == "sensitivity"


def test_contract_cli_explain_placebo_and_subset_instability(capsys) -> None:
    for code in ("PLACEBO_PERMUTATION_MISMATCH", "SUBSET_INSTABILITY"):
        assert main(["explain", code]) == 0
        assert code in capsys.readouterr().out
        assert main(["explain", code, "--format", "json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["code"] == code and payload["probe"] == "sensitivity"


def test_contract_cli_list_checks_includes_all_four_p09_codes(capsys) -> None:
    assert main(["list-checks", "--format", "json"]) == 0
    items = {d["code"]: d for d in json.loads(capsys.readouterr().out)}
    for code in (
        "UNMEASURED_CONFOUNDING_FRAGILE",
        "UNMEASURED_CONFOUNDING_BOUND",
        "PLACEBO_PERMUTATION_MISMATCH",
        "SUBSET_INSTABILITY",
    ):
        assert items[code]["probe"] == "sensitivity"


def test_contract_catalog_entries_complete_p09() -> None:
    for code in (
        "UNMEASURED_CONFOUNDING_FRAGILE",
        "UNMEASURED_CONFOUNDING_BOUND",
        "PLACEBO_PERMUTATION_MISMATCH",
        "SUBSET_INSTABILITY",
    ):
        doc = CHECK_CATALOG[code]
        assert doc.code == code and doc.probe == "sensitivity"
        assert doc.what_it_checks and doc.false_positive_boundary and doc.agent_guidance


def test_contract_check_path_equals_check_dataframe_sensitivity(tmp_path: Path) -> None:
    df = _make_obs_continuous(300, 300, mean_c=50.0, mean_t=58.0, sd=10.0)
    p = write_csv_tmp(df, tmp_path, name="parity_s.csv")
    d_df = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_BOUND")[0].details
    d_p = findings_by_code(check(p, group="period", metric="revenue", mode="observational", n_permutations=0), "UNMEASURED_CONFOUNDING_BOUND")[0].details
    for k in ("e_value", "e_value_ci", "robustness_value_rv"):
        assert pytest.approx(d_df[k], rel=1e-9) == d_p[k]


def test_contract_cli_alpha_flag_controls_sensitivity_activation(tmp_path: Path, capsys) -> None:
    df = _make_obs_continuous(500, 500, mean_c=100.0, mean_t=102.8, sd=20.0)
    p = write_csv_tmp(df, tmp_path, name="alpha_s.csv")
    assert main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--alpha", "0.001", "--format", "json", "--permutations", "0"]) == 0
    j001 = json.loads(capsys.readouterr().out)
    assert not any(f["code"].startswith("UNMEASURED_CONFOUNDING_") for f in j001["findings"])
