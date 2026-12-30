"""Dedicated unit test suite for P04: Positivity / Common Support / Propensity Overlap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causallint import Severity, check
from causallint.checks.overlap import _build_design_matrix, _fit_l2_logistic, run_overlap_check
from causallint.cli import main as cli_main
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)

# ---------------------------------------------------------------------------
# Deterministic builders for propensity overlap regimes
# ---------------------------------------------------------------------------


def _exact_std_normal(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=n)
    return (x - np.mean(x)) / np.std(x, ddof=1)


def _make_numeric_overlap_df(
    sep_sd: float = 3.0,
    n_c: int = 200,
    n_t: int = 200,
    group_col: str = "period",
    c_lbl: str = "before",
    t_lbl: str = "after",
    seed: int = 11,
) -> pd.DataFrame:
    """Single numeric covariate with exact Cohen's d separation (r_group < 0.95 when sep_sd <= 4.5)."""
    rng = np.random.default_rng(seed)
    xc = 30.0 + 3.0 * _exact_std_normal(n_c, seed)
    xt = 30.0 + 3.0 * sep_sd + 3.0 * _exact_std_normal(n_t, seed + 1)
    y = rng.normal(50.0, 5.0, size=n_c + n_t)
    return pd.DataFrame(
        {
            group_col: [c_lbl] * n_c + [t_lbl] * n_t,
            "age": np.concatenate([xc, xt]),
            "revenue": y,
        }
    )


def _make_cat_overlap_df(
    p_c_hi: float = 0.10,
    p_t_hi: float = 0.90,
    n_c: int = 200,
    n_t: int = 200,
    seed: int = 21,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    nc_hi = int(round(n_c * p_c_hi))
    nt_hi = int(round(n_t * p_t_hi))
    cat_c = ["high"] * nc_hi + ["low"] * (n_c - nc_hi)
    cat_t = ["high"] * nt_hi + ["low"] * (n_t - nt_hi)
    return pd.DataFrame(
        {
            "period": ["before"] * n_c + ["after"] * n_t,
            "tier": cat_c + cat_t,
            "revenue": rng.normal(40.0, 5.0, size=n_c + n_t),
        }
    )


# ===========================================================================
# GROUP A: True-Positive Detection Regimes (26 tests)
# ===========================================================================


def test_tp_overlap_violation_single_numeric_severe_separation() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "OVERLAP_VIOLATION")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["propensity_auc"] >= 0.85


def test_tp_overlap_violation_multi_numeric_joint_separation() -> None:
    # Each covariate alone has moderate shift (~1.3 sd -> AUC ~ 0.82), together AUC > 0.90 -> OVERLAP_VIOLATION
    n = 200
    rng = np.random.default_rng(14)
    df = pd.DataFrame(
        {
            "period": ["before"] * n + ["after"] * n,
            "x1": np.concatenate([_exact_std_normal(n, 1), 1.3 + _exact_std_normal(n, 2)]),
            "x2": np.concatenate([_exact_std_normal(n, 3), 1.3 + _exact_std_normal(n, 4)]),
            "revenue": rng.normal(30.0, 4.0, size=2 * n),
        }
    )
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "OVERLAP_VIOLATION")
    assert len(hits) == 1
    assert hits[0].details["propensity_auc"] >= 0.85


def test_tp_overlap_violation_reverse_direction_control_higher() -> None:
    df = _make_numeric_overlap_df(sep_sd=-3.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_tp_overlap_violation_categorical_strong_separation() -> None:
    # 10/90 vs 90/10 -> Cramer's V ~ 0.80 (< 0.95 so not leakage!), AUC ~ 0.90 -> OVERLAP_VIOLATION
    df = _make_cat_overlap_df(p_c_hi=0.10, p_t_hi=0.90)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" not in finding_codes(rep)
    hits = findings_by_code(rep, "OVERLAP_VIOLATION")
    assert len(hits) == 1
    assert hits[0].details["propensity_auc"] >= 0.85


def test_tp_overlap_violation_multi_categorical_joint_separation() -> None:
    rng = np.random.default_rng(18)
    n = 250
    c1 = rng.choice(["A", "B"], size=n, p=[0.80, 0.20])
    t1 = rng.choice(["A", "B"], size=n, p=[0.20, 0.80])
    c2 = rng.choice(["X", "Y"], size=n, p=[0.80, 0.20])
    t2 = rng.choice(["X", "Y"], size=n, p=[0.20, 0.80])
    df = pd.DataFrame(
        {
            "period": ["before"] * n + ["after"] * n,
            "dim1": np.concatenate([c1, t1]),
            "dim2": np.concatenate([c2, t2]),
            "revenue": rng.normal(20.0, 4.0, size=2 * n),
        }
    )
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_tp_overlap_violation_mixed_numeric_and_categorical() -> None:
    df = _make_numeric_overlap_df(sep_sd=1.4, n_c=200, n_t=200)
    df["tier"] = ["low"] * 160 + ["high"] * 40 + ["low"] * 40 + ["high"] * 160
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "OVERLAP_VIOLATION")
    assert len(hits) == 1
    assert set(hits[0].details["covariates_used"]) == {"age", "tier"}


def test_tp_overlap_violation_boolean_covariate_strong_skew() -> None:
    df = _make_cat_overlap_df(p_c_hi=0.10, p_t_hi=0.90)
    df["is_high"] = df["tier"] == "high"
    rep = check(df[["period", "is_high", "revenue"]], group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_tp_overlap_violation_missingness_pattern_separation() -> None:
    df = _make_cat_overlap_df(p_c_hi=0.10, p_t_hi=0.90)
    df["tier"] = df["tier"].replace({"high": np.nan})
    rep = check(df, group="period", metric="revenue", dims=["tier"], mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_tp_overlap_violation_disjoint_support_zero_overlap() -> None:
    # Uniform [0, 10] vs [11, 21]: strictly disjoint (AUC == 1.0, outside_support_share == 1.0), r_group ~ 0.885 < 0.95!
    rng = np.random.default_rng(19)
    xc = np.linspace(0.0, 10.0, 150)
    xt = np.linspace(11.0, 21.0, 150)
    df = pd.DataFrame(
        {
            "period": ["before"] * 150 + ["after"] * 150,
            "score_x": np.concatenate([xc, xt]),
            "revenue": rng.normal(20.0, 5.0, size=300),
        }
    )
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "OVERLAP_VIOLATION")
    assert len(hits) == 1
    assert hits[0].details["propensity_auc"] == pytest.approx(1.0, abs=1e-12)
    assert hits[0].details["outside_support_share"] == pytest.approx(1.0, abs=1e-12)


def test_tp_overlap_violation_triggered_by_auc_ge_0_85() -> None:
    # sep_sd = 1.65 -> AUC ~ 0.875 >= 0.85, extreme_propensity_share < 0.20
    df = _make_numeric_overlap_df(sep_sd=1.65, n_c=250, n_t=250, seed=33)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "OVERLAP_VIOLATION")
    assert len(hits) == 1
    assert hits[0].details["propensity_auc"] >= 0.85
    assert hits[0].details["extreme_propensity_share"] < 0.20


def test_tp_overlap_violation_triggered_by_extreme_share_ge_0_20() -> None:
    # Direct mixture: 35% of treatment sits far in right tail, 35% of control far in left tail -> high extreme_share
    rng = np.random.default_rng(34)
    xc = np.concatenate([rng.normal(-6.0, 0.3, 70), rng.normal(0.0, 0.5, 130)])
    xt = np.concatenate([rng.normal(6.0, 0.3, 70), rng.normal(0.0, 0.5, 130)])
    df = pd.DataFrame({"period": ["before"] * 200 + ["after"] * 200, "x": np.concatenate([xc, xt]), "y": rng.normal(0, 1, 400)})
    rep = check(df, group="period", metric="y", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "OVERLAP_VIOLATION")
    assert len(hits) == 1
    assert hits[0].details["extreme_propensity_share"] >= 0.20


def test_tp_overlap_thin_numeric_moderate_separation() -> None:
    # sep_sd = 1.05 -> AUC ~ 0.77 in [0.72, 0.85), extreme_share < 0.20 -> OVERLAP_THIN (WARNING)
    df = _make_numeric_overlap_df(sep_sd=1.05, n_c=250, n_t=250, seed=41)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "OVERLAP_THIN" in codes
    assert "OVERLAP_VIOLATION" not in codes
    hit = findings_by_code(rep, "OVERLAP_THIN")[0]
    assert hit.severity is Severity.WARNING
    assert 0.72 <= hit.details["propensity_auc"] < 0.85


def test_tp_overlap_thin_categorical_moderate_skew() -> None:
    # 22/78 vs 78/22 -> AUC ~ 0.78 -> OVERLAP_THIN
    df = _make_cat_overlap_df(p_c_hi=0.22, p_t_hi=0.78)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_THIN" in finding_codes(rep)
    assert "OVERLAP_VIOLATION" not in finding_codes(rep)


def test_tp_overlap_thin_multi_weak_covariates_combining() -> None:
    # 4 weak covariates (sep=0.52 each -> individual AUC ~ 0.64 < 0.72), joint AUC = Phi(0.52*2/sqrt(2)) ~ 0.77!
    n = 250
    rng = np.random.default_rng(45)
    data: dict[str, object] = {"period": ["before"] * n + ["after"] * n, "y": rng.normal(10.0, 2.0, size=2 * n)}
    for i in range(4):
        data[f"w{i}"] = np.concatenate([_exact_std_normal(n, 50 + 2 * i), 0.52 + _exact_std_normal(n, 51 + 2 * i)])
    rep = check(pd.DataFrame(data), group="period", metric="y", mode="observational", n_permutations=0)
    assert "OVERLAP_THIN" in finding_codes(rep)
    assert "OVERLAP_VIOLATION" not in finding_codes(rep)


def test_tp_overlap_thin_triggered_by_extreme_share_5_to_20pct() -> None:
    # 12% of treatment in far tail, 12% of control in far tail -> extreme_share in [0.05, 0.20) while AUC ~ 0.61!
    rng = np.random.default_rng(48)
    xc = np.concatenate([rng.normal(-12.0, 0.2, 24), rng.normal(0.0, 0.5, 176)])
    xt = np.concatenate([rng.normal(12.0, 0.2, 24), rng.normal(0.0, 0.5, 176)])
    df_c = pd.DataFrame({"x": xc})
    df_t = pd.DataFrame({"x": xt})
    findings = run_overlap_check(df_c, df_t, ["x"])
    assert len(findings) == 1
    assert findings[0].code == "OVERLAP_THIN"
    assert findings[0].details["propensity_auc"] < 0.72
    assert 0.05 <= findings[0].details["extreme_propensity_share"] < 0.20


def test_tp_overlap_binary_outcome_metric() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df["converted"] = np.tile([0, 1], len(df) // 2)
    rep = check(df[["period", "age", "converted"]], group="period", metric="converted", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_tp_overlap_ratio_outcome_metric() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df["orders"] = 2.0
    df["visits"] = 10.0
    rep = check(df[["period", "age", "orders", "visits"]], group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_tp_overlap_unit_clustered_dataset() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0, n_c=100, n_t=100)
    df["user_id"] = [f"u_{i}" for i in range(len(df))]
    df_rep = pd.concat([df, df], ignore_index=True)
    rep = check(df_rep, group="period", metric="revenue", unit="user_id", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_tp_overlap_asymmetric_20_80_base_share_true_violation() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0, n_c=400, n_t=100)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "OVERLAP_VIOLATION")
    assert len(hits) == 1
    assert hits[0].details["low_threshold"] == pytest.approx(0.05, abs=1e-12)
    assert hits[0].details["high_threshold"] == pytest.approx(0.95, abs=1e-12)


def test_tp_overlap_asymmetric_10_90_scaled_low_threshold() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0, n_c=450, n_t=50)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "OVERLAP_VIOLATION")
    assert len(hits) == 1
    assert hits[0].details["low_threshold"] == pytest.approx(0.025, abs=1e-12)
    assert hits[0].details["high_threshold"] == pytest.approx(0.95, abs=1e-12)


def test_tp_overlap_asymmetric_90_10_scaled_high_threshold() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0, n_c=50, n_t=450)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "OVERLAP_VIOLATION")
    assert len(hits) == 1
    assert hits[0].details["low_threshold"] == pytest.approx(0.05, abs=1e-12)
    assert hits[0].details["high_threshold"] == pytest.approx(0.975, abs=1e-12)


def test_tp_overlap_many_covariates_over_25_feature_cap() -> None:
    n = 150
    rng = np.random.default_rng(52)
    data: dict[str, object] = {
        "period": ["before"] * n + ["after"] * n,
        "sep_col": np.concatenate([_exact_std_normal(n, 1), 3.0 + _exact_std_normal(n, 2)]),
        "revenue": rng.normal(20.0, 2.0, size=2 * n),
    }
    for i in range(30):
        data[f"noise_{i:02d}"] = rng.normal(0.0, 1.0, size=2 * n)
    rep = check(pd.DataFrame(data), group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "OVERLAP_VIOLATION")
    assert len(hits) == 1
    assert len(hits[0].details["covariates_used"]) == 25


def test_tp_overlap_high_cardinality_categorical_top6_encoded() -> None:
    # 12 categories: top 6 strongly skewed between control and treatment
    cats_c = ["c0"] * 60 + ["c1"] * 60 + ["c2"] * 40 + ["c3"] * 10 + ["c4"] * 10 + ["c5"] * 5 + [f"r{i}" for i in range(6)] + ["r0"] * 9
    cats_t = ["c0"] * 5 + ["c1"] * 10 + ["c2"] * 10 + ["c3"] * 60 + ["c4"] * 60 + ["c5"] * 40 + [f"r{i}" for i in range(6)] + ["r1"] * 9
    df = pd.DataFrame({"period": ["before"] * len(cats_c) + ["after"] * len(cats_t), "cat12": cats_c + cats_t, "y": np.linspace(1, 10, len(cats_c) + len(cats_t))})
    rep = check(df, group="period", metric="y", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_tp_overlap_observational_and_ab_modes_both_detect() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    for m in ("observational", "ab"):
        rep = check(df, group="period", metric="revenue", mode=m, n_permutations=0)
        hits = findings_by_code(rep, "OVERLAP_VIOLATION")
        assert len(hits) == 1 and hits[0].severity is Severity.CRITICAL


def test_tp_overlap_outside_support_share_large_on_extrapolation() -> None:
    df = _make_numeric_overlap_df(sep_sd=4.0, n_c=200, n_t=200)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "OVERLAP_VIOLATION")[0].details
    assert d["outside_support_share"] > 0.50


def test_tp_overlap_combined_with_simpson_and_mixshift() -> None:
    rng = np.random.default_rng(60)
    xc = rng.normal(10.0, 2.5, 250)
    xt = rng.normal(14.5, 2.5, 250)
    yc = 6.0 * xc + rng.normal(0.0, 8.0, 250)
    yt = 6.0 * xt - 12.0 + rng.normal(0.0, 8.0, 250)
    df = pd.DataFrame({"period": ["before"] * 250 + ["after"] * 250, "x": np.concatenate([xc, xt]), "y": np.concatenate([yc, yt])})
    rep = check(df, group="period", metric="y", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "OVERLAP_VIOLATION" in codes
    assert "MIX_SHIFT_DOMINANT" in codes
    assert "SIMPSON_REVERSAL" in codes


# ===========================================================================
# GROUP B: True-Negative & Boundary Anti-False-Positive Regimes (22 tests)
# ===========================================================================


def test_tn_clean_randomized_ab_no_overlap_finding() -> None:
    df = _make_numeric_overlap_df(sep_sd=0.0, group_col="variant", c_lbl="control", t_lbl="treatment")
    df["region"] = np.tile(["north", "south"], len(df) // 2)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_clean_observational_balanced_covariates() -> None:
    df = _make_numeric_overlap_df(sep_sd=0.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_legitimate_20_80_split_balanced_covariates_no_false_alarm() -> None:
    df = _make_numeric_overlap_df(sep_sd=0.0, n_c=400, n_t=100)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_legitimate_05_95_extreme_base_split_no_false_alarm() -> None:
    df = _make_numeric_overlap_df(sep_sd=0.0, n_c=570, n_t=30)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_legitimate_95_05_extreme_base_split_no_false_alarm() -> None:
    df = _make_numeric_overlap_df(sep_sd=0.0, n_c=30, n_t=570)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_mild_imbalance_below_auc_0_72_no_finding() -> None:
    # sep_sd = 0.50 -> AUC ~ 0.64 < 0.72, extreme_share == 0
    df = _make_numeric_overlap_df(sep_sd=0.50, n_c=250, n_t=250)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_post_treatment_col_excluded_eliminates_overlap_violation() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df["clean_x"] = np.concatenate([_exact_std_normal(200, 7), _exact_std_normal(200, 8)])
    r1 = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(r1)

    r2 = check(df, group="period", metric="revenue", post_treatment=["age"], mode="observational", n_permutations=0)
    assert not (finding_codes(r2) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_all_dims_post_treatment_returns_empty() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    assert run_overlap_check(df[df["period"] == "before"], df[df["period"] == "after"], ["age"], post_treatment=["age"]) == []


def test_tn_empty_dims_returns_empty() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    assert run_overlap_check(df[df["period"] == "before"], df[df["period"] == "after"], []) == []


def test_tn_small_control_below_20_returns_empty() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0, n_c=19, n_t=100)
    assert run_overlap_check(df[df["period"] == "before"], df[df["period"] == "after"], ["age"]) == []


def test_tn_small_treatment_below_20_returns_empty() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0, n_c=100, n_t=19)
    assert run_overlap_check(df[df["period"] == "before"], df[df["period"] == "after"], ["age"]) == []


def test_tn_design_matrix_returns_none_when_n_below_30() -> None:
    df = pd.DataFrame({"x": np.arange(29, dtype=float)})
    assert _build_design_matrix(df, ["x"]) is None


def test_tn_constant_numeric_covariates_only_returns_empty() -> None:
    df_c = pd.DataFrame({"x": np.full(50, 7.0)})
    df_t = pd.DataFrame({"x": np.full(50, 7.0)})
    assert run_overlap_check(df_c, df_t, ["x"]) == []


def test_tn_constant_categorical_covariates_only_returns_empty() -> None:
    df_c = pd.DataFrame({"c": ["only"] * 50})
    df_t = pd.DataFrame({"c": ["only"] * 50})
    assert run_overlap_check(df_c, df_t, ["c"]) == []


def test_tn_sparse_numeric_fewer_than_10_finite_skipped() -> None:
    x = np.full(100, np.nan)
    x[:9] = np.arange(9, dtype=float)
    df = pd.DataFrame({"sparse_x": x})
    assert _build_design_matrix(df, ["sparse_x"]) is None


def test_tn_leakage_column_stripped_before_overlap_in_engine() -> None:
    df = _make_numeric_overlap_df(sep_sd=0.0)
    df["group_alias"] = np.where(df["period"] == "after", 1.0, 0.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" in finding_codes(rep)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_explicit_dims_omitting_separated_col_no_overlap() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df["clean_x"] = np.concatenate([_exact_std_normal(200, 9), _exact_std_normal(200, 10)])
    rep = check(df, group="period", metric="revenue", dims=["clean_x"], mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_high_cardinality_id_column_excluded() -> None:
    df = _make_numeric_overlap_df(sep_sd=0.0)
    # ID encodes arm prefix (would separate 100% if included!) -> auto-skipped by loader
    df["customer_id"] = [f"c_{i}" for i in range(200)] + [f"t_{i}" for i in range(200)]
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_monotonic_row_index_excluded() -> None:
    df = _make_numeric_overlap_df(sep_sd=0.0)
    # Sequential 0..399 perfectly separates stacked control(0..199) and treatment(200..399)!
    df["row_idx"] = np.arange(len(df))
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_collinear_duplicate_covariates_l2_regularized_stable() -> None:
    df = _make_numeric_overlap_df(sep_sd=0.0)
    df["age_dup1"] = df["age"]
    df["age_dup2"] = 2.0 * df["age"] + 5.0
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_tn_pure_quadratic_symmetric_difference_linear_logistic_bounds() -> None:
    # Mean-identical N(0,1) vs N(0,4): linear logistic model cannot separate symmetric variances
    df_c = pd.DataFrame({"x": _exact_std_normal(200, 1)})
    df_t = pd.DataFrame({"x": 4.0 * _exact_std_normal(200, 2)})
    findings = run_overlap_check(df_c, df_t, ["x"])
    assert findings == []


def test_tn_unit_clustered_clean_no_overlap() -> None:
    df = _make_numeric_overlap_df(sep_sd=0.0, n_c=100, n_t=100, group_col="variant", c_lbl="control", t_lbl="treatment")
    df["user_id"] = [f"u_{i}" for i in range(len(df))]
    df_rep = pd.concat([df, df], ignore_index=True)
    rep = check(df_rep, group="variant", metric="revenue", unit="user_id", mode="ab", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


# ===========================================================================
# GROUP C: Mathematical Invariants & Exact Numerical Checks (21 tests)
# ===========================================================================


def test_inv_propensity_scores_strictly_in_0_1() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.5)
    X = _build_design_matrix(df, ["age"])
    assert X is not None
    y = (df["period"] == "after").to_numpy(dtype=float)
    ps = _fit_l2_logistic(X, y, reg=2.0)
    assert np.all(np.isfinite(ps))
    assert np.all((ps > 0.0) & (ps < 1.0))


def test_inv_propensity_mean_matches_base_rate() -> None:
    # Unpenalized intercept optimality condition: mean(ps) == mean(y)
    df = _make_numeric_overlap_df(sep_sd=2.0, n_c=300, n_t=100)
    X = _build_design_matrix(df, ["age"])
    assert X is not None
    y = (df["period"] == "after").to_numpy(dtype=float)
    ps = _fit_l2_logistic(X, y, reg=2.0)
    assert float(np.mean(ps)) == pytest.approx(float(np.mean(y)), abs=1e-4)


def test_inv_swap_control_treatment_preserves_auc_and_extreme_share() -> None:
    df = _make_numeric_overlap_df(sep_sd=2.5, n_c=300, n_t=100)
    r1 = check(df, group="period", metric="revenue", control="before", treatment="after", mode="observational", n_permutations=0)
    r2 = check(df, group="period", metric="revenue", control="after", treatment="before", mode="observational", n_permutations=0)
    d1 = findings_by_code(r1, "OVERLAP_VIOLATION")[0].details
    d2 = findings_by_code(r2, "OVERLAP_VIOLATION")[0].details
    assert d2["propensity_auc"] == pytest.approx(d1["propensity_auc"], abs=1e-4)
    assert d2["extreme_propensity_share"] == pytest.approx(d1["extreme_propensity_share"], abs=1e-4)
    assert d2["outside_support_share"] == pytest.approx(d1["outside_support_share"], abs=1e-4)
    assert d2["low_threshold"] == pytest.approx(1.0 - d1["high_threshold"], abs=1e-12)


def test_inv_affine_scale_invariance_numeric_covariate() -> None:
    df = _make_numeric_overlap_df(sep_sd=2.5)
    df2 = df.copy()
    df2["age"] = df2["age"] * 1000.0
    d1 = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    d2 = findings_by_code(check(df2, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    assert d2["propensity_auc"] == pytest.approx(d1["propensity_auc"], abs=1e-6)
    assert d2["extreme_propensity_share"] == pytest.approx(d1["extreme_propensity_share"], abs=1e-6)


def test_inv_affine_shift_invariance_numeric_covariate() -> None:
    df = _make_numeric_overlap_df(sep_sd=2.5)
    df2 = df.copy()
    df2["age"] = df2["age"] + 50000.0
    d1 = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    d2 = findings_by_code(check(df2, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    assert d2["propensity_auc"] == pytest.approx(d1["propensity_auc"], abs=1e-6)
    assert d2["extreme_propensity_share"] == pytest.approx(d1["extreme_propensity_share"], abs=1e-6)


def test_inv_negative_scale_invariance_numeric_covariate() -> None:
    df = _make_numeric_overlap_df(sep_sd=2.5)
    df2 = df.copy()
    df2["age"] = -7.0 * df2["age"]
    d1 = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    d2 = findings_by_code(check(df2, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    assert d2["propensity_auc"] == pytest.approx(d1["propensity_auc"], abs=1e-6)
    assert d2["extreme_propensity_share"] == pytest.approx(d1["extreme_propensity_share"], abs=1e-6)


def test_inv_auc_exact_bounds_0_to_1() -> None:
    for sep in (1.05, 2.5):
        rep = check(_make_numeric_overlap_df(sep_sd=sep), group="period", metric="revenue", mode="observational", n_permutations=0)
        f = next(x for x in rep.findings if x.check == "overlap")
        assert 0.0 <= f.details["propensity_auc"] <= 1.0
        assert 0.0 <= f.details["extreme_propensity_share"] <= 1.0
        assert 0.0 <= f.details["outside_support_share"] <= 1.0


def test_inv_auc_strictly_monotonic_in_mean_separation() -> None:
    codes_seq = []
    aucs = []
    for sep in (0.0, 1.05, 2.0, 3.5):
        df = _make_numeric_overlap_df(sep_sd=sep, n_c=200, n_t=200, seed=19)
        X = _build_design_matrix(df, ["age"])
        assert X is not None
        y = (df["period"] == "after").to_numpy(dtype=float)
        ps = _fit_l2_logistic(X, y, reg=2.0)
        from scipy import stats

        u, _ = stats.mannwhitneyu(ps[200:], ps[:200], alternative="two-sided")
        aucs.append(float(u / (200 * 200)))
        rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
        hit = next((f.code for f in rep.findings if f.check == "overlap"), None)
        codes_seq.append(hit)
    assert all(b > a for a, b in zip(aucs[:-1], aucs[1:], strict=True))
    assert codes_seq == [None, "OVERLAP_THIN", "OVERLAP_VIOLATION", "OVERLAP_VIOLATION"]


def test_inv_auc_equals_1_on_strictly_separable_data() -> None:
    df_c = pd.DataFrame({"x": np.linspace(-10.0, -1.0, 60)})
    df_t = pd.DataFrame({"x": np.linspace(1.0, 10.0, 60)})
    f = run_overlap_check(df_c, df_t, ["x"])[0]
    assert f.code == "OVERLAP_VIOLATION"
    assert f.details["propensity_auc"] == pytest.approx(1.0, abs=1e-12)


def test_inv_l2_reg_shrinks_extreme_probabilities() -> None:
    df = _make_numeric_overlap_df(sep_sd=2.5)
    X = _build_design_matrix(df, ["age"])
    assert X is not None
    y = (df["period"] == "after").to_numpy(dtype=float)
    ps_weak = _fit_l2_logistic(X, y, reg=0.1)
    ps_strong = _fit_l2_logistic(X, y, reg=50.0)
    assert float(np.std(ps_strong)) < float(np.std(ps_weak))


def test_inv_row_order_permutation_invariance() -> None:
    df = _make_numeric_overlap_df(sep_sd=2.5)
    df_p = df.sample(frac=1.0, random_state=88).reset_index(drop=True)
    d1 = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    d2 = findings_by_code(check(df_p, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    assert d1["propensity_auc"] == pytest.approx(d2["propensity_auc"], abs=1e-5)
    assert d1["extreme_propensity_share"] == pytest.approx(d2["extreme_propensity_share"], abs=1e-5)


def test_inv_determinism_repeated_runs() -> None:
    df = _make_numeric_overlap_df(sep_sd=2.5)
    j1 = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).to_json()
    j2 = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).to_json()
    assert j1 == j2


def test_inv_threshold_formula_exact_base_share() -> None:
    for n_c, n_t in ((450, 50), (200, 200), (50, 450)):
        df = _make_numeric_overlap_df(sep_sd=3.0, n_c=n_c, n_t=n_t)
        d = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
        base = n_t / (n_c + n_t)
        assert d["low_threshold"] == pytest.approx(min(0.05, 0.25 * base), abs=1e-12)
        assert d["high_threshold"] == pytest.approx(max(0.95, 1.0 - 0.25 * (1.0 - base)), abs=1e-12)


def test_inv_design_matrix_columns_standardized_mean_0_std_1() -> None:
    df = _make_numeric_overlap_df(sep_sd=1.5)
    df["tier"] = np.tile(["a", "b", "c"], len(df) // 3 + 1)[: len(df)]
    X = _build_design_matrix(df, ["age", "tier"])
    assert X is not None
    assert np.allclose(X[:, 0], 1.0, atol=1e-12)
    for j in range(1, X.shape[1]):
        assert abs(float(np.mean(X[:, j]))) < 1e-10
        assert abs(float(np.std(X[:, j])) - 1.0) < 1e-10


def test_inv_design_matrix_max_features_cap_respected() -> None:
    rng = np.random.default_rng(77)
    data = {f"f{i}": rng.normal(0.0, 1.0, size=60) for i in range(40)}
    X = _build_design_matrix(pd.DataFrame(data), list(data.keys()), max_features=25)
    assert X is not None
    assert X.shape == (60, 26)


def test_inv_design_matrix_categorical_top6_drops_first_max_5_dummies() -> None:
    df = pd.DataFrame({"c10": [f"cat_{i % 10}" for i in range(100)]})
    X = _build_design_matrix(df, ["c10"])
    assert X is not None
    # 1 intercept + 5 dummies (top 6 categories, drop first)
    assert X.shape == (100, 6)


def test_inv_adding_pure_noise_covariate_does_not_create_violation() -> None:
    rng = np.random.default_rng(81)
    df = _make_numeric_overlap_df(sep_sd=0.0, n_c=250, n_t=250)
    df["noise_1"] = rng.normal(0.0, 1.0, size=500)
    df["noise_2"] = rng.choice(["p", "q", "r"], size=500)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"OVERLAP_VIOLATION", "OVERLAP_THIN"})


def test_inv_metric_scale_and_shift_do_not_affect_overlap() -> None:
    df = _make_numeric_overlap_df(sep_sd=2.5)
    df2 = df.copy()
    df2["revenue"] = df2["revenue"] * 99.0 - 1234.0
    d1 = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    d2 = findings_by_code(check(df2, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    assert d1["propensity_auc"] == pytest.approx(d2["propensity_auc"], abs=1e-12)


def test_inv_overlap_violation_details_schema_and_types() -> None:
    d = findings_by_code(
        check(_make_numeric_overlap_df(sep_sd=3.0), group="period", metric="revenue", mode="observational", n_permutations=0),
        "OVERLAP_VIOLATION",
    )[0].details
    assert set(d.keys()) == {
        "propensity_auc",
        "extreme_propensity_share",
        "outside_support_share",
        "low_threshold",
        "high_threshold",
        "covariates_used",
    }
    assert isinstance(d["covariates_used"], list)


def test_inv_overlap_thin_details_schema_and_types() -> None:
    d = findings_by_code(
        check(_make_numeric_overlap_df(sep_sd=1.05, n_c=250, n_t=250, seed=41), group="period", metric="revenue", mode="observational", n_permutations=0),
        "OVERLAP_THIN",
    )[0].details
    assert set(d.keys()) == {
        "propensity_auc",
        "extreme_propensity_share",
        "outside_support_share",
        "covariates_used",
    }


def test_inv_covariates_used_capped_at_25_and_excludes_post_treatment() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df["post_col"] = np.linspace(0, 1, len(df))
    d = findings_by_code(
        check(df, group="period", metric="revenue", post_treatment=["post_col"], mode="observational", n_permutations=0),
        "OVERLAP_VIOLATION",
    )[0].details
    assert "post_col" not in d["covariates_used"]
    assert len(d["covariates_used"]) <= 25


# ===========================================================================
# GROUP D: Dirty / Hostile Data Resilience (19 tests)
# ===========================================================================


def test_dirty_nan_in_numeric_covariate_median_imputed() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.5, n_c=200, n_t=200)
    # Set 25% of age values to NaN (balanced across arms) -> remaining 75% still drive OVERLAP_VIOLATION
    df.loc[df.index % 4 == 0, "age"] = np.nan
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_pos_neg_inf_in_numeric_covariate_no_warning() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df.loc[0, "age"] = np.inf
    df.loc[1, "age"] = -np.inf
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_extreme_magnitude_1e12_covariate_stable() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df["age"] = df["age"] * 1e10
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_nan_in_categorical_covariate() -> None:
    df = _make_cat_overlap_df(p_c_hi=0.10, p_t_hi=0.90)
    df.loc[[0, 1, 200, 201], "tier"] = np.nan
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_dirty_nan_in_group_column_dropped() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    extra = pd.DataFrame({"period": [np.nan] * 20, "age": [100.0] * 20, "revenue": [50.0] * 20})
    rep = check(pd.concat([df, extra], ignore_index=True), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_dirty_nan_in_metric_column_handled() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df.loc[:5, "revenue"] = np.nan
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_dirty_percentage_string_metric_with_overlap() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df["pct"] = df["revenue"].map(lambda v: f"{v:.1f}%")
    rep = check(df[["period", "age", "pct"]], group="period", metric="pct", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_dirty_currency_metric_with_overlap() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df["usd"] = (df["revenue"] * 100.0).map(lambda v: f"${v:,.2f}")
    rep = check(df[["period", "age", "usd"]], group="period", metric="usd", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)


def test_dirty_utf8_bom_csv_overlap(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_numeric_overlap_df(sep_sd=3.0), tmp_path, name="bom.csv", bom=True)
    assert "OVERLAP_VIOLATION" in finding_codes(check(p, group="period", metric="revenue", mode="observational", n_permutations=0))


def test_dirty_gbk_csv_chinese_covariates_overlap(tmp_path: Path) -> None:
    df = _make_cat_overlap_df(p_c_hi=0.10, p_t_hi=0.90)
    df["tier"] = df["tier"].replace({"low": "普通会员", "high": "黑金会员"})
    p = write_csv_tmp(df, tmp_path, name="gbk.csv", encoding="gbk")
    assert "OVERLAP_VIOLATION" in finding_codes(check(p, group="period", metric="revenue", mode="observational", n_permutations=0))


def test_dirty_semicolon_csv_overlap(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_numeric_overlap_df(sep_sd=3.0), tmp_path, name="semi.csv", sep=";")
    assert "OVERLAP_VIOLATION" in finding_codes(check(p, group="period", metric="revenue", mode="observational", n_permutations=0))


def test_dirty_tab_tsv_overlap(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_numeric_overlap_df(sep_sd=3.0), tmp_path, name="tab.tsv", sep="\t")
    assert "OVERLAP_VIOLATION" in finding_codes(check(p, group="period", metric="revenue", mode="observational", n_permutations=0))


def test_dirty_pipe_csv_overlap(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_numeric_overlap_df(sep_sd=3.0), tmp_path, name="pipe.csv", sep="|")
    assert "OVERLAP_VIOLATION" in finding_codes(check(p, group="period", metric="revenue", mode="observational", n_permutations=0))


def test_dirty_at_delimiter_csv_overlap(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_numeric_overlap_df(sep_sd=3.0), tmp_path, name="at.csv", sep="@")
    assert "OVERLAP_VIOLATION" in finding_codes(check(p, group="period", metric="revenue", mode="observational", n_permutations=0))


def test_dirty_whitespace_padded_group_labels_overlap() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df["period"] = df["period"].map(lambda s: f" {s} ")
    assert "OVERLAP_VIOLATION" in finding_codes(check(df, group="period", metric="revenue", mode="observational", n_permutations=0))


def test_dirty_boolean_and_float_group_labels_overlap() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df_b = df.copy()
    df_b["period"] = df_b["period"] == "after"
    assert "OVERLAP_VIOLATION" in finding_codes(check(df_b, group="period", metric="revenue", mode="observational", n_permutations=0))

    df_f = df.copy()
    df_f["period"] = np.where(df_f["period"] == "after", 1.0, 0.0)
    assert "OVERLAP_VIOLATION" in finding_codes(check(df_f, group="period", metric="revenue", mode="observational", n_permutations=0))


def test_dirty_multi_arm_explicit_selection_overlap() -> None:
    df = _make_numeric_overlap_df(sep_sd=0.0, group_col="arm", c_lbl="A", t_lbl="B")
    arm_c = pd.DataFrame({"arm": ["C"] * 200, "age": 42.0 + 3.0 * _exact_std_normal(200, 99), "revenue": [50.0] * 200})
    df3 = pd.concat([df, arm_c], ignore_index=True)
    r_ab = check(df3, group="arm", metric="revenue", control="A", treatment="B", mode="observational", n_permutations=0)
    r_ac = check(df3, group="arm", metric="revenue", control="A", treatment="C", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" not in finding_codes(r_ab)
    assert "OVERLAP_VIOLATION" in finding_codes(r_ac)


def test_dirty_negative_metric_and_zero_control_mean_overlap() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    c_mean = float(df.loc[df["period"] == "before", "revenue"].mean())
    df["revenue"] = df["revenue"] - c_mean
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert rep.overall.rel_diff is None
    assert "OVERLAP_VIOLATION" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_duplicate_and_zero_inflated_metric_with_overlap() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0, n_c=200, n_t=200)
    y = np.zeros(len(df), dtype=float)
    y[:3] = [10.0, 20.0, 30.0]
    y[200:203] = [12.0, 22.0, 32.0]
    df["revenue"] = y
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in finding_codes(rep)
    assert_strict_report_invariants(rep)


# ===========================================================================
# GROUP E: API / CLI / Formatter / Catalog / Config Contracts (20 tests)
# ===========================================================================


def test_contract_verdict_critical_on_overlap_violation() -> None:
    rep = check(_make_numeric_overlap_df(sep_sd=3.0), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert rep.has_critical is True


def test_contract_verdict_warning_on_overlap_thin() -> None:
    rep = check(_make_numeric_overlap_df(sep_sd=1.05, n_c=250, n_t=250, seed=41), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_THIN" in finding_codes(rep)
    assert rep.has_critical is False
    assert rep.verdict == "PROCEED_WITH_CAUTION"


def test_contract_passed_checks_includes_overlap_when_clean() -> None:
    r_clean = check(_make_numeric_overlap_df(sep_sd=0.0), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "overlap" in r_clean.passed_checks

    r_bad = check(_make_numeric_overlap_df(sep_sd=3.0), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "overlap" not in r_bad.passed_checks


def test_contract_skipped_checks_when_no_dims() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)[["period", "revenue"]]
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert any(sk.check == "simpson_mixshift_overlap_multiplicity" for sk in rep.skipped_checks)
    assert "overlap" not in rep.passed_checks


def test_contract_next_question_populated_both_codes() -> None:
    r_v = check(_make_numeric_overlap_df(sep_sd=3.0), group="period", metric="revenue", mode="observational", n_permutations=0)
    r_t = check(_make_numeric_overlap_df(sep_sd=1.05, n_c=250, n_t=250, seed=41), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "common-support" in (findings_by_code(r_v, "OVERLAP_VIOLATION")[0].next_question or "")
    assert "common-support" in (findings_by_code(r_t, "OVERLAP_THIN")[0].next_question or "")


def test_contract_strict_json_invariants_both_codes() -> None:
    for sep in (1.05, 3.0):
        assert_strict_report_invariants(
            check(_make_numeric_overlap_df(sep_sd=sep, n_c=250, n_t=250, seed=41), group="period", metric="revenue", mode="observational", n_permutations=0)
        )


def test_contract_to_text_compact_and_verbose_overlap() -> None:
    rep = check(_make_numeric_overlap_df(sep_sd=3.0), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "OVERLAP_VIOLATION" in rep.to_text(verbose=False)
    assert "AUC=" in rep.to_text(verbose=True)


def test_contract_to_markdown_overlap() -> None:
    rep = check(_make_numeric_overlap_df(sep_sd=3.0), group="period", metric="revenue", mode="observational", n_permutations=0)
    md = rep.to_markdown()
    assert "**CRITICAL `OVERLAP_VIOLATION`**" in md
    assert "*Next question*" in md


def test_contract_cli_check_exit_0_default_on_overlap_violation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_numeric_overlap_df(sep_sd=3.0), tmp_path)
    assert cli_main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0"]) == 0
    assert "OVERLAP_VIOLATION" in capsys.readouterr().out


def test_contract_cli_strict_exit_2_on_overlap_violation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_numeric_overlap_df(sep_sd=3.0), tmp_path)
    assert cli_main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0", "--strict"]) == 2
    assert "OVERLAP_VIOLATION" in capsys.readouterr().out


def test_contract_cli_strict_exit_0_on_overlap_thin(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_numeric_overlap_df(sep_sd=1.05, n_c=250, n_t=250, seed=41), tmp_path)
    assert cli_main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0", "--strict"]) == 0
    assert "OVERLAP_THIN" in capsys.readouterr().out


def test_contract_cli_post_treatment_flag_clears_overlap_violation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df["clean_x"] = np.concatenate([_exact_std_normal(200, 1), _exact_std_normal(200, 2)])
    p = write_csv_tmp(df, tmp_path)
    rc = cli_main(
        [
            "check",
            str(p),
            "--group",
            "period",
            "--metric",
            "revenue",
            "--post-treatment",
            "age",
            "--mode",
            "observational",
            "--permutations",
            "0",
            "--strict",
        ]
    )
    assert rc == 0
    assert "OVERLAP_VIOLATION" not in capsys.readouterr().out


def test_contract_cli_dims_flag_selects_overlap_covariates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    df["clean_x"] = np.concatenate([_exact_std_normal(200, 1), _exact_std_normal(200, 2)])
    p = write_csv_tmp(df, tmp_path)
    assert cli_main(
        ["check", str(p), "--group", "period", "--metric", "revenue", "--dims", "age", "--mode", "observational", "--permutations", "0", "--format", "json"]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    ov = next(f for f in payload["findings"] if f["code"] == "OVERLAP_VIOLATION")
    assert ov["details"]["covariates_used"] == ["age"]


def test_contract_cli_format_json_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_numeric_overlap_df(sep_sd=3.0), tmp_path)
    assert cli_main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "OVERLAP_VIOLATION" for f in payload["findings"])


def test_contract_cli_format_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_numeric_overlap_df(sep_sd=3.0), tmp_path)
    assert cli_main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0", "--format", "md"]) == 0
    assert "OVERLAP_VIOLATION" in capsys.readouterr().out


def test_contract_cli_shorthand_without_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_numeric_overlap_df(sep_sd=3.0), tmp_path)
    assert cli_main([str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0"]) == 0
    assert "OVERLAP_VIOLATION" in capsys.readouterr().out


def test_contract_cli_explain_both_overlap_codes_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    for code in ("OVERLAP_VIOLATION", "OVERLAP_THIN"):
        assert cli_main(["explain", code]) == 0
        assert f"Code: {code}" in capsys.readouterr().out
        assert cli_main(["explain", code, "--format", "json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["code"] == code and doc["probe"] == "overlap"


def test_contract_cli_list_checks_contains_both_overlap_codes(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list-checks", "--format", "json"]) == 0
    by_code = {item["code"]: item for item in json.loads(capsys.readouterr().out)}
    assert by_code["OVERLAP_VIOLATION"]["probe"] == "overlap"
    assert by_code["OVERLAP_THIN"]["probe"] == "overlap"


def test_contract_check_path_matches_dataframe_overlap(tmp_path: Path) -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    p = write_csv_tmp(df, tmp_path)
    d1 = findings_by_code(check(df, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    d2 = findings_by_code(check(p, group="period", metric="revenue", mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    assert d1["propensity_auc"] == pytest.approx(d2["propensity_auc"], abs=1e-6)
    assert d1["extreme_propensity_share"] == pytest.approx(d2["extreme_propensity_share"], abs=1e-6)


def test_contract_overlap_independent_of_alpha_and_min_stratum_n() -> None:
    df = _make_numeric_overlap_df(sep_sd=3.0)
    d1 = findings_by_code(check(df, group="period", metric="revenue", alpha=0.05, min_stratum_n=10, mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    d2 = findings_by_code(check(df, group="period", metric="revenue", alpha=0.001, min_stratum_n=50, mode="observational", n_permutations=0), "OVERLAP_VIOLATION")[0].details
    assert d1["propensity_auc"] == pytest.approx(d2["propensity_auc"], abs=1e-12)
