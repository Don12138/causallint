"""Problem P16: Regression to the Mean (RTM) & Extreme Baseline Selection unit test suite.

Covers `src/causallint/checks/rtm.py` across true-positive detection regimes,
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
from causallint.checks.rtm import _fit_ancova_hc1, run_rtm_check
from causallint.cli import main as cli_main
from causallint.stats import compute_smd, welch_t_test
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_tail_rtm_df(
    *,
    n_total: int = 400,
    tail: str = "lower",
    quantile: float = 0.25,
    rho: float = 0.35,
    true_effect: float = 0.0,
    mean_pre: float = 100.0,
    sd_pre: float = 15.0,
    seed: int = 1601,
) -> pd.DataFrame:
    """Bivariate normal pre/post data where treatment is selected from an extreme baseline tail."""
    rng = np.random.default_rng(seed)
    z1 = rng.normal(0.0, 1.0, size=n_total)
    z2 = rng.normal(0.0, 1.0, size=n_total)
    pre = mean_pre + sd_pre * z1
    post_base = mean_pre + sd_pre * (rho * z1 + np.sqrt(max(1.0 - rho**2, 0.0)) * z2)

    if tail == "lower":
        thresh = float(np.quantile(pre, quantile))
        is_t = pre <= thresh
    else:
        thresh = float(np.quantile(pre, 1.0 - quantile))
        is_t = pre >= thresh

    post = post_base + np.where(is_t, true_effect, 0.0)
    return pd.DataFrame(
        {
            "group": np.where(is_t, "treatment", "control"),
            "pre_score": pre,
            "post_score": post,
        }
    )


def _make_controlled_rtm_df(
    *,
    n_c: int = 120,
    n_t: int = 120,
    shift_pre: float = -1.2,
    rho: float = 0.2,
    true_effect: float = 0.0,
    sd_c: float = 10.0,
    sd_t: float = 10.0,
    seed: int = 1602,
) -> pd.DataFrame:
    """Construct two groups with exact baseline separation and Galton shrinkage post = mu + rho*(pre - mu) + eps."""
    rng = np.random.default_rng(seed)
    mu = 50.0
    pre_c = rng.normal(mu, sd_c, size=n_c)
    pre_t = rng.normal(mu + shift_pre * sd_c, sd_t, size=n_t)
    noise_sd = sd_c * np.sqrt(max(1.0 - rho**2, 0.05))
    post_c = mu + rho * (pre_c - mu) + rng.normal(0.0, noise_sd, size=n_c)
    post_t = mu + rho * (pre_t - mu) + true_effect + rng.normal(0.0, noise_sd, size=n_t)
    return pd.DataFrame(
        {
            "group": ["control"] * n_c + ["treatment"] * n_t,
            "pre_score": np.concatenate([pre_c, pre_t]),
            "post_score": np.concatenate([post_c, post_t]),
        }
    )


def _make_clean_balanced_pre_df(n_per_arm: int = 150, rho: float = 0.5, lift: float = 0.0, seed: int = 1603) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 2 * n_per_arm
    z1 = rng.normal(0.0, 1.0, size=n)
    z2 = rng.normal(0.0, 1.0, size=n)
    pre = 100.0 + 10.0 * z1
    post = 100.0 + 10.0 * (rho * z1 + np.sqrt(1.0 - rho**2) * z2)
    grp = np.array(["control"] * n_per_arm + ["treatment"] * n_per_arm)
    post = post + np.where(grp == "treatment", lift, 0.0)
    return pd.DataFrame({"variant": grp, "pre_score": pre, "post_score": post})


# =============================================================================
# Section A: True-Positive Detection Regimes (26 tests)
# =============================================================================


def test_tp_lower_tail_selection_critical() -> None:
    df = _make_tail_rtm_df(n_total=500, tail="lower", quantile=0.25, rho=0.3, true_effect=0.0, seed=1601)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["smd_pre"] <= -1.0
    assert hits[0].details["change_score_diff"] > 0.0


def test_tp_upper_tail_selection_critical() -> None:
    df = _make_tail_rtm_df(tail="upper", quantile=0.25, rho=0.3, true_effect=0.0, seed=102)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["smd_pre"] >= 1.0
    assert hits[0].details["change_score_diff"] < 0.0


def test_tp_moderate_lower_tail_warning() -> None:
    df = _make_controlled_rtm_df(n_c=150, n_t=150, shift_pre=-0.70, rho=0.2, true_effect=0.0, seed=103)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert -1.0 < hits[0].details["smd_pre"] <= -0.50


def test_tp_moderate_upper_tail_warning() -> None:
    df = _make_controlled_rtm_df(n_c=150, n_t=150, shift_pre=0.72, rho=0.2, true_effect=0.0, seed=104)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert 0.50 <= hits[0].details["smd_pre"] < 1.0


def test_tp_severe_triggered_by_ancova_p_ge_alpha() -> None:
    df = _make_controlled_rtm_df(n_c=140, n_t=140, shift_pre=-1.5, rho=0.25, true_effect=0.0, seed=105)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["change_score_p"] < 0.01
    assert f.details["ancova_p"] >= 0.05


def test_tp_severe_triggered_by_ancova_shrinkage_le_30pct() -> None:
    # Real positive effect makes ANCOVA significant (p < 0.05), yet |ancova| <= 0.30 * |change_score|
    rng = np.random.default_rng(106)
    n = 300
    pre_c = rng.normal(100.0, 10.0, size=n)
    pre_t = rng.normal(80.0, 10.0, size=n)  # SMD ~ -2.0
    # True effect = +3.5; natural RTM reversion = 0.8 * 20 = +16 -> change_score ~ +19.5, ancova ~ +3.5 (18% <= 30%)
    post_c = 100.0 + 0.2 * (pre_c - 100.0) + rng.normal(0.0, 4.0, size=n)
    post_t = 100.0 + 0.2 * (pre_t - 100.0) + 3.5 + rng.normal(0.0, 4.0, size=n)
    df = pd.DataFrame(
        {"group": ["control"] * n + ["treatment"] * n, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([post_c, post_t])}
    )
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["ancova_p"] < 0.05
    assert abs(f.details["ancova_diff"]) <= 0.30 * abs(f.details["change_score_diff"])


def test_tp_warning_when_ancova_between_30_and_55pct_and_sig() -> None:
    # |SMD| >= 1.0 and change_p < 0.01, yet ancova_p < 0.05 AND 0.30 < |ancova/change| <= 0.55 -> WARNING only
    rng = np.random.default_rng(107)
    n = 300
    pre_c = rng.normal(100.0, 10.0, size=n)
    pre_t = rng.normal(80.0, 10.0, size=n)
    # RTM reversion ~ +16, true effect = +12 -> change_score ~ +28, ancova ~ +12 (ratio ~ 0.43)
    post_c = 100.0 + 0.2 * (pre_c - 100.0) + rng.normal(0.0, 4.0, size=n)
    post_t = 100.0 + 0.2 * (pre_t - 100.0) + 12.0 + rng.normal(0.0, 4.0, size=n)
    df = pd.DataFrame(
        {"group": ["control"] * n + ["treatment"] * n, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([post_c, post_t])}
    )
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.severity is Severity.WARNING
    assert f.details["ancova_p"] < 0.05
    ratio = abs(f.details["ancova_diff"]) / abs(f.details["change_score_diff"])
    assert 0.30 < ratio <= 0.55


def test_tp_ancova_sign_flip_triggers_collapse() -> None:
    # Treatment actually harms (-5) on bottom-tail units, but RTM (+16) makes change-score positive (+11)
    rng = np.random.default_rng(108)
    n = 200
    pre_c = rng.normal(100.0, 10.0, size=n)
    pre_t = rng.normal(80.0, 10.0, size=n)
    post_c = 100.0 + 0.2 * (pre_c - 100.0) + rng.normal(0.0, 5.0, size=n)
    post_t = 100.0 + 0.2 * (pre_t - 100.0) - 5.0 + rng.normal(0.0, 5.0, size=n)
    df = pd.DataFrame(
        {"group": ["control"] * n + ["treatment"] * n, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([post_c, post_t])}
    )
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.details["change_score_diff"] > 0.0
    assert f.details["ancova_diff"] < 0.0


def test_tp_ancova_loses_significance_triggers_collapse_clause() -> None:
    # Under hard tail selection, T and pre are collinear so ANCOVA SE is inflated by VIF:
    # |ancova| > 0.55 * |change| AND same sign, yet change_p < 0.05 while ancova_p >= 0.05 -> triggers 3rd clause!
    rng = np.random.default_rng(1091)
    n = 64
    pre = rng.normal(100.0, 15.0, size=n)
    is_t = pre <= np.quantile(pre, 0.25)
    post = 100.0 + 0.70 * (pre - 100.0) + np.where(is_t, 11.0, 0.0) + rng.normal(0.0, 15.0, size=n)
    df = pd.DataFrame({"group": np.where(is_t, "treatment", "control"), "pre": pre, "post": post})
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")
    assert len(hits) == 1
    d = hits[0].details
    assert abs(d["ancova_diff"]) > 0.55 * abs(d["change_score_diff"])
    assert np.sign(d["ancova_diff"]) == np.sign(d["change_score_diff"])
    assert d["change_score_p"] < 0.05
    assert d["ancova_p"] >= 0.05


def test_tp_bivariate_normal_pure_noise_zero_corr() -> None:
    df = _make_tail_rtm_df(n_total=500, tail="lower", quantile=0.20, rho=0.0, seed=110)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["galton_corr"] < -0.60


def test_tp_bivariate_normal_moderate_persistence_rho_05() -> None:
    df = _make_tail_rtm_df(n_total=500, tail="upper", quantile=0.20, rho=0.5, seed=111)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.severity is Severity.CRITICAL
    assert -0.65 < f.details["galton_corr"] < -0.35


def test_tp_latent_trait_plus_measurement_error_dgp() -> None:
    rng = np.random.default_rng(112)
    n = 400
    theta = rng.normal(50.0, 8.0, size=n)
    pre = theta + rng.normal(0.0, 12.0, size=n)
    post = theta + rng.normal(0.0, 12.0, size=n)
    is_t = pre < np.quantile(pre, 0.25)
    df = pd.DataFrame({"group": np.where(is_t, "treatment", "control"), "pre": pre, "post": post})
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_tp_percentile_cutoff_top_10pct_stores() -> None:
    df = _make_tail_rtm_df(n_total=500, tail="upper", quantile=0.10, rho=0.3, seed=113)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["var_ratio_t_over_c"] < 0.7


def test_tp_percentile_cutoff_bottom_15pct_patients() -> None:
    df = _make_tail_rtm_df(n_total=400, tail="lower", quantile=0.15, rho=0.25, seed=114)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["smd_pre"] < -1.5


def test_tp_soft_logistic_extreme_selection() -> None:
    rng = np.random.default_rng(115)
    n = 500
    pre = rng.normal(100.0, 15.0, size=n)
    post = 100.0 + 0.3 * (pre - 100.0) + rng.normal(0.0, 14.0, size=n)
    prob_t = 1.0 / (1.0 + np.exp(0.18 * (pre - 92.0)))
    is_t = rng.uniform(size=n) < prob_t
    df = pd.DataFrame({"group": np.where(is_t, "treatment", "control"), "pre": pre, "post": post})
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_tp_skewed_lognormal_baseline_rtm() -> None:
    rng = np.random.default_rng(116)
    n = 500
    latent = rng.normal(3.0, 0.5, size=n)
    pre = np.exp(latent + rng.normal(0.0, 0.6, size=n))
    post = np.exp(latent + rng.normal(0.0, 0.6, size=n))
    is_t = pre >= np.quantile(pre, 0.80)
    df = pd.DataFrame({"group": np.where(is_t, "treatment", "control"), "pre": pre, "post": post})
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_tp_heavy_tailed_student_t_baseline_rtm() -> None:
    rng = np.random.default_rng(117)
    n = 500
    pre = 50.0 + 10.0 * rng.standard_t(df=4, size=n)
    post = 50.0 + 0.25 * (pre - 50.0) + 10.0 * rng.standard_t(df=4, size=n)
    is_t = pre <= np.quantile(pre, 0.20)
    df = pd.DataFrame({"group": np.where(is_t, "treatment", "control"), "pre": pre, "post": post})
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_tp_binary_outcome_extreme_binary_pre_rtm() -> None:
    rng = np.random.default_rng(118)
    n = 400
    p_true = rng.uniform(0.2, 0.8, size=n)
    pre = rng.binomial(1, p_true)
    post = rng.binomial(1, p_true)
    # Treat mostly those with pre == 0, control mostly those with pre == 1
    is_t = np.where(pre == 0, rng.uniform(size=n) < 0.85, rng.uniform(size=n) < 0.15)
    df = pd.DataFrame({"group": np.where(is_t, "treatment", "control"), "pre_conv": pre, "post_conv": post})
    rep = check(df, group="group", metric="post_conv", pre_metric="pre_conv", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_tp_unit_clustered_repeated_rows_rtm() -> None:
    base = _make_tail_rtm_df(n_total=120, tail="lower", quantile=0.30, rho=0.2, seed=119)
    base["store_id"] = [f"S{i:03d}" for i in range(len(base))]
    # Repeat each store 4 times with small intra-store observation jitter
    rng = np.random.default_rng(120)
    rows = pd.concat([base] * 4, ignore_index=True)
    rows["pre_score"] = rows["pre_score"] + rng.normal(0.0, 0.5, size=len(rows))
    rows["post_score"] = rows["post_score"] + rng.normal(0.0, 0.5, size=len(rows))
    rep = check(
        rows,
        group="group",
        metric="post_score",
        pre_metric="pre_score",
        unit="store_id",
        mode="observational",
        n_permutations=0,
    )
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_tp_co_occurs_with_pre_period_imbalance_and_lords() -> None:
    df = _make_tail_rtm_df(n_total=500, tail="lower", quantile=0.25, rho=0.3, seed=1601)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "REGRESSION_TO_THE_MEAN" in codes
    assert "PRE_PERIOD_IMBALANCE" in codes
    assert "LORDS_PARADOX_DIVERGENCE" in codes


def test_tp_both_ab_and_observational_modes_detect_rtm() -> None:
    df = _make_controlled_rtm_df(n_c=100, n_t=100, shift_pre=-1.4, rho=0.2, seed=122)
    rep_ab = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="ab", n_permutations=0)
    rep_obs = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep_ab)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep_obs)


def test_tp_negative_scale_metric_rtm() -> None:
    df = _make_tail_rtm_df(tail="lower", mean_pre=-500.0, sd_pre=30.0, rho=0.25, seed=123)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_tp_unequal_group_sizes_90_10_split() -> None:
    df = _make_tail_rtm_df(n_total=400, tail="lower", quantile=0.10, rho=0.2, seed=124)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["var_ratio_t_over_c"] < 1.0


def test_tp_unequal_group_sizes_10_90_split() -> None:
    # Flip arm labels so control is the extreme 10% tail and treatment is the broader 90%
    df = _make_tail_rtm_df(n_total=400, tail="lower", quantile=0.10, rho=0.2, seed=125)
    df["group"] = np.where(df["group"] == "treatment", "control", "treatment")
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["var_ratio_t_over_c"] > 1.0


def test_tp_custom_alpha_stricter_001() -> None:
    df = _make_controlled_rtm_df(n_c=150, n_t=150, shift_pre=-1.4, rho=0.2, true_effect=0.0, seed=126)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", alpha=0.01, n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.severity is Severity.CRITICAL


def test_tp_minimal_sample_size_15_per_arm() -> None:
    df = _make_controlled_rtm_df(n_c=15, n_t=15, shift_pre=-2.5, rho=0.0, true_effect=0.0, seed=127)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


# =============================================================================
# Section B: True-Negative & Boundary Anti-False-Positive Regimes (21 tests)
# =============================================================================


def test_tn_randomized_ab_balanced_baseline_no_rtm() -> None:
    df = _make_clean_balanced_pre_df(n_per_arm=200, rho=0.2, lift=2.0, seed=201)
    rep = check(df, group="variant", metric="post_score", pre_metric="pre_score", mode="ab", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_smd_just_below_050_boundary() -> None:
    # Exact controlled arrays with |SMD_pre| == 0.45 < 0.50
    rng = np.random.default_rng(202)
    z_c = rng.normal(0.0, 1.0, size=150)
    z_c = (z_c - z_c.mean()) / z_c.std(ddof=1)
    z_t = rng.normal(0.0, 1.0, size=150)
    z_t = (z_t - z_t.mean()) / z_t.std(ddof=1)
    pre_c = 100.0 + 10.0 * z_c
    pre_t = 95.5 + 10.0 * z_t  # exact SMD = -0.45
    post_c = 100.0 + rng.normal(0.0, 10.0, size=150)
    post_t = 100.0 + rng.normal(0.0, 10.0, size=150)
    df = pd.DataFrame(
        {"group": ["control"] * 150 + ["treatment"] * 150, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([post_c, post_t])}
    )
    assert abs(compute_smd(pre_c, pre_t) + 0.45) < 1e-10
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_smd_boundary_straddle_048_vs_055() -> None:
    rng = np.random.default_rng(203)
    z_c = rng.normal(0.0, 1.0, size=200)
    z_c = (z_c - z_c.mean()) / z_c.std(ddof=1)
    z_t = rng.normal(0.0, 1.0, size=200)
    z_t = (z_t - z_t.mean()) / z_t.std(ddof=1)
    post_c = 100.0 + rng.normal(0.0, 8.0, size=200)
    post_t = 100.0 + rng.normal(0.0, 8.0, size=200)

    df_below = pd.DataFrame(
        {"group": ["control"] * 200 + ["treatment"] * 200, "pre": np.concatenate([100.0 + 10.0 * z_c, 95.2 + 10.0 * z_t]), "post": np.concatenate([post_c, post_t])}
    )
    df_above = pd.DataFrame(
        {"group": ["control"] * 200 + ["treatment"] * 200, "pre": np.concatenate([100.0 + 10.0 * z_c, 94.5 + 10.0 * z_t]), "post": np.concatenate([post_c, post_t])}
    )
    rep_below = check(df_below, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    rep_above = check(df_above, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep_below)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep_above)


def test_tn_random_walk_no_galton_shrinkage() -> None:
    # post = pre + noise -> gain = noise is uncorrelated with pre (r_galton ~ 0)
    rng = np.random.default_rng(204)
    pre_c = rng.normal(100.0, 10.0, size=200)
    pre_t = rng.normal(75.0, 10.0, size=200)
    post_c = pre_c + rng.normal(0.0, 5.0, size=200)
    post_t = pre_t + rng.normal(0.0, 5.0, size=200)
    df = pd.DataFrame(
        {"group": ["control"] * 200 + ["treatment"] * 200, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([post_c, post_t])}
    )
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_explosive_divergence_positive_galton_corr() -> None:
    # Rich-get-richer: post = 1.4 * pre + noise -> r_galton > 0
    rng = np.random.default_rng(205)
    pre_c = rng.normal(100.0, 10.0, size=200)
    pre_t = rng.normal(125.0, 10.0, size=200)
    post_c = 1.4 * pre_c + rng.normal(0.0, 5.0, size=200)
    post_t = 1.4 * pre_t + rng.normal(0.0, 5.0, size=200)
    df = pd.DataFrame(
        {"group": ["control"] * 200 + ["treatment"] * 200, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([post_c, post_t])}
    )
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_galton_corr_weak_negative_above_minus_025() -> None:
    # post = 0.94 * pre + noise with sizable noise -> -0.20 < r_galton < 0
    rng = np.random.default_rng(206)
    pre_c = rng.normal(100.0, 10.0, size=200)
    pre_t = rng.normal(85.0, 10.0, size=200)
    post_c = 100.0 + 0.94 * (pre_c - 100.0) + rng.normal(0.0, 10.0, size=200)
    post_t = 100.0 + 0.94 * (pre_t - 100.0) + rng.normal(0.0, 10.0, size=200)
    all_pre = np.concatenate([pre_c, pre_t])
    all_gain = np.concatenate([post_c - pre_c, post_t - pre_t])
    r, _ = stats.pearsonr(all_pre, all_gain)
    assert -0.25 < r < 0.0
    df = pd.DataFrame({"group": ["control"] * 200 + ["treatment"] * 200, "pre": all_pre, "post": np.concatenate([post_c, post_t])})
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_galton_p_value_not_significant() -> None:
    # Small n=16/arm where r_galton ~ -0.32 (crosses -0.25) yet p_galton >= 0.01
    rng = np.random.default_rng(207)
    n = 16
    pre_c = rng.normal(100.0, 10.0, size=n)
    pre_t = rng.normal(82.0, 10.0, size=n)
    # Construct gain with controlled correlation -0.32 with pre
    all_pre = np.concatenate([pre_c, pre_t])
    pre_z = (all_pre - all_pre.mean()) / all_pre.std()
    orth = rng.normal(0.0, 1.0, size=2 * n)
    orth = orth - np.dot(orth, pre_z) / np.dot(pre_z, pre_z) * pre_z
    orth = orth / orth.std()
    gain = 10.0 * (-0.32 * pre_z + np.sqrt(1.0 - 0.32**2) * orth)
    r, p = stats.pearsonr(all_pre, gain)
    assert r < -0.25 and p >= 0.01
    df = pd.DataFrame({"group": ["control"] * n + ["treatment"] * n, "pre": all_pre, "post": all_pre + gain})
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_lower_tail_gets_worse_no_reversion() -> None:
    # Lower-tail treated units deteriorate further (change_diff < 0, same sign as smd_pre < 0)
    rng = np.random.default_rng(208)
    n = 200
    pre_c = rng.normal(100.0, 10.0, size=n)
    pre_t = rng.normal(80.0, 10.0, size=n)
    post_c = 100.0 + 0.3 * (pre_c - 100.0) + rng.normal(0.0, 5.0, size=n)
    post_t = 100.0 + 0.3 * (pre_t - 100.0) - 25.0 + rng.normal(0.0, 5.0, size=n)
    df = pd.DataFrame(
        {"group": ["control"] * n + ["treatment"] * n, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([post_c, post_t])}
    )
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_upper_tail_keeps_rising_no_reversion() -> None:
    rng = np.random.default_rng(209)
    n = 200
    pre_c = rng.normal(100.0, 10.0, size=n)
    pre_t = rng.normal(120.0, 10.0, size=n)
    post_c = 100.0 + 0.3 * (pre_c - 100.0) + rng.normal(0.0, 5.0, size=n)
    post_t = 100.0 + 0.3 * (pre_t - 100.0) + 25.0 + rng.normal(0.0, 5.0, size=n)
    df = pd.DataFrame(
        {"group": ["control"] * n + ["treatment"] * n, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([post_c, post_t])}
    )
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_genuine_large_causal_effect_survives_ancova() -> None:
    # Massive genuine causal effect (+30) dominates RTM (+14) -> ANCOVA retains ~68% of change-score with p << 0.001
    rng = np.random.default_rng(210)
    n = 200
    pre_c = rng.normal(100.0, 10.0, size=n)
    pre_t = rng.normal(80.0, 10.0, size=n)
    post_c = 100.0 + 0.3 * (pre_c - 100.0) + rng.normal(0.0, 5.0, size=n)
    post_t = 100.0 + 0.3 * (pre_t - 100.0) + 30.0 + rng.normal(0.0, 5.0, size=n)
    df = pd.DataFrame(
        {"group": ["control"] * n + ["treatment"] * n, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([post_c, post_t])}
    )
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_ratio_metric_always_skips_rtm() -> None:
    df = _make_tail_rtm_df(n_total=300, tail="lower", quantile=0.25, rho=0.2, seed=211)
    df["orders"] = np.clip(df["post_score"], 1.0, None)
    df["visits"] = 10.0
    rep = check(df, group="group", num="orders", den="visits", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_sample_size_14_control_below_threshold() -> None:
    df = _make_controlled_rtm_df(n_c=14, n_t=30, shift_pre=-2.0, rho=0.0, seed=212)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_sample_size_14_treatment_below_threshold() -> None:
    df = _make_controlled_rtm_df(n_c=30, n_t=14, shift_pre=-2.0, rho=0.0, seed=213)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_unit_clustered_fewer_than_15_units_despite_many_rows() -> None:
    df_units = _make_controlled_rtm_df(n_c=12, n_t=12, shift_pre=-2.5, rho=0.0, seed=214)
    df_units["uid"] = [f"U{i}" for i in range(len(df_units))]
    df_rep = pd.concat([df_units] * 10, ignore_index=True)
    rep = check(df_rep, group="group", metric="post_score", pre_metric="pre_score", unit="uid", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_zero_gain_identical_pre_and_post() -> None:
    df = _make_controlled_rtm_df(n_c=80, n_t=80, shift_pre=-2.0, rho=0.0, seed=215)
    df["post_score"] = df["pre_score"]
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_constant_pre_metric() -> None:
    df = _make_controlled_rtm_df(n_c=80, n_t=80, shift_pre=-2.0, rho=0.0, seed=216)
    df["pre_score"] = 42.0
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_constant_gain_parallel_shift() -> None:
    df = _make_controlled_rtm_df(n_c=80, n_t=80, shift_pre=-2.0, rho=0.0, seed=217)
    df["post_score"] = df["pre_score"] + 7.5
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_no_pre_metric_flag_skips_rtm() -> None:
    df = _make_tail_rtm_df(seed=218)
    rep = check(df, group="group", metric="post_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)
    assert any(sk.check == "pre_metric_placebo_lords_rtm" for sk in rep.skipped_checks)


def test_tn_clean_parallel_growth_did_with_baseline_offset() -> None:
    rng = np.random.default_rng(219)
    n = 150
    pre_c = rng.normal(100.0, 10.0, size=n)
    pre_t = rng.normal(75.0, 10.0, size=n)
    # Exact parallel growth (common trend +5, zero reversion)
    post_c = pre_c + 5.0 + rng.normal(0.0, 3.0, size=n)
    post_t = pre_t + 5.0 + rng.normal(0.0, 3.0, size=n)
    df = pd.DataFrame(
        {"group": ["control"] * n + ["treatment"] * n, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([post_c, post_t])}
    )
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_change_score_diff_exact_zero() -> None:
    # Balanced gains between arms (change_score_diff == 0) -> reverts_toward_mean is False
    rng = np.random.default_rng(220)
    n = 100
    pre_c = rng.normal(100.0, 10.0, size=n)
    pre_t = rng.normal(80.0, 10.0, size=n)
    gain_c = -0.5 * (pre_c - pre_c.mean()) + rng.normal(0.0, 3.0, size=n)
    gain_t = -0.5 * (pre_t - pre_t.mean()) + rng.normal(0.0, 3.0, size=n)
    gain_t = gain_t - gain_t.mean() + gain_c.mean()  # exact equal mean gain
    df = pd.DataFrame(
        {"group": ["control"] * n + ["treatment"] * n, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([pre_c + gain_c, pre_t + gain_t])}
    )
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_tn_matched_observational_balanced_baseline_passes_rtm() -> None:
    df = _make_clean_balanced_pre_df(n_per_arm=120, rho=0.4, lift=0.0, seed=221)
    rep = check(df, group="variant", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)
    assert "rtm" in rep.passed_checks


# =============================================================================
# Section C: Mathematical Invariants & Exact Numerical Cross-Checks (21 tests)
# =============================================================================


def test_math_ancova_hc1_exact_ols_slope_vs_numpy() -> None:
    rng = np.random.default_rng(301)
    n = 120
    t = rng.binomial(1, 0.5, size=n).astype(float)
    x = rng.normal(10.0, 3.0, size=n)
    y = 2.0 + 3.5 * t + 0.6 * x + rng.normal(0.0, 2.0, size=n)
    b1, _, _ = _fit_ancova_hc1(y, t, x)
    X = np.column_stack([np.ones(n), t, x])
    beta_ref = np.linalg.solve(X.T @ X, X.T @ y)
    assert abs(b1 - float(beta_ref[1])) < 1e-12


def test_math_ancova_hc1_exact_sandwich_se_and_p() -> None:
    rng = np.random.default_rng(302)
    n = 150
    t = rng.binomial(1, 0.4, size=n).astype(float)
    x = rng.normal(0.0, 2.0, size=n)
    # Strongly heteroskedastic residuals depending on t and x
    eps = rng.normal(0.0, 1.0, size=n) * (1.0 + 2.5 * t + 0.8 * np.abs(x))
    y = 1.0 + 1.8 * t + 0.4 * x + eps
    b1, se1, p1 = _fit_ancova_hc1(y, t, x)

    X = np.column_stack([np.ones(n), t, x])
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    e = y - X @ beta
    inv_xtx = np.linalg.inv(X.T @ X)
    cov_hc1 = (n / (n - 3)) * (inv_xtx @ (X.T @ np.diag(e**2) @ X) @ inv_xtx)
    se_ref = float(np.sqrt(cov_hc1[1, 1]))
    p_ref = float(2.0 * stats.norm.sf(abs(beta[1]) / se_ref))
    assert abs(b1 - float(beta[1])) < 1e-12
    assert abs(se1 - se_ref) < 1e-12
    assert abs(p1 - p_ref) < 1e-12


def test_math_ancova_hc1_zero_residual_exact_fit() -> None:
    t = np.array([0.0] * 20 + [1.0] * 20)
    x = np.linspace(-2.0, 2.0, 40)
    y = 3.0 + 5.0 * t + 0.7 * x
    b1, se1, p1 = _fit_ancova_hc1(y, t, x)
    assert abs(b1 - 5.0) < 1e-12
    assert se1 <= 1e-12
    assert p1 == 0.0


def test_math_ancova_hc1_zero_residual_zero_effect() -> None:
    t = np.array([0.0] * 20 + [1.0] * 20)
    x = np.linspace(-2.0, 2.0, 40)
    y = 3.0 + 0.0 * t + 0.7 * x
    b1, se1, p1 = _fit_ancova_hc1(y, t, x)
    assert abs(b1) < 1e-12
    assert se1 <= 1e-12
    assert p1 == 1.0


def test_math_ancova_hc1_collinear_design_no_crash() -> None:
    t = np.array([0.0] * 20 + [1.0] * 20)
    x = t.copy()  # exact collinearity between t and x_pre
    y = 1.0 + 2.0 * t + np.linspace(-0.1, 0.1, 40)
    b1, se1, p1 = _fit_ancova_hc1(y, t, x)
    assert np.isfinite(b1) and np.isfinite(se1) and np.isfinite(p1)


def test_math_galton_corr_exact_pearson_formula() -> None:
    df = _make_tail_rtm_df(n_total=300, tail="lower", quantile=0.25, rho=0.3, seed=306)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0].details
    pre = df["pre_score"].to_numpy(dtype=float)
    gain = (df["post_score"] - df["pre_score"]).to_numpy(dtype=float)
    r_ref, p_ref = stats.pearsonr(pre, gain)
    assert abs(d["galton_corr"] - float(r_ref)) < 1e-12
    assert abs(d["galton_p"] - float(p_ref)) < 1e-12


def test_math_galton_theoretical_rho_relation() -> None:
    # For equal-variance bivariate normal with correlation rho, corr(pre, post - pre) = -sqrt((1 - rho) / 2)
    df = _make_tail_rtm_df(n_total=2000, tail="lower", quantile=0.20, rho=0.5, seed=307)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    r = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0].details["galton_corr"]
    expected = -np.sqrt((1.0 - 0.5) / 2.0)  # -0.5
    assert abs(r - expected) < 0.05


def test_math_smd_pre_exact_match_compute_smd() -> None:
    df = _make_tail_rtm_df(n_total=300, tail="upper", quantile=0.25, rho=0.3, seed=308)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0].details
    pre_c = df.loc[df["group"] == "control", "pre_score"].to_numpy(dtype=float)
    pre_t = df.loc[df["group"] == "treatment", "pre_score"].to_numpy(dtype=float)
    smd_ref = compute_smd(pre_c, pre_t)
    assert smd_ref is not None
    assert abs(d["smd_pre"] - smd_ref) < 1e-12


def test_math_var_ratio_exact_ddof1() -> None:
    df = _make_tail_rtm_df(n_total=300, tail="lower", quantile=0.20, rho=0.3, seed=309)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0].details
    vc = float(np.var(df.loc[df["group"] == "control", "pre_score"], ddof=1))
    vt = float(np.var(df.loc[df["group"] == "treatment", "pre_score"], ddof=1))
    assert abs(d["var_ratio_t_over_c"] - (vt / vc)) < 1e-12


def test_math_var_ratio_fallback_when_control_var_zero() -> None:
    rng = np.random.default_rng(310)
    n = 40
    pre_c = np.full(n, 100.0)
    pre_t = rng.normal(70.0, 10.0, size=n)
    post_c = 100.0 + rng.normal(0.0, 4.0, size=n)
    post_t = 100.0 + rng.normal(0.0, 4.0, size=n)
    df = pd.DataFrame(
        {"group": ["control"] * n + ["treatment"] * n, "pre": np.concatenate([pre_c, pre_t]), "post": np.concatenate([post_c, post_t])}
    )
    rep = check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0].details
    assert d["var_ratio_t_over_c"] == 1.0


def test_math_change_score_diff_and_p_exact_welch() -> None:
    df = _make_controlled_rtm_df(n_c=100, n_t=100, shift_pre=-1.5, rho=0.2, seed=311)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0].details
    gc = (df.loc[df["group"] == "control", "post_score"] - df.loc[df["group"] == "control", "pre_score"]).to_numpy()
    gt = (df.loc[df["group"] == "treatment", "post_score"] - df.loc[df["group"] == "treatment", "pre_score"]).to_numpy()
    ref = welch_t_test(gc, gt)
    assert abs(d["change_score_diff"] - ref.abs_diff) < 1e-12
    assert abs(d["change_score_p"] - ref.p_value) < 1e-12


def test_math_ancova_details_match_direct_helper() -> None:
    df = _make_controlled_rtm_df(n_c=100, n_t=100, shift_pre=-1.5, rho=0.25, seed=312)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0].details
    t_ind = (df["group"] == "treatment").astype(float).to_numpy()
    b_ref, se_ref, p_ref = _fit_ancova_hc1(df["post_score"].to_numpy(), t_ind, df["pre_score"].to_numpy())
    assert abs(d["ancova_diff"] - b_ref) < 1e-12
    assert abs(d["ancova_se"] - se_ref) < 1e-12
    assert abs(d["ancova_p"] - p_ref) < 1e-12


def test_math_location_shift_invariance() -> None:
    df1 = _make_tail_rtm_df(n_total=300, seed=313)
    df2 = df1.copy()
    df2["pre_score"] += 1234.5
    df2["post_score"] += 1234.5
    d1 = findings_by_code(check(df1, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0].details
    d2 = findings_by_code(check(df2, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0].details
    for k in ("smd_pre", "var_ratio_t_over_c", "galton_corr", "galton_p", "change_score_diff", "change_score_p", "ancova_diff", "ancova_se", "ancova_p"):
        assert abs(d1[k] - d2[k]) < 1e-7, f"Mismatch on {k}"


def test_math_positive_scale_invariance() -> None:
    df1 = _make_tail_rtm_df(n_total=300, seed=314)
    k_scale = 7.5
    df2 = df1.copy()
    df2["pre_score"] *= k_scale
    df2["post_score"] *= k_scale
    d1 = findings_by_code(check(df1, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0].details
    d2 = findings_by_code(check(df2, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0].details
    for inv_k in ("smd_pre", "var_ratio_t_over_c", "galton_corr", "galton_p", "change_score_p", "ancova_p"):
        assert abs(d1[inv_k] - d2[inv_k]) < 1e-10
    for sc_k in ("change_score_diff", "ancova_diff", "ancova_se"):
        assert abs(d2[sc_k] - k_scale * d1[sc_k]) < 1e-9


def test_math_sign_negation_symmetry() -> None:
    df1 = _make_tail_rtm_df(n_total=300, seed=315)
    df2 = df1.copy()
    df2["pre_score"] = -df2["pre_score"]
    df2["post_score"] = -df2["post_score"]
    f1 = findings_by_code(check(df1, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0]
    f2 = findings_by_code(check(df2, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0]
    assert f1.severity is f2.severity
    assert abs(f1.details["smd_pre"] + f2.details["smd_pre"]) < 1e-10
    assert abs(f1.details["change_score_diff"] + f2.details["change_score_diff"]) < 1e-10
    assert abs(f1.details["ancova_diff"] + f2.details["ancova_diff"]) < 1e-10
    assert abs(f1.details["galton_corr"] - f2.details["galton_corr"]) < 1e-10


def test_math_arm_label_swap_symmetry() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=316)
    f1 = findings_by_code(
        check(df, group="group", metric="post_score", pre_metric="pre_score", control="control", treatment="treatment", mode="observational", n_permutations=0),
        "REGRESSION_TO_THE_MEAN",
    )[0]
    f2 = findings_by_code(
        check(df, group="group", metric="post_score", pre_metric="pre_score", control="treatment", treatment="control", mode="observational", n_permutations=0),
        "REGRESSION_TO_THE_MEAN",
    )[0]
    assert f1.severity is f2.severity
    assert abs(f1.details["smd_pre"] + f2.details["smd_pre"]) < 1e-10
    assert abs(f1.details["change_score_diff"] + f2.details["change_score_diff"]) < 1e-10
    assert abs(f1.details["ancova_diff"] + f2.details["ancova_diff"]) < 1e-10
    assert abs(f1.details["var_ratio_t_over_c"] * f2.details["var_ratio_t_over_c"] - 1.0) < 1e-10
    assert abs(f1.details["galton_corr"] - f2.details["galton_corr"]) < 1e-10


def test_math_row_shuffle_invariance() -> None:
    df1 = _make_tail_rtm_df(n_total=300, seed=317)
    df2 = df1.sample(frac=1.0, random_state=99).reset_index(drop=True)
    d1 = findings_by_code(check(df1, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0].details
    d2 = findings_by_code(check(df2, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0].details
    for k, v in d1.items():
        if isinstance(v, float):
            assert abs(v - d2[k]) < 1e-10
        else:
            assert v == d2[k]


def test_math_determinism_across_repeated_calls() -> None:
    df = _make_tail_rtm_df(n_total=250, seed=318)
    j1 = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0).to_json()
    j2 = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0).to_json()
    assert j1 == j2


def test_math_details_schema_exact_keys_and_finite_values() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=319)
    d = findings_by_code(check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0].details
    expected_keys = {
        "pre_metric",
        "smd_pre",
        "var_ratio_t_over_c",
        "galton_corr",
        "galton_p",
        "change_score_diff",
        "change_score_p",
        "ancova_diff",
        "ancova_se",
        "ancova_p",
    }
    assert set(d.keys()) == expected_keys
    assert d["pre_metric"] == "pre_score"
    for k in expected_keys - {"pre_metric"}:
        assert isinstance(d[k], float) and np.isfinite(d[k])


def test_math_unit_aggregation_matches_preaggregated_unit_means() -> None:
    base = _make_tail_rtm_df(n_total=100, tail="lower", quantile=0.30, rho=0.2, seed=320)
    base["uid"] = [f"U{i:03d}" for i in range(len(base))]
    rng = np.random.default_rng(321)
    expanded = pd.concat([base] * 3, ignore_index=True)
    expanded["pre_score"] += rng.normal(0.0, 1.0, size=len(expanded))
    expanded["post_score"] += rng.normal(0.0, 1.0, size=len(expanded))

    unit_agg = expanded.groupby(["uid", "group"], as_index=False)[["pre_score", "post_score"]].mean()

    d_unit = findings_by_code(
        check(expanded, group="group", metric="post_score", pre_metric="pre_score", unit="uid", mode="observational", n_permutations=0),
        "REGRESSION_TO_THE_MEAN",
    )[0].details
    d_manual = findings_by_code(
        check(unit_agg, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0),
        "REGRESSION_TO_THE_MEAN",
    )[0].details
    for k in ("smd_pre", "galton_corr", "change_score_diff", "ancova_diff", "ancova_se"):
        assert abs(d_unit[k] - d_manual[k]) < 1e-10


def test_math_constant_post_metric_total_reversion_exact_ancova_zero() -> None:
    # Extreme baseline selection where post reverts completely to a constant 100.0
    rng = np.random.default_rng(322)
    n = 60
    pre_c = rng.normal(100.0, 10.0, size=n)
    pre_t = rng.normal(75.0, 10.0, size=n)
    df = pd.DataFrame(
        {"group": ["control"] * n + ["treatment"] * n, "pre": np.concatenate([pre_c, pre_t]), "post": np.full(2 * n, 100.0)}
    )
    f = findings_by_code(check(df, group="group", metric="post", pre_metric="pre", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0]
    assert f.severity is Severity.CRITICAL
    assert abs(f.details["galton_corr"] + 1.0) < 1e-10
    assert abs(f.details["ancova_diff"]) < 1e-10
    assert abs(f.details["change_score_diff"] - (float(pre_c.mean()) - float(pre_t.mean()))) < 1e-10


# =============================================================================
# Section D: Dirty / Hostile Data Resilience (19 tests)
# =============================================================================


def test_dirty_nan_in_pre_metric() -> None:
    df = _make_tail_rtm_df(n_total=400, seed=401)
    df.loc[df.index[::4], "pre_score"] = np.nan
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_nan_in_post_metric() -> None:
    df = _make_tail_rtm_df(n_total=400, seed=402)
    df.loc[df.index[::4], "post_score"] = np.nan
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_nan_drops_below_15_returns_cleanly() -> None:
    df = _make_controlled_rtm_df(n_c=25, n_t=25, shift_pre=-2.0, rho=0.0, seed=403)
    df.loc[df.index[:15], "pre_score"] = np.nan  # leaves only 10 valid control rows
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" not in finding_codes(rep)


def test_dirty_pos_neg_inf_in_pre_and_post() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=404)
    df.loc[0, "pre_score"] = np.inf
    df.loc[1, "pre_score"] = -np.inf
    df.loc[2, "post_score"] = np.inf
    df.loc[3, "post_score"] = -np.inf
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)
    assert any("infinite" in w.lower() for w in rep.warnings_meta)
    assert_strict_report_invariants(rep)


def test_dirty_currency_and_commas_in_pre_and_post() -> None:
    df = _make_tail_rtm_df(n_total=300, mean_pre=1500.0, sd_pre=200.0, seed=405)
    df["pre_score"] = df["pre_score"].map(lambda v: f"${v:,.2f}")
    df["post_score"] = df["post_score"].map(lambda v: f"€{v:,.2f}")
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)
    assert any("currency" in w.lower() for w in rep.warnings_meta)


def test_dirty_percentage_strings_in_pre_and_post() -> None:
    df = _make_tail_rtm_df(n_total=300, mean_pre=50.0, sd_pre=10.0, seed=406)
    df["pre_score"] = df["pre_score"].map(lambda v: f"{v:.2f}%")
    df["post_score"] = df["post_score"].map(lambda v: f"{v:.2f}%")
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)
    assert any("percentage" in w.lower() for w in rep.warnings_meta)


def test_dirty_unparseable_text_tokens_in_pre_metric() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=407)
    df["pre_score"] = df["pre_score"].map(lambda v: f"{v:.3f}")
    df.loc[0, "pre_score"] = "NA"
    df.loc[1, "pre_score"] = "null"
    df.loc[2, "pre_score"] = "-"
    df.loc[3, "pre_score"] = "not_a_number"
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)
    assert any("coerced" in w.lower() for w in rep.warnings_meta)


def test_dirty_utf8_bom_csv_file(tmp_path: Path) -> None:
    df = _make_tail_rtm_df(n_total=250, seed=408)
    path = write_csv_tmp(df, tmp_path, name="rtm_bom.csv", bom=True)
    rep = check(path, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_gbk_encoded_chinese_columns_csv(tmp_path: Path) -> None:
    df = _make_tail_rtm_df(n_total=250, seed=409).rename(
        columns={"group": "分组", "pre_score": "基线分", "post_score": "后期分"}
    )
    df["分组"] = np.where(df["分组"] == "treatment", "实验组", "对照组")
    path = write_csv_tmp(df, tmp_path, name="rtm_gbk.csv", encoding="gbk")
    rep = check(
        path,
        group="分组",
        control="对照组",
        treatment="实验组",
        metric="后期分",
        pre_metric="基线分",
        mode="observational",
        n_permutations=0,
    )
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_semicolon_delimiter_csv(tmp_path: Path) -> None:
    df = _make_tail_rtm_df(n_total=250, seed=410)
    path = write_csv_tmp(df, tmp_path, name="rtm_semi.csv", sep=";")
    rep = check(path, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_tab_delimiter_tsv(tmp_path: Path) -> None:
    df = _make_tail_rtm_df(n_total=250, seed=411)
    path = write_csv_tmp(df, tmp_path, name="rtm.tsv", sep="\t")
    rep = check(path, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_pipe_delimiter_csv(tmp_path: Path) -> None:
    df = _make_tail_rtm_df(n_total=250, seed=412)
    path = write_csv_tmp(df, tmp_path, name="rtm_pipe.csv", sep="|")
    rep = check(path, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_at_delimiter_csv(tmp_path: Path) -> None:
    df = _make_tail_rtm_df(n_total=250, seed=413)
    path = write_csv_tmp(df, tmp_path, name="rtm_at.csv", sep="@")
    rep = check(path, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_missing_pre_metric_column_raises_validation_error() -> None:
    df = _make_tail_rtm_df(n_total=100, seed=414)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="group", metric="post_score", pre_metric="pre_scor", mode="observational", n_permutations=0)
    assert "--pre-metric" in exc_info.value.message
    assert "pre_score" in (exc_info.value.hint or "")


def test_dirty_multi_arm_group_with_explicit_control_treatment() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=415)
    extra = pd.DataFrame({"group": ["arm_c"] * 40, "pre_score": np.full(40, 100.0), "post_score": np.full(40, 100.0)})
    full = pd.concat([df, extra], ignore_index=True)
    rep = check(
        full,
        group="group",
        control="control",
        treatment="treatment",
        metric="post_score",
        pre_metric="pre_score",
        mode="observational",
        n_permutations=0,
    )
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_boolean_group_labels() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=416)
    df["group"] = df["group"] == "treatment"
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert rep.overall.control_label == "False"
    assert rep.overall.treatment_label == "True"
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_float_group_labels() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=417)
    df["group"] = np.where(df["group"] == "treatment", 1.0, 0.0)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_whitespace_in_column_names_and_group_labels(tmp_path: Path) -> None:
    df = _make_tail_rtm_df(n_total=250, seed=418)
    df["group"] = df["group"].map(lambda s: f"  {s}  ")
    df = df.rename(columns={"group": " group ", "pre_score": " pre_score ", "post_score": " post_score "})
    path = write_csv_tmp(df, tmp_path, name="rtm_ws.csv")
    rep = check(path, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


def test_dirty_unit_col_with_missing_unit_ids() -> None:
    base = _make_tail_rtm_df(n_total=120, seed=419)
    base["uid"] = [f"U{i:03d}" if i % 6 != 0 else None for i in range(len(base))]
    rep = check(base, group="group", metric="post_score", pre_metric="pre_score", unit="uid", mode="observational", n_permutations=0)
    assert "REGRESSION_TO_THE_MEAN" in finding_codes(rep)


# =============================================================================
# Section E: API / CLI / Formatter / Catalog / Config Contracts (18 tests)
# =============================================================================


def test_contract_critical_rtm_sets_verdict_and_has_critical() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=501)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert rep.has_critical is True


def test_contract_warning_rtm_direct_finding_attributes() -> None:
    df = _make_controlled_rtm_df(n_c=150, n_t=150, shift_pre=-0.70, rho=0.2, seed=502)
    df_c = df.loc[df["group"] == "control"]
    df_t = df.loc[df["group"] == "treatment"]
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="post_score")
    findings = run_rtm_check(df_c, df_t, pre_metric="pre_score", spec=spec)
    assert len(findings) == 1
    assert findings[0].code == "REGRESSION_TO_THE_MEAN"
    assert findings[0].check == "rtm"
    assert findings[0].severity is Severity.WARNING
    assert findings[0].dimension == "pre_score"


def test_contract_passed_checks_includes_rtm_when_clean() -> None:
    df = _make_clean_balanced_pre_df(seed=503)
    rep = check(df, group="variant", metric="post_score", pre_metric="pre_score", mode="ab", n_permutations=0)
    assert "rtm" in rep.passed_checks


def test_contract_passed_checks_excludes_rtm_when_flagged() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=504)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert "rtm" not in rep.passed_checks


def test_contract_skipped_checks_unlock_hint_without_pre_metric() -> None:
    df = _make_clean_balanced_pre_df(seed=505)
    rep = check(df, group="variant", metric="post_score", mode="ab", n_permutations=0)
    sk = next(s for s in rep.skipped_checks if s.check == "pre_metric_placebo_lords_rtm")
    assert sk.unlock_hint is not None
    assert "--pre-metric" in sk.unlock_hint
    assert "Regression to the Mean" in sk.unlock_hint


def test_contract_finding_next_question_and_guardrails() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=506)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "REGRESSION_TO_THE_MEAN")[0]
    assert f.next_question and "pre_score" in f.next_question
    assert len(rep.interpretation_guardrails) >= 2


def test_contract_to_dict_and_strict_json_serialization() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=507)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    d_dict = rep.to_dict()
    assert parsed == d_dict
    rtm_json = next(f for f in parsed["findings"] if f["code"] == "REGRESSION_TO_THE_MEAN")
    assert rtm_json["severity"] == "CRITICAL"
    assert "galton_corr" in rtm_json["details"]


def test_contract_to_text_compact_and_verbose() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=508)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    compact = rep.to_text(verbose=False)
    verbose = rep.to_text(verbose=True)
    assert "VERDICT: DO_NOT_TRUST_YET" in compact
    assert "REGRESSION_TO_THE_MEAN" in compact
    assert "Next question:" in compact
    assert "REGRESSION_TO_THE_MEAN" in verbose
    assert "Passed check groups:" in verbose


def test_contract_to_markdown_renders_finding() -> None:
    df = _make_tail_rtm_df(n_total=300, seed=509)
    rep = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    md = rep.to_markdown()
    assert "**CRITICAL `REGRESSION_TO_THE_MEAN`** (`pre_score`)" in md
    assert "*Next question*:" in md


def test_contract_check_path_equals_check_dataframe(tmp_path: Path) -> None:
    df = _make_tail_rtm_df(n_total=250, seed=510)
    path = write_csv_tmp(df, tmp_path, name="rtm_eq.csv")
    d_df = findings_by_code(check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0].details
    d_path = findings_by_code(check(path, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0), "REGRESSION_TO_THE_MEAN")[0].details
    for k in ("smd_pre", "galton_corr", "change_score_diff", "ancova_diff"):
        assert abs(d_df[k] - d_path[k]) < 1e-8


def test_contract_cli_pre_metric_flag_text_json_md(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_tail_rtm_df(n_total=250, seed=511), tmp_path, name="cli_rtm.csv")
    for fmt, needle in (("text", "REGRESSION_TO_THE_MEAN"), ("json", '"REGRESSION_TO_THE_MEAN"'), ("md", "`REGRESSION_TO_THE_MEAN`")):
        rc = cli_main(["check", str(path), "--group", "group", "--metric", "post_score", "--pre-metric", "pre_score", "--mode", "observational", "--permutations", "0", "--format", fmt])
        assert rc == 0
        out = capsys.readouterr().out
        assert needle in out
        if fmt == "json":
            assert json.loads(out)["verdict"] == "DO_NOT_TRUST_YET"


def test_contract_cli_shorthand_without_check_subcommand(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_tail_rtm_df(n_total=250, seed=512), tmp_path, name="short_rtm.csv")
    rc = cli_main([str(path), "--group", "group", "--metric", "post_score", "--pre-metric", "pre_score", "--permutations", "0", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "REGRESSION_TO_THE_MEAN" for f in payload["findings"])


def test_contract_cli_strict_exit_code_2_on_critical_rtm(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_tail_rtm_df(n_total=250, seed=513), tmp_path, name="strict_crit.csv")
    rc = cli_main(["check", str(path), "--group", "group", "--metric", "post_score", "--pre-metric", "pre_score", "--permutations", "0", "--strict"])
    assert rc == 2
    capsys.readouterr()


def test_contract_cli_strict_exit_code_0_on_clean_pre_metric(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_clean_balanced_pre_df(seed=514), tmp_path, name="strict_clean.csv")
    rc = cli_main(["check", str(path), "--group", "variant", "--metric", "post_score", "--pre-metric", "pre_score", "--mode", "ab", "--permutations", "0", "--strict"])
    assert rc == 0
    capsys.readouterr()


def test_contract_cli_explain_rtm_text_and_json(capsys) -> None:
    assert cli_main(["explain", "regression_to_the_mean"]) == 0
    out_txt = capsys.readouterr().out
    assert "Code: REGRESSION_TO_THE_MEAN (probe: rtm)" in out_txt
    assert "--pre-metric" in out_txt

    assert cli_main(["explain", "REGRESSION_TO_THE_MEAN", "--format", "json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["code"] == "REGRESSION_TO_THE_MEAN"
    assert doc["probe"] == "rtm"


def test_contract_cli_list_checks_includes_rtm(capsys) -> None:
    assert cli_main(["list-checks"]) == 0
    assert "REGRESSION_TO_THE_MEAN" in capsys.readouterr().out

    assert cli_main(["list-checks", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert any(r["code"] == "REGRESSION_TO_THE_MEAN" and r["probe"] == "rtm" for r in rows)


def test_contract_catalog_entry_fields_nonempty() -> None:
    doc = CHECK_CATALOG["REGRESSION_TO_THE_MEAN"]
    assert doc.probe == "rtm"
    assert doc.activation and doc.what_it_checks and doc.false_positive_boundary and doc.agent_guidance


def test_contract_pre_metric_excluded_from_candidate_dims() -> None:
    df = _make_tail_rtm_df(n_total=250, seed=518)
    rep_auto = check(df, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    assert all(bd.dimension != "pre_score" for bd in rep_auto.mix_shifts)
    rep_explicit = check(df, group="group", metric="post_score", pre_metric="pre_score", dims=["pre_score"], mode="observational", n_permutations=0)
    assert all(bd.dimension != "pre_score" for bd in rep_explicit.mix_shifts)
