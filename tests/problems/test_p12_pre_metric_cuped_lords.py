"""P12 dedicated test suite: Pre-Period Placebo, CUPED Variance Reduction & Lord's Paradox."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causallint import InputValidationError, Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks.pre_metric import run_pre_metric_check
from causallint.checks.rtm import _fit_ancova_hc1
from causallint.cli import main
from causallint.stats import compute_smd, evaluate_metric, welch_t_test
from causallint.types import MetricKind, MetricSpec, OverallEffect
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_pre_post_df(
    n_c: int = 300,
    n_t: int = 300,
    pre_mean_c: float = 50.0,
    pre_mean_t: float = 50.0,
    pre_sd: float = 10.0,
    beta_pre: float = 0.85,
    true_tau: float = 0.0,
    noise_sd: float = 3.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a pre-post dataset with Y = intercept + beta_pre * X + true_tau * T + eps."""
    rng = np.random.default_rng(seed)
    pre_c = rng.normal(pre_mean_c, pre_sd, size=n_c)
    pre_t = rng.normal(pre_mean_t, pre_sd, size=n_t)
    post_c = 5.0 + beta_pre * pre_c + rng.normal(0.0, noise_sd, size=n_c)
    post_t = 5.0 + beta_pre * pre_t + true_tau + rng.normal(0.0, noise_sd, size=n_t)
    return pd.DataFrame(
        {
            "variant": ["control"] * n_c + ["treatment"] * n_t,
            "rev_pre": np.concatenate([pre_c, pre_t]),
            "rev_post": np.concatenate([post_c, post_t]),
        }
    )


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
# 1. TRUE-POSITIVE DETECTION REGIMES (25 tests)
# =============================================================================


def test_tp_pre_period_imbalance_critical_positive_diff() -> None:
    df = _make_pre_post_df(pre_mean_c=50.0, pre_mean_t=55.0, pre_sd=10.0, seed=1)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PRE_PERIOD_IMBALANCE")[0]
    assert hit.severity is Severity.CRITICAL
    assert hit.details["abs_diff"] > 0
    assert hit.details["p_value"] < 0.01
    assert report.verdict == "DO_NOT_TRUST_YET"


def test_tp_pre_period_imbalance_critical_negative_diff() -> None:
    df = _make_pre_post_df(pre_mean_c=60.0, pre_mean_t=52.0, pre_sd=10.0, seed=2)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PRE_PERIOD_IMBALANCE")[0]
    assert hit.severity is Severity.CRITICAL
    assert hit.details["abs_diff"] < 0
    assert hit.details["p_value"] < 0.01


def test_tp_pre_period_imbalance_warning_between_001_and_005() -> None:
    # Construct exact Welch t ~ 2.25 -> p ~ 0.025 (0.01 <= p < 0.05 -> WARNING, not CRITICAL)
    rng = np.random.default_rng(3)
    n = 200
    x_c = rng.normal(0.0, 1.0, size=n)
    x_c = (x_c - x_c.mean()) / x_c.std(ddof=1) * 10.0 + 50.0
    x_t = rng.normal(0.0, 1.0, size=n)
    x_t = (x_t - x_t.mean()) / x_t.std(ddof=1) * 10.0 + 52.25  # SE = 1.0, t = 2.25, p ~ 0.025
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "rev_pre": np.concatenate([x_c, x_t]),
            "rev_post": np.concatenate([x_c, x_t]) + rng.normal(0.0, 1.0, size=2 * n),
        }
    )
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PRE_PERIOD_IMBALANCE")[0]
    assert hit.severity is Severity.WARNING
    assert 0.01 <= hit.details["p_value"] < 0.05


def test_tp_pre_period_imbalance_on_binary_pre_metric() -> None:
    rng = np.random.default_rng(4)
    n = 250
    pre_c = rng.binomial(1, 0.20, size=n)
    pre_t = rng.binomial(1, 0.35, size=n)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "pre_conv": np.concatenate([pre_c, pre_t]),
            "post_conv": rng.binomial(1, 0.25, size=2 * n),
        }
    )
    report = check(df, group="variant", metric="post_conv", pre_metric="pre_conv", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PRE_PERIOD_IMBALANCE")[0]
    assert hit.severity is Severity.CRITICAL


def test_tp_pre_period_imbalance_on_ratio_metric() -> None:
    rng = np.random.default_rng(5)
    n = 200
    pre_c = rng.normal(10.0, 2.0, size=n)
    pre_t = rng.normal(12.0, 2.0, size=n)
    vis = rng.integers(5, 20, size=2 * n)
    ord_n = rng.binomial(vis, 0.2)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "pre_orders": np.concatenate([pre_c, pre_t]),
            "orders": ord_n,
            "visits": vis,
        }
    )
    report = check(df, group="variant", num="orders", den="visits", pre_metric="pre_orders", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)
    assert "CUPED_CONCLUSION_FLIP" not in finding_codes(report)
    assert "LORDS_PARADOX_DIVERGENCE" not in finding_codes(report)


def test_tp_pre_period_imbalance_with_unit_aggregation() -> None:
    rng = np.random.default_rng(6)
    rows = []
    for arm, mu in (("control", 50.0), ("treatment", 58.0)):
        for u in range(60):
            pre_u = float(rng.normal(mu, 6.0))
            for _ in range(4):
                rows.append(
                    {
                        "variant": arm,
                        "user_id": f"{arm[0]}_{u}",
                        "rev_pre": pre_u + float(rng.normal(0.0, 0.5)),
                        "rev_post": pre_u + float(rng.normal(0.0, 2.0)),
                    }
                )
    report = check(pd.DataFrame(rows), group="variant", metric="rev_post", pre_metric="rev_pre", unit="user_id", mode="ab", n_permutations=0)
    assert findings_by_code(report, "PRE_PERIOD_IMBALANCE")[0].severity is Severity.CRITICAL


def test_tp_cuped_flip_null_to_significant_via_variance_reduction() -> None:
    # Balanced pre_metric (zero pre diff), huge pre variance (sd=20), tiny residual noise (sd=1.0), small true lift=+0.8
    # Raw diff ~ +0.8 with SE ~ 1.6 -> raw p > 0.50; CUPED SE ~ 0.08 -> CUPED p < 1e-10!
    rng = np.random.default_rng(7)
    n = 300
    x_c = rng.normal(0.0, 1.0, size=n)
    x_c = (x_c - x_c.mean()) / x_c.std(ddof=1) * 20.0 + 100.0
    x_t = rng.normal(0.0, 1.0, size=n)
    x_t = (x_t - x_t.mean()) / x_t.std(ddof=1) * 20.0 + 100.0
    y_c = x_c + rng.normal(0.0, 1.0, size=n)
    y_t = x_t + 0.8 + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "rev_pre": np.concatenate([x_c, x_t]),
            "rev_post": np.concatenate([y_c, y_t]),
        }
    )
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" not in finding_codes(report)
    hit = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["raw_p_value"] >= 0.05
    assert hit.details["cuped_p_value"] < 0.01
    assert hit.details["variance_reduction_pct"] > 95.0


def test_tp_cuped_flip_significant_to_null_removes_spurious_baseline_lift() -> None:
    # Pre-period differs by +4, zero true treatment effect -> raw is significant, CUPED is null
    df = _make_pre_post_df(n_c=400, n_t=400, pre_mean_c=50.0, pre_mean_t=54.0, pre_sd=10.0, beta_pre=0.9, true_tau=0.0, noise_sd=3.0, seed=8)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0]
    assert hit.details["raw_p_value"] < 0.05
    assert hit.details["cuped_p_value"] >= 0.05


def test_tp_cuped_sign_flip_raw_positive_to_cuped_negative() -> None:
    # Baseline +6 in treatment, true treatment effect is -2.0 -> raw = +3.4 (sig +), CUPED = -2.0 (sig -)
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=56.0, pre_sd=8.0, beta_pre=0.9, true_tau=-2.0, noise_sd=2.0, seed=9)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0]
    assert hit.details["raw_diff"] > 0 and hit.details["raw_p_value"] < 0.05
    assert hit.details["cuped_diff"] < 0 and hit.details["cuped_p_value"] < 0.05


def test_tp_cuped_sign_flip_raw_negative_to_cuped_positive() -> None:
    # Baseline -6 in treatment, true treatment effect is +2.0 -> raw < 0 (sig), CUPED > 0 (sig)
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=56.0, pre_mean_t=50.0, pre_sd=8.0, beta_pre=0.9, true_tau=2.0, noise_sd=2.0, seed=10)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0]
    assert hit.details["raw_diff"] < 0 and hit.details["cuped_diff"] > 0


def test_tp_cuped_flip_with_strong_negative_correlation() -> None:
    # Negatively correlated pre_metric (e.g. pre-period latency predicting post-period engagement)
    rng = np.random.default_rng(11)
    n = 300
    x_c = rng.normal(0.0, 1.0, size=n)
    x_c = (x_c - x_c.mean()) / x_c.std(ddof=1) * 15.0 + 100.0
    x_t = rng.normal(0.0, 1.0, size=n)
    x_t = (x_t - x_t.mean()) / x_t.std(ddof=1) * 15.0 + 100.0
    y_c = 200.0 - 0.9 * x_c + rng.normal(0.0, 1.0, size=n)
    y_t = 200.0 - 0.9 * x_t + 0.7 + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "pre_latency": np.concatenate([x_c, x_t]),
            "post_score": np.concatenate([y_c, y_t]),
        }
    )
    report = check(df, group="variant", metric="post_score", pre_metric="pre_latency", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0]
    assert hit.details["correlation"] < -0.9
    assert hit.details["theta"] < 0
    assert hit.details["variance_reduction_pct"] > 80.0


def test_tp_cuped_flip_on_binary_post_metric_with_continuous_pre() -> None:
    rng = np.random.default_rng(12)
    n = 400
    x_c = rng.normal(0.0, 1.0, size=n)
    x_t = rng.normal(0.6, 1.0, size=n)  # baseline advantage in treatment
    # Probability driven entirely by x, zero true treatment effect
    p_c = 1.0 / (1.0 + np.exp(-2.5 * x_c))
    p_t = 1.0 / (1.0 + np.exp(-2.5 * x_t))
    y_c = rng.binomial(1, p_c)
    y_t = rng.binomial(1, p_t)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "pre_propensity": np.concatenate([x_c, x_t]),
            "converted": np.concatenate([y_c, y_t]),
        }
    )
    report = check(df, group="variant", metric="converted", pre_metric="pre_propensity", mode="ab", n_permutations=0)
    assert "CUPED_CONCLUSION_FLIP" in finding_codes(report)


def test_tp_cuped_flip_with_unit_repeated_rows() -> None:
    rng = np.random.default_rng(13)
    rows = []
    for arm, shift in (("control", 0.0), ("treatment", 4.5)):
        for u in range(100):
            pre_u = float(rng.normal(50.0 + shift, 8.0))
            post_u = 0.9 * pre_u + float(rng.normal(2.0, 1.5))
            for _ in range(3):
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "rev_pre": pre_u, "rev_post": post_u})
    report = check(pd.DataFrame(rows), group="variant", metric="rev_post", pre_metric="rev_pre", unit="user_id", mode="ab", n_permutations=0)
    assert "CUPED_CONCLUSION_FLIP" in finding_codes(report)


def test_tp_cuped_flip_with_custom_alpha_001() -> None:
    rng = np.random.default_rng(14)
    n = 300
    x_c = rng.normal(0.0, 1.0, size=n)
    x_c = (x_c - x_c.mean()) / x_c.std(ddof=1) * 15.0 + 50.0
    x_t = rng.normal(0.0, 1.0, size=n)
    x_t = (x_t - x_t.mean()) / x_t.std(ddof=1) * 15.0 + 50.0
    y_c = x_c + rng.normal(0.0, 1.0, size=n)
    y_t = x_t + 0.5 + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "rev_pre": np.concatenate([x_c, x_t]),
            "rev_post": np.concatenate([y_c, y_t]),
        }
    )
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", alpha=0.01, mode="ab", n_permutations=0)
    hit = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0]
    assert hit.details["raw_p_value"] >= 0.01 and hit.details["cuped_p_value"] < 0.01


def test_tp_cuped_flip_with_custom_alpha_010() -> None:
    rng = np.random.default_rng(15)
    n = 250
    x_c = rng.normal(0.0, 1.0, size=n)
    x_c = (x_c - x_c.mean()) / x_c.std(ddof=1) * 12.0 + 50.0
    x_t = rng.normal(0.0, 1.0, size=n)
    x_t = (x_t - x_t.mean()) / x_t.std(ddof=1) * 12.0 + 50.0
    y_c = x_c + rng.normal(0.0, 1.0, size=n)
    y_t = x_t + 0.25 + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "rev_pre": np.concatenate([x_c, x_t]),
            "rev_post": np.concatenate([y_c, y_t]),
        }
    )
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", alpha=0.10, mode="ab", n_permutations=0)
    hit = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0]
    assert hit.details["raw_p_value"] >= 0.10 and hit.details["cuped_p_value"] < 0.10


def test_tp_lords_paradox_classic_cafeteria_zero_gain_positive_ancova() -> None:
    # Classic Lord (1967): both groups stable around own baseline (Y_i = mu_g + 0.5*(X_i - mu_g) + eps)
    # => change-score diff = 0 (p > 0.3), while ANCOVA diff = 0.5 * (mu_t - mu_c) > 0 (p < 1e-6)!
    rng = np.random.default_rng(16)
    n = 300
    x_c = rng.normal(130.0, 10.0, size=n)
    x_t = rng.normal(160.0, 10.0, size=n)
    y_c = 130.0 + 0.5 * (x_c - 130.0) + rng.normal(0.0, 5.0, size=n)
    y_t = 160.0 + 0.5 * (x_t - 160.0) + rng.normal(0.0, 5.0, size=n)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "w_pre": np.concatenate([x_c, x_t]),
            "w_post": np.concatenate([y_c, y_t]),
        }
    )
    report = check(df, group="variant", metric="w_post", pre_metric="w_pre", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "LORDS_PARADOX_DIVERGENCE")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["change_score_p"] >= 0.10
    assert hit.details["ancova_p"] < 0.001
    assert hit.details["ancova_diff"] > 10.0


def test_tp_lords_paradox_reverse_zero_ancova_significant_change_score() -> None:
    # Pure regression toward common mean: Y = 0.4 * X + eps (same DGP for both arms, zero ANCOVA effect!)
    # Treatment starts higher (X_t = 60, X_c = 50) -> change-score is strongly negative (-6, p<1e-6) while ANCOVA ~ 0!
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=60.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=3.0, seed=17)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "LORDS_PARADOX_DIVERGENCE")[0]
    assert hit.details["change_score_diff"] < -4.0 and hit.details["change_score_p"] < 0.001
    assert hit.details["ancova_p"] >= 0.10


def test_tp_lords_paradox_opposite_signs_change_neg_ancova_pos() -> None:
    # Y = 0.4 * X + 2.5 * T + eps, Delta_X = +10 -> ANCOVA = +2.5 (>0, sig), Change-score = 2.5 - 0.6*10 = -3.5 (<0, sig)!
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=60.0, pre_sd=8.0, beta_pre=0.4, true_tau=2.5, noise_sd=2.5, seed=18)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "LORDS_PARADOX_DIVERGENCE")[0]
    assert hit.details["change_score_diff"] < 0 and hit.details["change_score_p"] < 0.01
    assert hit.details["ancova_diff"] > 0 and hit.details["ancova_p"] < 0.01


def test_tp_lords_paradox_opposite_signs_change_pos_ancova_neg() -> None:
    # Y = 0.4 * X - 2.5 * T + eps, Delta_X = -10 -> ANCOVA = -2.5 (<0, sig), Change-score = -2.5 + 0.6*10 = +3.5 (>0, sig)!
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=60.0, pre_mean_t=50.0, pre_sd=8.0, beta_pre=0.4, true_tau=-2.5, noise_sd=2.5, seed=19)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "LORDS_PARADOX_DIVERGENCE")[0]
    assert hit.details["change_score_diff"] > 0 and hit.details["ancova_diff"] < 0


def test_tp_lords_paradox_negative_smd_pre() -> None:
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=65.0, pre_mean_t=55.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=3.0, seed=20)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "LORDS_PARADOX_DIVERGENCE")[0]
    assert hit.details["smd_pre"] < -0.5
    assert hit.details["change_score_diff"] > 0


def test_tp_lords_paradox_fires_in_moderate_smd_band_without_rtm() -> None:
    # 0.15 <= |smd_pre| < 0.50 triggers LORDS_PARADOX_DIVERGENCE but NOT REGRESSION_TO_THE_MEAN (which needs >= 0.50)
    df = _make_pre_post_df(n_c=400, n_t=400, pre_mean_c=50.0, pre_mean_t=53.0, pre_sd=10.0, beta_pre=0.3, true_tau=1.2, noise_sd=2.0, seed=210)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    codes = finding_codes(report)
    assert "LORDS_PARADOX_DIVERGENCE" in codes
    assert "REGRESSION_TO_THE_MEAN" not in codes
    hit = findings_by_code(report, "LORDS_PARADOX_DIVERGENCE")[0]
    assert 0.15 <= abs(hit.details["smd_pre"]) < 0.50


def test_tp_lords_paradox_with_unit_aggregation() -> None:
    rng = np.random.default_rng(22)
    rows = []
    for arm, mu in (("control", 50.0), ("treatment", 60.0)):
        for u in range(100):
            x_u = float(rng.normal(mu, 8.0))
            y_u = 0.4 * x_u + (2.5 if arm == "treatment" else 0.0) + float(rng.normal(0.0, 2.0))
            for _ in range(3):
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "rev_pre": x_u, "rev_post": y_u})
    report = check(pd.DataFrame(rows), group="variant", metric="rev_post", pre_metric="rev_pre", unit="user_id", mode="observational", n_permutations=0)
    assert "LORDS_PARADOX_DIVERGENCE" in finding_codes(report)


def test_tp_all_three_pre_metric_findings_cooccur() -> None:
    # Delta_X = +8 -> PRE_PERIOD_IMBALANCE (CRITICAL)
    # beta_pre = 0.4, true_tau = 0.0 -> raw diff ~ +3.2 (sig), CUPED ~ 0 (null) -> CUPED_CONCLUSION_FLIP
    # change-score = -4.8 (sig -), ANCOVA ~ 0 (null) -> LORDS_PARADOX_DIVERGENCE
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=23)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    codes = finding_codes(report)
    assert {"PRE_PERIOD_IMBALANCE", "CUPED_CONCLUSION_FLIP", "LORDS_PARADOX_DIVERGENCE"}.issubset(codes)


def test_tp_pre_period_imbalance_active_in_observational_mode() -> None:
    df = _make_pre_post_df(pre_mean_c=50.0, pre_mean_t=56.0, pre_sd=8.0, seed=24)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    assert findings_by_code(report, "PRE_PERIOD_IMBALANCE")[0].severity is Severity.CRITICAL


def test_tp_lords_paradox_amplifying_slope_greater_than_one() -> None:
    # Compounding growth regime: Y = 1.8 * X - 3.0 * T + eps, Delta_X = +8
    # ANCOVA = -3.0 (< 0, sig), while Change-score = -3.0 + 0.8 * 8 = +3.4 (> 0, sig)!
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=1.8, true_tau=-3.0, noise_sd=2.5, seed=25)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    hit = findings_by_code(report, "LORDS_PARADOX_DIVERGENCE")[0]
    assert hit.details["change_score_diff"] > 0 and hit.details["ancova_diff"] < 0


# =============================================================================
# 2. TRUE-NEGATIVE & BOUNDARY ANTI-FALSE-POSITIVE REGIMES (20 tests)
# =============================================================================


def test_tn_balanced_pre_and_null_effect_passes_cleanly() -> None:
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=50.0, beta_pre=0.8, true_tau=0.0, noise_sd=3.0, seed=31)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    codes = finding_codes(report)
    assert "PRE_PERIOD_IMBALANCE" not in codes
    assert "CUPED_CONCLUSION_FLIP" not in codes
    assert "LORDS_PARADOX_DIVERGENCE" not in codes
    assert "pre_metric" in report.passed_checks
    assert report.verdict == "LOOKS_SOUND"


def test_tn_balanced_pre_and_strong_true_effect_no_cuped_flip() -> None:
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=50.0, beta_pre=0.8, true_tau=6.0, noise_sd=3.0, seed=32)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "CUPED_CONCLUSION_FLIP" not in finding_codes(report)
    assert "LORDS_PARADOX_DIVERGENCE" not in finding_codes(report)
    assert "pre_metric" in report.passed_checks


def test_tn_balanced_baseline_below_smd_015_never_triggers_lords() -> None:
    # Even with beta_pre=0.1, exact identical pre means -> smd_pre = 0 < 0.15 -> no Lord's Paradox
    rng = np.random.default_rng(33)
    n = 250
    x = rng.normal(50.0, 10.0, size=n)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "rev_pre": np.concatenate([x, x]),
            "rev_post": np.concatenate([0.1 * x + rng.normal(0.0, 2.0, n), 0.1 * x + 3.0 + rng.normal(0.0, 2.0, n)]),
        }
    )
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    assert "LORDS_PARADOX_DIVERGENCE" not in finding_codes(report)


def test_tn_parallel_growth_beta_one_no_lords_even_under_large_imbalance() -> None:
    # When beta_pre == 1.0, change-score == ANCOVA exactly! No Lord's Paradox despite huge baseline gap.
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=62.0, pre_sd=8.0, beta_pre=1.0, true_tau=3.0, noise_sd=2.0, seed=34)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)
    assert "LORDS_PARADOX_DIVERGENCE" not in finding_codes(report)


def test_tn_fewer_than_10_control_rows_returns_empty() -> None:
    df = _make_pre_post_df(n_c=9, n_t=50, pre_mean_c=10.0, pre_mean_t=90.0, seed=35)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="rev_post")
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    assert run_pre_metric_check(df_c, df_t, "rev_pre", spec, _make_overall(df_c, df_t, spec)) == []


def test_tn_fewer_than_10_treatment_rows_returns_empty() -> None:
    df = _make_pre_post_df(n_c=50, n_t=9, pre_mean_c=10.0, pre_mean_t=90.0, seed=36)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="rev_post")
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    assert run_pre_metric_check(df_c, df_t, "rev_pre", spec, _make_overall(df_c, df_t, spec)) == []


def test_tn_between_10_and_14_rows_runs_placebo_but_skips_cuped_and_lords() -> None:
    df = _make_pre_post_df(n_c=12, n_t=12, pre_mean_c=50.0, pre_mean_t=75.0, pre_sd=5.0, beta_pre=0.2, true_tau=0.0, noise_sd=1.0, seed=37)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="rev_post")
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hits = run_pre_metric_check(df_c, df_t, "rev_pre", spec, _make_overall(df_c, df_t, spec))
    codes = {h.code for h in hits}
    assert "PRE_PERIOD_IMBALANCE" in codes
    assert "CUPED_CONCLUSION_FLIP" not in codes
    assert "LORDS_PARADOX_DIVERGENCE" not in codes


def test_tn_ratio_metric_clean_pre_skips_cuped_and_lords_without_error() -> None:
    rng = np.random.default_rng(38)
    n = 150
    vis = rng.integers(5, 20, size=2 * n)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "pre_kpi": rng.normal(10.0, 2.0, size=2 * n),
            "orders": rng.binomial(vis, 0.25),
            "visits": vis,
        }
    )
    report = check(df, group="variant", num="orders", den="visits", pre_metric="pre_kpi", mode="ab", n_permutations=0)
    assert "pre_metric" in report.passed_checks
    assert "CUPED_CONCLUSION_FLIP" not in finding_codes(report)


def test_tn_constant_pre_metric_skips_cuped_and_lords_safely() -> None:
    rng = np.random.default_rng(39)
    n = 100
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "rev_pre": np.full(2 * n, 50.0),
            "rev_post": rng.normal(10.0, 2.0, size=2 * n),
        }
    )
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "CUPED_CONCLUSION_FLIP" not in finding_codes(report)
    assert "LORDS_PARADOX_DIVERGENCE" not in finding_codes(report)


def test_tn_constant_post_metric_skips_cuped_and_lords_safely() -> None:
    rng = np.random.default_rng(40)
    n = 100
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "rev_pre": rng.normal(50.0, 5.0, size=2 * n),
            "rev_post": np.full(2 * n, 12.0),
        }
    )
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "CUPED_CONCLUSION_FLIP" not in finding_codes(report)


def test_tn_zero_correlation_pre_post_no_cuped_flip() -> None:
    df = _make_pre_post_df(n_c=250, n_t=250, pre_mean_c=50.0, pre_mean_t=50.0, beta_pre=0.0, true_tau=2.0, noise_sd=3.0, seed=41)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "CUPED_CONCLUSION_FLIP" not in finding_codes(report)


def test_tn_opposite_sign_raw_vs_cuped_both_nonsignificant_no_flip() -> None:
    # Raw diff tiny positive (p > 0.5), CUPED diff tiny negative (p > 0.5) -> neither significant -> no flip
    rng = np.random.default_rng(42)
    n = 100
    x_c = rng.normal(50.0, 5.0, size=n)
    x_t = rng.normal(50.5, 5.0, size=n)
    y_c = 0.8 * x_c + rng.normal(0.0, 6.0, size=n)
    y_t = 0.8 * x_t - 0.1 + rng.normal(0.0, 6.0, size=n)
    df = pd.DataFrame({"variant": ["control"] * n + ["treatment"] * n, "rev_pre": np.concatenate([x_c, x_t]), "rev_post": np.concatenate([y_c, y_t])})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="rev_post")
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    ov = _make_overall(df_c, df_t, spec)
    assert ov.p_value >= 0.05
    hits = run_pre_metric_check(df_c, df_t, "rev_pre", spec, ov)
    assert all(h.code != "CUPED_CONCLUSION_FLIP" for h in hits)


def test_tn_opposite_sign_change_vs_ancova_both_nonsignificant_no_lords() -> None:
    rng = np.random.default_rng(43)
    n = 60
    x_c = rng.normal(50.0, 10.0, size=n)
    x_t = rng.normal(53.0, 10.0, size=n)  # SMD ~ 0.30
    y_c = 0.8 * x_c + rng.normal(0.0, 15.0, size=n)
    y_t = 0.8 * x_t + 0.3 + rng.normal(0.0, 15.0, size=n)
    df = pd.DataFrame({"variant": ["control"] * n + ["treatment"] * n, "rev_pre": np.concatenate([x_c, x_t]), "rev_post": np.concatenate([y_c, y_t])})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="rev_post")
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hits = run_pre_metric_check(df_c, df_t, "rev_pre", spec, _make_overall(df_c, df_t, spec))
    assert all(h.code != "LORDS_PARADOX_DIVERGENCE" for h in hits)


def test_tn_lords_sig_diverge_suppressed_when_max_p_below_010() -> None:
    # Same sign, one p < 0.05 and the other p ~ 0.07 (< 0.10) -> does NOT trigger sig_diverge
    rng = np.random.default_rng(44)
    n = 200
    x_c = rng.normal(0.0, 1.0, size=n)
    x_c = (x_c - x_c.mean()) / x_c.std(ddof=1) * 5.0 + 50.0
    x_t = rng.normal(0.0, 1.0, size=n)
    x_t = (x_t - x_t.mean()) / x_t.std(ddof=1) * 5.0 + 51.0  # SMD = 0.20
    eps_c = rng.normal(0.0, 1.0, size=n)
    eps_c = (eps_c - eps_c.mean()) / eps_c.std(ddof=1) * 5.0
    eps_t = rng.normal(0.0, 1.0, size=n)
    eps_t = (eps_t - eps_t.mean()) / eps_t.std(ddof=1) * 5.0
    # beta_pre = 0.85, tau = 1.05 => ancova = 1.05 (SE~0.50, p~0.036), change_score = 1.05 - 0.15 = 0.90 (SE~0.50, p~0.073)
    y_c = 0.85 * x_c + eps_c
    y_t = 0.85 * x_t + 1.05 + eps_t
    df = pd.DataFrame({"variant": ["control"] * n + ["treatment"] * n, "rev_pre": np.concatenate([x_c, x_t]), "rev_post": np.concatenate([y_c, y_t])})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="rev_post")
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hits = run_pre_metric_check(df_c, df_t, "rev_pre", spec, _make_overall(df_c, df_t, spec))
    assert all(h.code != "LORDS_PARADOX_DIVERGENCE" for h in hits)


def test_tn_lords_sig_diverge_suppressed_when_estimate_gap_small_relative_to_se() -> None:
    # Same sign, p_anc < 0.05, p_chg >= 0.10, but |chg - anc| <= 1.5 * max(se) -> no trigger
    rng = np.random.default_rng(45)
    n = 200
    x_c = rng.normal(0.0, 1.0, size=n)
    x_c = (x_c - x_c.mean()) / x_c.std(ddof=1) * 5.0 + 50.0
    x_t = rng.normal(0.0, 1.0, size=n)
    x_t = (x_t - x_t.mean()) / x_t.std(ddof=1) * 5.0 + 51.0  # SMD = 0.20, Delta_X = 1.0
    eps_c = rng.normal(0.0, 1.0, size=n)
    eps_c = (eps_c - eps_c.mean()) / eps_c.std(ddof=1) * 5.0
    eps_t = rng.normal(0.0, 1.0, size=n)
    eps_t = (eps_t - eps_t.mean()) / eps_t.std(ddof=1) * 5.0
    # beta_pre = 0.75 => |chg - anc| = 0.25, while SE ~ 0.50 => 0.25 <= 1.5 * 0.50 = 0.75
    y_c = 0.75 * x_c + eps_c
    y_t = 0.75 * x_t + 1.02 + eps_t
    df = pd.DataFrame({"variant": ["control"] * n + ["treatment"] * n, "rev_pre": np.concatenate([x_c, x_t]), "rev_post": np.concatenate([y_c, y_t])})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="rev_post")
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hits = run_pre_metric_check(df_c, df_t, "rev_pre", spec, _make_overall(df_c, df_t, spec))
    assert all(h.code != "LORDS_PARADOX_DIVERGENCE" for h in hits)


def test_tn_pre_period_p_just_above_005_no_imbalance_alert() -> None:
    rng = np.random.default_rng(46)
    n = 200
    x_c = rng.normal(0.0, 1.0, size=n)
    x_c = (x_c - x_c.mean()) / x_c.std(ddof=1) * 10.0 + 50.0
    x_t = rng.normal(0.0, 1.0, size=n)
    x_t = (x_t - x_t.mean()) / x_t.std(ddof=1) * 10.0 + 51.70  # SE=1.0, t=1.70 -> p~0.09
    df = pd.DataFrame({"variant": ["control"] * n + ["treatment"] * n, "rev_pre": np.concatenate([x_c, x_t]), "rev_post": np.concatenate([x_c, x_t])})
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" not in finding_codes(report)


def test_tn_pre_period_p_003_is_warning_not_critical() -> None:
    rng = np.random.default_rng(47)
    n = 200
    x_c = rng.normal(0.0, 1.0, size=n)
    x_c = (x_c - x_c.mean()) / x_c.std(ddof=1) * 10.0 + 50.0
    x_t = rng.normal(0.0, 1.0, size=n)
    x_t = (x_t - x_t.mean()) / x_t.std(ddof=1) * 10.0 + 52.15  # SE=1.0, t=2.15 -> p~0.032
    df = pd.DataFrame({"variant": ["control"] * n + ["treatment"] * n, "rev_pre": np.concatenate([x_c, x_t]), "rev_post": np.concatenate([x_c, x_t]) + rng.normal(0.0, 1.0, 2 * n)})
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PRE_PERIOD_IMBALANCE")[0]
    assert hit.severity is Severity.WARNING
    assert not report.has_critical


def test_tn_identical_pre_and_post_metric_handled_without_runtime_warning() -> None:
    rng = np.random.default_rng(48)
    n = 150
    x = rng.normal(50.0, 10.0, size=2 * n)
    df = pd.DataFrame({"variant": ["control"] * n + ["treatment"] * n, "rev_pre": x, "rev_post": x.copy()})
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)


def test_tn_unit_aggregation_below_10_units_returns_empty() -> None:
    rng = np.random.default_rng(49)
    rows = []
    for arm, mu in (("control", 10.0), ("treatment", 90.0)):
        for u in range(8):
            for _ in range(10):
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "rev_pre": float(rng.normal(mu, 1.0)), "rev_post": float(rng.normal(mu, 1.0))})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="rev_post", unit="user_id")
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    assert run_pre_metric_check(df_c, df_t, "rev_pre", spec, _make_overall(df_c, df_t, spec)) == []


def test_tn_unit_aggregation_12_units_runs_placebo_skips_cuped() -> None:
    rng = np.random.default_rng(50)
    rows = []
    for arm, mu in (("control", 50.0), ("treatment", 75.0)):
        for u in range(12):
            for _ in range(4):
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "rev_pre": float(rng.normal(mu, 3.0)), "rev_post": float(rng.normal(0.5 * mu, 2.0))})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="rev_post", unit="user_id")
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hits = run_pre_metric_check(df_c, df_t, "rev_pre", spec, _make_overall(df_c, df_t, spec))
    codes = {h.code for h in hits}
    assert "PRE_PERIOD_IMBALANCE" in codes
    assert "CUPED_CONCLUSION_FLIP" not in codes


# =============================================================================
# 3. MATHEMATICAL INVARIANTS & EXACT NUMERICAL CROSS-CHECKS (20 tests)
# =============================================================================


def test_math_cuped_point_estimate_exact_algebraic_identity() -> None:
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=55.0, pre_sd=10.0, beta_pre=0.9, true_tau=0.0, noise_sd=3.0, seed=101)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    d = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0].details
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    raw_y_diff = dt["rev_post"].mean() - dc["rev_post"].mean()
    raw_x_diff = dt["rev_pre"].mean() - dc["rev_pre"].mean()
    assert d["cuped_diff"] == pytest.approx(raw_y_diff - d["theta"] * raw_x_diff, rel=1e-12, abs=1e-12)


def test_math_cuped_theta_exact_cov_over_var() -> None:
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=55.0, pre_sd=10.0, beta_pre=0.9, true_tau=0.0, noise_sd=3.0, seed=102)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    d = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0].details
    x = df["rev_pre"].to_numpy()
    y = df["rev_post"].to_numpy()
    expected_theta = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))
    assert d["theta"] == pytest.approx(expected_theta, rel=1e-12)


def test_math_cuped_variance_reduction_equals_100_r_squared() -> None:
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=55.0, pre_sd=10.0, beta_pre=0.9, true_tau=0.0, noise_sd=3.0, seed=103)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    d = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0].details
    assert 0.0 <= d["variance_reduction_pct"] <= 100.0
    assert d["variance_reduction_pct"] == pytest.approx(100.0 * d["correlation"] ** 2, rel=1e-12)


def test_math_cuped_correlation_bounds_and_theta_sign_match() -> None:
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=55.0, pre_sd=10.0, beta_pre=-0.8, true_tau=0.0, noise_sd=3.0, seed=104)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    d = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0].details
    assert -1.0 <= d["correlation"] <= 1.0
    assert np.sign(d["correlation"]) == np.sign(d["theta"])


def test_math_cuped_pooled_variance_reduction_exact() -> None:
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=54.0, pre_sd=10.0, beta_pre=0.85, true_tau=0.0, noise_sd=3.0, seed=105)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    d = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0].details
    x = df["rev_pre"].to_numpy()
    y = df["rev_post"].to_numpy()
    y_cuped = y - d["theta"] * (x - np.mean(x))
    empirical_red = 100.0 * (1.0 - float(np.var(y_cuped, ddof=1)) / float(np.var(y, ddof=1)))
    assert empirical_red == pytest.approx(d["variance_reduction_pct"], rel=1e-10)


def test_math_cuped_ci_brackets_point_estimate() -> None:
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=55.0, pre_sd=10.0, beta_pre=0.9, true_tau=0.0, noise_sd=3.0, seed=106)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    d = findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0].details
    assert d["cuped_ci_low"] < d["cuped_diff"] < d["cuped_ci_high"]


def test_math_lords_paradox_exact_ancova_minus_change_score_identity() -> None:
    # Exact Frisch-Waugh-Lovell algebraic identity:
    # ancova_diff - change_score_diff == (1 - b2_ols) * (X_bar_t - X_bar_c)
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=60.0, pre_sd=8.0, beta_pre=0.4, true_tau=2.5, noise_sd=2.5, seed=107)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    d = findings_by_code(report, "LORDS_PARADOX_DIVERGENCE")[0].details

    x = df["rev_pre"].to_numpy()
    y = df["rev_post"].to_numpy()
    t = (df["variant"] == "treatment").astype(float).to_numpy()
    X = np.column_stack([np.ones(len(y)), t, x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    b2_ols = float(beta[2])
    dx = float(x[t == 1].mean() - x[t == 0].mean())
    assert (d["ancova_diff"] - d["change_score_diff"]) == pytest.approx((1.0 - b2_ols) * dx, rel=1e-10, abs=1e-10)


def test_math_fit_ancova_hc1_matches_manual_sandwich_exact() -> None:
    rng = np.random.default_rng(108)
    n = 200
    t = np.concatenate([np.zeros(100), np.ones(100)])
    x = rng.normal(10.0, 3.0, size=n) + 2.0 * t
    # Heteroskedastic errors (larger variance in treatment)
    eps = rng.normal(0.0, 1.0, size=n) * (1.0 + 2.0 * t)
    y = 3.0 + 1.5 * t + 0.7 * x + eps

    b1, se1, p1 = _fit_ancova_hc1(y, t, x)
    X = np.column_stack([np.ones(n), t, x])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    e = y - X @ beta
    cov_hc1 = (n / (n - 3)) * (xtx_inv @ ((X * (e[:, None] ** 2)).T @ X) @ xtx_inv)
    expected_se = math.sqrt(cov_hc1[1, 1])
    assert b1 == pytest.approx(float(beta[1]), rel=1e-12)
    assert se1 == pytest.approx(expected_se, rel=1e-12)
    assert 0.0 <= p1 <= 1.0


def test_math_fit_ancova_hc1_matches_raw_diff_when_x_orthogonal_to_t() -> None:
    rng = np.random.default_rng(109)
    n_arm = 150
    x_arm = rng.normal(0.0, 5.0, size=n_arm)
    x = np.concatenate([x_arm, x_arm])  # exact same X distribution in both arms -> mean(X_t) == mean(X_c)
    t = np.concatenate([np.zeros(n_arm), np.ones(n_arm)])
    y = 2.0 * t + 0.6 * x + rng.normal(0.0, 1.0, size=2 * n_arm)
    b1, _, _ = _fit_ancova_hc1(y, t, x)
    raw_diff = float(y[t == 1].mean() - y[t == 0].mean())
    assert b1 == pytest.approx(raw_diff, abs=1e-12)


def test_math_lords_smd_pre_matches_compute_smd_exact() -> None:
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=60.0, pre_sd=8.0, beta_pre=0.4, true_tau=2.5, noise_sd=2.5, seed=110)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    d = findings_by_code(report, "LORDS_PARADOX_DIVERGENCE")[0].details
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    expected_smd = compute_smd(dc["rev_pre"].to_numpy(), dt["rev_pre"].to_numpy())
    assert d["smd_pre"] == pytest.approx(expected_smd, rel=1e-12)


def test_math_pre_period_imbalance_matches_welch_t_test_exact() -> None:
    df = _make_pre_post_df(n_c=250, n_t=250, pre_mean_c=50.0, pre_mean_t=54.0, pre_sd=9.0, seed=111)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    d = findings_by_code(report, "PRE_PERIOD_IMBALANCE")[0].details
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    wt = welch_t_test(dc["rev_pre"].to_numpy(), dt["rev_pre"].to_numpy())
    assert d["control_mean"] == pytest.approx(wt.control_value, rel=1e-12)
    assert d["treatment_mean"] == pytest.approx(wt.treatment_value, rel=1e-12)
    assert d["abs_diff"] == pytest.approx(d["treatment_mean"] - d["control_mean"], abs=1e-12)
    assert d["p_value"] == pytest.approx(wt.p_value, rel=1e-12)


def test_math_pre_shift_invariance_cuped_and_ancova() -> None:
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=112)
    df_shift = df.assign(rev_pre=df["rev_pre"] + 5000.0)
    r1 = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    r2 = check(df_shift, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    c1 = findings_by_code(r1, "CUPED_CONCLUSION_FLIP")[0].details
    c2 = findings_by_code(r2, "CUPED_CONCLUSION_FLIP")[0].details
    assert c1["theta"] == pytest.approx(c2["theta"], rel=1e-10)
    assert c1["cuped_diff"] == pytest.approx(c2["cuped_diff"], rel=1e-10, abs=1e-10)
    assert c1["correlation"] == pytest.approx(c2["correlation"], rel=1e-10)
    l1 = findings_by_code(r1, "LORDS_PARADOX_DIVERGENCE")[0].details
    l2 = findings_by_code(r2, "LORDS_PARADOX_DIVERGENCE")[0].details
    assert l1["ancova_diff"] == pytest.approx(l2["ancova_diff"], rel=1e-10, abs=1e-10)


def test_math_equal_shift_invariance_for_change_score() -> None:
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=2.5, noise_sd=2.5, seed=113)
    df_shift = df.assign(rev_pre=df["rev_pre"] + 1000.0, rev_post=df["rev_post"] + 1000.0)
    l1 = findings_by_code(check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0), "LORDS_PARADOX_DIVERGENCE")[0].details
    l2 = findings_by_code(check(df_shift, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0), "LORDS_PARADOX_DIVERGENCE")[0].details
    assert l1["change_score_diff"] == pytest.approx(l2["change_score_diff"], rel=1e-10, abs=1e-10)
    assert l1["ancova_diff"] == pytest.approx(l2["ancova_diff"], rel=1e-10, abs=1e-10)


def test_math_joint_scale_equivariance() -> None:
    k = 7.5
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=114)
    df_scaled = df.assign(rev_pre=df["rev_pre"] * k, rev_post=df["rev_post"] * k)
    r1 = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    r2 = check(df_scaled, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    c1, c2 = findings_by_code(r1, "CUPED_CONCLUSION_FLIP")[0].details, findings_by_code(r2, "CUPED_CONCLUSION_FLIP")[0].details
    assert c2["cuped_diff"] == pytest.approx(k * c1["cuped_diff"], rel=1e-10, abs=1e-10)
    assert c2["theta"] == pytest.approx(c1["theta"], rel=1e-10)
    assert c2["cuped_p_value"] == pytest.approx(c1["cuped_p_value"], rel=1e-10)
    l1, l2 = findings_by_code(r1, "LORDS_PARADOX_DIVERGENCE")[0].details, findings_by_code(r2, "LORDS_PARADOX_DIVERGENCE")[0].details
    assert l2["smd_pre"] == pytest.approx(l1["smd_pre"], rel=1e-12)
    assert l2["ancova_diff"] == pytest.approx(k * l1["ancova_diff"], rel=1e-10, abs=1e-10)


def test_math_pre_only_scale_scales_theta_inversely_and_preserves_cuped_diff() -> None:
    k = 10.0
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=55.0, pre_sd=8.0, beta_pre=0.9, true_tau=0.0, noise_sd=2.5, seed=115)
    df_pre_scaled = df.assign(rev_pre=df["rev_pre"] * k)
    r1 = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    r2 = check(df_pre_scaled, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    c1 = findings_by_code(r1, "CUPED_CONCLUSION_FLIP")[0].details
    c2 = findings_by_code(r2, "CUPED_CONCLUSION_FLIP")[0].details
    assert c2["theta"] == pytest.approx(c1["theta"] / k, rel=1e-12)
    assert c2["cuped_diff"] == pytest.approx(c1["cuped_diff"], rel=1e-10, abs=1e-10)
    assert c2["cuped_p_value"] == pytest.approx(c1["cuped_p_value"], rel=1e-10)


def test_math_row_shuffle_invariance() -> None:
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=116)
    df_shuf = df.sample(frac=1.0, random_state=777).reset_index(drop=True)
    r1 = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    r2 = check(df_shuf, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert finding_codes(r1) == finding_codes(r2)
    for code in ("PRE_PERIOD_IMBALANCE", "CUPED_CONCLUSION_FLIP", "LORDS_PARADOX_DIVERGENCE"):
        d1, d2 = findings_by_code(r1, code)[0].details, findings_by_code(r2, code)[0].details
        for k, v in d1.items():
            if isinstance(v, float):
                assert d2[k] == pytest.approx(v, rel=1e-11, abs=1e-11)


def test_math_determinism_repeated_calls() -> None:
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=117)
    j1 = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0).to_json()
    assert j1 == j2


def test_math_pre_metric_excluded_from_candidate_dims_and_mix_shifts() -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=54.0, seed=118)
    df["region"] = np.tile(["east", "west"], 200)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert all(bd.dimension != "rev_pre" for bd in report.mix_shifts)


def test_math_arm_swap_antisymmetry_preserves_p_values_and_negates_diffs() -> None:
    df = _make_pre_post_df(n_c=300, n_t=300, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=119)
    r1 = check(df, group="variant", control="control", treatment="treatment", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    r2 = check(df, group="variant", control="treatment", treatment="control", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    p1, p2 = findings_by_code(r1, "PRE_PERIOD_IMBALANCE")[0].details, findings_by_code(r2, "PRE_PERIOD_IMBALANCE")[0].details
    assert p1["abs_diff"] == pytest.approx(-p2["abs_diff"], abs=1e-12)
    assert p1["p_value"] == pytest.approx(p2["p_value"], rel=1e-12)
    c1, c2 = findings_by_code(r1, "CUPED_CONCLUSION_FLIP")[0].details, findings_by_code(r2, "CUPED_CONCLUSION_FLIP")[0].details
    assert c1["cuped_diff"] == pytest.approx(-c2["cuped_diff"], abs=1e-12)
    assert c1["theta"] == pytest.approx(c2["theta"], rel=1e-12)
    l1, l2 = findings_by_code(r1, "LORDS_PARADOX_DIVERGENCE")[0].details, findings_by_code(r2, "LORDS_PARADOX_DIVERGENCE")[0].details
    assert l1["smd_pre"] == pytest.approx(-l2["smd_pre"], abs=1e-12)
    assert l1["change_score_diff"] == pytest.approx(-l2["change_score_diff"], abs=1e-12)
    assert l1["ancova_diff"] == pytest.approx(-l2["ancova_diff"], abs=1e-11)


def test_math_exact_details_schemas_all_three_codes() -> None:
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=120)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert set(findings_by_code(report, "PRE_PERIOD_IMBALANCE")[0].details.keys()) == {
        "pre_metric",
        "control_mean",
        "treatment_mean",
        "abs_diff",
        "p_value",
    }
    assert set(findings_by_code(report, "CUPED_CONCLUSION_FLIP")[0].details.keys()) == {
        "pre_metric",
        "correlation",
        "variance_reduction_pct",
        "theta",
        "raw_diff",
        "raw_p_value",
        "cuped_diff",
        "cuped_p_value",
        "cuped_ci_low",
        "cuped_ci_high",
    }
    assert set(findings_by_code(report, "LORDS_PARADOX_DIVERGENCE")[0].details.keys()) == {
        "pre_metric",
        "smd_pre",
        "change_score_diff",
        "change_score_p",
        "ancova_diff",
        "ancova_se",
        "ancova_p",
    }


# =============================================================================
# 4. DIRTY / HOSTILE DATA RESILIENCE (18 tests)
# =============================================================================


def test_dirty_partial_nan_in_pre_metric_handled_safely() -> None:
    df = _make_pre_post_df(n_c=250, n_t=250, pre_mean_c=50.0, pre_mean_t=56.0, seed=301)
    df.loc[df.index[::5], "rev_pre"] = np.nan
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_all_nan_pre_metric_no_crash_or_warning() -> None:
    df = _make_pre_post_df(n_c=100, n_t=100, seed=302)
    df["rev_pre"] = np.nan
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PRE_PERIOD_IMBALANCE" not in finding_codes(report)


def test_dirty_inf_in_pre_metric_cleaned_without_warning() -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=303)
    df.loc[0, "rev_pre"] = float("inf")
    df.loc[1, "rev_pre"] = float("-inf")
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert any("infinite" in w.lower() for w in report.warnings_meta)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_currency_strings_in_pre_metric() -> None:
    df = _make_pre_post_df(n_c=250, n_t=250, pre_mean_c=50.0, pre_mean_t=56.0, seed=304)
    df["rev_pre"] = df["rev_pre"].map(lambda v: f"${v:,.2f}" if v >= 0 else f"-${abs(v):,.2f}")
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)
    assert any("currency" in w.lower() for w in report.warnings_meta)


def test_dirty_percentage_strings_in_pre_metric() -> None:
    df = _make_pre_post_df(n_c=250, n_t=250, pre_mean_c=15.0, pre_mean_t=22.0, pre_sd=4.0, seed=305)
    df["rev_pre"] = df["rev_pre"].map(lambda v: f"{v:.2f}%")
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)
    assert any("percentage" in w.lower() for w in report.warnings_meta)


def test_dirty_commas_and_missing_tokens_in_pre_metric() -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=1000.0, pre_mean_t=1200.0, pre_sd=100.0, seed=306)
    s = df["rev_pre"].map(lambda v: f"{v:,.2f}").astype(object)
    s.iloc[0], s.iloc[1], s.iloc[2] = "NA", "null", "-"
    df["rev_pre"] = s
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_boolean_text_in_pre_metric() -> None:
    rng = np.random.default_rng(307)
    n = 200
    pre_c = np.where(rng.binomial(1, 0.20, size=n) == 1, "true", "false")
    pre_t = np.where(rng.binomial(1, 0.45, size=n) == 1, "true", "false")
    df = pd.DataFrame({"variant": ["control"] * n + ["treatment"] * n, "pre_flag": np.concatenate([pre_c, pre_t]), "y": rng.normal(10.0, 2.0, 2 * n)})
    report = check(df, group="variant", metric="y", pre_metric="pre_flag", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_garbage_tokens_mixed_into_pre_metric() -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=308)
    s = df["rev_pre"].map(lambda v: f"{v:.3f}").astype(object)
    s.iloc[5] = "not_a_number"
    s.iloc[205] = "???"
    df["rev_pre"] = s
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert any("unparseable" in w.lower() for w in report.warnings_meta)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_utf8_bom_csv_with_pre_metric(tmp_path: Path) -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=309)
    p = write_csv_tmp(df, tmp_path, name="bom_pre.csv", bom=True)
    report = check(p, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_gbk_csv_chinese_columns_with_pre_metric(tmp_path: Path) -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=310)
    df = df.rename(columns={"variant": "实验组", "rev_pre": "实验前营收", "rev_post": "实验后营收"})
    p = write_csv_tmp(df, tmp_path, name="gbk_pre.csv", encoding="gbk")
    report = check(p, group="实验组", metric="实验后营收", pre_metric="实验前营收", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_semicolon_csv_with_pre_metric(tmp_path: Path) -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=311)
    p = write_csv_tmp(df, tmp_path, name="semi_pre.csv", sep=";")
    report = check(p, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_tab_tsv_with_pre_metric(tmp_path: Path) -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=312)
    p = write_csv_tmp(df, tmp_path, name="tab_pre.tsv", sep="\t")
    report = check(p, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_pipe_csv_with_pre_metric(tmp_path: Path) -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=313)
    p = write_csv_tmp(df, tmp_path, name="pipe_pre.csv", sep="|")
    report = check(p, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_at_csv_with_pre_metric(tmp_path: Path) -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=314)
    p = write_csv_tmp(df, tmp_path, name="at_pre.csv", sep="@")
    report = check(p, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_multi_arm_selects_control_treatment_for_pre_metric() -> None:
    df_ab = _make_pre_post_df(n_c=150, n_t=150, pre_mean_c=50.0, pre_mean_t=50.0, seed=315)
    df_ab["arm"] = np.where(df_ab["variant"] == "control", "A", "B")
    # Arm C has extreme pre_metric; must NOT contaminate A vs B
    df_c = pd.DataFrame({"arm": ["C"] * 100, "rev_pre": np.full(100, 999.0), "rev_post": np.full(100, 999.0)})
    df_all = pd.concat([df_ab.drop(columns=["variant"]), df_c], ignore_index=True)
    report = check(df_all, group="arm", control="A", treatment="B", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" not in finding_codes(report)


def test_dirty_boolean_group_labels_with_pre_metric() -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=316)
    df["treated"] = df["variant"] == "treatment"
    report = check(df.drop(columns=["variant"]), group="treated", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_float_group_labels_with_pre_metric() -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=317)
    df["arm_f"] = np.where(df["variant"] == "treatment", 1.0, 0.0)
    report = check(df.drop(columns=["variant"]), group="arm_f", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "PRE_PERIOD_IMBALANCE" in finding_codes(report)


def test_dirty_huge_scale_1e9_values_no_overflow_or_warning() -> None:
    df = _make_pre_post_df(n_c=250, n_t=250, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=318)
    df["rev_pre"] = df["rev_pre"] * 1e7
    df["rev_post"] = df["rev_post"] * 1e7
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="observational", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "LORDS_PARADOX_DIVERGENCE" in finding_codes(report)


# =============================================================================
# 5. API / CLI / FORMATTER / CATALOG / CONFIG CONTRACTS (17 tests)
# =============================================================================


def test_contract_omitting_pre_metric_adds_skipped_check_with_unlock_hint() -> None:
    df = _make_pre_post_df(n_c=100, n_t=100, seed=401)
    report = check(df, group="variant", metric="rev_post", mode="ab", n_permutations=0)
    sk = [s for s in report.skipped_checks if s.check == "pre_metric_placebo_lords_rtm"]
    assert len(sk) == 1
    assert sk[0].unlock_hint is not None and "--pre-metric" in sk[0].unlock_hint


def test_contract_providing_pre_metric_removes_skipped_and_passes_when_clean() -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=50.0, true_tau=0.0, seed=402)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert all(s.check != "pre_metric_placebo_lords_rtm" for s in report.skipped_checks)
    assert "pre_metric" in report.passed_checks


def test_contract_critical_pre_period_imbalance_sets_verdict_and_has_critical() -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=403)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert report.has_critical
    assert report.verdict == "DO_NOT_TRUST_YET"
    assert "pre_metric" not in report.passed_checks


def test_contract_warning_only_cuped_flip_sets_proceed_with_caution() -> None:
    rng = np.random.default_rng(404)
    n = 300
    x_c = rng.normal(0.0, 1.0, size=n)
    x_c = (x_c - x_c.mean()) / x_c.std(ddof=1) * 20.0 + 100.0
    x_t = rng.normal(0.0, 1.0, size=n)
    x_t = (x_t - x_t.mean()) / x_t.std(ddof=1) * 20.0 + 100.0
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "rev_pre": np.concatenate([x_c, x_t]),
            "rev_post": np.concatenate([x_c + rng.normal(0.0, 1.0, n), x_t + 0.8 + rng.normal(0.0, 1.0, n)]),
        }
    )
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert not report.has_critical
    assert report.verdict == "PROCEED_WITH_CAUTION"
    assert "CUPED_CONCLUSION_FLIP" in finding_codes(report)


def test_contract_next_question_populated_on_all_three_findings() -> None:
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=23)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    for code in ("PRE_PERIOD_IMBALANCE", "CUPED_CONCLUSION_FLIP", "LORDS_PARADOX_DIVERGENCE"):
        hit = findings_by_code(report, code)[0]
        assert hit.next_question is not None and len(hit.next_question) > 20


def test_contract_strict_report_invariants_and_json_serialization() -> None:
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=406)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(report)
    codes = {f["code"] for f in parsed["findings"]}
    assert {"PRE_PERIOD_IMBALANCE", "CUPED_CONCLUSION_FLIP", "LORDS_PARADOX_DIVERGENCE"}.issubset(codes)


def test_contract_text_formatter_compact_and_verbose() -> None:
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=407)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    t_compact = report.to_text(verbose=False)
    t_verbose = report.to_text(verbose=True)
    assert "PRE_PERIOD_IMBALANCE" in t_compact
    assert "CUPED_CONCLUSION_FLIP" in t_verbose
    assert "LORDS_PARADOX_DIVERGENCE" in t_verbose


def test_contract_markdown_formatter_renders_all_pre_metric_findings() -> None:
    df = _make_pre_post_df(n_c=350, n_t=350, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=408)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    md = report.to_markdown()
    assert "PRE_PERIOD_IMBALANCE" in md
    assert "CUPED_CONCLUSION_FLIP" in md
    assert "LORDS_PARADOX_DIVERGENCE" in md


def test_contract_cli_check_pre_metric_text_json_md(tmp_path: Path, capsys) -> None:
    df = _make_pre_post_df(n_c=250, n_t=250, pre_mean_c=50.0, pre_mean_t=56.0, seed=409)
    p = write_csv_tmp(df, tmp_path, name="cli_pre.csv")
    base = ["check", str(p), "--group", "variant", "--metric", "rev_post", "--pre-metric", "rev_pre", "--permutations", "0"]

    assert main(base) == 0
    assert "PRE_PERIOD_IMBALANCE" in capsys.readouterr().out

    assert main([*base, "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "PRE_PERIOD_IMBALANCE" for f in payload["findings"])

    assert main([*base, "--format", "md"]) == 0
    assert "### causallint Verdict:" in capsys.readouterr().out


def test_contract_cli_strict_exits_2_on_critical_pre_period_imbalance(tmp_path: Path, capsys) -> None:
    df = _make_pre_post_df(n_c=250, n_t=250, pre_mean_c=50.0, pre_mean_t=56.0, seed=410)
    p = write_csv_tmp(df, tmp_path, name="strict_pre_crit.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "rev_post", "--pre-metric", "rev_pre", "--permutations", "0", "--strict"])
    capsys.readouterr()
    assert rc == 2


def test_contract_cli_strict_exits_0_on_warning_only_cuped_flip(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(411)
    n = 300
    x_c = rng.normal(0.0, 1.0, size=n)
    x_c = (x_c - x_c.mean()) / x_c.std(ddof=1) * 20.0 + 100.0
    x_t = rng.normal(0.0, 1.0, size=n)
    x_t = (x_t - x_t.mean()) / x_t.std(ddof=1) * 20.0 + 100.0
    df = pd.DataFrame(
        {
            "variant": ["control"] * n + ["treatment"] * n,
            "rev_pre": np.concatenate([x_c, x_t]),
            "rev_post": np.concatenate([x_c + rng.normal(0.0, 1.0, n), x_t + 0.8 + rng.normal(0.0, 1.0, n)]),
        }
    )
    p = write_csv_tmp(df, tmp_path, name="strict_pre_warn.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "rev_post", "--pre-metric", "rev_pre", "--permutations", "0", "--strict"])
    capsys.readouterr()
    assert rc == 0


def test_contract_cli_explain_all_three_pre_metric_codes(capsys) -> None:
    for code in ("PRE_PERIOD_IMBALANCE", "CUPED_CONCLUSION_FLIP", "LORDS_PARADOX_DIVERGENCE"):
        assert main(["explain", code]) == 0
        assert f"Code: {code}" in capsys.readouterr().out
        assert main(["explain", code, "--format", "json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["code"] == code
        assert payload["probe"] == "pre_metric"


def test_contract_cli_list_checks_includes_all_three_pre_metric_codes(capsys) -> None:
    assert main(["list-checks", "--format", "json"]) == 0
    items = {d["code"]: d for d in json.loads(capsys.readouterr().out)}
    for code in ("PRE_PERIOD_IMBALANCE", "CUPED_CONCLUSION_FLIP", "LORDS_PARADOX_DIVERGENCE"):
        assert code in items and items[code]["probe"] == "pre_metric"


def test_contract_missing_pre_metric_column_raises_validation_error_with_hint() -> None:
    df = _make_pre_post_df(n_c=30, n_t=30, seed=414)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="variant", metric="rev_post", pre_metric="rev_pr", n_permutations=0)
    assert exc_info.value.hint is not None and "rev_pre" in exc_info.value.hint


def test_contract_check_path_vs_dataframe_parity(tmp_path: Path) -> None:
    df = _make_pre_post_df(n_c=250, n_t=250, pre_mean_c=50.0, pre_mean_t=58.0, pre_sd=8.0, beta_pre=0.4, true_tau=0.0, noise_sd=2.5, seed=415)
    p = write_csv_tmp(df, tmp_path, name="parity_pre.csv")
    r_df = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    r_path = check(p, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert r_df.verdict == r_path.verdict
    assert finding_codes(r_df) == finding_codes(r_path)
    c1 = findings_by_code(r_df, "CUPED_CONCLUSION_FLIP")[0].details
    c2 = findings_by_code(r_path, "CUPED_CONCLUSION_FLIP")[0].details
    assert c1["cuped_diff"] == pytest.approx(c2["cuped_diff"], rel=1e-10, abs=1e-10)


def test_contract_catalog_entries_complete_for_pre_metric_codes() -> None:
    for code in ("PRE_PERIOD_IMBALANCE", "CUPED_CONCLUSION_FLIP", "LORDS_PARADOX_DIVERGENCE"):
        doc = CHECK_CATALOG[code]
        assert doc.probe == "pre_metric"
        assert "--pre-metric" in doc.activation
        assert len(doc.what_it_checks) > 20
        assert len(doc.agent_guidance) > 20


def test_contract_interpretation_guardrails_present() -> None:
    df = _make_pre_post_df(n_c=200, n_t=200, pre_mean_c=50.0, pre_mean_t=56.0, seed=417)
    report = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert len(report.interpretation_guardrails) >= 2
    assert all(isinstance(g, str) and len(g) > 20 for g in report.interpretation_guardrails)
