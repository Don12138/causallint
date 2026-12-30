"""Problem P17: Weak Instruments Effective F & Noncompliance ITT vs 2SLS LATE unit test suite.

Covers `src/causallint/checks/iv_compliance.py` across true-positive detection regimes,
true-negative / boundary anti-false-positive regimes, exact mathematical invariants,
dirty/hostile data resilience, and API/CLI/Formatter/Catalog contracts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causallint import InputValidationError, MetricKind, MetricSpec, Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks.iv_compliance import _hc1_simple_ols, run_iv_and_compliance_check
from causallint.cli import main as cli_main
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_compliance_df(
    *,
    n_per_arm: int = 200,
    always_rate: float = 0.0,
    never_rate: float = 0.15,
    true_late: float = 4.0,
    noise_sd: float = 2.0,
    seed: int = 1701,
) -> pd.DataFrame:
    """Randomized assignment Z (group) with exact stochastic receipt D (received)."""
    rng = np.random.default_rng(seed)
    z = np.array([0] * n_per_arm + [1] * n_per_arm)
    u = rng.uniform(size=len(z))
    d = np.where(z == 0, (u < always_rate).astype(int), (u >= never_rate).astype(int))
    y = 10.0 + true_late * d + rng.normal(0.0, noise_sd, size=len(z))
    return pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "received": d, "outcome": y})


def _make_continuous_iv_df(
    *,
    n: int = 400,
    pi_strength: float = 0.6,
    true_late: float = 3.0,
    confound: float = 1.5,
    seed: int = 1702,
) -> pd.DataFrame:
    """Observational IV dataset with continuous instrument Z and endogenous binary treatment D (group)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=n)
    u = rng.normal(0.0, 1.0, size=n)
    latent = pi_strength * z + 0.8 * u + rng.normal(0.0, 1.0, size=n)
    d = (latent > 0.0).astype(int)
    y = 20.0 + true_late * d + confound * u + rng.normal(0.0, 1.5, size=n)
    return pd.DataFrame({"treated": d, "z_score": z, "outcome": y})


def _make_exact_f_iv_df(target_f: float, n: int = 300, true_late: float = 2.0, seed: int = 1703) -> pd.DataFrame:
    """Construct continuous Z and binary D with exact target HC1 effective F via binary search on Z noise."""
    rng = np.random.default_rng(seed)
    d = np.array([0] * (n // 2) + [1] * (n - n // 2), dtype=float)
    base_noise = rng.normal(0.0, 1.0, size=n)
    # Orthogonalize noise to d so signal-to-noise scales smoothly with s
    dc = d - d.mean()
    base_noise = base_noise - (np.dot(base_noise, dc) / np.dot(dc, dc)) * dc
    base_noise = base_noise / base_noise.std()

    lo, hi = 1e-4, 1e3
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        z_cand = d + mid * base_noise
        _, _, f_val = _hc1_simple_ols(z_cand, d)
        if f_val > target_f:
            lo = mid
        else:
            hi = mid
    z = d + 0.5 * (lo + hi) * base_noise
    y = 5.0 + true_late * d + rng.normal(0.0, 1.5, size=n)
    return pd.DataFrame({"treated": d.astype(int), "z_iv": z, "outcome": y})


# =============================================================================
# Section A: True-Positive Detection Regimes (27 tests)
# =============================================================================


def test_tp_iv_irrelevant_instrument_f_lt_10_critical() -> None:
    df = _make_continuous_iv_df(n=300, pi_strength=0.0, seed=101)
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv" if "z_iv" in df else "z_score", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "WEAK_INSTRUMENT")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["effective_f"] < 10.0


def test_tp_iv_weak_continuous_instrument_f_between_1_and_9_critical() -> None:
    df = _make_exact_f_iv_df(target_f=5.5, n=300, seed=102)
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "WEAK_INSTRUMENT")[0]
    assert f.severity is Severity.CRITICAL
    assert 4.0 < f.details["effective_f"] < 7.0
    assert f.details["lee_tf_104_passed"] is False


def test_tp_iv_borderline_continuous_instrument_f_10_to_23_warning() -> None:
    df = _make_exact_f_iv_df(target_f=16.5, n=300, seed=103)
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "WEAK_INSTRUMENT")[0]
    assert f.severity is Severity.WARNING
    assert 10.0 <= f.details["effective_f"] < 23.1
    assert f.details["lee_tf_104_passed"] is False


def test_tp_iv_binary_weak_instrument_co_emits_weak_and_noncompliance() -> None:
    rng = np.random.default_rng(104)
    n = 160
    z = np.array([0] * 80 + [1] * 80)
    d = np.where(z == 0, rng.binomial(1, 0.45, size=n), rng.binomial(1, 0.55, size=n))
    y = 10.0 + 2.0 * d + rng.normal(0.0, 2.0, size=n)
    df = pd.DataFrame({"treated": d, "z_bin": z, "outcome": y})
    rep = check(df, group="treated", metric="outcome", instrument_col="z_bin", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "WEAK_INSTRUMENT" in codes
    assert "NONCOMPLIANCE_DILUTION" in codes
    assert findings_by_code(rep, "WEAK_INSTRUMENT")[0].severity is Severity.CRITICAL


def test_tp_iv_binary_borderline_f_and_low_compliance_both_warnings() -> None:
    # Exact counts: z=0 (n=200, d=1 count=70 -> 0.35), z=1 (n=200, d=1 count=110 -> 0.55) => pi1 = 0.20, F ~ 16.6
    z = np.array([0] * 200 + [1] * 200)
    d = np.array([1] * 70 + [0] * 130 + [1] * 110 + [0] * 90)
    rng = np.random.default_rng(105)
    y = 5.0 + 3.0 * d + rng.normal(0.0, 2.0, size=400)
    df = pd.DataFrame({"treated": d, "z_bin": z, "outcome": y})
    rep = check(df, group="treated", metric="outcome", instrument_col="z_bin", mode="observational", n_permutations=0)
    weak = findings_by_code(rep, "WEAK_INSTRUMENT")[0]
    nonc = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert weak.severity is Severity.WARNING
    assert nonc.severity is Severity.WARNING
    assert 10.0 <= weak.details["effective_f"] < 23.1


def test_tp_compliance_one_sided_never_takers_50pct() -> None:
    df = _make_compliance_df(n_per_arm=250, always_rate=0.0, never_rate=0.50, true_late=6.0, seed=106)
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert "WEAK_INSTRUMENT" not in finding_codes(rep)
    f = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert f.severity is Severity.WARNING
    assert f.details["always_taker_share"] == 0.0
    assert 0.40 <= f.details["never_taker_share"] <= 0.60


def test_tp_compliance_one_sided_always_takers_40pct() -> None:
    df = _make_compliance_df(n_per_arm=250, always_rate=0.40, never_rate=0.0, true_late=5.0, seed=107)
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert f.severity is Severity.WARNING
    assert 0.30 <= f.details["always_taker_share"] <= 0.50
    assert f.details["never_taker_share"] == 0.0


def test_tp_compliance_two_sided_noncompliance() -> None:
    df = _make_compliance_df(n_per_arm=300, always_rate=0.20, never_rate=0.30, true_late=6.0, seed=108)
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert f.details["always_taker_share"] > 0.10
    assert f.details["never_taker_share"] > 0.20
    assert abs(f.details["late_2sls"]) > 1.5 * abs(f.details["itt_reduced_form"])


def test_tp_compliance_severe_dilution_10pct_compliers() -> None:
    # Large N (2000/arm) so 10% compliance still has strong F > 40, yet extreme dilution
    z = np.array([0] * 2000 + [1] * 2000)
    d = np.array([1] * 200 + [0] * 1800 + [1] * 400 + [0] * 1600)  # pi1 = 0.10
    rng = np.random.default_rng(109)
    y = 10.0 + 10.0 * d + rng.normal(0.0, 2.0, size=4000)
    df = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "received": d, "outcome": y})
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert "WEAK_INSTRUMENT" not in finding_codes(rep)
    f = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert abs(f.details["first_stage_slope"] - 0.10) < 1e-12
    assert f.details["effective_f"] > 23.1


def test_tp_compliance_weak_encouragement_design_critical() -> None:
    z = np.array([0] * 100 + [1] * 100)
    d = np.array([1] * 48 + [0] * 52 + [1] * 54 + [0] * 46)  # pi1 = 0.06, F < 1
    rng = np.random.default_rng(110)
    y = 10.0 + 2.0 * d + rng.normal(0.0, 2.0, size=200)
    df = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "received": d, "outcome": y})
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert findings_by_code(rep, "WEAK_INSTRUMENT")[0].severity is Severity.CRITICAL
    assert findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0].severity is Severity.WARNING


def test_tp_compliance_borderline_f_encouragement_warning() -> None:
    z = np.array([0] * 200 + [1] * 200)
    d = np.array([1] * 70 + [0] * 130 + [1] * 110 + [0] * 90)
    rng = np.random.default_rng(111)
    y = 10.0 + 3.0 * d + rng.normal(0.0, 2.0, size=400)
    df = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "received": d, "outcome": y})
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert findings_by_code(rep, "WEAK_INSTRUMENT")[0].severity is Severity.WARNING
    assert findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0].severity is Severity.WARNING


def test_tp_compliance_just_below_70pct_boundary() -> None:
    # Exact 68% compliance (< 0.70)
    z = np.array([0] * 200 + [1] * 200)
    d = np.array([1] * 20 + [0] * 180 + [1] * 156 + [0] * 44)  # 0.78 - 0.10 = 0.68
    rng = np.random.default_rng(112)
    y = 10.0 + 4.0 * d + rng.normal(0.0, 2.0, size=400)
    df = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "received": d, "outcome": y})
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert "NONCOMPLIANCE_DILUTION" in finding_codes(rep)
    assert "WEAK_INSTRUMENT" not in finding_codes(rep)


def test_tp_iv_binary_strong_f_low_compliance_dilution() -> None:
    z = np.array([0] * 400 + [1] * 400)
    d = np.array([1] * 80 + [0] * 320 + [1] * 240 + [0] * 160)  # pi1 = 0.40, F > 140
    rng = np.random.default_rng(113)
    y = 10.0 + 5.0 * d + rng.normal(0.0, 2.0, size=800)
    df = pd.DataFrame({"treated": d, "z_encourage": z, "outcome": y})
    rep = check(df, group="treated", metric="outcome", instrument_col="z_encourage", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert f.details["mode"] == "iv"
    assert f.details["effective_f"] > 104.7
    assert "WEAK_INSTRUMENT" not in finding_codes(rep)


def test_tp_iv_negative_first_stage_strong_but_low_abs_compliance() -> None:
    # Reversed binary instrument: pi1 = -0.45 (abs < 0.70, strong F > 100)
    z = np.array([0] * 300 + [1] * 300)
    d = np.array([1] * 225 + [0] * 75 + [1] * 90 + [0] * 210)  # 0.30 - 0.75 = -0.45
    rng = np.random.default_rng(114)
    y = 10.0 + 4.0 * d + rng.normal(0.0, 2.0, size=600)
    df = pd.DataFrame({"treated": d, "z_inv": z, "outcome": y})
    rep = check(df, group="treated", metric="outcome", instrument_col="z_inv", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert abs(f.details["first_stage_slope"] + 0.45) < 1e-12


def test_tp_iv_zero_variance_instrument_critical() -> None:
    df = _make_continuous_iv_df(n=100, seed=115)
    df["z_score"] = 1.0
    rep = check(df, group="treated", metric="outcome", instrument_col="z_score", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "WEAK_INSTRUMENT")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["effective_f"] == 0.0


def test_tp_compliance_zero_variance_received_all_zero_critical() -> None:
    df = _make_compliance_df(n_per_arm=60, seed=116)
    df["received"] = 0
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "WEAK_INSTRUMENT")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["effective_f"] == 0.0


def test_tp_compliance_zero_variance_received_all_one_critical() -> None:
    df = _make_compliance_df(n_per_arm=60, seed=117)
    df["received"] = 1
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "WEAK_INSTRUMENT")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["effective_f"] == 0.0


def test_tp_small_n_below_20_critical() -> None:
    df = _make_compliance_df(n_per_arm=9, always_rate=0.1, never_rate=0.1, seed=118)  # n = 18 < 20
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "WEAK_INSTRUMENT")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["n"] == 18
    assert f.details["effective_f"] == 0.0


def test_tp_exact_zero_first_stage_slope_binary_late_none() -> None:
    # Exact 50% receipt in both control and treatment -> pi1 == 0.0 exactly
    z = np.array([0] * 40 + [1] * 40)
    d = np.array([0] * 20 + [1] * 20 + [0] * 20 + [1] * 20)
    rng = np.random.default_rng(119)
    y = 10.0 + rng.normal(0.0, 2.0, size=80)
    df = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "received": d, "outcome": y})
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    weak = findings_by_code(rep, "WEAK_INSTRUMENT")[0]
    nonc = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert weak.severity is Severity.CRITICAL
    assert weak.details["late_2sls"] is None
    assert weak.details["late_se"] is None
    assert weak.details["late_p_value"] is None
    assert "N/A" in nonc.summary


def test_tp_continuous_dosage_weak_received_critical() -> None:
    rng = np.random.default_rng(120)
    n = 200
    z = np.array([0] * 100 + [1] * 100)
    dosage = rng.uniform(0.0, 10.0, size=n) + 0.2 * z  # weak continuous dosage
    y = 5.0 + 1.5 * dosage + rng.normal(0.0, 2.0, size=n)
    df = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "dosage": dosage, "outcome": y})
    rep = check(df, group="variant", metric="outcome", received_col="dosage", mode="ab", n_permutations=0)
    assert "WEAK_INSTRUMENT" in finding_codes(rep)
    assert "NONCOMPLIANCE_DILUTION" not in finding_codes(rep)


def test_tp_ratio_metric_weak_iv_critical() -> None:
    df = _make_exact_f_iv_df(target_f=3.0, n=240, seed=121)
    df["orders"] = np.clip(df["outcome"], 0.1, None)
    df["visits"] = 10.0
    rep = check(df, group="treated", num="orders", den="visits", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "WEAK_INSTRUMENT")[0].severity is Severity.CRITICAL


def test_tp_ratio_metric_noncompliance_dilution() -> None:
    df = _make_compliance_df(n_per_arm=250, always_rate=0.15, never_rate=0.35, true_late=5.0, seed=122)
    df["orders"] = np.clip(df["outcome"], 0.1, None)
    df["visits"] = 5.0
    rep = check(df, group="variant", num="orders", den="visits", received_col="received", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert f.details["late_2sls"] is not None
    assert abs(f.details["late_2sls"] - 1.0) < 0.35  # 5.0 / 5.0 = 1.0


def test_tp_binary_outcome_weak_iv_critical() -> None:
    rng = np.random.default_rng(123)
    df = _make_exact_f_iv_df(target_f=4.0, n=240, seed=123)
    df["converted"] = rng.binomial(1, 0.3 + 0.2 * df["treated"])
    rep = check(df, group="treated", metric="converted", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "WEAK_INSTRUMENT")[0].severity is Severity.CRITICAL


def test_tp_binary_outcome_noncompliance_dilution() -> None:
    rng = np.random.default_rng(124)
    df = _make_compliance_df(n_per_arm=300, always_rate=0.10, never_rate=0.45, seed=124)
    df["converted"] = rng.binomial(1, 0.2 + 0.3 * df["received"])
    rep = check(df, group="variant", metric="converted", received_col="received", mode="ab", n_permutations=0)
    assert "NONCOMPLIANCE_DILUTION" in finding_codes(rep)


def test_tp_heteroskedastic_first_stage_deflates_hc1_f_below_homoskedastic() -> None:
    # Extreme high-leverage heteroskedasticity at large |z| inflates HC1 SE vs homoskedastic OLS SE
    rng = np.random.default_rng(125)
    n = 300
    z = rng.normal(0.0, 1.0, size=n)
    # Give high-leverage points extreme opposite residuals so HC1 F << homoskedastic F
    d = np.where(z > 0.0, 1, 0)
    high_lev = np.abs(z) > 1.3
    d[high_lev] = 1 - d[high_lev]  # flip treatment at high-|z| leverage points
    y = 10.0 + 2.0 * d + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame({"treated": d, "z_het": z, "outcome": y})

    slope, se_hc1, f_hc1 = _hc1_simple_ols(z, d.astype(float))
    # Compute homoskedastic OLS F for contrast
    xc = z - z.mean()
    resid = d - (d.mean() + slope * xc)
    se_homo = math.sqrt(float(np.sum(resid**2)) / (n - 2) / float(np.dot(xc, xc)))
    f_homo = (slope / se_homo) ** 2
    assert f_hc1 < f_homo  # HC1 properly penalizes high-leverage residual variance
    rep = check(df, group="treated", metric="outcome", instrument_col="z_het", mode="observational", n_permutations=0)
    assert "WEAK_INSTRUMENT" in finding_codes(rep)


def test_tp_strong_continuous_iv_emits_info_summary() -> None:
    df = _make_exact_f_iv_df(target_f=200.0, n=400, true_late=3.0, seed=126)
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert hits[0].details["lee_tf_104_passed"] is True


def test_tp_strong_high_compliance_emits_info_summary() -> None:
    df = _make_compliance_df(n_per_arm=250, always_rate=0.05, never_rate=0.10, true_late=3.0, seed=127)
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert rep.verdict == "LOOKS_SOUND"


# =============================================================================
# Section B: True-Negative & Boundary Anti-False-Positive Regimes (20 tests)
# =============================================================================


def test_tn_high_compliance_75pct_no_noncompliance_warning() -> None:
    z = np.array([0] * 200 + [1] * 200)
    d = np.array([1] * 20 + [0] * 180 + [1] * 170 + [0] * 30)  # pi1 = 0.85 - 0.10 = 0.75
    rng = np.random.default_rng(201)
    y = 10.0 + 3.0 * d + rng.normal(0.0, 2.0, size=400)
    df = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "received": d, "outcome": y})
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "WEAK_INSTRUMENT" not in codes
    assert "NONCOMPLIANCE_DILUTION" not in codes
    assert "IV_ESTIMATE_SUMMARY" in codes


def test_tn_compliance_just_above_70pct_boundary() -> None:
    z = np.array([0] * 200 + [1] * 200)
    d = np.array([1] * 20 + [0] * 180 + [1] * 164 + [0] * 36)  # 0.82 - 0.10 = 0.72 >= 0.70
    rng = np.random.default_rng(202)
    y = 10.0 + 3.0 * d + rng.normal(0.0, 2.0, size=400)
    df = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "received": d, "outcome": y})
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert "NONCOMPLIANCE_DILUTION" not in finding_codes(rep)
    assert "IV_ESTIMATE_SUMMARY" in finding_codes(rep)


def test_tn_strong_iv_f_above_23_1_below_104_7_passes_warning() -> None:
    df = _make_exact_f_iv_df(target_f=55.0, n=300, seed=203)
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert "WEAK_INSTRUMENT" not in finding_codes(rep)
    info = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")[0]
    assert 23.1 <= info.details["effective_f"] < 104.7
    assert info.details["lee_tf_104_passed"] is False


def test_tn_strong_iv_f_above_104_7_passes_lee_tf() -> None:
    df = _make_exact_f_iv_df(target_f=150.0, n=350, seed=204)
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    info = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")[0]
    assert info.details["effective_f"] >= 104.7
    assert info.details["lee_tf_104_passed"] is True


def test_tn_strong_negative_binary_iv_abs_pi_above_070() -> None:
    # Inverted binary instrument: pi1 = -0.80 -> |pi1| >= 0.70, strong F -> clean INFO
    z = np.array([0] * 200 + [1] * 200)
    d = np.array([1] * 180 + [0] * 20 + [1] * 20 + [0] * 180)
    rng = np.random.default_rng(205)
    y = 10.0 + 3.0 * d + rng.normal(0.0, 2.0, size=400)
    df = pd.DataFrame({"treated": d, "z_neg": z, "outcome": y})
    rep = check(df, group="treated", metric="outcome", instrument_col="z_neg", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "WEAK_INSTRUMENT" not in codes
    assert "NONCOMPLIANCE_DILUTION" not in codes
    assert "IV_ESTIMATE_SUMMARY" in codes


def test_tn_continuous_dosage_strong_received_small_slope_no_dilution() -> None:
    rng = np.random.default_rng(206)
    n = 400
    z = np.array([0] * 200 + [1] * 200)
    dosage = 2.0 + 0.30 * z + rng.normal(0.0, 0.15, size=n)  # non-binary, F >> 100
    y = 5.0 + 2.0 * dosage + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "dosage": dosage, "outcome": y})
    rep = check(df, group="variant", metric="outcome", received_col="dosage", mode="ab", n_permutations=0)
    assert "NONCOMPLIANCE_DILUTION" not in finding_codes(rep)
    assert "IV_ESTIMATE_SUMMARY" in finding_codes(rep)


def test_tn_non_01_binary_instrument_levels_2_and_5_skips_complier_shares() -> None:
    z = np.array([2] * 200 + [5] * 200)
    d = np.array([1] * 20 + [0] * 180 + [1] * 170 + [0] * 30)
    rng = np.random.default_rng(207)
    y = 10.0 + 2.0 * d + rng.normal(0.0, 2.0, size=400)
    df = pd.DataFrame({"treated": d, "z_code": z, "outcome": y})
    rep = check(df, group="treated", metric="outcome", instrument_col="z_code", mode="observational", n_permutations=0)
    info = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")[0]
    assert info.details["always_taker_share"] is None
    assert info.details["never_taker_share"] is None


def test_tn_non_01_binary_received_levels_1_and_2_skips_complier_shares() -> None:
    z = np.array([0] * 200 + [1] * 200)
    d = np.array([2] * 40 + [1] * 160 + [2] * 160 + [1] * 40)  # slope = 0.60, not {0,1}
    rng = np.random.default_rng(208)
    y = 10.0 + 2.0 * d + rng.normal(0.0, 2.0, size=400)
    df = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "dose_lvl": d, "outcome": y})
    rep = check(df, group="variant", metric="outcome", received_col="dose_lvl", mode="ab", n_permutations=0)
    assert "NONCOMPLIANCE_DILUTION" not in finding_codes(rep)
    info = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")[0]
    assert info.details["always_taker_share"] is None
    assert info.details["never_taker_share"] is None


def test_tn_null_treatment_effect_with_strong_iv_no_false_alarm() -> None:
    df = _make_exact_f_iv_df(target_f=180.0, n=400, true_late=0.0, seed=209)
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    info = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")[0]
    assert info.details["late_p_value"] > 0.05
    assert "WEAK_INSTRUMENT" not in finding_codes(rep)


def test_tn_exact_n_20_strong_iv_not_rejected_by_small_n() -> None:
    # Exactly n = 20 rows (at the boundary >= 20) with 90% compliance (1 mismatch per arm -> finite high F)
    z = np.array([0] * 10 + [1] * 10)
    d = np.array([1] + [0] * 9 + [0] + [1] * 9)  # pi1 = 0.80, F ~ 34.0
    rng = np.random.default_rng(210)
    y = 5.0 + 4.0 * d + rng.normal(0.0, 1.0, size=20)
    df = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "received": d, "outcome": y})
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert "WEAK_INSTRUMENT" not in finding_codes(rep)
    assert "IV_ESTIMATE_SUMMARY" in finding_codes(rep)


def test_tn_strong_iv_ratio_metric_clean_info() -> None:
    df = _make_exact_f_iv_df(target_f=160.0, n=350, true_late=2.0, seed=211)
    df["orders"] = np.clip(df["outcome"], 0.1, None)
    df["visits"] = 4.0
    rep = check(df, group="treated", num="orders", den="visits", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert "IV_ESTIMATE_SUMMARY" in finding_codes(rep)
    assert "WEAK_INSTRUMENT" not in finding_codes(rep)


def test_tn_strong_compliance_binary_outcome_clean_info() -> None:
    rng = np.random.default_rng(212)
    df = _make_compliance_df(n_per_arm=250, always_rate=0.05, never_rate=0.10, seed=212)
    df["converted"] = rng.binomial(1, 0.25 + 0.25 * df["received"])
    rep = check(df, group="variant", metric="converted", received_col="received", mode="ab", n_permutations=0)
    assert "IV_ESTIMATE_SUMMARY" in finding_codes(rep)
    assert "WEAK_INSTRUMENT" not in finding_codes(rep)
    assert "NONCOMPLIANCE_DILUTION" not in finding_codes(rep)


def test_tn_neither_flag_passed_skips_probe() -> None:
    df = _make_compliance_df(seed=213)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert not (codes & {"WEAK_INSTRUMENT", "NONCOMPLIANCE_DILUTION", "IV_ESTIMATE_SUMMARY"})
    assert any(sk.check == "iv_compliance" for sk in rep.skipped_checks)


def test_tn_direct_call_neither_col_returns_empty() -> None:
    df = _make_compliance_df(seed=214)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    out = run_iv_and_compliance_check(df.loc[df["variant"] == "control"], df.loc[df["variant"] == "treatment"], spec)
    assert out == []


def test_tn_observational_strong_iv_with_endogeneity_recovers_late() -> None:
    df = _make_continuous_iv_df(n=1200, pi_strength=1.2, true_late=3.0, confound=4.0, seed=215)
    rep = check(df, group="treated", metric="outcome", instrument_col="z_score", mode="observational", n_permutations=0)
    info = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")[0]
    assert abs(info.details["late_2sls"] - 3.0) < 3.0 * info.details["late_se"]


def test_tn_ab_mode_with_strong_85pct_compliance_looks_sound() -> None:
    df = _make_compliance_df(n_per_arm=250, always_rate=0.05, never_rate=0.10, true_late=2.5, seed=216)
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert rep.verdict == "LOOKS_SOUND"
    assert "iv_compliance" in rep.passed_checks


def test_tn_observational_mode_with_strong_iv_in_passed_checks() -> None:
    df = _make_exact_f_iv_df(target_f=150.0, n=300, true_late=0.0, seed=217)
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert "iv_compliance" in rep.passed_checks


def test_tn_strong_multivalued_discrete_instrument_0_1_2() -> None:
    rng = np.random.default_rng(218)
    n = 450
    z = rng.choice([0, 1, 2], size=n)
    p_d = np.where(z == 0, 0.1, np.where(z == 1, 0.5, 0.9))
    d = rng.binomial(1, p_d)
    y = 10.0 + 3.0 * d + rng.normal(0.0, 2.0, size=n)
    df = pd.DataFrame({"treated": d, "z_ord": z, "outcome": y})
    rep = check(df, group="treated", metric="outcome", instrument_col="z_ord", mode="observational", n_permutations=0)
    info = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")[0]
    assert info.details["always_taker_share"] is None
    assert info.details["never_taker_share"] is None
    assert info.details["effective_f"] > 104.7


def test_tn_large_scale_instrument_values_scale_invariant_f() -> None:
    df = _make_exact_f_iv_df(target_f=120.0, n=300, seed=219)
    df["z_iv"] = df["z_iv"] * 1e4
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    info = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")[0]
    assert abs(info.details["effective_f"] - 120.0) < 0.5


def test_tn_exact_f_threshold_crossing_10_and_23_1() -> None:
    df_crit = _make_exact_f_iv_df(target_f=8.5, n=300, seed=220)
    df_warn = _make_exact_f_iv_df(target_f=16.0, n=300, seed=220)
    df_pass = _make_exact_f_iv_df(target_f=30.0, n=300, seed=220)

    r_crit = check(df_crit, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    r_warn = check(df_warn, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    r_pass = check(df_pass, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)

    assert findings_by_code(r_crit, "WEAK_INSTRUMENT")[0].severity is Severity.CRITICAL
    assert findings_by_code(r_warn, "WEAK_INSTRUMENT")[0].severity is Severity.WARNING
    assert "WEAK_INSTRUMENT" not in finding_codes(r_pass)
    assert findings_by_code(r_pass, "IV_ESTIMATE_SUMMARY")[0].severity is Severity.INFO


# =============================================================================
# Section C: Mathematical Invariants & Exact Numerical Cross-Checks (21 tests)
# =============================================================================


def test_math_hc1_simple_ols_exact_slope_se_f() -> None:
    rng = np.random.default_rng(301)
    n = 150
    x = rng.normal(2.0, 1.5, size=n)
    y = 3.0 + 1.7 * x + rng.normal(0.0, 1.0, size=n) * (0.5 + np.abs(x))
    slope, se, f_eff = _hc1_simple_ols(x, y)

    xc = x - x.mean()
    yc = y - y.mean()
    sxx = float(np.dot(xc, xc))
    b_ref = float(np.dot(xc, yc) / sxx)
    a_ref = float(y.mean() - b_ref * x.mean())
    resid = y - (a_ref + b_ref * x)
    var_ref = (n / (n - 2)) * float(np.sum((xc**2) * (resid**2))) / (sxx**2)
    se_ref = math.sqrt(var_ref)
    f_ref = (b_ref / se_ref) ** 2

    assert abs(slope - b_ref) < 1e-12
    assert abs(se - se_ref) < 1e-12
    assert abs(f_eff - f_ref) < 1e-10


def test_math_hc1_simple_ols_small_n_lt_4_returns_zero_nan() -> None:
    slope, se, f_eff = _hc1_simple_ols(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 5.0]))
    assert slope == 0.0
    assert math.isnan(se)
    assert f_eff == 0.0


def test_math_hc1_simple_ols_zero_variance_x_returns_zero_nan() -> None:
    slope, se, f_eff = _hc1_simple_ols(np.ones(20), np.arange(20, dtype=float))
    assert slope == 0.0
    assert math.isnan(se)
    assert f_eff == 0.0


def test_math_exact_wald_identity_late_equals_itt_over_pi1() -> None:
    df_c = _make_compliance_df(n_per_arm=200, always_rate=0.15, never_rate=0.35, true_late=5.0, seed=304)
    d_comp = findings_by_code(
        check(df_c, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0),
        "NONCOMPLIANCE_DILUTION",
    )[0].details
    assert abs(d_comp["late_2sls"] - (d_comp["itt_reduced_form"] / d_comp["first_stage_slope"])) < 1e-12

    df_iv = _make_exact_f_iv_df(target_f=140.0, n=300, true_late=3.0, seed=304)
    d_iv = findings_by_code(
        check(df_iv, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0),
        "IV_ESTIMATE_SUMMARY",
    )[0].details
    assert abs(d_iv["late_2sls"] - (d_iv["itt_reduced_form"] / d_iv["first_stage_slope"])) < 1e-12


def test_math_exact_effective_f_equals_t_stat_squared() -> None:
    df = _make_exact_f_iv_df(target_f=80.0, n=300, seed=305)
    d = findings_by_code(
        check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0),
        "IV_ESTIMATE_SUMMARY",
    )[0].details
    assert abs(d["effective_f"] - (d["first_stage_slope"] / d["first_stage_se"]) ** 2) < 1e-10


def test_math_exact_compliance_accounting_identity() -> None:
    # Complier share + always-taker share + never-taker share == 1.0 identically
    df = _make_compliance_df(n_per_arm=250, always_rate=0.18, never_rate=0.27, seed=306)
    d = findings_by_code(
        check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0),
        "NONCOMPLIANCE_DILUTION",
    )[0].details
    total = d["first_stage_slope"] + d["always_taker_share"] + d["never_taker_share"]
    assert abs(total - 1.0) < 1e-12


def test_math_exact_2sls_hc1_se_and_p_value_cross_check() -> None:
    df = _make_exact_f_iv_df(target_f=130.0, n=260, true_late=2.5, seed=307)
    d = findings_by_code(
        check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0),
        "IV_ESTIMATE_SUMMARY",
    )[0].details

    z = df["z_iv"].to_numpy(dtype=float)
    d_arr = df["treated"].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=float)
    n = len(y)
    zc = z - z.mean()
    dc = d_arr - d_arr.mean()
    yc = y - y.mean()
    late_ref = float(np.dot(zc, yc) / np.dot(zc, dc))
    alpha_iv = float(y.mean() - late_ref * d_arr.mean())
    e_iv = y - (alpha_iv + late_ref * d_arr)
    var_ref = (n / (n - 2)) * float(np.sum((zc**2) * (e_iv**2))) / (float(np.dot(zc, dc)) ** 2)
    se_ref = math.sqrt(var_ref)
    p_ref = float(2.0 * stats.norm.sf(abs(late_ref) / se_ref))

    assert abs(d["late_2sls"] - late_ref) < 1e-12
    assert abs(d["late_se"] - se_ref) < 1e-12
    assert abs(d["late_p_value"] - p_ref) < 1e-12


def test_math_exact_late_recovery_with_strong_confounder_bias() -> None:
    # Strong unobserved confounder biases naive OLS strongly upward while 2SLS recovers true LATE=2.0
    rng = np.random.default_rng(308)
    n = 2000
    z = rng.normal(0.0, 1.0, size=n)
    u = rng.normal(0.0, 1.0, size=n)
    d = (1.5 * z + 1.5 * u + rng.normal(0.0, 0.5, size=n) > 0.0).astype(int)
    y = 10.0 + 2.0 * d + 6.0 * u + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame({"treated": d, "z_iv": z, "outcome": y})
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    info = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")[0]
    assert rep.overall.abs_diff > 5.0  # naive OLS severely confounded
    assert abs(info.details["late_2sls"] - 2.0) < 3.0 * info.details["late_se"]


def test_math_itt_equals_overall_diff_in_compliance_mode() -> None:
    df = _make_compliance_df(n_per_arm=200, always_rate=0.1, never_rate=0.35, true_late=4.0, seed=309)
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0].details
    assert abs(d["itt_reduced_form"] - rep.overall.abs_diff) < 1e-12


def test_math_instrument_affine_rescaling_invariance() -> None:
    df1 = _make_exact_f_iv_df(target_f=140.0, n=300, true_late=3.0, seed=310)
    a, b = 5.0, -17.0
    df2 = df1.copy()
    df2["z_iv"] = a * df2["z_iv"] + b
    d1 = findings_by_code(check(df1, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    d2 = findings_by_code(check(df2, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    for inv_k in ("effective_f", "late_2sls", "late_se", "late_p_value"):
        assert abs(d1[inv_k] - d2[inv_k]) < 1e-9
    assert abs(d2["first_stage_slope"] - d1["first_stage_slope"] / a) < 1e-10
    assert abs(d2["itt_reduced_form"] - d1["itt_reduced_form"] / a) < 1e-10


def test_math_instrument_sign_flip_invariance() -> None:
    df1 = _make_exact_f_iv_df(target_f=140.0, n=300, true_late=3.0, seed=311)
    df2 = df1.copy()
    df2["z_iv"] = -df2["z_iv"]
    d1 = findings_by_code(check(df1, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    d2 = findings_by_code(check(df2, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    assert abs(d1["first_stage_slope"] + d2["first_stage_slope"]) < 1e-10
    assert abs(d1["itt_reduced_form"] + d2["itt_reduced_form"]) < 1e-10
    for inv_k in ("effective_f", "late_2sls", "late_se", "late_p_value"):
        assert abs(d1[inv_k] - d2[inv_k]) < 1e-10


def test_math_outcome_shift_invariance() -> None:
    df1 = _make_compliance_df(n_per_arm=200, always_rate=0.1, never_rate=0.35, true_late=4.0, seed=312)
    df2 = df1.copy()
    df2["outcome"] += 500.0
    d1 = findings_by_code(check(df1, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0), "NONCOMPLIANCE_DILUTION")[0].details
    d2 = findings_by_code(check(df2, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0), "NONCOMPLIANCE_DILUTION")[0].details
    for k in ("effective_f", "first_stage_slope", "itt_reduced_form", "itt_se", "late_2sls", "late_se", "late_p_value"):
        assert abs(d1[k] - d2[k]) < 1e-9


def test_math_outcome_scale_homogeneity() -> None:
    df1 = _make_exact_f_iv_df(target_f=140.0, n=300, true_late=2.5, seed=313)
    k_scale = 4.0
    df2 = df1.copy()
    df2["outcome"] *= k_scale
    d1 = findings_by_code(check(df1, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    d2 = findings_by_code(check(df2, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    for inv_k in ("effective_f", "first_stage_slope", "first_stage_se", "late_p_value"):
        assert abs(d1[inv_k] - d2[inv_k]) < 1e-10
    for sc_k in ("itt_reduced_form", "itt_se", "late_2sls", "late_se"):
        assert abs(d2[sc_k] - k_scale * d1[sc_k]) < 1e-9


def test_math_arm_swap_symmetry_compliance_mode() -> None:
    df = _make_compliance_df(n_per_arm=200, always_rate=0.10, never_rate=0.35, true_late=4.0, seed=314)
    d1 = findings_by_code(
        check(df, group="variant", control="control", treatment="treatment", metric="outcome", received_col="received", mode="ab", n_permutations=0),
        "NONCOMPLIANCE_DILUTION",
    )[0].details
    d2 = findings_by_code(
        check(df, group="variant", control="treatment", treatment="control", metric="outcome", received_col="received", mode="ab", n_permutations=0),
        "NONCOMPLIANCE_DILUTION",
    )[0].details
    assert abs(d1["first_stage_slope"] + d2["first_stage_slope"]) < 1e-10
    assert abs(d1["itt_reduced_form"] + d2["itt_reduced_form"]) < 1e-10
    assert abs(d1["late_2sls"] - d2["late_2sls"]) < 1e-10
    assert abs(d1["effective_f"] - d2["effective_f"]) < 1e-10
    assert abs(d1["always_taker_share"] - (1.0 - d2["never_taker_share"])) < 1e-10


def test_math_arm_swap_symmetry_iv_mode() -> None:
    df = _make_exact_f_iv_df(target_f=140.0, n=300, true_late=3.0, seed=315)
    d1 = findings_by_code(
        check(df, group="treated", control="0", treatment="1", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0),
        "IV_ESTIMATE_SUMMARY",
    )[0].details
    d2 = findings_by_code(
        check(df, group="treated", control="1", treatment="0", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0),
        "IV_ESTIMATE_SUMMARY",
    )[0].details
    assert abs(d1["first_stage_slope"] + d2["first_stage_slope"]) < 1e-10
    assert abs(d1["late_2sls"] + d2["late_2sls"]) < 1e-10
    assert abs(d1["effective_f"] - d2["effective_f"]) < 1e-10
    assert abs(d1["itt_reduced_form"] - d2["itt_reduced_form"]) < 1e-10
    assert abs(d1["late_se"] - d2["late_se"]) < 1e-10


def test_math_row_shuffle_invariance() -> None:
    df1 = _make_compliance_df(n_per_arm=200, always_rate=0.1, never_rate=0.35, true_late=4.0, seed=316)
    df2 = df1.sample(frac=1.0, random_state=77).reset_index(drop=True)
    d1 = findings_by_code(check(df1, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0), "NONCOMPLIANCE_DILUTION")[0].details
    d2 = findings_by_code(check(df2, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0), "NONCOMPLIANCE_DILUTION")[0].details
    for k, v in d1.items():
        if isinstance(v, float):
            assert abs(v - d2[k]) < 1e-10
        else:
            assert v == d2[k]


def test_math_determinism_across_repeated_calls() -> None:
    df = _make_exact_f_iv_df(target_f=140.0, n=250, seed=317)
    j1 = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0).to_json()
    j2 = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0).to_json()
    assert j1 == j2


def test_math_zero_iv_residual_exact_p_late_0_and_1() -> None:
    df = _make_exact_f_iv_df(target_f=150.0, n=200, seed=318)
    # Exact noiseless structural equation Y = 5.0 * D -> late == 5.0, se == 0.0, p == 0.0
    df_nz = df.copy()
    df_nz["outcome"] = 10.0 + 5.0 * df_nz["treated"]
    d_nz = findings_by_code(check(df_nz, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    assert abs(d_nz["late_2sls"] - 5.0) < 1e-12
    assert d_nz["late_se"] <= 1e-12
    assert d_nz["late_p_value"] == 0.0

    # Constant outcome Y = 7.0 -> late == 0.0, se == 0.0, p == 1.0
    df_z = df.copy()
    df_z["outcome"] = 7.0
    d_z = findings_by_code(check(df_z, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    assert abs(d_z["late_2sls"]) < 1e-12
    assert d_z["late_se"] <= 1e-12
    assert d_z["late_p_value"] == 1.0


def test_math_lee_tf_104_flag_exact_boolean() -> None:
    for tf, expected in ((100.0, False), (110.0, True)):
        df = _make_exact_f_iv_df(target_f=tf, n=300, seed=319)
        d = findings_by_code(check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
        assert d["lee_tf_104_passed"] is expected


def test_math_details_schema_exact_14_keys() -> None:
    df = _make_compliance_df(n_per_arm=200, always_rate=0.05, never_rate=0.10, seed=320)
    d = findings_by_code(check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    expected_keys = {
        "mode",
        "column",
        "n",
        "first_stage_slope",
        "first_stage_se",
        "effective_f",
        "itt_reduced_form",
        "itt_se",
        "late_2sls",
        "late_se",
        "late_p_value",
        "always_taker_share",
        "never_taker_share",
        "lee_tf_104_passed",
    }
    assert set(d.keys()) == expected_keys


def test_math_mode_tag_compliance_vs_iv() -> None:
    df_c = _make_compliance_df(n_per_arm=200, always_rate=0.05, never_rate=0.10, seed=321)
    d_c = findings_by_code(check(df_c, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    assert d_c["mode"] == "compliance"
    assert d_c["column"] == "received"

    df_iv = _make_exact_f_iv_df(target_f=140.0, n=300, seed=321)
    d_iv = findings_by_code(check(df_iv, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    assert d_iv["mode"] == "iv"
    assert d_iv["column"] == "z_iv"


# =============================================================================
# Section D: Dirty / Hostile Data Resilience (19 tests)
# =============================================================================


def test_dirty_both_received_and_instrument_raises_validation_error() -> None:
    df = _make_compliance_df(seed=401)
    df["z_iv"] = np.linspace(0.0, 1.0, len(df))
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="variant", metric="outcome", received_col="received", instrument_col="z_iv", n_permutations=0)
    assert "--received" in exc_info.value.message
    assert "--instrument" in exc_info.value.message


def test_dirty_missing_received_column_raises_validation_error() -> None:
    df = _make_compliance_df(seed=402)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="variant", metric="outcome", received_col="recieved", n_permutations=0)
    assert "--received" in exc_info.value.message
    assert "received" in (exc_info.value.hint or "")


def test_dirty_missing_instrument_column_raises_validation_error() -> None:
    df = _make_continuous_iv_df(seed=403)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="treated", metric="outcome", instrument_col="z_scor", n_permutations=0)
    assert "--instrument" in exc_info.value.message
    assert "z_score" in (exc_info.value.hint or "")


def test_dirty_nan_in_received_col() -> None:
    df = _make_compliance_df(n_per_arm=200, always_rate=0.1, never_rate=0.35, seed=404)
    df["received"] = df["received"].astype(float)
    df.loc[df.index[:30], "received"] = np.nan
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert f.details["n"] == len(df) - 30


def test_dirty_nan_in_instrument_col() -> None:
    df = _make_exact_f_iv_df(target_f=140.0, n=300, seed=405)
    df.loc[df.index[::10], "z_iv"] = np.nan
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")[0]
    assert f.details["n"] == 270


def test_dirty_nan_in_outcome_with_iv() -> None:
    df = _make_exact_f_iv_df(target_f=140.0, n=300, seed=406)
    df.loc[df.index[:25], "outcome"] = np.nan
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "IV_ESTIMATE_SUMMARY")[0]
    assert f.details["n"] == 275


def test_dirty_nan_reduces_valid_n_below_20() -> None:
    df = _make_exact_f_iv_df(target_f=140.0, n=40, seed=407)
    df.loc[df.index[:25], "z_iv"] = np.nan  # leaves 15 valid rows < 20
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "WEAK_INSTRUMENT")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["n"] == 15


def test_dirty_pos_neg_inf_in_instrument_and_received() -> None:
    df_iv = _make_exact_f_iv_df(target_f=140.0, n=300, seed=408)
    df_iv.loc[0, "z_iv"] = np.inf
    df_iv.loc[1, "z_iv"] = -np.inf
    rep_iv = check(df_iv, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert "IV_ESTIMATE_SUMMARY" in finding_codes(rep_iv)
    assert_strict_report_invariants(rep_iv)

    df_c = _make_compliance_df(n_per_arm=200, always_rate=0.05, never_rate=0.10, seed=408)
    df_c["received"] = df_c["received"].astype(float)
    df_c.loc[0, "received"] = np.inf
    rep_c = check(df_c, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert "IV_ESTIMATE_SUMMARY" in finding_codes(rep_c)
    assert_strict_report_invariants(rep_c)


def test_dirty_boolean_text_received_true_false() -> None:
    df = _make_compliance_df(n_per_arm=200, always_rate=0.10, never_rate=0.40, seed=409)
    df["received"] = np.where(df["received"] == 1, "True", "False")
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert f.details["always_taker_share"] is not None
    assert f.details["never_taker_share"] is not None


def test_dirty_currency_and_commas_in_continuous_instrument() -> None:
    df = _make_exact_f_iv_df(target_f=140.0, n=300, seed=410)
    df["z_iv"] = (df["z_iv"] * 1000.0 + 5000.0).map(lambda v: f"${v:,.2f}")
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert "IV_ESTIMATE_SUMMARY" in finding_codes(rep)


def test_dirty_percentage_strings_in_instrument_and_metric() -> None:
    df = _make_exact_f_iv_df(target_f=140.0, n=300, seed=411)
    df["z_iv"] = (df["z_iv"] * 10.0 + 50.0).map(lambda v: f"{v:.2f}%")
    df["outcome"] = df["outcome"].map(lambda v: f"{v:.2f}%")
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert "IV_ESTIMATE_SUMMARY" in finding_codes(rep)


def test_dirty_ratio_zero_denominator_rows_skipped() -> None:
    df = _make_compliance_df(n_per_arm=200, always_rate=0.10, never_rate=0.35, true_late=5.0, seed=412)
    df["orders"] = np.clip(df["outcome"], 0.1, None)
    df["visits"] = 5.0
    df.loc[df.index[:10], "visits"] = 0.0
    rep = check(df, group="variant", num="orders", den="visits", received_col="received", mode="ab", n_permutations=0)
    f = findings_by_code(rep, "NONCOMPLIANCE_DILUTION")[0]
    assert f.details["n"] == len(df) - 10
    assert_strict_report_invariants(rep)


def test_dirty_utf8_bom_csv_iv(tmp_path: Path) -> None:
    df = _make_exact_f_iv_df(target_f=4.5, n=250, seed=413)
    path = write_csv_tmp(df, tmp_path, name="iv_bom.csv", bom=True)
    rep = check(path, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert findings_by_code(rep, "WEAK_INSTRUMENT")[0].severity is Severity.CRITICAL


def test_dirty_gbk_chinese_csv_compliance(tmp_path: Path) -> None:
    df = _make_compliance_df(n_per_arm=200, always_rate=0.10, never_rate=0.40, seed=414).rename(
        columns={"variant": "分配组", "received": "实际接受", "outcome": "结果"}
    )
    df["分配组"] = np.where(df["分配组"] == "treatment", "实验", "对照")
    path = write_csv_tmp(df, tmp_path, name="iv_gbk.csv", encoding="gbk")
    rep = check(
        path,
        group="分配组",
        control="对照",
        treatment="实验",
        metric="结果",
        received_col="实际接受",
        mode="ab",
        n_permutations=0,
    )
    assert "NONCOMPLIANCE_DILUTION" in finding_codes(rep)


def test_dirty_semicolon_delimiter_csv(tmp_path: Path) -> None:
    df = _make_compliance_df(n_per_arm=200, always_rate=0.1, never_rate=0.4, seed=415)
    path = write_csv_tmp(df, tmp_path, name="iv_semi.csv", sep=";")
    rep = check(path, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert "NONCOMPLIANCE_DILUTION" in finding_codes(rep)


def test_dirty_tab_pipe_at_delimiters_csv(tmp_path: Path) -> None:
    df = _make_exact_f_iv_df(target_f=5.0, n=220, seed=416)
    for sep, fname in (("\t", "iv.tsv"), ("|", "iv_pipe.csv"), ("@", "iv_at.csv")):
        path = write_csv_tmp(df, tmp_path, name=fname, sep=sep)
        rep = check(path, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
        assert findings_by_code(rep, "WEAK_INSTRUMENT")[0].severity is Severity.CRITICAL


def test_dirty_multi_arm_group_with_control_treatment_iv() -> None:
    df = _make_compliance_df(n_per_arm=180, always_rate=0.1, never_rate=0.4, seed=417)
    extra = pd.DataFrame({"variant": ["arm_extra"] * 40, "received": np.zeros(40, dtype=int), "outcome": np.full(40, 10.0)})
    full = pd.concat([df, extra], ignore_index=True)
    rep = check(
        full,
        group="variant",
        control="control",
        treatment="treatment",
        metric="outcome",
        received_col="received",
        mode="ab",
        n_permutations=0,
    )
    assert "NONCOMPLIANCE_DILUTION" in finding_codes(rep)


def test_dirty_boolean_and_float_group_labels_compliance() -> None:
    df_b = _make_compliance_df(n_per_arm=180, always_rate=0.05, never_rate=0.10, seed=418)
    df_b["variant"] = df_b["variant"] == "treatment"
    rep_b = check(df_b, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert "IV_ESTIMATE_SUMMARY" in finding_codes(rep_b)

    df_f = _make_exact_f_iv_df(target_f=140.0, n=250, seed=418)
    df_f["treated"] = df_f["treated"].astype(float)
    rep_f = check(df_f, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert "IV_ESTIMATE_SUMMARY" in finding_codes(rep_f)


def test_dirty_received_and_instrument_excluded_from_candidate_dims() -> None:
    df_c = _make_compliance_df(n_per_arm=200, always_rate=0.05, never_rate=0.10, seed=419)
    rep_c = check(df_c, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert all(bd.dimension != "received" for bd in rep_c.mix_shifts)
    assert "POTENTIAL_LEAKAGE" not in finding_codes(rep_c)

    df_iv = _make_exact_f_iv_df(target_f=150.0, n=250, seed=419)
    rep_iv = check(df_iv, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert all(bd.dimension != "z_iv" for bd in rep_iv.mix_shifts)


# =============================================================================
# Section E: API / CLI / Formatter / Catalog / Config Contracts (19 tests)
# =============================================================================


def test_contract_verdict_critical_on_weak_iv() -> None:
    df = _make_exact_f_iv_df(target_f=4.0, n=250, seed=501)
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert rep.has_critical is True


def test_contract_verdict_warning_on_noncompliance_only() -> None:
    df = _make_compliance_df(n_per_arm=250, always_rate=0.10, never_rate=0.40, true_late=4.0, seed=502)
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert rep.verdict == "PROCEED_WITH_CAUTION"
    assert rep.has_critical is False


def test_contract_verdict_looks_sound_on_strong_iv_info() -> None:
    df = _make_compliance_df(n_per_arm=250, always_rate=0.05, never_rate=0.10, true_late=4.0, seed=503)
    rep = check(df, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert rep.verdict == "LOOKS_SOUND"
    assert "iv_compliance" in rep.passed_checks


def test_contract_passed_checks_excludes_iv_compliance_when_flagged() -> None:
    df = _make_exact_f_iv_df(target_f=15.0, n=250, seed=504)
    rep = check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert "iv_compliance" not in rep.passed_checks


def test_contract_skipped_checks_unlock_hint_without_flags() -> None:
    df = _make_compliance_df(seed=505)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    sk = next(s for s in rep.skipped_checks if s.check == "iv_compliance")
    assert sk.unlock_hint is not None
    assert "--received" in sk.unlock_hint and "--instrument" in sk.unlock_hint


def test_contract_next_question_and_guardrails_all_three_codes() -> None:
    r_weak = check(_make_exact_f_iv_df(target_f=4.0, n=250, seed=506), group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    r_dil = check(_make_compliance_df(n_per_arm=250, always_rate=0.1, never_rate=0.4, seed=506), group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    r_info = check(_make_exact_f_iv_df(target_f=150.0, n=250, seed=506), group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)

    assert "Anderson-Rubin" in (findings_by_code(r_weak, "WEAK_INSTRUMENT")[0].next_question or "")
    assert "exclusion restriction" in (findings_by_code(r_dil, "NONCOMPLIANCE_DILUTION")[0].next_question or "")
    assert "exclusion restriction" in (findings_by_code(r_info, "IV_ESTIMATE_SUMMARY")[0].next_question or "")
    for rep in (r_weak, r_dil, r_info):
        assert len(rep.interpretation_guardrails) >= 2


def test_contract_to_dict_and_strict_json_all_regimes() -> None:
    # Include exact pi1==0 case where late_2sls is None
    z = np.array([0] * 40 + [1] * 40)
    d = np.array([0] * 20 + [1] * 20 + [0] * 20 + [1] * 20)
    df_zero = pd.DataFrame({"variant": np.where(z == 1, "treatment", "control"), "received": d, "outcome": np.linspace(1.0, 2.0, 80)})

    for rep in (
        check(df_zero, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0),
        check(_make_compliance_df(n_per_arm=200, always_rate=0.1, never_rate=0.4, seed=507), group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0),
        check(_make_exact_f_iv_df(target_f=150.0, n=250, seed=507), group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0),
    ):
        parsed = assert_strict_report_invariants(rep)
        assert parsed == rep.to_dict()


def test_contract_to_text_compact_and_verbose() -> None:
    r_info = check(_make_compliance_df(n_per_arm=200, always_rate=0.05, never_rate=0.10, seed=508), group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    assert "[INFO] IV_ESTIMATE_SUMMARY" in r_info.to_text(verbose=False)
    assert "[INFO] IV_ESTIMATE_SUMMARY" in r_info.to_text(verbose=True)

    r_weak = check(_make_exact_f_iv_df(target_f=4.0, n=250, seed=508), group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0)
    assert "WEAK_INSTRUMENT" in r_weak.to_text(verbose=False)
    assert "WEAK_INSTRUMENT" in r_weak.to_text(verbose=True)


def test_contract_to_markdown_renders_iv_findings() -> None:
    r_dil = check(_make_compliance_df(n_per_arm=200, always_rate=0.1, never_rate=0.4, seed=509), group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    md = r_dil.to_markdown()
    assert "**WARNING `NONCOMPLIANCE_DILUTION`** (`received`)" in md
    assert "*Next question*:" in md


def test_contract_check_path_matches_check_dataframe(tmp_path: Path) -> None:
    df = _make_exact_f_iv_df(target_f=140.0, n=250, seed=510)
    path = write_csv_tmp(df, tmp_path, name="iv_eq.csv")
    d_df = findings_by_code(check(df, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    d_path = findings_by_code(check(path, group="treated", metric="outcome", instrument_col="z_iv", mode="observational", n_permutations=0), "IV_ESTIMATE_SUMMARY")[0].details
    for k in ("effective_f", "late_2sls", "itt_reduced_form"):
        assert abs(d_df[k] - d_path[k]) < 1e-8


def test_contract_cli_received_flag_all_formats(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_compliance_df(n_per_arm=200, always_rate=0.1, never_rate=0.4, seed=511), tmp_path, name="cli_rec.csv")
    for fmt, needle in (("text", "NONCOMPLIANCE_DILUTION"), ("json", '"NONCOMPLIANCE_DILUTION"'), ("md", "`NONCOMPLIANCE_DILUTION`")):
        rc = cli_main(["check", str(path), "--group", "variant", "--metric", "outcome", "--received", "received", "--mode", "ab", "--permutations", "0", "--format", fmt])
        assert rc == 0
        assert needle in capsys.readouterr().out


def test_contract_cli_instrument_flag_all_formats(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_exact_f_iv_df(target_f=5.0, n=250, seed=512), tmp_path, name="cli_iv.csv")
    for fmt, needle in (("text", "WEAK_INSTRUMENT"), ("json", '"WEAK_INSTRUMENT"'), ("md", "`WEAK_INSTRUMENT`")):
        rc = cli_main(["check", str(path), "--group", "treated", "--metric", "outcome", "--instrument", "z_iv", "--mode", "observational", "--permutations", "0", "--format", fmt])
        assert rc == 0
        assert needle in capsys.readouterr().out


def test_contract_cli_both_received_and_instrument_returns_exit_1(tmp_path: Path, capsys) -> None:
    df = _make_compliance_df(seed=513)
    df["z_iv"] = np.linspace(0.0, 1.0, len(df))
    path = write_csv_tmp(df, tmp_path, name="both_iv.csv")
    rc = cli_main(["check", str(path), "--group", "variant", "--metric", "outcome", "--received", "received", "--instrument", "z_iv", "--permutations", "0"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "Error:" in err and "Hint:" in err and "Traceback" not in err


def test_contract_cli_strict_exit_code_2_on_weak_iv(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_exact_f_iv_df(target_f=4.0, n=250, seed=514), tmp_path, name="strict_iv.csv")
    rc = cli_main(["check", str(path), "--group", "treated", "--metric", "outcome", "--instrument", "z_iv", "--mode", "observational", "--permutations", "0", "--strict"])
    assert rc == 2
    capsys.readouterr()


def test_contract_cli_strict_exit_code_0_on_noncompliance_warning_only(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_compliance_df(n_per_arm=250, always_rate=0.10, never_rate=0.40, seed=515), tmp_path, name="strict_warn.csv")
    rc = cli_main(["check", str(path), "--group", "variant", "--metric", "outcome", "--received", "received", "--mode", "ab", "--permutations", "0", "--strict"])
    assert rc == 0
    capsys.readouterr()


def test_contract_cli_explain_weak_instrument_text_and_json(capsys) -> None:
    assert cli_main(["explain", "WEAK_INSTRUMENT"]) == 0
    txt = capsys.readouterr().out
    assert "Code: WEAK_INSTRUMENT (probe: iv_compliance)" in txt

    assert cli_main(["explain", "weak_instrument", "--format", "json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["code"] == "WEAK_INSTRUMENT" and doc["probe"] == "iv_compliance"


def test_contract_cli_explain_noncompliance_and_iv_summary(capsys) -> None:
    for code in ("NONCOMPLIANCE_DILUTION", "IV_ESTIMATE_SUMMARY"):
        assert cli_main(["explain", code]) == 0
        assert f"Code: {code}" in capsys.readouterr().out
        assert cli_main(["explain", code, "--format", "json"]) == 0
        assert json.loads(capsys.readouterr().out)["code"] == code


def test_contract_cli_list_checks_includes_all_three_iv_codes(capsys) -> None:
    assert cli_main(["list-checks"]) == 0
    txt = capsys.readouterr().out
    for code in ("WEAK_INSTRUMENT", "NONCOMPLIANCE_DILUTION", "IV_ESTIMATE_SUMMARY"):
        assert code in txt

    assert cli_main(["list-checks", "--format", "json"]) == 0
    codes = {r["code"] for r in json.loads(capsys.readouterr().out) if r["probe"] == "iv_compliance"}
    assert codes == {"WEAK_INSTRUMENT", "NONCOMPLIANCE_DILUTION", "IV_ESTIMATE_SUMMARY"}


def test_contract_catalog_entries_complete() -> None:
    for code in ("WEAK_INSTRUMENT", "NONCOMPLIANCE_DILUTION", "IV_ESTIMATE_SUMMARY"):
        doc = CHECK_CATALOG[code]
        assert doc.probe == "iv_compliance"
        assert doc.activation and doc.what_it_checks and doc.false_positive_boundary and doc.agent_guidance
