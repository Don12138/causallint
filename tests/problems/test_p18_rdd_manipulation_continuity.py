"""Problem P18: RDD Running-Variable Manipulation, Covariate Jumps & Local Linear RDD unit test suite.

Covers `src/causallint/checks/rdd.py` across true-positive detection regimes,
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

from causallint import InputValidationError, MetricKind, MetricSpec, OverallEffect, Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks.rdd import _local_linear_rdd, run_rdd_checks
from causallint.cli import main as cli_main
from causallint.stats import bh_fdr
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_clean_rdd_df(
    *,
    n: int = 400,
    cutoff: float = 70.0,
    span: float = 30.0,
    tau: float = 4.0,
    slope_left: float = 0.2,
    slope_right: float = 0.2,
    noise_sd: float = 1.5,
    seed: int = 1801,
) -> pd.DataFrame:
    """Clean sharp RDD with symmetric smooth running variable around cutoff and no manipulation."""
    rng = np.random.default_rng(seed)
    half = n // 2
    # Exact symmetric uniform placement around cutoff guarantees zero accidental bunching
    r_left = cutoff - rng.uniform(0.05, span, size=half)
    r_right = cutoff + rng.uniform(0.05, span, size=n - half)
    r = np.concatenate([r_left, r_right])
    d = (r >= cutoff).astype(int)
    dist = r - cutoff
    y = 50.0 + np.where(d == 1, slope_right * dist + tau, slope_left * dist) + rng.normal(0.0, noise_sd, size=n)
    return pd.DataFrame({"eligible": d, "score": r, "outcome": y})


def _make_bunched_rdd_df(
    *,
    n_left_near: int = 40,
    n_right_near: int = 160,
    n_far_each: int = 100,
    cutoff: float = 70.0,
    seed: int = 1802,
) -> pd.DataFrame:
    """RDD with controlled asymmetric density right around the cutoff."""
    rng = np.random.default_rng(seed)
    r_far_l = cutoff - rng.uniform(12.0, 30.0, size=n_far_each)
    r_near_l = cutoff - rng.uniform(0.05, 6.0, size=n_left_near)
    r_near_r = cutoff + rng.uniform(0.05, 6.0, size=n_right_near)
    r_far_r = cutoff + rng.uniform(12.0, 30.0, size=n_far_each)
    r = np.concatenate([r_far_l, r_near_l, r_near_r, r_far_r])
    d = (r >= cutoff).astype(int)
    y = 50.0 + 0.2 * (r - cutoff) + 3.0 * d + rng.normal(0.0, 1.5, size=len(r))
    return pd.DataFrame({"eligible": d, "score": r, "outcome": y})


def _make_flip_rdd_df(
    *,
    n: int = 400,
    cutoff: float = 50.0,
    global_slope: float = 1.5,
    local_tau: float = -6.0,
    noise_sd: float = 1.0,
    seed: int = 1803,
) -> pd.DataFrame:
    """RDD where strong slope makes naive global mean difference opposite in sign to true local jump."""
    rng = np.random.default_rng(seed)
    half = n // 2
    r = np.concatenate([cutoff - rng.uniform(0.05, 25.0, size=half), cutoff + rng.uniform(0.05, 25.0, size=n - half)])
    d = (r >= cutoff).astype(int)
    y = 100.0 + global_slope * (r - cutoff) + local_tau * d + rng.normal(0.0, noise_sd, size=n)
    return pd.DataFrame({"eligible": d, "score": r, "outcome": y})


# =============================================================================
# Section A: True-Positive Detection Regimes (27 tests)
# =============================================================================


def test_tp_manipulation_right_bunching_critical() -> None:
    df = _make_bunched_rdd_df(n_left_near=35, n_right_near=150, n_far_each=100, cutoff=70.0, seed=101)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "RDD_MANIPULATION_DETECTED")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["right_share"] > 0.65
    assert hits[0].details["p_value"] < 0.001


def test_tp_manipulation_left_bunching_critical() -> None:
    df = _make_bunched_rdd_df(n_left_near=150, n_right_near=35, n_far_each=100, cutoff=70.0, seed=102)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "RDD_MANIPULATION_DETECTED")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["right_share"] < 0.35


def test_tp_manipulation_moderate_bunching_warning() -> None:
    # Inner window exact counts: 32 left vs 58 right -> n=90, right_share=0.644, binom p = 0.0079 in [0.001, 0.01)
    rng = np.random.default_rng(103)
    r = np.concatenate(
        [
            70.0 - rng.uniform(15.0, 30.0, size=150),
            70.0 - rng.uniform(0.05, 1.5, size=32),
            70.0 + rng.uniform(0.05, 1.5, size=58),
            70.0 + rng.uniform(15.0, 30.0, size=150),
        ]
    )
    d = (r >= 70.0).astype(int)
    y = 50.0 + 2.0 * d + rng.normal(0.0, 1.0, size=len(r))
    df = pd.DataFrame({"eligible": d, "score": r, "outcome": y})
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_MANIPULATION_DETECTED")[0]
    assert f.severity is Severity.WARNING
    assert 0.001 <= f.details["p_value"] < 0.01


def test_tp_manipulation_point_mass_exact_cutoff() -> None:
    # Strategic heaping right at score == 70.0 (counted as >= 0.0 on right side)
    df = _make_clean_rdd_df(n=300, cutoff=70.0, seed=104)
    heap = pd.DataFrame({"eligible": np.ones(80, dtype=int), "score": np.full(80, 70.0), "outcome": np.full(80, 54.0)})
    full = pd.concat([df, heap], ignore_index=True)
    rep = check(full, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_MANIPULATION_DETECTED")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["n_right"] > f.details["n_left"]


def test_tp_manipulation_inner_window_05h_detection() -> None:
    # Balanced globally (200 left vs 200 right), yet tightly bunched on right just above cutoff
    rng = np.random.default_rng(105)
    r = np.concatenate(
        [
            50.0 - rng.uniform(8.0, 25.0, size=180),
            50.0 - rng.uniform(0.1, 2.0, size=20),
            50.0 + rng.uniform(0.1, 2.0, size=120),
            50.0 + rng.uniform(8.0, 25.0, size=80),
        ]
    )
    d = (r >= 50.0).astype(int)
    y = 20.0 + 3.0 * d + rng.normal(0.0, 1.0, size=len(r))
    df = pd.DataFrame({"eligible": d, "score": r, "outcome": y})
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_MANIPULATION_DETECTED")[0]
    assert f.severity is Severity.CRITICAL


def test_tp_manipulation_outer_window_fallback_small_n() -> None:
    # Small dataset (n=46) where inner window 0.5*h has < 30 points -> falls back to full h window
    rng = np.random.default_rng(106)
    r = np.concatenate(
        [
            50.0 - rng.uniform(10.0, 18.0, size=5),
            50.0 + rng.uniform(10.0, 18.0, size=31),
            50.0 - rng.uniform(25.0, 30.0, size=5),
            50.0 + rng.uniform(25.0, 30.0, size=5),
        ]
    )
    d = (r >= 50.0).astype(int)
    y = 10.0 + 2.0 * d + rng.normal(0.0, 1.0, size=len(r))
    df = pd.DataFrame({"eligible": d, "score": r, "outcome": y})
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_MANIPULATION_DETECTED")[0]
    assert f.details["n_left"] + f.details["n_right"] >= 30


def test_tp_manipulation_negative_cutoff() -> None:
    df = _make_bunched_rdd_df(n_left_near=25, n_right_near=120, n_far_each=80, cutoff=-10.5, seed=107)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=-10.5, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_MANIPULATION_DETECTED")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["cutoff"] == -10.5


def test_tp_manipulation_zero_cutoff() -> None:
    df = _make_bunched_rdd_df(n_left_near=25, n_right_near=120, n_far_each=80, cutoff=0.0, seed=108)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=0.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_MANIPULATION_DETECTED")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["cutoff"] == 0.0


def test_tp_covariate_jump_single_numeric_critical() -> None:
    rng = np.random.default_rng(109)
    df = _make_clean_rdd_df(n=400, cutoff=70.0, seed=109)
    # Pre-treatment covariate jumps sharply (+1.2 SD) at cutoff
    df["age_baseline"] = 40.0 + 10.0 * rng.normal(size=len(df)) + np.where(df["score"] >= 70.0, 12.0, 0.0)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "RDD_COVARIATE_JUMP")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].dimension == "age_baseline"
    assert hits[0].details["jumped_covariates"][0]["jump_sd"] >= 0.40


def test_tp_covariate_jump_moderate_warning() -> None:
    # Controlled covariate jump with 0.25 <= jump_sd < 0.40 and p < 0.01 -> WARNING (not CRITICAL)
    rng = np.random.default_rng(110)
    df = _make_clean_rdd_df(n=1200, cutoff=70.0, seed=110)
    # Linear slope in score makes global SD ~ 20, while local linear RDD removes slope so jump = 6.2 (~0.31 SD) has tiny SE
    dist = df["score"].to_numpy() - 70.0
    df["income_pre"] = 100.0 + 1.0 * dist + np.where(dist >= 0.0, 6.2, 0.0) + rng.normal(0.0, 1.0, size=len(df))
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, dims=["income_pre"], mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_COVARIATE_JUMP")[0]
    assert f.severity is Severity.WARNING
    jsd = f.details["jumped_covariates"][0]["jump_sd"]
    assert 0.25 <= jsd < 0.40


def test_tp_covariate_jump_negative_direction_critical() -> None:
    rng = np.random.default_rng(111)
    df = _make_clean_rdd_df(n=400, cutoff=70.0, seed=111)
    df["baseline_risk"] = 50.0 + 5.0 * rng.normal(size=len(df)) - np.where(df["score"] >= 70.0, 8.0, 0.0)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_COVARIATE_JUMP")[0]
    assert f.severity is Severity.CRITICAL
    assert f.details["jumped_covariates"][0]["jump"] < 0.0


def test_tp_covariate_jump_multiple_covariates_ranked_by_jump_sd() -> None:
    rng = np.random.default_rng(112)
    df = _make_clean_rdd_df(n=800, cutoff=70.0, seed=112)
    df["clean_x"] = rng.normal(0.0, 1.0, size=len(df))
    df["small_jump"] = rng.normal(0.0, 1.0, size=len(df)) + np.where(df["score"] >= 70.0, 1.4, 0.0)
    df["big_jump"] = rng.normal(0.0, 1.0, size=len(df)) + np.where(df["score"] >= 70.0, 3.5, 0.0)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_COVARIATE_JUMP")[0]
    assert f.dimension == "big_jump"
    jumped = f.details["jumped_covariates"]
    assert len(jumped) == 2
    assert jumped[0]["dimension"] == "big_jump"
    assert jumped[1]["dimension"] == "small_jump"
    assert jumped[0]["jump_sd"] > jumped[1]["jump_sd"]


def test_tp_covariate_jump_survives_bh_fdr_among_many_clean_dims() -> None:
    rng = np.random.default_rng(113)
    df = _make_clean_rdd_df(n=700, cutoff=70.0, seed=113)
    for idx in range(8):
        df[f"noise_{idx}"] = rng.normal(0.0, 1.0, size=len(df))
    df["bad_cov"] = rng.normal(0.0, 1.0, size=len(df)) + np.where(df["score"] >= 70.0, 2.5, 0.0)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_COVARIATE_JUMP")[0]
    assert f.dimension == "bad_cov"
    assert f.details["jumped_covariates"][0]["q_value"] < 0.05


def test_tp_global_vs_local_flip_positive_global_negative_local() -> None:
    df = _make_flip_rdd_df(n=400, cutoff=50.0, global_slope=1.5, local_tau=-6.0, seed=114)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_GLOBAL_VS_LOCAL_FLIP")[0]
    assert f.severity is Severity.WARNING
    assert f.details["global_diff"] > 0.0
    assert f.details["local_rdd_effect"] < 0.0


def test_tp_global_vs_local_flip_negative_global_positive_local() -> None:
    df = _make_flip_rdd_df(n=400, cutoff=50.0, global_slope=-1.5, local_tau=6.0, seed=115)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_GLOBAL_VS_LOCAL_FLIP")[0]
    assert f.severity is Severity.WARNING
    assert f.details["global_diff"] < 0.0
    assert f.details["local_rdd_effect"] > 0.0


def test_tp_global_vs_local_flip_significant_global_nonsig_opposite_local() -> None:
    # Steep positive global slope gives massive positive global diff (p << 0.001), small negative local jump (p >= 0.05)
    df = _make_flip_rdd_df(n=400, cutoff=50.0, global_slope=2.0, local_tau=-0.8, noise_sd=3.0, seed=116)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_GLOBAL_VS_LOCAL_FLIP")[0]
    assert rep.overall.p_value < 0.05
    assert f.details["local_rdd_effect"] < 0.0


def test_tp_global_vs_local_flip_nonsig_global_sig_opposite_local() -> None:
    # Tune global slope so global diff is slightly negative (p >= 0.05), while local jump is sharply positive (p < 0.001)
    rng = np.random.default_rng(117)
    n = 400
    r = np.concatenate([50.0 - rng.uniform(0.05, 25.0, size=200), 50.0 + rng.uniform(0.05, 25.0, size=200)])
    d = (r >= 50.0).astype(int)
    dist = r - 50.0
    y = 50.0 - 0.205 * dist + 5.0 * d + rng.normal(0.0, 1.5, size=n)
    df = pd.DataFrame({"eligible": d, "score": r, "outcome": y})
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    assert rep.overall.abs_diff < 0.0
    assert rep.overall.p_value >= 0.05
    f = findings_by_code(rep, "RDD_GLOBAL_VS_LOCAL_FLIP")[0]
    assert f.details["local_rdd_effect"] > 0.0
    assert f.details["local_rdd_p"] < 0.05


def test_tp_global_vs_local_flip_nonlinear_cubic_confounding() -> None:
    rng = np.random.default_rng(118)
    n = 400
    r = np.concatenate([0.0 - rng.uniform(0.05, 4.0, size=200), 0.0 + rng.uniform(0.05, 4.0, size=200)])
    d = (r >= 0.0).astype(int)
    y = 10.0 + 0.5 * (r**3) - 3.5 * d + rng.normal(0.0, 0.8, size=n)
    df = pd.DataFrame({"eligible": d, "score": r, "outcome": y})
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=0.0, mode="observational", n_permutations=0)
    assert "RDD_GLOBAL_VS_LOCAL_FLIP" in finding_codes(rep)


def test_tp_global_vs_local_flip_binary_outcome() -> None:
    rng = np.random.default_rng(119)
    r = np.concatenate([50.0 - rng.uniform(0.05, 25.0, size=400), 50.0 + rng.uniform(0.05, 25.0, size=400)])
    d = (r >= 50.0).astype(int)
    dist = r - 50.0
    # Probability increases strongly with r overall (global diff > 0), yet drops sharply (-0.55) right at cutoff
    p_y = np.clip(0.75 + 0.032 * dist - 0.55 * d, 0.02, 0.98)
    y = rng.binomial(1, p_y)
    df = pd.DataFrame({"eligible": d, "score": r, "converted": y})
    rep = check(df, group="eligible", metric="converted", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    assert "RDD_GLOBAL_VS_LOCAL_FLIP" in finding_codes(rep)


def test_tp_global_vs_local_flip_ratio_metric() -> None:
    df = _make_flip_rdd_df(n=400, cutoff=50.0, global_slope=1.5, local_tau=-6.0, seed=120)
    df["orders"] = np.clip(df["outcome"], 1.0, None)
    df["visits"] = 10.0
    rep = check(df, group="eligible", num="orders", den="visits", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    assert "RDD_GLOBAL_VS_LOCAL_FLIP" in finding_codes(rep)


def test_tp_co_occurrence_manipulation_and_covariate_jump() -> None:
    rng = np.random.default_rng(121)
    df = _make_bunched_rdd_df(n_left_near=30, n_right_near=140, n_far_each=100, cutoff=70.0, seed=121)
    df["cov_jump"] = rng.normal(0.0, 1.0, size=len(df)) + np.where(df["score"] >= 70.0, 2.0, 0.0)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "RDD_MANIPULATION_DETECTED" in codes
    assert "RDD_COVARIATE_JUMP" in codes
    assert "RDD_LOCAL_SUMMARY" not in codes


def test_tp_co_occurrence_all_three_rdd_alerts() -> None:
    rng = np.random.default_rng(122)
    df = _make_bunched_rdd_df(n_left_near=30, n_right_near=140, n_far_each=100, cutoff=70.0, seed=122)
    dist = df["score"].to_numpy() - 70.0
    d = df["eligible"].to_numpy()
    df["outcome"] = 100.0 + 1.5 * dist - 6.0 * d + rng.normal(0.0, 1.0, size=len(df))
    df["cov_jump"] = rng.normal(0.0, 1.0, size=len(df)) + 2.0 * d
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert {"RDD_MANIPULATION_DETECTED", "RDD_COVARIATE_JUMP", "RDD_GLOBAL_VS_LOCAL_FLIP"}.issubset(codes)
    assert "RDD_LOCAL_SUMMARY" not in codes


def test_tp_manipulation_suppresses_rdd_local_summary() -> None:
    df = _make_bunched_rdd_df(n_left_near=30, n_right_near=140, n_far_each=100, cutoff=70.0, seed=123)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_MANIPULATION_DETECTED" in finding_codes(rep)
    assert "RDD_LOCAL_SUMMARY" not in finding_codes(rep)


def test_tp_covariate_jump_suppresses_rdd_local_summary() -> None:
    rng = np.random.default_rng(124)
    df = _make_clean_rdd_df(n=400, cutoff=70.0, seed=124)
    df["bad_x"] = rng.normal(0.0, 1.0, size=len(df)) + np.where(df["score"] >= 70.0, 2.0, 0.0)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_COVARIATE_JUMP" in finding_codes(rep)
    assert "RDD_LOCAL_SUMMARY" not in finding_codes(rep)


def test_tp_clean_sharp_rdd_positive_jump_emits_local_summary() -> None:
    df = _make_clean_rdd_df(n=400, cutoff=70.0, tau=5.0, seed=125)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "RDD_LOCAL_SUMMARY")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert abs(hits[0].details["local_rdd_effect"] - 5.0) < 1.5
    assert hits[0].details["local_rdd_p"] < 0.01


def test_tp_clean_sharp_rdd_zero_jump_emits_local_summary() -> None:
    df = _make_clean_rdd_df(n=400, cutoff=70.0, tau=0.0, slope_left=0.0, slope_right=0.0, seed=1801)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "RDD_LOCAL_SUMMARY")
    assert len(hits) == 1
    assert hits[0].details["local_rdd_p"] > 0.05


def test_tp_fuzzy_rdd_noisy_group_assignment_around_cutoff() -> None:
    rng = np.random.default_rng(127)
    df = _make_clean_rdd_df(n=400, cutoff=70.0, tau=4.0, seed=127)
    # Fuzzy assignment: 15% crossover around cutoff
    flip = rng.uniform(size=len(df)) < 0.15
    df["eligible"] = np.where(flip, 1 - df["eligible"], df["eligible"])
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)


# =============================================================================
# Section B: True-Negative & Boundary Anti-False-Positive Regimes (20 tests)
# =============================================================================


def test_tn_uniform_running_var_no_manipulation() -> None:
    df = _make_clean_rdd_df(n=400, cutoff=70.0, seed=201)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_MANIPULATION_DETECTED" not in finding_codes(rep)


def test_tn_symmetric_gaussian_centered_at_cutoff_no_manipulation() -> None:
    rng = np.random.default_rng(202)
    z = rng.normal(0.0, 10.0, size=250)
    # Antithetic symmetric pairing guarantees exact balanced density at cutoff
    r = 70.0 + np.concatenate([z, -z])
    d = (r >= 70.0).astype(int)
    y = 20.0 + 3.0 * d + rng.normal(0.0, 1.5, size=len(r))
    df = pd.DataFrame({"eligible": d, "score": r, "outcome": y})
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_MANIPULATION_DETECTED" not in finding_codes(rep)


def test_tn_large_n_tiny_imbalance_below_6pp_guard() -> None:
    # Inner window has 1410 left vs 1590 right -> right_share = 0.53 (p < 0.002), yet |0.53 - 0.5| = 0.03 < 0.06
    rng = np.random.default_rng(203)
    r = np.concatenate(
        [
            50.0 - rng.uniform(10.0, 20.0, size=1000),
            50.0 - rng.uniform(0.05, 1.0, size=1410),
            50.0 + rng.uniform(0.05, 1.0, size=1590),
            50.0 + rng.uniform(10.0, 20.0, size=1000),
        ]
    )
    d = (r >= 50.0).astype(int)
    y = 10.0 + 2.0 * d + rng.normal(0.0, 1.0, size=len(r))
    df = pd.DataFrame({"eligible": d, "score": r, "outcome": y})
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    assert "RDD_MANIPULATION_DETECTED" not in finding_codes(rep)


def test_tn_small_n_large_share_not_significant_p_ge_001() -> None:
    # Inner window has 17 left vs 25 right (right_share = 0.595 >= 0.56, yet binomial p = 0.28 >= 0.01)
    rng = np.random.default_rng(204)
    r = np.concatenate(
        [
            50.0 - rng.uniform(15.0, 25.0, size=100),
            50.0 - rng.uniform(0.05, 1.0, size=17),
            50.0 + rng.uniform(0.05, 1.0, size=25),
            50.0 + rng.uniform(15.0, 25.0, size=100),
        ]
    )
    d = (r >= 50.0).astype(int)
    y = 10.0 + 2.0 * d + rng.normal(0.0, 1.0, size=len(r))
    df = pd.DataFrame({"eligible": d, "score": r, "outcome": y})
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    assert "RDD_MANIPULATION_DETECTED" not in finding_codes(rep)


def test_tn_continuous_linear_covariate_no_jump() -> None:
    # Strongly correlated with r globally (huge global SMD), yet strictly continuous at cutoff -> NO jump!
    rng = np.random.default_rng(205)
    df = _make_clean_rdd_df(n=400, cutoff=70.0, seed=205)
    df["smooth_income"] = 100.0 + 3.0 * (df["score"] - 70.0) + rng.normal(0.0, 2.0, size=len(df))
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, dims=["smooth_income"], mode="observational", n_permutations=0)
    assert "RDD_COVARIATE_JUMP" not in finding_codes(rep)


def test_tn_continuous_kinked_covariate_continuous_at_cutoff_no_jump() -> None:
    # Slope changes at cutoff (kink), level stays strictly continuous -> local linear RDD absorbs kink!
    rng = np.random.default_rng(206)
    df = _make_clean_rdd_df(n=500, cutoff=70.0, seed=206)
    dist = df["score"].to_numpy() - 70.0
    df["kinked_x"] = 50.0 + 1.0 * dist + 2.0 * np.maximum(dist, 0.0) + rng.normal(0.0, 1.5, size=len(df))
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, dims=["kinked_x"], mode="observational", n_permutations=0)
    assert "RDD_COVARIATE_JUMP" not in finding_codes(rep)


def test_tn_small_covariate_jump_below_025_sd_guard() -> None:
    # Huge N makes a 0.14 SD jump statistically significant (p < 0.001), yet practical < 0.25 SD guard suppresses alarm
    rng = np.random.default_rng(207)
    df = _make_clean_rdd_df(n=2000, cutoff=70.0, seed=207)
    df["tiny_cov"] = rng.normal(0.0, 1.0, size=len(df)) + np.where(df["score"] >= 70.0, 0.14, 0.0)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, dims=["tiny_cov"], mode="observational", n_permutations=0)
    assert "RDD_COVARIATE_JUMP" not in finding_codes(rep)


def test_tn_post_treatment_covariate_excluded_from_rdd_jump() -> None:
    rng = np.random.default_rng(208)
    df = _make_clean_rdd_df(n=400, cutoff=70.0, seed=208)
    df["post_clicks"] = rng.normal(0.0, 1.0, size=len(df)) + np.where(df["score"] >= 70.0, 3.0, 0.0)
    rep = check(
        df,
        group="eligible",
        metric="outcome",
        running_var="score",
        cutoff=70.0,
        post_treatment=["post_clicks"],
        mode="observational",
        n_permutations=0,
    )
    assert "RDD_COVARIATE_JUMP" not in finding_codes(rep)


def test_tn_categorical_and_boolean_covariates_ignored_by_cov_jump() -> None:
    df = _make_clean_rdd_df(n=300, cutoff=70.0, seed=209)
    df["region"] = np.where(df["score"] >= 70.0, "north", "south")
    df["is_vip"] = df["score"] >= 70.0
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, dims=["region", "is_vip"], mode="observational", n_permutations=0)
    assert "RDD_COVARIATE_JUMP" not in finding_codes(rep)


def test_tn_constant_covariate_skipped_safely() -> None:
    df = _make_clean_rdd_df(n=300, cutoff=70.0, seed=210)
    df["const_cov"] = 5.0
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, dims=["const_cov"], mode="observational", n_permutations=0)
    assert "RDD_COVARIATE_JUMP" not in finding_codes(rep)


def test_tn_same_sign_global_and_local_no_flip() -> None:
    df = _make_clean_rdd_df(n=400, cutoff=70.0, tau=5.0, slope_left=0.5, slope_right=0.5, seed=211)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_GLOBAL_VS_LOCAL_FLIP" not in finding_codes(rep)
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)


def test_tn_opposite_sign_both_nonsignificant_no_flip() -> None:
    # Direct test with overall nonsig (+0.05, p=0.6) and local nonsig (-0.05, p=0.7) -> NO flip
    df = _make_clean_rdd_df(n=200, cutoff=50.0, tau=0.0, slope_left=0.0, slope_right=0.0, noise_sd=8.0, seed=212)
    df_c = df.loc[df["eligible"] == 0]
    df_t = df.loc[df["eligible"] == 1]
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    # Compute actual local rdd sign and set overall to small opposite sign with high p=0.60
    r = df["score"].to_numpy()
    y = df["outcome"].to_numpy()
    res = _local_linear_rdd(r, y, cutoff=50.0, bandwidth=15.0)
    assert res is not None and res[2] >= 0.05
    opp_sign = -np.sign(res[0]) if abs(res[0]) > 1e-6 else 1.0
    ov = OverallEffect(
        control_label="0",
        treatment_label="1",
        n_control=len(df_c),
        n_treatment=len(df_t),
        control_value=50.0,
        treatment_value=50.0 + float(opp_sign) * 0.05,
        abs_diff=float(opp_sign) * 0.05,
        rel_diff=0.001,
        se=0.5,
        p_value=0.60,
        ci_low=-1.0,
        ci_high=1.0,
        test_name="welch_t",
    )
    findings = run_rdd_checks(df_c, df_t, "score", 50.0, [], spec, ov, alpha=0.05)
    assert all(f.code != "RDD_GLOBAL_VS_LOCAL_FLIP" for f in findings)


def test_tn_n_below_40_returns_empty() -> None:
    df = _make_clean_rdd_df(n=39, cutoff=70.0, seed=213)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert not (codes & {"RDD_MANIPULATION_DETECTED", "RDD_COVARIATE_JUMP", "RDD_GLOBAL_VS_LOCAL_FLIP", "RDD_LOCAL_SUMMARY"})


def test_tn_constant_running_var_returns_empty() -> None:
    df = _make_clean_rdd_df(n=100, cutoff=70.0, seed=214)
    df["score"] = 70.0
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert not (codes & {"RDD_MANIPULATION_DETECTED", "RDD_COVARIATE_JUMP", "RDD_GLOBAL_VS_LOCAL_FLIP", "RDD_LOCAL_SUMMARY"})


def test_tn_cutoff_far_outside_data_range_no_local_rdd() -> None:
    df = _make_clean_rdd_df(n=100, cutoff=70.0, span=20.0, seed=215)
    # Cutoff 500 is far above max(score) ~ 90 -> n_right == 0 so local RDD returns None without crash
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=500.0, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" not in finding_codes(rep)
    assert "RDD_GLOBAL_VS_LOCAL_FLIP" not in finding_codes(rep)


def test_tn_fewer_than_8_points_on_one_side_local_rdd_none() -> None:
    r = np.concatenate([np.linspace(-5.0, -0.5, 7), np.linspace(0.5, 5.0, 50)])
    y = 1.0 + 2.0 * (r >= 0.0)
    assert _local_linear_rdd(r, y, cutoff=0.0, bandwidth=10.0) is None


def test_tn_fewer_than_30_valid_outcome_rows_skips_local_rdd() -> None:
    df = _make_clean_rdd_df(n=80, cutoff=70.0, seed=217)
    # Keep only 24 non-NaN outcomes (< 30)
    df.loc[df.index[12:40], "outcome"] = np.nan
    df.loc[df.index[52:], "outcome"] = np.nan
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" not in finding_codes(rep)
    assert "RDD_GLOBAL_VS_LOCAL_FLIP" not in finding_codes(rep)


def test_tn_no_rdd_flags_skips_probe() -> None:
    df = _make_clean_rdd_df(n=200, cutoff=70.0, seed=218)
    rep = check(df, group="eligible", metric="outcome", mode="observational", n_permutations=0)
    assert any(sk.check == "rdd" for sk in rep.skipped_checks)
    assert not (finding_codes(rep) & {"RDD_MANIPULATION_DETECTED", "RDD_COVARIATE_JUMP", "RDD_GLOBAL_VS_LOCAL_FLIP", "RDD_LOCAL_SUMMARY"})


def test_tn_covariate_with_lt_30_finite_values_skipped() -> None:
    rng = np.random.default_rng(219)
    df = _make_clean_rdd_df(n=120, cutoff=70.0, seed=219)
    cov = np.full(len(df), np.nan)
    cov[:12] = rng.normal(0.0, 1.0, size=12)
    cov[-12:] = rng.normal(10.0, 1.0, size=12)  # only 24 finite (< 30)
    df["sparse_cov"] = cov
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, dims=["sparse_cov"], mode="observational", n_permutations=0)
    assert "RDD_COVARIATE_JUMP" not in finding_codes(rep)


def test_tn_exact_n_40_eligible_boundary() -> None:
    df = _make_clean_rdd_df(n=40, cutoff=70.0, tau=5.0, seed=220)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)


# =============================================================================
# Section C: Mathematical Invariants & Exact Numerical Cross-Checks (21 tests)
# =============================================================================


def test_math_local_linear_rdd_exact_noiseless_jump_recovery() -> None:
    c = 50.0
    r = np.concatenate([np.linspace(c - 10.0, c - 0.2, 40), np.linspace(c + 0.2, c + 10.0, 40)])
    d = (r >= c).astype(float)
    y = 10.0 + 2.5 * (r - c) + 4.0 * d - 1.5 * d * (r - c)
    res = _local_linear_rdd(r, y, cutoff=c, bandwidth=8.0)
    assert res is not None
    tau, se, p = res
    assert abs(tau - 4.0) < 1e-10
    assert se <= 1e-12
    assert p == 0.0


def test_math_local_linear_rdd_exact_noiseless_zero_jump() -> None:
    c = 25.0
    r = np.concatenate([np.linspace(c - 10.0, c - 0.1, 30), np.linspace(c + 0.1, c + 10.0, 30)])
    d = (r >= c).astype(float)
    y = 5.0 + 3.0 * (r - c) - 2.0 * d * (r - c)  # continuous kink, zero jump
    res = _local_linear_rdd(r, y, cutoff=c, bandwidth=8.0)
    assert res is not None
    tau, se, p = res
    assert abs(tau) < 1e-10
    assert se <= 1e-12
    assert p == 1.0


def test_math_local_linear_rdd_exact_wls_and_hc1_sandwich() -> None:
    rng = np.random.default_rng(303)
    c = 10.0
    h = 5.0
    r = np.concatenate([c - rng.uniform(0.1, 8.0, size=60), c + rng.uniform(0.1, 8.0, size=60)])
    d = (r >= c).astype(float)
    y = 2.0 + 3.0 * d + 0.8 * (r - c) - 0.5 * d * (r - c) + rng.normal(0.0, 1.0, size=120) * (1.0 + 0.5 * np.abs(r - c))
    res = _local_linear_rdd(r, y, cutoff=c, bandwidth=h)
    assert res is not None
    tau, se, p = res

    # Independent manual WLS + HC1 sandwich calculation
    mask = np.abs(r - c) <= h
    dist_w = r[mask] - c
    y_w = y[mask]
    d_w = (dist_w >= 0.0).astype(float)
    w = np.maximum(1.0 - np.abs(dist_w) / h, 1e-3)
    X = np.column_stack([np.ones(len(y_w)), d_w, dist_w, d_w * dist_w])
    W = np.diag(w)
    beta_ref = np.linalg.solve(X.T @ W @ X, X.T @ W @ y_w)
    e = y_w - X @ beta_ref
    inv_xtwx = np.linalg.inv(X.T @ W @ X)
    n = len(y_w)
    cov_ref = (n / (n - 4)) * (inv_xtwx @ (X.T @ np.diag((w * e) ** 2) @ X) @ inv_xtwx)
    se_ref = math.sqrt(float(cov_ref[1, 1]))
    p_ref = float(2.0 * stats.norm.sf(abs(beta_ref[1]) / se_ref))

    assert abs(tau - float(beta_ref[1])) < 1e-11
    assert abs(se - se_ref) < 1e-11
    assert abs(p - p_ref) < 1e-11


def test_math_triangular_kernel_boundary_floor_1e3() -> None:
    # Add an extreme value strictly at |r - c| == bandwidth; floor weight 1e-3 keeps it weakly active (not zero)
    c = 0.0
    h = 4.0
    r_base = np.concatenate([np.linspace(-3.5, -0.2, 20), np.linspace(0.2, 3.5, 20)])
    y_base = 2.0 * (r_base >= 0.0)
    r_ext = np.concatenate([r_base, [h]])
    y_ext = np.concatenate([y_base, [1000.0]])
    tau_base = _local_linear_rdd(r_base, y_base, cutoff=c, bandwidth=h)[0]
    tau_ext = _local_linear_rdd(r_ext, y_ext, cutoff=c, bandwidth=h)[0]
    assert abs(tau_base - 2.0) < 1e-10
    assert tau_ext != tau_base  # boundary point gets small 1e-3 weight, not 0


def test_math_local_linear_rdd_different_slopes_left_right_unbiased() -> None:
    rng = np.random.default_rng(305)
    c = 0.0
    r = np.concatenate([-rng.uniform(0.01, 5.0, size=300), rng.uniform(0.01, 5.0, size=300)])
    d = (r >= c).astype(float)
    y = 10.0 + 3.0 * r - 5.0 * d * r + 2.5 * d + rng.normal(0.0, 1.0, size=600)
    res = _local_linear_rdd(r, y, cutoff=c, bandwidth=2.5)
    assert res is not None
    tau, se, _ = res
    assert abs(tau - 2.5) < 3.0 * se


def test_math_boundary_assignment_r_eq_cutoff_goes_right() -> None:
    # Verify exact boundary r == cutoff counts on right side (d_w == 1.0)
    c = 10.0
    r = np.concatenate([np.linspace(5.0, 9.5, 20), [c], np.linspace(10.5, 15.0, 20)])
    # Give r == c the right-side intercept value (10 + 5 = 15); noiseless recovery must stay exact 5.0
    y = np.where(r >= c, 15.0 + (r - c), 10.0 + (r - c))
    tau, se, _ = _local_linear_rdd(r, y, cutoff=c, bandwidth=6.0)
    assert abs(tau - 5.0) < 1e-10
    assert se <= 1e-12


def test_math_adaptive_bandwidth_exact_formula() -> None:
    df = _make_clean_rdd_df(n=400, cutoff=70.0, seed=307)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    h_reported = findings_by_code(rep, "RDD_LOCAL_SUMMARY")[0].details["bandwidth"]

    r = df["score"].to_numpy(dtype=float)
    h_rot = 0.75 * float(np.std(r)) * (len(r) ** (-0.2))
    abs_d = np.sort(np.abs(r - 70.0))
    min_h = float(abs_d[min(len(abs_d) - 1, max(40, int(0.15 * len(r))))])
    h_ref = max(h_rot, min_h)
    assert abs(h_reported - h_ref) < 1e-12


def test_math_density_inner_window_exact_counts_and_binomial_p() -> None:
    df = _make_bunched_rdd_df(n_left_near=35, n_right_near=145, n_far_each=100, cutoff=70.0, seed=308)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    d = findings_by_code(rep, "RDD_MANIPULATION_DETECTED")[0].details

    r = df["score"].to_numpy(dtype=float)
    dist = r - 70.0
    h_rot = 0.75 * float(np.std(r)) * (len(r) ** (-0.2))
    abs_d = np.sort(np.abs(dist))
    h = max(h_rot, float(abs_d[min(len(abs_d) - 1, max(40, int(0.15 * len(r))))]))
    h_use = 0.5 * h
    d_in = dist[np.abs(dist) <= h_use]
    nl = int(np.sum(d_in < 0.0))
    nr = int(np.sum(d_in >= 0.0))
    p_ref = float(stats.binomtest(nr, nl + nr, p=0.5, alternative="two-sided").pvalue)

    assert abs(d["bandwidth"] - h_use) < 1e-12
    assert d["n_left"] == nl
    assert d["n_right"] == nr
    assert abs(d["right_share"] - nr / (nl + nr)) < 1e-12
    assert abs(d["p_value"] - p_ref) < 1e-12


def test_math_covariate_jump_sd_and_bh_q_exact_cross_check() -> None:
    rng = np.random.default_rng(309)
    df = _make_clean_rdd_df(n=600, cutoff=70.0, seed=309)
    df["c1"] = rng.normal(0.0, 2.0, size=len(df)) + np.where(df["score"] >= 70.0, 5.0, 0.0)
    df["c2"] = rng.normal(0.0, 2.0, size=len(df))
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, dims=["c1", "c2"], mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_COVARIATE_JUMP")[0]
    h = f.details["bandwidth"]
    r = df["score"].to_numpy(dtype=float)

    res1 = _local_linear_rdd(r, df["c1"].to_numpy(dtype=float), cutoff=70.0, bandwidth=h)
    res2 = _local_linear_rdd(r, df["c2"].to_numpy(dtype=float), cutoff=70.0, bandwidth=h)
    q_vals = bh_fdr([res1[2], res2[2]])
    top = f.details["jumped_covariates"][0]
    assert abs(top["jump"] - res1[0]) < 1e-12
    assert abs(top["jump_sd"] - abs(res1[0]) / float(np.std(df["c1"]))) < 1e-12
    assert abs(top["q_value"] - q_vals[0]) < 1e-12


def test_math_running_var_shift_invariance() -> None:
    df1 = _make_clean_rdd_df(n=350, cutoff=70.0, tau=4.0, seed=310)
    df2 = df1.copy()
    shift = 500.0
    df2["score"] += shift
    d1 = findings_by_code(check(df1, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    d2 = findings_by_code(check(df2, group="eligible", metric="outcome", running_var="score", cutoff=70.0 + shift, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    for k in ("bandwidth", "local_rdd_effect", "local_rdd_se", "local_rdd_p"):
        assert abs(d1[k] - d2[k]) < 1e-10


def test_math_running_var_positive_scale_invariance() -> None:
    df1 = _make_clean_rdd_df(n=350, cutoff=70.0, tau=4.0, seed=311)
    scale = 10.0
    df2 = df1.copy()
    df2["score"] *= scale
    d1 = findings_by_code(check(df1, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    d2 = findings_by_code(check(df2, group="eligible", metric="outcome", running_var="score", cutoff=70.0 * scale, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    assert abs(d2["bandwidth"] - scale * d1["bandwidth"]) < 1e-9
    for k in ("local_rdd_effect", "local_rdd_se", "local_rdd_p"):
        assert abs(d1[k] - d2[k]) < 1e-10


def test_math_outcome_shift_invariance() -> None:
    df1 = _make_clean_rdd_df(n=350, cutoff=70.0, tau=4.0, seed=312)
    df2 = df1.copy()
    df2["outcome"] += 250.0
    d1 = findings_by_code(check(df1, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    d2 = findings_by_code(check(df2, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    for k in ("local_rdd_effect", "local_rdd_se", "local_rdd_p"):
        assert abs(d1[k] - d2[k]) < 1e-9


def test_math_outcome_scale_homogeneity() -> None:
    df1 = _make_clean_rdd_df(n=350, cutoff=70.0, tau=4.0, seed=313)
    k_scale = 3.5
    df2 = df1.copy()
    df2["outcome"] *= k_scale
    d1 = findings_by_code(check(df1, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    d2 = findings_by_code(check(df2, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    assert abs(d2["local_rdd_effect"] - k_scale * d1["local_rdd_effect"]) < 1e-9
    assert abs(d2["local_rdd_se"] - k_scale * d1["local_rdd_se"]) < 1e-9
    assert abs(d2["local_rdd_p"] - d1["local_rdd_p"]) < 1e-10


def test_math_outcome_negation_symmetry() -> None:
    df1 = _make_clean_rdd_df(n=350, cutoff=70.0, tau=4.0, seed=314)
    df2 = df1.copy()
    df2["outcome"] = -df2["outcome"]
    d1 = findings_by_code(check(df1, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    d2 = findings_by_code(check(df2, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    assert abs(d1["local_rdd_effect"] + d2["local_rdd_effect"]) < 1e-10
    assert abs(d1["local_rdd_se"] - d2["local_rdd_se"]) < 1e-10
    assert abs(d1["local_rdd_p"] - d2["local_rdd_p"]) < 1e-10


def test_math_running_var_mirror_reflection() -> None:
    c = 70.0
    df1 = _make_clean_rdd_df(n=350, cutoff=c, tau=4.0, seed=315)
    df2 = df1.copy()
    df2["score"] = 2.0 * c - df2["score"]
    df2["eligible"] = 1 - df2["eligible"]
    d1 = findings_by_code(check(df1, group="eligible", metric="outcome", running_var="score", cutoff=c, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    d2 = findings_by_code(check(df2, group="eligible", metric="outcome", running_var="score", cutoff=c, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    assert abs(d1["bandwidth"] - d2["bandwidth"]) < 1e-10
    assert abs(d1["local_rdd_effect"] + d2["local_rdd_effect"]) < 1e-10
    assert abs(d1["local_rdd_se"] - d2["local_rdd_se"]) < 1e-10


def test_math_row_shuffle_invariance() -> None:
    df1 = _make_clean_rdd_df(n=350, cutoff=70.0, tau=4.0, seed=316)
    df2 = df1.sample(frac=1.0, random_state=42).reset_index(drop=True)
    d1 = findings_by_code(check(df1, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    d2 = findings_by_code(check(df2, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    for k in ("bandwidth", "local_rdd_effect", "local_rdd_se", "local_rdd_p"):
        assert abs(d1[k] - d2[k]) < 1e-10


def test_math_determinism_across_repeated_calls() -> None:
    df = _make_clean_rdd_df(n=250, cutoff=70.0, seed=317)
    j1 = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0).to_json()
    j2 = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0).to_json()
    assert j1 == j2


def test_math_rank_deficient_discrete_running_var_no_crash() -> None:
    # Only 2 distinct r values (-1 and +1) -> slope columns collinear with intercept/D, lstsq + pinv stay finite
    r = np.array([-1.0] * 30 + [1.0] * 30)
    y = np.array([10.0] * 30 + [15.0] * 30) + np.linspace(-0.2, 0.2, 60)
    res = _local_linear_rdd(r, y, cutoff=0.0, bandwidth=2.0)
    assert res is not None
    assert all(np.isfinite(v) for v in res)


def test_math_details_schema_manipulation() -> None:
    df = _make_bunched_rdd_df(seed=319)
    d = findings_by_code(check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_MANIPULATION_DETECTED")[0].details
    assert set(d.keys()) == {"running_var", "cutoff", "bandwidth", "n_left", "n_right", "right_share", "p_value"}


def test_math_details_schema_covariate_jump() -> None:
    rng = np.random.default_rng(320)
    df = _make_clean_rdd_df(n=350, cutoff=70.0, seed=320)
    df["cov_a"] = rng.normal(0.0, 1.0, size=len(df)) + np.where(df["score"] >= 70.0, 2.0, 0.0)
    d = findings_by_code(check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_COVARIATE_JUMP")[0].details
    assert set(d.keys()) == {"cutoff", "bandwidth", "jumped_covariates"}
    assert set(d["jumped_covariates"][0].keys()) == {"dimension", "jump", "jump_sd", "se", "p_value", "q_value"}


def test_math_details_schema_flip_and_local_summary() -> None:
    d_flip = findings_by_code(
        check(_make_flip_rdd_df(seed=321), group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0),
        "RDD_GLOBAL_VS_LOCAL_FLIP",
    )[0].details
    assert set(d_flip.keys()) == {"cutoff", "bandwidth", "local_rdd_effect", "local_rdd_se", "local_rdd_p", "global_diff"}

    d_loc = findings_by_code(
        check(_make_clean_rdd_df(seed=321), group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0),
        "RDD_LOCAL_SUMMARY",
    )[0].details
    assert set(d_loc.keys()) == {"cutoff", "bandwidth", "local_rdd_effect", "local_rdd_se", "local_rdd_p"}


# =============================================================================
# Section D: Dirty / Hostile Data Resilience (19 tests)
# =============================================================================


def test_dirty_running_var_without_cutoff_raises_validation_error() -> None:
    df = _make_clean_rdd_df(n=100, seed=401)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="eligible", metric="outcome", running_var="score", cutoff=None, n_permutations=0)
    assert "--running-var" in exc_info.value.message and "--cutoff" in exc_info.value.message


def test_dirty_cutoff_without_running_var_raises_validation_error() -> None:
    df = _make_clean_rdd_df(n=100, seed=402)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="eligible", metric="outcome", running_var=None, cutoff=70.0, n_permutations=0)
    assert "--running-var" in exc_info.value.message and "--cutoff" in exc_info.value.message


def test_dirty_missing_running_var_column_raises_validation_error() -> None:
    df = _make_clean_rdd_df(n=100, seed=403)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="eligible", metric="outcome", running_var="scor", cutoff=70.0, n_permutations=0)
    assert "--running-var" in exc_info.value.message
    assert "score" in (exc_info.value.hint or "")


def test_dirty_nan_in_running_var() -> None:
    df = _make_clean_rdd_df(n=350, cutoff=70.0, seed=404)
    df.loc[df.index[::5], "score"] = np.nan
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)


def test_dirty_nan_in_outcome_and_covariate() -> None:
    rng = np.random.default_rng(405)
    df = _make_clean_rdd_df(n=350, cutoff=70.0, seed=405)
    df["cov"] = rng.normal(0.0, 1.0, size=len(df)) + np.where(df["score"] >= 70.0, 2.0, 0.0)
    df.loc[df.index[::7], "outcome"] = np.nan
    df.loc[df.index[::6], "cov"] = np.nan
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_COVARIATE_JUMP" in finding_codes(rep)


def test_dirty_pos_neg_inf_in_running_var_and_outcome() -> None:
    df = _make_clean_rdd_df(n=350, cutoff=70.0, seed=406)
    df.loc[0, "score"] = np.inf
    df.loc[1, "score"] = -np.inf
    df.loc[2, "outcome"] = np.inf
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_percentage_strings_in_running_var() -> None:
    df = _make_clean_rdd_df(n=350, cutoff=70.0, span=20.0, seed=407)
    df["score"] = df["score"].map(lambda v: f"{v:.2f}%")
    # Cleaned to proportions -> cutoff is 0.70
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=0.70, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)


def test_dirty_currency_and_commas_in_running_var() -> None:
    df = _make_clean_rdd_df(n=350, cutoff=1000.0, span=300.0, seed=408)
    df["score"] = df["score"].map(lambda v: f"${v:,.2f}")
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=1000.0, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)


def test_dirty_unparseable_strings_in_running_var() -> None:
    df = _make_clean_rdd_df(n=350, cutoff=70.0, seed=409)
    df["score"] = df["score"].map(lambda v: f"{v:.3f}")
    df.loc[0, "score"] = "N/A"
    df.loc[1, "score"] = "invalid_score"
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)


def test_dirty_nan_cutoff_does_not_crash_or_warn() -> None:
    df = _make_clean_rdd_df(n=120, cutoff=70.0, seed=410)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=float("nan"), mode="observational", n_permutations=0)
    assert_strict_report_invariants(rep)


def test_dirty_ratio_zero_denominator_rows_in_rdd() -> None:
    df = _make_clean_rdd_df(n=350, cutoff=70.0, seed=411)
    df["orders"] = np.clip(df["outcome"], 1.0, None)
    df["visits"] = 10.0
    df = df.drop(columns=["outcome"])
    df.loc[df.index[:10], "visits"] = 0.0
    rep = check(df, group="eligible", num="orders", den="visits", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_utf8_bom_csv_rdd(tmp_path: Path) -> None:
    df = _make_bunched_rdd_df(seed=412)
    path = write_csv_tmp(df, tmp_path, name="rdd_bom.csv", bom=True)
    rep = check(path, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_MANIPULATION_DETECTED" in finding_codes(rep)


def test_dirty_gbk_chinese_csv_rdd(tmp_path: Path) -> None:
    df = _make_bunched_rdd_df(seed=413).rename(columns={"eligible": "分组", "score": "考分", "outcome": "录取分"})
    df["分组"] = np.where(df["分组"] == 1, "达标", "未达标")
    path = write_csv_tmp(df, tmp_path, name="rdd_gbk.csv", encoding="gbk")
    rep = check(
        path,
        group="分组",
        control="未达标",
        treatment="达标",
        metric="录取分",
        running_var="考分",
        cutoff=70.0,
        mode="observational",
        n_permutations=0,
    )
    assert "RDD_MANIPULATION_DETECTED" in finding_codes(rep)


def test_dirty_semicolon_delimiter_csv_rdd(tmp_path: Path) -> None:
    path = write_csv_tmp(_make_flip_rdd_df(seed=414), tmp_path, name="rdd_semi.csv", sep=";")
    rep = check(path, group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    assert "RDD_GLOBAL_VS_LOCAL_FLIP" in finding_codes(rep)


def test_dirty_tab_delimiter_tsv_rdd(tmp_path: Path) -> None:
    path = write_csv_tmp(_make_clean_rdd_df(n=300, seed=415), tmp_path, name="rdd.tsv", sep="\t")
    rep = check(path, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)


def test_dirty_pipe_and_at_delimiters_csv_rdd(tmp_path: Path) -> None:
    df = _make_bunched_rdd_df(seed=416)
    for sep, fname in (("|", "rdd_pipe.csv"), ("@", "rdd_at.csv")):
        path = write_csv_tmp(df, tmp_path, name=fname, sep=sep)
        rep = check(path, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
        assert "RDD_MANIPULATION_DETECTED" in finding_codes(rep)


def test_dirty_multi_arm_group_with_control_treatment_rdd() -> None:
    df = _make_clean_rdd_df(n=300, cutoff=70.0, seed=417)
    df["eligible"] = np.where(df["eligible"] == 1, "above", "below")
    extra = pd.DataFrame({"eligible": ["exempt"] * 30, "score": np.full(30, 70.0), "outcome": np.full(30, 50.0)})
    full = pd.concat([df, extra], ignore_index=True)
    rep = check(
        full,
        group="eligible",
        control="below",
        treatment="above",
        metric="outcome",
        running_var="score",
        cutoff=70.0,
        mode="observational",
        n_permutations=0,
    )
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)


def test_dirty_boolean_and_float_group_labels_rdd() -> None:
    df_b = _make_clean_rdd_df(n=300, cutoff=70.0, seed=418)
    df_b["eligible"] = df_b["eligible"] == 1
    assert "RDD_LOCAL_SUMMARY" in finding_codes(check(df_b, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0))

    df_f = _make_clean_rdd_df(n=300, cutoff=70.0, seed=418)
    df_f["eligible"] = df_f["eligible"].astype(float)
    assert "RDD_LOCAL_SUMMARY" in finding_codes(check(df_f, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0))


def test_dirty_running_var_excluded_from_candidate_dims_and_cov_tests() -> None:
    df = _make_clean_rdd_df(n=350, cutoff=70.0, seed=419)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, dims=["score"], mode="observational", n_permutations=0)
    assert all(bd.dimension != "score" for bd in rep.mix_shifts)
    assert "RDD_COVARIATE_JUMP" not in finding_codes(rep)


# =============================================================================
# Section E: API / CLI / Formatter / Catalog / Config Contracts (19 tests)
# =============================================================================


def test_contract_critical_manipulation_sets_verdict_and_has_critical() -> None:
    rep = check(_make_bunched_rdd_df(seed=501), group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert rep.has_critical is True


def test_contract_critical_covariate_jump_sets_verdict_and_has_critical() -> None:
    rng = np.random.default_rng(502)
    df = _make_clean_rdd_df(n=400, cutoff=70.0, seed=502)
    df["x_bad"] = rng.normal(0.0, 1.0, size=len(df)) + np.where(df["score"] >= 70.0, 2.0, 0.0)
    rep = check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert rep.has_critical is True


def test_contract_warning_flip_attributes() -> None:
    rep = check(_make_flip_rdd_df(seed=503), group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    f = findings_by_code(rep, "RDD_GLOBAL_VS_LOCAL_FLIP")[0]
    assert f.severity is Severity.WARNING
    assert f.check == "rdd"
    assert f.dimension == "score"


def test_contract_passed_checks_includes_rdd_on_local_summary() -> None:
    rep = check(_make_clean_rdd_df(n=350, seed=504), group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "rdd" in rep.passed_checks
    assert "RDD_LOCAL_SUMMARY" in finding_codes(rep)


def test_contract_passed_checks_excludes_rdd_when_flagged() -> None:
    rep = check(_make_flip_rdd_df(seed=505), group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    assert "rdd" not in rep.passed_checks


def test_contract_skipped_checks_unlock_hint_without_rdd_flags() -> None:
    rep = check(_make_clean_rdd_df(n=200, seed=506), group="eligible", metric="outcome", mode="observational", n_permutations=0)
    sk = next(s for s in rep.skipped_checks if s.check == "rdd")
    assert sk.unlock_hint is not None
    assert "--running-var" in sk.unlock_hint and "--cutoff" in sk.unlock_hint


def test_contract_next_question_and_guardrails() -> None:
    r_man = check(_make_bunched_rdd_df(seed=507), group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    r_flip = check(_make_flip_rdd_df(seed=507), group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0)
    assert findings_by_code(r_man, "RDD_MANIPULATION_DETECTED")[0].next_question
    assert findings_by_code(r_flip, "RDD_GLOBAL_VS_LOCAL_FLIP")[0].next_question
    assert len(r_man.interpretation_guardrails) >= 2


def test_contract_to_dict_and_strict_json_all_four_codes() -> None:
    rng = np.random.default_rng(508)
    df_cov = _make_clean_rdd_df(n=350, cutoff=70.0, seed=508)
    df_cov["bad_c"] = rng.normal(0.0, 1.0, size=len(df_cov)) + np.where(df_cov["score"] >= 70.0, 2.0, 0.0)

    for rep in (
        check(_make_bunched_rdd_df(seed=508), group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0),
        check(df_cov, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0),
        check(_make_flip_rdd_df(seed=508), group="eligible", metric="outcome", running_var="score", cutoff=50.0, mode="observational", n_permutations=0),
        check(_make_clean_rdd_df(seed=508), group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0),
    ):
        parsed = assert_strict_report_invariants(rep)
        assert parsed == rep.to_dict()


def test_contract_to_text_compact_and_verbose() -> None:
    r_man = check(_make_bunched_rdd_df(seed=509), group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_MANIPULATION_DETECTED" in r_man.to_text(verbose=False)
    assert "RDD_MANIPULATION_DETECTED" in r_man.to_text(verbose=True)

    r_loc = check(_make_clean_rdd_df(seed=509), group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    assert "RDD_LOCAL_SUMMARY" in r_loc.to_text(verbose=True)


def test_contract_to_markdown_renders_rdd_findings() -> None:
    r_man = check(_make_bunched_rdd_df(seed=510), group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    md = r_man.to_markdown()
    assert "**CRITICAL `RDD_MANIPULATION_DETECTED`** (`score`)" in md
    assert "70.0" in md


def test_contract_check_path_matches_check_dataframe(tmp_path: Path) -> None:
    df = _make_clean_rdd_df(n=300, cutoff=70.0, seed=511)
    path = write_csv_tmp(df, tmp_path, name="rdd_eq.csv")
    d_df = findings_by_code(check(df, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    d_path = findings_by_code(check(path, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0), "RDD_LOCAL_SUMMARY")[0].details
    for k in ("bandwidth", "local_rdd_effect", "local_rdd_se", "local_rdd_p"):
        assert abs(d_df[k] - d_path[k]) < 1e-8


def test_contract_cli_running_var_and_cutoff_all_formats(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_bunched_rdd_df(seed=512), tmp_path, name="cli_rdd.csv")
    for fmt, needle in (("text", "RDD_MANIPULATION_DETECTED"), ("json", '"RDD_MANIPULATION_DETECTED"'), ("md", "`RDD_MANIPULATION_DETECTED`")):
        rc = cli_main(["check", str(path), "--group", "eligible", "--metric", "outcome", "--running-var", "score", "--cutoff", "70", "--mode", "observational", "--permutations", "0", "--format", fmt])
        assert rc == 0
        assert needle in capsys.readouterr().out


def test_contract_cli_negative_cutoff_flag(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_bunched_rdd_df(cutoff=-5.5, seed=513), tmp_path, name="cli_neg.csv")
    rc = cli_main(["check", str(path), "--group", "eligible", "--metric", "outcome", "--running-var", "score", "--cutoff=-5.5", "--mode", "observational", "--permutations", "0", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "RDD_MANIPULATION_DETECTED" and f["details"]["cutoff"] == -5.5 for f in payload["findings"])


def test_contract_cli_missing_cutoff_exits_1(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_clean_rdd_df(n=100, seed=514), tmp_path, name="no_cut.csv")
    rc = cli_main(["check", str(path), "--group", "eligible", "--metric", "outcome", "--running-var", "score", "--permutations", "0"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "Error:" in err and "Hint:" in err and "Traceback" not in err


def test_contract_cli_strict_exit_code_2_on_critical_rdd(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_bunched_rdd_df(seed=515), tmp_path, name="strict_rdd.csv")
    rc = cli_main(["check", str(path), "--group", "eligible", "--metric", "outcome", "--running-var", "score", "--cutoff", "70", "--mode", "observational", "--permutations", "0", "--strict"])
    assert rc == 2
    capsys.readouterr()


def test_contract_cli_strict_exit_code_0_on_clean_rdd_info(tmp_path: Path, capsys) -> None:
    path = write_csv_tmp(_make_clean_rdd_df(n=350, cutoff=70.0, tau=5.0, seed=516), tmp_path, name="strict_clean_rdd.csv")
    rc = cli_main(["check", str(path), "--group", "eligible", "--metric", "outcome", "--running-var", "score", "--cutoff", "70", "--mode", "observational", "--permutations", "0", "--strict"])
    assert rc == 0
    capsys.readouterr()


def test_contract_cli_explain_all_four_rdd_codes(capsys) -> None:
    for code in ("RDD_MANIPULATION_DETECTED", "RDD_COVARIATE_JUMP", "RDD_GLOBAL_VS_LOCAL_FLIP", "RDD_LOCAL_SUMMARY"):
        assert cli_main(["explain", code.lower()]) == 0
        assert f"Code: {code} (probe: rdd)" in capsys.readouterr().out
        assert cli_main(["explain", code, "--format", "json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["code"] == code and doc["probe"] == "rdd"


def test_contract_cli_list_checks_includes_all_four_rdd_codes(capsys) -> None:
    assert cli_main(["list-checks"]) == 0
    txt = capsys.readouterr().out
    expected = {"RDD_MANIPULATION_DETECTED", "RDD_COVARIATE_JUMP", "RDD_GLOBAL_VS_LOCAL_FLIP", "RDD_LOCAL_SUMMARY"}
    for code in expected:
        assert code in txt

    assert cli_main(["list-checks", "--format", "json"]) == 0
    found = {r["code"] for r in json.loads(capsys.readouterr().out) if r["probe"] == "rdd"}
    assert found == expected


def test_contract_catalog_entries_complete() -> None:
    for code in ("RDD_MANIPULATION_DETECTED", "RDD_COVARIATE_JUMP", "RDD_GLOBAL_VS_LOCAL_FLIP", "RDD_LOCAL_SUMMARY"):
        doc = CHECK_CATALOG[code]
        assert doc.probe == "rdd"
        assert doc.activation and doc.what_it_checks and doc.false_positive_boundary and doc.agent_guidance
