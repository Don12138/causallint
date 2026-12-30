"""Numerical accuracy cross-checks against scipy and independent analytical formulas."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from causallint.stats import (
    bh_fdr,
    delta_method_ratio_test,
    two_proportion_z_test,
    welch_t_test,
)


def test_welch_t_matches_scipy() -> None:
    rng = np.random.default_rng(7)
    xc = rng.normal(10.0, 2.5, size=120)
    xt = rng.normal(11.0, 3.2, size=150)

    res = welch_t_test(xc, xt)
    ref = stats.ttest_ind(xt, xc, equal_var=False)
    ref_ci = ref.confidence_interval(confidence_level=0.95)
    mw_ref = stats.mannwhitneyu(xt, xc, alternative="two-sided")

    assert pytest.approx(res.p_value, rel=1e-9, abs=1e-12) == float(ref.pvalue)
    assert pytest.approx(res.ci_low, rel=1e-9, abs=1e-12) == float(ref_ci.low)
    assert pytest.approx(res.ci_high, rel=1e-9, abs=1e-12) == float(ref_ci.high)
    assert pytest.approx(res.robust_p_value, rel=1e-9, abs=1e-12) == float(mw_ref.pvalue)


def test_two_proportion_z_matches_analytical() -> None:
    xc = np.array([1] * 40 + [0] * 160, dtype=float)
    xt = np.array([1] * 60 + [0] * 140, dtype=float)
    res = two_proportion_z_test(xc, xt)

    pc, pt = 0.20, 0.30
    p_pool = 100 / 400
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / 200 + 1 / 200))
    z = (pt - pc) / se_pool
    p_expected = float(2 * stats.norm.sf(abs(z)))
    se_unpooled = math.sqrt(pc * (1 - pc) / 200 + pt * (1 - pt) / 200)
    z95 = float(stats.norm.ppf(0.975))

    assert pytest.approx(res.abs_diff, abs=1e-12) == 0.10
    assert pytest.approx(res.p_value, rel=1e-9, abs=1e-12) == p_expected
    assert pytest.approx(res.ci_low, abs=1e-12) == 0.10 - z95 * se_unpooled
    assert pytest.approx(res.ci_high, abs=1e-12) == 0.10 + z95 * se_unpooled


def test_delta_method_ratio_matches_analytical() -> None:
    rng = np.random.default_rng(19)
    dc = rng.integers(1, 10, size=250).astype(float)
    nc = rng.binomial(dc.astype(int), 0.2).astype(float)
    dt = rng.integers(1, 10, size=260).astype(float)
    nt = rng.binomial(dt.astype(int), 0.25).astype(float)

    res = delta_method_ratio_test(nc, dc, nt, dt)

    def _var_r(n_arr: np.ndarray, d_arr: np.ndarray) -> float:
        r = n_arr.sum() / d_arr.sum()
        cov = np.cov(n_arr, d_arr, ddof=1)
        m = len(n_arr)
        dbar = d_arr.mean()
        return float((cov[0, 0] - 2 * r * cov[0, 1] + (r**2) * cov[1, 1]) / (m * dbar**2))

    expected_diff = nt.sum() / dt.sum() - nc.sum() / dc.sum()
    expected_se = math.sqrt(_var_r(nc, dc) + _var_r(nt, dt))
    expected_p = float(2 * stats.norm.sf(abs(expected_diff) / expected_se))

    assert pytest.approx(res.abs_diff, abs=1e-12) == expected_diff
    assert pytest.approx(res.se, rel=1e-9, abs=1e-12) == expected_se
    assert pytest.approx(res.p_value, rel=1e-9, abs=1e-12) == expected_p


def test_bh_fdr_matches_scipy() -> None:
    pvals = [0.001, 0.04, 0.03, 0.20, 0.50, 0.008]
    q_ours = bh_fdr(pvals)
    q_ref = stats.false_discovery_control(pvals, method="bh")
    assert np.allclose(q_ours, q_ref, atol=1e-12)


def test_zero_variance_edge_cases_emit_no_runtime_warning() -> None:
    # pytest runs with -W error::RuntimeWarning
    res_t = welch_t_test(np.ones(20), np.ones(20))
    assert res_t.p_value == 1.0
    res_p = two_proportion_z_test(np.zeros(30), np.zeros(30))
    assert res_p.p_value == 1.0
    res_r = delta_method_ratio_test(np.zeros(20), np.zeros(20), np.zeros(20), np.zeros(20))
    assert res_r.p_value == 1.0
