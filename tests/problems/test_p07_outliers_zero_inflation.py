"""Problem P07: Whale Outliers, Heavy Tails & Zero-Inflation Distortion test suite.

Covers ``src/causallint/checks/outliers.py`` (``OUTLIER_FLIP``, ``ZERO_INFLATED_METRIC``)
across continuous, unit-clustered, ratio, and binary metrics, exact trimmed/winsorized/
Mann-Whitney cross-checks, scale/shift/sign/swap invariants, dirty inputs, and CLI contracts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causallint import Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks.outliers import run_outlier_check
from causallint.cli import main
from causallint.stats import delta_method_ratio_test, evaluate_metric, welch_t_test
from causallint.types import MetricKind, MetricSpec, OverallEffect
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_whale_df(
    n_per_arm: int = 500,
    *,
    body_c: float = 50.0,
    body_t: float = 49.0,
    sd: float = 4.0,
    n_whales: int = 3,
    whale_val: float = 2000.0,
    whale_arm: str = "treatment",
    seed: int = 701,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    yc = rng.normal(body_c, sd, size=n_per_arm)
    yt = rng.normal(body_t, sd, size=n_per_arm)
    if n_whales > 0:
        if whale_arm == "treatment":
            yt[:n_whales] = whale_val
        else:
            yc[:n_whales] = whale_val
    return pd.DataFrame(
        {
            "variant": ["control"] * n_per_arm + ["treatment"] * n_per_arm,
            "spend": np.concatenate([yc, yt]),
        }
    )


def _make_ratio_whale_df(
    n_per_arm: int = 500,
    *,
    rate_c: float = 2.0,
    rate_t: float = 1.8,
    n_whales: int = 3,
    whale_num: float = 5000.0,
    whale_arm: str = "treatment",
    seed: int = 702,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dc = rng.integers(5, 15, size=n_per_arm).astype(float)
    dt = rng.integers(5, 15, size=n_per_arm).astype(float)
    nc = np.maximum(0.0, dc * rate_c + rng.normal(0.0, 2.0, size=n_per_arm))
    nt = np.maximum(0.0, dt * rate_t + rng.normal(0.0, 2.0, size=n_per_arm))
    if n_whales > 0:
        if whale_arm == "treatment":
            nt[:n_whales] = whale_num
        else:
            nc[:n_whales] = whale_num
    return pd.DataFrame(
        {
            "variant": ["control"] * n_per_arm + ["treatment"] * n_per_arm,
            "revenue": np.concatenate([nc, nt]),
            "visits": np.concatenate([dc, dt]),
        }
    )


def _make_zero_inflated_df(
    n_per_arm: int = 1000,
    *,
    n_nonzero_c: int = 5,
    n_nonzero_t: int = 6,
    val_low: float = 20.0,
    val_high: float = 80.0,
    seed: int = 703,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    yc = np.zeros(n_per_arm, dtype=float)
    yt = np.zeros(n_per_arm, dtype=float)
    if n_nonzero_c > 0:
        yc[:n_nonzero_c] = rng.uniform(val_low, val_high, size=n_nonzero_c)
    if n_nonzero_t > 0:
        yt[:n_nonzero_t] = rng.uniform(val_low, val_high, size=n_nonzero_t)
    return pd.DataFrame(
        {
            "variant": ["control"] * n_per_arm + ["treatment"] * n_per_arm,
            "spend": np.concatenate([yc, yt]),
        }
    )


# =============================================================================
# Section 1: True-Positive Detection Regimes (26 tests)
# =============================================================================


def test_tp_continuous_upper_whale_reverses_sign() -> None:
    df = _make_whale_df(500, body_c=50.0, body_t=49.0, n_whales=3, whale_val=2000.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert "reverses sign" in hits[0].summary
    assert hits[0].details["full_diff"] > 0 and hits[0].details["trimmed_diff"] < 0


def test_tp_continuous_upper_whale_loses_significance_both_trim_and_win() -> None:
    rng = np.random.default_rng(710)
    yc = rng.normal(50.0, 4.0, size=600)
    yt = rng.normal(50.05, 4.0, size=600)
    # 5 whales at +250 create strong full Welch significance while keeping body slightly positive & null
    yt[:5] = 250.0
    df = pd.DataFrame({"variant": ["control"] * 600 + ["treatment"] * 600, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert rep.overall.p_value < 0.05
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert "loses significance" in hits[0].summary
    assert hits[0].details["trimmed_p_value"] >= 0.10


def test_tp_continuous_control_upper_whale_reverses_sign_negative_lift() -> None:
    df = _make_whale_df(500, body_c=49.0, body_t=50.0, n_whales=3, whale_val=2000.0, whale_arm="control")
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert hits[0].details["full_diff"] < 0 and hits[0].details["trimmed_diff"] > 0


def test_tp_continuous_lower_tail_control_glitch_reverses_sign() -> None:
    df = _make_whale_df(500, body_c=50.0, body_t=49.0, n_whales=3, whale_val=-2000.0, whale_arm="control")
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert hits[0].details["full_diff"] > 0 and hits[0].details["trimmed_diff"] < 0


def test_tp_continuous_lower_tail_treatment_glitch_reverses_sign() -> None:
    df = _make_whale_df(500, body_c=49.0, body_t=50.0, n_whales=3, whale_val=-2000.0, whale_arm="treatment")
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert hits[0].details["full_diff"] < 0 and hits[0].details["trimmed_diff"] > 0


def test_tp_continuous_both_tails_asymmetric_glitches() -> None:
    rng = np.random.default_rng(715)
    yc = rng.normal(50.0, 4.0, size=500)
    yt = rng.normal(49.0, 4.0, size=500)
    yc[:2] = -1500.0
    yt[:2] = 1500.0
    df = pd.DataFrame({"variant": ["control"] * 500 + ["treatment"] * 500, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_tp_continuous_trim_and_mw_lose_sig_even_when_win_stays_sig() -> None:
    # Engineered so full_p < 0.05, trim_p >= 0.10, mw_p >= 0.10, while win_p < 0.10
    rng = np.random.default_rng(716)
    yc = rng.normal(0.0, 1.0, size=500)
    yt = yc.copy()  # identical body -> trimmed and MW are near-null
    # Push top 1.5% (8 points) up modestly and top 0.8% (4 points) strongly so q99_t rises
    order = np.argsort(yt)
    yt[order[-8:-4]] += 12.0
    yt[order[-4:]] += 20.0
    df = pd.DataFrame({"variant": ["control"] * 500 + ["treatment"] * 500, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    d = hits[0].details
    assert d["full_p_value"] < 0.05
    assert d["trimmed_p_value"] >= 0.10
    assert d["mann_whitney_p"] >= 0.10


def test_tp_continuous_sign_flip_triggers_even_when_overall_not_significant() -> None:
    df = _make_whale_df(500, body_c=50.0, body_t=49.5, sd=5.0, n_whales=2, whale_val=500.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert rep.overall.p_value >= 0.05
    assert rep.overall.abs_diff > 0
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert hits[0].details["trimmed_diff"] < 0


def test_tp_continuous_unit_clustered_whale_user_triggers_flip() -> None:
    rng = np.random.default_rng(718)
    rows = []
    for arm, base in (("control", 50.0), ("treatment", 49.0)):
        for u in range(120):
            uid = f"{arm[0]}_{u}"
            val = 3000.0 if (arm == "treatment" and u == 0) else base
            for _ in range(3):
                rows.append({"user_id": uid, "variant": arm, "spend": val + float(rng.normal(0.0, 2.0))})
    df = pd.DataFrame(rows)
    rep = check(df, group="variant", metric="spend", unit="user_id", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_tp_continuous_lognormal_baseline_with_pareto_whales() -> None:
    rng = np.random.default_rng(719)
    yc = rng.lognormal(3.0, 0.5, size=600)
    yt = rng.lognormal(2.95, 0.5, size=600)
    yt[:3] = 5000.0
    df = pd.DataFrame({"variant": ["control"] * 600 + ["treatment"] * 600, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_tp_continuous_moderately_zero_inflated_60pct_with_whale_flip() -> None:
    rng = np.random.default_rng(720)
    yc = np.concatenate([np.zeros(300), rng.normal(30.0, 3.0, size=200)])
    yt = np.concatenate([np.zeros(300), rng.normal(28.0, 3.0, size=200)])
    yt[-2:] = 3000.0
    df = pd.DataFrame({"variant": ["control"] * 500 + ["treatment"] * 500, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert hits[0].details["zero_share"] == pytest.approx(0.60, abs=1e-12)
    assert hits[0].details["median_diff"] is None


def test_tp_continuous_zero_inflated_99_4pct_emits_info_not_flip() -> None:
    df = _make_zero_inflated_df(1000, n_nonzero_c=5, n_nonzero_t=6)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)
    hits = findings_by_code(rep, "ZERO_INFLATED_METRIC")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert hits[0].details["zero_share"] > 0.99


def test_tp_continuous_zero_inflated_99pct_with_large_positive_values_no_false_flip() -> None:
    df = _make_zero_inflated_df(1000, n_nonzero_c=2, n_nonzero_t=8, val_low=500.0, val_high=1000.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)
    assert "ZERO_INFLATED_METRIC" in finding_codes(rep)


def test_tp_continuous_two_tailed_sparse_zero_inflation_emits_info() -> None:
    yc = np.zeros(1000, dtype=float)
    yt = np.zeros(1000, dtype=float)
    yc[:4] = -50.0
    yc[4:8] = 50.0
    yt[:4] = -50.0
    yt[4:8] = 50.0
    df = pd.DataFrame({"variant": ["control"] * 1000 + ["treatment"] * 1000, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "ZERO_INFLATED_METRIC" in finding_codes(rep)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tp_continuous_zero_inflated_unit_clustered() -> None:
    rows = []
    for arm in ("control", "treatment"):
        for u in range(400):
            val = 50.0 if u < 2 else 0.0
            for _ in range(2):
                rows.append({"user_id": f"{arm[0]}_{u}", "variant": arm, "spend": val})
    df = pd.DataFrame(rows)
    rep = check(df, group="variant", metric="spend", unit="user_id", mode="ab", n_permutations=0)
    assert "ZERO_INFLATED_METRIC" in finding_codes(rep)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tp_continuous_fallback_sort_drop_when_q99_equals_max() -> None:
    # Two-level continuous values (10.0 and 20.0, plus 1 whale at 20.0? Better:
    # control = 99*10 + 1*10 -> q01=q99=10 so len(trim)==len(x); treatment = 98*9 + 2*200 -> q99=200!
    # Wait: make control all 10.0 (fallback drops 1), treatment 198*9.5 + 2*100 (q99=100 -> fallback drops 2 of 200 -> trim is all 9.5 < 10.0!)
    yc = np.full(200, 10.0)
    yt = np.array([9.5] * 198 + [100.0] * 2)
    df = pd.DataFrame({"variant": ["control"] * 200 + ["treatment"] * 200, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert hits[0].details["full_diff"] > 0 and hits[0].details["trimmed_diff"] < 0


def test_tp_ratio_top1pct_numerator_whale_reverses_sign() -> None:
    df = _make_ratio_whale_df(500, rate_c=2.0, rate_t=1.8, n_whales=3, whale_num=5000.0)
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert "reverses sign" in hits[0].summary


def test_tp_ratio_top1pct_numerator_whale_loses_significance() -> None:
    rng = np.random.default_rng(726)
    dc = np.full(600, 10.0)
    dt = np.full(600, 10.0)
    nc = np.maximum(0.0, 20.0 + rng.normal(0.0, 2.0, size=600))
    nt = np.maximum(0.0, 20.05 + rng.normal(0.0, 2.0, size=600))
    nt[:5] = 300.0
    df = pd.DataFrame(
        {
            "variant": ["control"] * 600 + ["treatment"] * 600,
            "revenue": np.concatenate([nc, nt]),
            "visits": np.concatenate([dc, dt]),
        }
    )
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    assert rep.overall.p_value < 0.05
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert "loses significance" in hits[0].summary


def test_tp_ratio_control_whale_reverses_sign() -> None:
    df = _make_ratio_whale_df(500, rate_c=1.8, rate_t=2.0, n_whales=3, whale_num=5000.0, whale_arm="control")
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert hits[0].details["full_diff"] < 0 and hits[0].details["trimmed_diff"] > 0


def test_tp_ratio_unit_clustered_whale_user_reverses_sign() -> None:
    rng = np.random.default_rng(728)
    rows = []
    for arm, rate in (("control", 2.0), ("treatment", 1.8)):
        for u in range(150):
            uid = f"{arm[0]}_{u}"
            for s in range(2):
                vis = 10.0
                rev = 2500.0 if (arm == "treatment" and u == 0 and s == 0) else max(0.0, vis * rate + float(rng.normal(0, 1)))
                rows.append({"user_id": uid, "variant": arm, "revenue": rev, "visits": vis})
    df = pd.DataFrame(rows)
    rep = check(df, group="variant", num="revenue", den="visits", unit="user_id", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_tp_ratio_unit_clustered_whale_loses_significance() -> None:
    rng = np.random.default_rng(729)
    rows = []
    for arm, base in (("control", 20.0), ("treatment", 20.05)):
        for u in range(500):
            uid = f"{arm[0]}_{u}"
            rev = 220.0 if (arm == "treatment" and u < 4) else max(0.0, base + float(rng.normal(0, 2.0)))
            rows.append({"user_id": uid, "variant": arm, "revenue": rev, "visits": 10.0})
    df = pd.DataFrame(rows)
    rep = check(df, group="variant", num="revenue", den="visits", unit="user_id", mode="ab", n_permutations=0)
    assert rep.overall.p_value < 0.05
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_tp_ratio_sign_flip_triggers_even_when_overall_not_sig() -> None:
    df = _make_ratio_whale_df(500, rate_c=2.0, rate_t=1.9, n_whales=2, whale_num=1200.0)
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    assert rep.overall.p_value >= 0.05
    assert rep.overall.abs_diff > 0
    hits = findings_by_code(rep, "OUTLIER_FLIP")
    assert len(hits) == 1
    assert hits[0].details["trimmed_diff"] < 0


def _make_same_sign_borderline_whale_df(
    whale_val: float,
    *,
    n_per_arm: int = 600,
    n_whales: int = 5,
    seed: int = 731,
) -> pd.DataFrame:
    """Create centered body with small positive lift + top-<1% whales so full & trimmed share positive sign."""
    rng = np.random.default_rng(seed)
    yc = rng.normal(50.0, 4.0, size=n_per_arm)
    yc = yc - np.mean(yc) + 50.0
    yt = rng.normal(50.0, 4.0, size=n_per_arm)
    yt[n_whales:] = yt[n_whales:] - np.mean(yt[n_whales:]) + 50.05
    yt[:n_whales] = whale_val
    return pd.DataFrame(
        {"variant": ["control"] * n_per_arm + ["treatment"] * n_per_arm, "spend": np.concatenate([yc, yt])}
    )


def test_tp_continuous_custom_alpha_010_catches_borderline_outlier_sig() -> None:
    # Full p ≈ 0.07 in [0.05, 0.10), same positive sign after trim, trimmed & win p >= 0.10
    df = _make_same_sign_borderline_whale_df(whale_val=120.0, n_per_arm=600, n_whales=5, seed=731)
    r05 = check(df, group="variant", metric="spend", mode="ab", alpha=0.05, n_permutations=0)
    assert 0.05 <= r05.overall.p_value < 0.10
    assert "OUTLIER_FLIP" not in finding_codes(r05)

    r10 = check(df, group="variant", metric="spend", mode="ab", alpha=0.10, n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(r10)


def test_tp_continuous_exact_min_n_30_per_arm_whale_detected() -> None:
    df = _make_whale_df(30, body_c=50.0, body_t=48.0, sd=2.0, n_whales=1, whale_val=500.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_tp_ratio_exact_min_n_30_per_arm_whale_detected() -> None:
    df = _make_ratio_whale_df(30, rate_c=2.0, rate_t=1.7, n_whales=1, whale_num=800.0)
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_tp_continuous_bot_burst_0_8pct_treatment_over_flat_control() -> None:
    rng = np.random.default_rng(734)
    yc = rng.normal(10.0, 1.0, size=500)
    yt = rng.normal(9.9, 1.0, size=500)
    yt[:4] = 10000.0
    df = pd.DataFrame({"variant": ["control"] * 500 + ["treatment"] * 500, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


# =============================================================================
# Section 2: True-Negative & Boundary Anti-False-Positive Regimes (20 tests)
# =============================================================================


def test_tn_clean_normal_true_positive_lift_no_flip() -> None:
    df = _make_whale_df(500, body_c=50.0, body_t=53.0, n_whales=0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)
    assert "outliers" in rep.passed_checks


def test_tn_clean_normal_true_negative_lift_no_flip() -> None:
    df = _make_whale_df(500, body_c=50.0, body_t=47.0, n_whales=0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_clean_normal_null_same_sign_no_flip() -> None:
    rng = np.random.default_rng(740)
    yc = rng.normal(50.0, 6.0, size=500)
    yt = rng.normal(50.0, 6.0, size=500)
    yc = yc - np.mean(yc) + 50.0
    yt = yt - np.mean(yt) + 50.30
    df = pd.DataFrame({"variant": ["control"] * 500 + ["treatment"] * 500, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert rep.overall.p_value >= 0.05
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_clean_heavy_tailed_lognormal_genuine_broad_shift() -> None:
    rng = np.random.default_rng(741)
    yc = rng.lognormal(3.0, 0.8, size=800)
    yt = rng.lognormal(3.25, 0.8, size=800)
    df = pd.DataFrame({"variant": ["control"] * 800 + ["treatment"] * 800, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_clean_gamma_skewed_genuine_shift() -> None:
    rng = np.random.default_rng(742)
    yc = rng.gamma(shape=2.0, scale=10.0, size=600)
    yt = rng.gamma(shape=2.0, scale=12.5, size=600)
    df = pd.DataFrame({"variant": ["control"] * 600 + ["treatment"] * 600, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_binary_metric_skips_outlier_check() -> None:
    rng = np.random.default_rng(743)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 300 + ["treatment"] * 300,
            "converted": np.concatenate([rng.binomial(1, 0.2, 300), rng.binomial(1, 0.3, 300)]),
        }
    )
    rep = check(df, group="variant", metric="converted", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)
    assert "ZERO_INFLATED_METRIC" not in finding_codes(rep)
    assert any(sk.check == "outliers" for sk in rep.skipped_checks)


def test_tn_binary_rare_event_0_5pct_skips_outlier_check() -> None:
    yc = np.zeros(1000, dtype=int)
    yt = np.zeros(1000, dtype=int)
    yc[:3] = 1
    yt[:8] = 1
    df = pd.DataFrame({"variant": ["control"] * 1000 + ["treatment"] * 1000, "converted": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="converted", mode="ab", n_permutations=0)
    assert rep.metric_spec.kind is MetricKind.BINARY
    assert "ZERO_INFLATED_METRIC" not in finding_codes(rep)
    assert any(sk.check == "outliers" for sk in rep.skipped_checks)


def test_tn_continuous_below_min_n_29_per_arm_returns_empty() -> None:
    df = _make_whale_df(29, body_c=50.0, body_t=48.0, n_whales=1, whale_val=5000.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_ratio_below_min_n_29_per_arm_returns_empty() -> None:
    df = _make_ratio_whale_df(29, rate_c=2.0, rate_t=1.7, n_whales=1, whale_num=5000.0)
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_unit_clustered_fewer_than_30_units_despite_300_rows() -> None:
    rows = []
    for arm, base in (("control", 50.0), ("treatment", 48.0)):
        for u in range(25):
            val = 5000.0 if (arm == "treatment" and u == 0) else base
            for _ in range(12):
                rows.append({"user_id": f"{arm[0]}_{u}", "variant": arm, "spend": val})
    df = pd.DataFrame(rows)
    rep = check(df, group="variant", metric="spend", unit="user_id", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_constant_zero_variance_equal_arms_no_flip() -> None:
    df = pd.DataFrame({"variant": ["control"] * 100 + ["treatment"] * 100, "spend": [5.0] * 200})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)
    assert "ZERO_INFLATED_METRIC" not in finding_codes(rep)


def test_tn_constant_zero_variance_unequal_arms_no_flip() -> None:
    df = pd.DataFrame({"variant": ["control"] * 100 + ["treatment"] * 100, "spend": [5.0] * 100 + [6.0] * 100})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_direct_continuous_all_zeros_emits_zero_inflated_not_flip() -> None:
    df_c = pd.DataFrame({"spend": np.zeros(60)})
    df_t = pd.DataFrame({"spend": np.zeros(60)})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="spend")
    st = evaluate_metric(df_c, df_t, spec)
    ov = OverallEffect(
        control_label="c",
        treatment_label="t",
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
    )
    hits = run_outlier_check(df_c, df_t, spec, ov)
    assert [h.code for h in hits] == ["ZERO_INFLATED_METRIC"]


def test_tn_clean_ratio_broad_lift_no_flip() -> None:
    df = _make_ratio_whale_df(500, rate_c=2.0, rate_t=2.4, n_whales=0)
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_clean_ratio_unit_clustered_broad_lift_no_flip() -> None:
    rng = np.random.default_rng(751)
    rows = []
    for arm, rate in (("control", 2.0), ("treatment", 2.5)):
        for u in range(120):
            for _ in range(2):
                vis = float(rng.integers(5, 15))
                rows.append({"user_id": f"{arm[0]}_{u}", "variant": arm, "revenue": vis * rate, "visits": vis})
    df = pd.DataFrame(rows)
    rep = check(df, group="variant", num="revenue", den="visits", unit="user_id", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_symmetric_whales_both_arms_broad_lift_preserved() -> None:
    rng = np.random.default_rng(752)
    yc = rng.normal(50.0, 4.0, size=500)
    yt = rng.normal(53.0, 4.0, size=500)
    yc[:3] = 2000.0
    yt[:3] = 2000.0
    df = pd.DataFrame({"variant": ["control"] * 500 + ["treatment"] * 500, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_zero_inflated_70pct_zeros_broad_positive_lift_no_flip() -> None:
    rng = np.random.default_rng(753)
    yc = np.concatenate([np.zeros(350), rng.normal(30.0, 4.0, size=150)])
    yt = np.concatenate([np.zeros(350), rng.normal(38.0, 4.0, size=150)])
    df = pd.DataFrame({"variant": ["control"] * 500 + ["treatment"] * 500, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)
    assert "ZERO_INFLATED_METRIC" not in finding_codes(rep)


def test_tn_trim_stays_below_010_same_sign_not_flagged() -> None:
    # Full p < 0.05, trimmed p in (0.05, 0.09) -> trim_loses_sig is False (requires >= 0.10)
    rng = np.random.default_rng(754)
    yc = rng.normal(50.0, 5.0, size=500)
    yt = rng.normal(50.62, 5.0, size=500)
    yt[:3] = 120.0
    df = pd.DataFrame({"variant": ["control"] * 500 + ["treatment"] * 500, "spend": np.concatenate([yc, yt])})
    q99_c, q01_c = np.quantile(yc, [0.99, 0.01])
    q99_t, q01_t = np.quantile(yt, [0.99, 0.01])
    p_trim = welch_t_test(yc[(yc <= q99_c) & (yc >= q01_c)], yt[(yt <= q99_t) & (yt >= q01_t)]).p_value
    assert p_trim < 0.10
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_tn_trim_loses_sig_but_win_and_mw_stay_sig_not_flagged() -> None:
    # Exact analytical construction: trim drops top 2 (leaving p_trim >= 0.10, same sign),
    # while winsorize caps them at q99 (leaving p_win < 0.10) and MW stays < 0.10 -> no OUTLIER_FLIP.
    xc = np.linspace(4.5, 5.5, 200)
    xt = np.linspace(4.5, 5.5, 200) + 0.02
    xt[197] = 15.0
    xt[198] = 20.0
    xt[199] = 20.0
    q99_c, q01_c = float(np.quantile(xc, 0.99)), float(np.quantile(xc, 0.01))
    q99_t, q01_t = float(np.quantile(xt, 0.99)), float(np.quantile(xt, 0.01))
    res_trim = welch_t_test(xc[(xc <= q99_c) & (xc >= q01_c)], xt[(xt <= q99_t) & (xt >= q01_t)])
    res_win = welch_t_test(np.clip(xc, q01_c, q99_c), np.clip(xt, q01_t, q99_t))
    assert res_trim.abs_diff > 0 and res_trim.p_value >= 0.10
    assert res_win.p_value < 0.10

    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="spend")
    ov = OverallEffect(
        control_label="c",
        treatment_label="t",
        n_control=200,
        n_treatment=200,
        control_value=float(np.mean(xc)),
        treatment_value=float(np.mean(xt)),
        abs_diff=float(np.mean(xt) - np.mean(xc)),
        rel_diff=None,
        se=0.09,
        p_value=0.01,
        ci_low=0.05,
        ci_high=0.45,
        test_name="welch_t",
        robust_p_value=0.01,
    )
    assert run_outlier_check(pd.DataFrame({"spend": xc}), pd.DataFrame({"spend": xt}), spec, ov) == []


def test_tn_custom_alpha_001_not_sig_same_sign_no_flip() -> None:
    df = _make_same_sign_borderline_whale_df(whale_val=450.0, n_per_arm=600, n_whales=5, seed=756)
    r05 = check(df, group="variant", metric="spend", mode="ab", alpha=0.05, n_permutations=0)
    assert 0.01 <= r05.overall.p_value < 0.05
    assert "OUTLIER_FLIP" in finding_codes(r05)
    r01 = check(df, group="variant", metric="spend", mode="ab", alpha=0.01, n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(r01)


# =============================================================================
# Section 3: Mathematical Invariants & Exact Numerical Cross-Checks (20 tests)
# =============================================================================


def test_math_exact_trimmed_diff_and_p_matches_scipy() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=1500.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "OUTLIER_FLIP")[0].details

    xc = df.loc[df["variant"] == "control", "spend"].to_numpy()
    xt = df.loc[df["variant"] == "treatment", "spend"].to_numpy()
    tc = xc[(xc <= np.quantile(xc, 0.99)) & (xc >= np.quantile(xc, 0.01))]
    tt = xt[(xt <= np.quantile(xt, 0.99)) & (xt >= np.quantile(xt, 0.01))]
    ref = stats.ttest_ind(tt, tc, equal_var=False)
    assert pytest.approx(d["trimmed_diff"], abs=1e-12) == float(np.mean(tt) - np.mean(tc))
    assert pytest.approx(d["trimmed_p_value"], rel=1e-9, abs=1e-12) == float(ref.pvalue)


def test_math_exact_winsorized_diff_and_p_matches_scipy() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=1500.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "OUTLIER_FLIP")[0].details

    xc = df.loc[df["variant"] == "control", "spend"].to_numpy()
    xt = df.loc[df["variant"] == "treatment", "spend"].to_numpy()
    wc = np.clip(xc, np.quantile(xc, 0.01), np.quantile(xc, 0.99))
    wt = np.clip(xt, np.quantile(xt, 0.01), np.quantile(xt, 0.99))
    ref = stats.ttest_ind(wt, wc, equal_var=False)
    assert pytest.approx(d["winsorized_diff"], abs=1e-12) == float(np.mean(wt) - np.mean(wc))
    assert pytest.approx(d["winsorized_p_value"], rel=1e-9, abs=1e-12) == float(ref.pvalue)


def test_math_exact_median_diff_when_zero_share_le_50pct() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=48.5, n_whales=2, whale_val=1800.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "OUTLIER_FLIP")[0].details
    xc = df.loc[df["variant"] == "control", "spend"].to_numpy()
    xt = df.loc[df["variant"] == "treatment", "spend"].to_numpy()
    assert pytest.approx(d["median_diff"], abs=1e-12) == float(np.median(xt) - np.median(xc))


def test_math_median_diff_is_none_when_zero_share_gt_50pct() -> None:
    rng = np.random.default_rng(763)
    yc = np.concatenate([np.zeros(260), rng.normal(25.0, 2.0, size=240)])
    yt = np.concatenate([np.zeros(260), rng.normal(23.0, 2.0, size=240)])
    yt[-2:] = 3000.0
    df = pd.DataFrame({"variant": ["control"] * 500 + ["treatment"] * 500, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "OUTLIER_FLIP")[0].details
    assert d["zero_share"] == pytest.approx(0.52, abs=1e-12)
    assert d["median_diff"] is None


def test_math_exact_zero_share_calculation() -> None:
    df = _make_zero_inflated_df(1000, n_nonzero_c=4, n_nonzero_t=7)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "ZERO_INFLATED_METRIC")[0].details
    assert pytest.approx(d["zero_share"], abs=1e-12) == (2000 - 11) / 2000


def test_math_exact_mann_whitney_p_matches_scipy() -> None:
    df = _make_whale_df(300, body_c=50.0, body_t=49.0, n_whales=2, whale_val=1500.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "OUTLIER_FLIP")[0].details
    xc = df.loc[df["variant"] == "control", "spend"].to_numpy()
    xt = df.loc[df["variant"] == "treatment", "spend"].to_numpy()
    mw = stats.mannwhitneyu(xt, xc, alternative="two-sided")
    assert pytest.approx(d["mann_whitney_p"], rel=1e-9, abs=1e-12) == float(mw.pvalue)


def test_math_ratio_trimmed_and_winsorized_match_independent_delta_method() -> None:
    df = _make_ratio_whale_df(400, rate_c=2.0, rate_t=1.8, n_whales=2, whale_num=4000.0)
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "OUTLIER_FLIP")[0].details

    c = df.loc[df["variant"] == "control"]
    t = df.loc[df["variant"] == "treatment"]
    nc, dc = c["revenue"].to_numpy(), c["visits"].to_numpy()
    nt, dt = t["revenue"].to_numpy(), t["visits"].to_numpy()
    q99_nc, q99_nt = float(np.quantile(nc, 0.99)), float(np.quantile(nt, 0.99))
    ref_trim = delta_method_ratio_test(nc[nc <= q99_nc], dc[nc <= q99_nc], nt[nt <= q99_nt], dt[nt <= q99_nt])
    ref_win = delta_method_ratio_test(np.minimum(nc, q99_nc), dc, np.minimum(nt, q99_nt), dt)
    assert pytest.approx(d["trimmed_diff"], abs=1e-12) == ref_trim.abs_diff
    assert pytest.approx(d["trimmed_p_value"], abs=1e-12) == ref_trim.p_value
    assert pytest.approx(d["winsorized_diff"], abs=1e-12) == ref_win.abs_diff
    assert pytest.approx(d["winsorized_p_value"], abs=1e-12) == ref_win.p_value


def test_math_full_diff_and_full_p_match_overall() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=1500.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "OUTLIER_FLIP")[0].details
    assert pytest.approx(d["full_diff"], abs=1e-12) == rep.overall.abs_diff
    assert pytest.approx(d["full_p_value"], abs=1e-12) == rep.overall.p_value


def test_math_positive_scale_invariance_continuous() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=1500.0)
    k = 37.5
    df_s = df.copy()
    df_s["spend"] = df_s["spend"] * k
    d1 = findings_by_code(check(df, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    d2 = findings_by_code(check(df_s, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    for key in ("full_diff", "trimmed_diff", "winsorized_diff", "median_diff"):
        assert pytest.approx(d2[key], rel=1e-9) == k * d1[key]
    for key in ("full_p_value", "trimmed_p_value", "winsorized_p_value", "mann_whitney_p", "zero_share"):
        assert pytest.approx(d2[key], rel=1e-9, abs=1e-12) == d1[key]


def test_math_shift_invariance_continuous_nonzero() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=1500.0)
    df_sh = df.copy()
    df_sh["spend"] = df_sh["spend"] + 500.0
    d1 = findings_by_code(check(df, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    d2 = findings_by_code(check(df_sh, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    for key in ("full_diff", "trimmed_diff", "winsorized_diff", "median_diff", "full_p_value", "trimmed_p_value", "winsorized_p_value"):
        assert pytest.approx(d2[key], rel=1e-9, abs=1e-12) == d1[key]


def test_math_sign_negation_invariance_continuous() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=1500.0)
    df_neg = df.copy()
    df_neg["spend"] = -df_neg["spend"]
    d1 = findings_by_code(check(df, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    d2 = findings_by_code(check(df_neg, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    for key in ("full_diff", "trimmed_diff", "winsorized_diff", "median_diff"):
        assert pytest.approx(d2[key], rel=1e-9, abs=1e-12) == -d1[key]
    for key in ("full_p_value", "trimmed_p_value", "winsorized_p_value", "mann_whitney_p"):
        assert pytest.approx(d2[key], rel=1e-9, abs=1e-12) == d1[key]


def test_math_arm_swap_symmetry_continuous() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=1500.0)
    d1 = findings_by_code(
        check(df, group="variant", metric="spend", control="control", treatment="treatment", mode="ab", n_permutations=0),
        "OUTLIER_FLIP",
    )[0].details
    d2 = findings_by_code(
        check(df, group="variant", metric="spend", control="treatment", treatment="control", mode="ab", n_permutations=0),
        "OUTLIER_FLIP",
    )[0].details
    for key in ("full_diff", "trimmed_diff", "winsorized_diff", "median_diff"):
        assert pytest.approx(d2[key], rel=1e-9, abs=1e-12) == -d1[key]
    for key in ("full_p_value", "trimmed_p_value", "winsorized_p_value", "mann_whitney_p"):
        assert pytest.approx(d2[key], rel=1e-9, abs=1e-12) == d1[key]


def test_math_arm_swap_symmetry_ratio() -> None:
    df = _make_ratio_whale_df(400, rate_c=2.0, rate_t=1.8, n_whales=2, whale_num=4000.0)
    d1 = findings_by_code(
        check(df, group="variant", num="revenue", den="visits", control="control", treatment="treatment", mode="ab", n_permutations=0),
        "OUTLIER_FLIP",
    )[0].details
    d2 = findings_by_code(
        check(df, group="variant", num="revenue", den="visits", control="treatment", treatment="control", mode="ab", n_permutations=0),
        "OUTLIER_FLIP",
    )[0].details
    for key in ("full_diff", "trimmed_diff", "winsorized_diff"):
        assert pytest.approx(d2[key], rel=1e-9, abs=1e-12) == -d1[key]
    for key in ("full_p_value", "trimmed_p_value", "winsorized_p_value"):
        assert pytest.approx(d2[key], rel=1e-9, abs=1e-12) == d1[key]


def test_math_row_shuffle_invariance_continuous() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=1500.0)
    df_shuf = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    d1 = findings_by_code(check(df, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    d2 = findings_by_code(check(df_shuf, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    for k in d1:
        assert pytest.approx(d1[k], rel=1e-12, abs=1e-12) == d2[k]


def test_math_row_shuffle_invariance_ratio() -> None:
    df = _make_ratio_whale_df(400, rate_c=2.0, rate_t=1.8, n_whales=2, whale_num=4000.0)
    df_shuf = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    d1 = findings_by_code(check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    d2 = findings_by_code(check(df_shuf, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    for k in d1:
        assert pytest.approx(d1[k], rel=1e-12, abs=1e-12) == d2[k]


def test_math_ratio_numerator_scale_invariance() -> None:
    df = _make_ratio_whale_df(400, rate_c=2.0, rate_t=1.8, n_whales=2, whale_num=4000.0)
    k = 12.0
    df_s = df.copy()
    df_s["revenue"] = df_s["revenue"] * k
    d1 = findings_by_code(check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    d2 = findings_by_code(check(df_s, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    for key in ("full_diff", "trimmed_diff", "winsorized_diff"):
        assert pytest.approx(d2[key], rel=1e-9) == k * d1[key]
    for key in ("full_p_value", "trimmed_p_value", "winsorized_p_value"):
        assert pytest.approx(d2[key], rel=1e-9, abs=1e-12) == d1[key]


def test_math_ratio_denominator_scale_invariance() -> None:
    df = _make_ratio_whale_df(400, rate_c=2.0, rate_t=1.8, n_whales=2, whale_num=4000.0)
    k = 4.0
    df_s = df.copy()
    df_s["visits"] = df_s["visits"] * k
    d1 = findings_by_code(check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    d2 = findings_by_code(check(df_s, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    for key in ("full_diff", "trimmed_diff", "winsorized_diff"):
        assert pytest.approx(d2[key], rel=1e-9) == d1[key] / k
    for key in ("full_p_value", "trimmed_p_value", "winsorized_p_value"):
        assert pytest.approx(d2[key], rel=1e-9, abs=1e-12) == d1[key]


def test_math_monotonicity_whale_magnitude_moves_full_diff_keeps_trimmed_constant() -> None:
    full_diffs, trim_diffs = [], []
    for w_val in (400.0, 1200.0, 5000.0):
        df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=w_val, seed=777)
        d = findings_by_code(check(df, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
        full_diffs.append(d["full_diff"])
        trim_diffs.append(d["trimmed_diff"])
    assert full_diffs[0] < full_diffs[1] < full_diffs[2]
    assert pytest.approx(trim_diffs[0], abs=1e-12) == trim_diffs[1]
    assert pytest.approx(trim_diffs[1], abs=1e-12) == trim_diffs[2]


def test_math_determinism_repeated_outlier_runs() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=1500.0)
    j1 = check(df, group="variant", metric="spend", mode="ab", n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="spend", mode="ab", n_permutations=0).to_json()
    assert j1 == j2


def test_math_details_pvalues_bounded_in_unit_interval() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=3, whale_val=1500.0)
    d = findings_by_code(check(df, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0].details
    for key in ("full_p_value", "trimmed_p_value", "winsorized_p_value", "mann_whitney_p"):
        assert np.isfinite(d[key]) and 0.0 <= d[key] <= 1.0


# =============================================================================
# Section 4: Dirty / Hostile Data Resilience (20 tests)
# =============================================================================


def test_dirty_nans_in_metric_ignored_in_outlier_check() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=2000.0)
    df.loc[df.index[10:25], "spend"] = np.nan
    df.loc[df.index[410:425], "spend"] = np.nan
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_inf_and_neg_inf_cleaned_before_outlier_check() -> None:
    df = _make_whale_df(400, body_c=50.0, body_t=49.0, n_whales=2, whale_val=2000.0)
    df.loc[df.index[50], "spend"] = np.inf
    df.loc[df.index[450], "spend"] = -np.inf
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert any("infinite" in w.lower() for w in rep.warnings_meta)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_currency_strings_with_whale_value() -> None:
    df = _make_whale_df(300, body_c=50.0, body_t=49.0, n_whales=2, whale_val=15000.0)
    df["spend"] = df["spend"].map(lambda x: f"${x:,.2f}")
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_percentage_strings_with_outlier() -> None:
    df = _make_whale_df(300, body_c=12.0, body_t=11.0, sd=1.0, n_whales=2, whale_val=9500.0)
    df["rate"] = df["spend"].map(lambda x: f"{x:.2f}%")
    rep = check(df.drop(columns=["spend"]), group="variant", metric="rate", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_utf8_bom_csv_whale_trap(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_whale_df(300, n_whales=2), tmp_path, name="bom_w.csv", bom=True)
    rep = check(p, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_gbk_csv_whale_trap(tmp_path: Path) -> None:
    df = _make_whale_df(300, n_whales=2).rename(columns={"variant": "分组", "spend": "消费金额"})
    df["分组"] = df["分组"].map({"control": "对照组", "treatment": "实验组"})
    p = write_csv_tmp(df, tmp_path, name="gbk_w.csv", encoding="gbk")
    rep = check(p, group="分组", metric="消费金额", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_semicolon_sep_whale_trap(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_whale_df(300, n_whales=2), tmp_path, name="semi_w.csv", sep=";")
    rep = check(p, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_tab_sep_whale_trap(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_whale_df(300, n_whales=2), tmp_path, name="tab_w.tsv", sep="\t")
    rep = check(p, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_pipe_sep_whale_trap(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_whale_df(300, n_whales=2), tmp_path, name="pipe_w.csv", sep="|")
    rep = check(p, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_at_sep_whale_trap(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_whale_df(300, n_whales=2), tmp_path, name="at_w.csv", sep="@")
    rep = check(p, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_whitespace_headers_and_group_labels(tmp_path: Path) -> None:
    df = _make_whale_df(300, n_whales=2)
    lines = [" variant , spend "] + [f" {g} , {v:.4f} " for g, v in zip(df["variant"], df["spend"], strict=True)]
    p = tmp_path / "ws_w.csv"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = check(p, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_boolean_group_col_whale_trap() -> None:
    df = _make_whale_df(300, n_whales=2)
    df["variant"] = df["variant"] == "treatment"
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_float_group_col_whale_trap() -> None:
    df = _make_whale_df(300, n_whales=2)
    df["variant"] = np.where(df["variant"] == "treatment", 1.0, 0.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_multi_arm_selected_control_treatment_whale() -> None:
    rng = np.random.default_rng(784)
    ya = rng.normal(50.0, 4.0, size=300)
    yb = rng.normal(49.0, 4.0, size=300)
    yb[:2] = 5000.0
    yc = rng.normal(52.0, 4.0, size=300)
    df = pd.DataFrame(
        {"arm": ["A"] * 300 + ["B"] * 300 + ["C"] * 300, "spend": np.concatenate([ya, yb, yc])}
    )
    r_clean = check(df, group="arm", metric="spend", control="A", treatment="C", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in finding_codes(r_clean)
    r_flip = check(df, group="arm", metric="spend", control="A", treatment="B", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(r_flip)


def test_dirty_all_negative_metric_with_negative_whale() -> None:
    df = _make_whale_df(400, body_c=-50.0, body_t=-48.0, sd=4.0, n_whales=2, whale_val=-3000.0)
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_exact_zero_control_mean_with_whale() -> None:
    yc = np.array([-2.0, 2.0] * 150)
    yt = np.array([-3.0, 1.0] * 150)
    yt[:2] = 1000.0
    df = pd.DataFrame({"variant": ["control"] * 300 + ["treatment"] * 300, "spend": np.concatenate([yc, yt])})
    rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    assert parsed["overall"]["rel_diff"] is None
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_huge_scale_1e11_and_tiny_scale_1e_8_whales() -> None:
    base = _make_whale_df(300, body_c=50.0, body_t=49.0, n_whales=2, whale_val=2000.0)
    for scale in (1e11, 1e-8):
        df = base.copy()
        df["spend"] = df["spend"] * scale
        rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
        assert_strict_report_invariants(rep)
        assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_ratio_zero_and_negative_denominator_rows_with_whale() -> None:
    df = _make_ratio_whale_df(300, rate_c=2.0, rate_t=1.8, n_whales=2, whale_num=4000.0)
    df.loc[df.index[5:8], "visits"] = 0.0
    df.loc[df.index[10:12], "visits"] = -2.0
    rep = check(df, group="variant", num="revenue", den="visits", mode="observational", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "NEGATIVE_DENOMINATOR" in finding_codes(rep)
    assert "OUTLIER_FLIP" in finding_codes(rep)


def test_dirty_ratio_heavy_ties_at_top_no_crash() -> None:
    # 50% tied at 0, 50% tied at 10 -> q99 == 10 so mask keeps all rows; verify clean handling
    df = pd.DataFrame(
        {
            "variant": ["control"] * 100 + ["treatment"] * 100,
            "revenue": ([0.0] * 50 + [10.0] * 50) * 2,
            "visits": [5.0] * 200,
        }
    )
    rep = check(df, group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "OUTLIER_FLIP" not in finding_codes(rep)


def test_dirty_missing_unit_ids_dropped_before_unit_outlier_check() -> None:
    rng = np.random.default_rng(790)
    rows = []
    for arm, base in (("control", 50.0), ("treatment", 49.0)):
        for u in range(100):
            uid = None if u == 99 else f"{arm[0]}_{u}"
            val = 3000.0 if (arm == "treatment" and u == 0) else base + float(rng.normal(0, 1))
            rows.append({"user_id": uid, "variant": arm, "spend": val})
    df = pd.DataFrame(rows)
    rep = check(df, group="variant", metric="spend", unit="user_id", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "OUTLIER_FLIP" in finding_codes(rep)


# =============================================================================
# Section 5: API / CLI / Formatter / Catalog / Config Contracts (19 tests)
# =============================================================================


def test_contract_outlier_flip_verdict_proceed_with_caution() -> None:
    rep = check(_make_whale_df(400, n_whales=2), group="variant", metric="spend", mode="ab", n_permutations=0)
    assert rep.verdict == "PROCEED_WITH_CAUTION"
    assert rep.has_critical is False
    assert "outliers" not in rep.passed_checks


def test_contract_zero_inflated_keeps_looks_sound_and_passed() -> None:
    rep = check(_make_zero_inflated_df(1000), group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "ZERO_INFLATED_METRIC" in finding_codes(rep)
    assert rep.verdict == "LOOKS_SOUND"
    assert "outliers" in rep.passed_checks


def test_contract_binary_metric_records_outliers_in_skipped_checks() -> None:
    rng = np.random.default_rng(792)
    df = pd.DataFrame({"variant": ["control"] * 200 + ["treatment"] * 200, "conv": rng.binomial(1, 0.2, 400)})
    rep = check(df, group="variant", metric="conv", mode="ab", n_permutations=0)
    assert "outliers" not in rep.passed_checks
    assert any(sk.check == "outliers" for sk in rep.skipped_checks)


def test_contract_finding_dimension_matches_spec_label() -> None:
    r_c = check(_make_whale_df(400, n_whales=2), group="variant", metric="spend", mode="ab", n_permutations=0)
    assert findings_by_code(r_c, "OUTLIER_FLIP")[0].dimension == "spend"

    r_r = check(_make_ratio_whale_df(400, n_whales=2), group="variant", num="revenue", den="visits", mode="ab", n_permutations=0)
    assert findings_by_code(r_r, "OUTLIER_FLIP")[0].dimension == "revenue/visits"


def test_contract_next_question_and_guardrails_present() -> None:
    r_flip = check(_make_whale_df(400, n_whales=2), group="variant", metric="spend", mode="ab", n_permutations=0)
    r_zero = check(_make_zero_inflated_df(1000), group="variant", metric="spend", mode="ab", n_permutations=0)
    assert findings_by_code(r_flip, "OUTLIER_FLIP")[0].next_question
    assert findings_by_code(r_zero, "ZERO_INFLATED_METRIC")[0].next_question
    assert len(r_flip.interpretation_guardrails) >= 2


def test_contract_to_dict_and_strict_json_whale_and_zero_inflated() -> None:
    for df, code in ((_make_whale_df(400, n_whales=2), "OUTLIER_FLIP"), (_make_zero_inflated_df(1000), "ZERO_INFLATED_METRIC")):
        rep = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
        parsed = assert_strict_report_invariants(rep)
        assert any(f["code"] == code for f in parsed["findings"])


def test_contract_to_text_compact_and_verbose_outlier_flip() -> None:
    rep = check(_make_whale_df(400, n_whales=2), group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" in rep.to_text(verbose=False)
    assert "OUTLIER_FLIP" in rep.to_text(verbose=True)


def test_contract_to_text_zero_inflated_info_shown() -> None:
    rep = check(_make_zero_inflated_df(1000), group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "[INFO] ZERO_INFLATED_METRIC" in rep.to_text(verbose=False)
    assert "Info notes:" in rep.to_text(verbose=True)
    assert "ZERO_INFLATED_METRIC" in rep.to_text(verbose=True)


def test_contract_to_markdown_outlier_and_zero_inflated() -> None:
    r_flip = check(_make_whale_df(400, n_whales=2), group="variant", metric="spend", mode="ab", n_permutations=0)
    r_zero = check(_make_zero_inflated_df(1000), group="variant", metric="spend", mode="ab", n_permutations=0)
    assert "**WARNING `OUTLIER_FLIP`**" in r_flip.to_markdown()
    assert "**INFO `ZERO_INFLATED_METRIC`**" in r_zero.to_markdown()


def test_contract_cli_exit_0_normal_and_strict_on_warning(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_whale_df(400, n_whales=2), tmp_path, name="whale.csv")
    assert main(["check", str(p), "--group", "variant", "--metric", "spend", "--mode", "ab", "--permutations", "0"]) == 0
    assert "OUTLIER_FLIP" in capsys.readouterr().out
    assert main(["check", str(p), "--group", "variant", "--metric", "spend", "--mode", "ab", "--permutations", "0", "--strict"]) == 0
    capsys.readouterr()


def test_contract_cli_format_json_outlier_flip(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_whale_df(400, n_whales=2), tmp_path, name="whale_j.csv")
    assert main(["check", str(p), "--group", "variant", "--metric", "spend", "--format", "json", "--permutations", "0"]) == 0
    payload = json.loads(capsys.readouterr().out)
    hit = next(f for f in payload["findings"] if f["code"] == "OUTLIER_FLIP")
    assert "trimmed_diff" in hit["details"] and "winsorized_diff" in hit["details"]


def test_contract_cli_format_md_ratio_outlier(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_ratio_whale_df(400, n_whales=2), tmp_path, name="ratio_w.csv")
    assert main(["check", str(p), "--group", "variant", "--num", "revenue", "--den", "visits", "--format", "md", "--permutations", "0"]) == 0
    out = capsys.readouterr().out
    assert "OUTLIER_FLIP" in out and "revenue/visits" in out


def test_contract_cli_explain_outlier_flip_text_and_json(capsys) -> None:
    assert main(["explain", "OUTLIER_FLIP"]) == 0
    assert "probe: outliers" in capsys.readouterr().out
    assert main(["explain", "OUTLIER_FLIP", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["code"] == "OUTLIER_FLIP" and payload["probe"] == "outliers"


def test_contract_cli_explain_zero_inflated_text_and_json(capsys) -> None:
    assert main(["explain", "ZERO_INFLATED_METRIC"]) == 0
    assert "ZERO_INFLATED_METRIC" in capsys.readouterr().out
    assert main(["explain", "ZERO_INFLATED_METRIC", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["code"] == "ZERO_INFLATED_METRIC" and payload["probe"] == "outliers"


def test_contract_cli_list_checks_includes_outlier_codes(capsys) -> None:
    assert main(["list-checks", "--format", "json"]) == 0
    items = {d["code"]: d for d in json.loads(capsys.readouterr().out)}
    assert items["OUTLIER_FLIP"]["probe"] == "outliers"
    assert items["ZERO_INFLATED_METRIC"]["probe"] == "outliers"


def test_contract_catalog_entries_complete() -> None:
    for code in ("OUTLIER_FLIP", "ZERO_INFLATED_METRIC"):
        doc = CHECK_CATALOG[code]
        assert doc.code == code and doc.probe == "outliers"
        assert doc.what_it_checks and doc.false_positive_boundary and doc.agent_guidance


def test_contract_check_path_equals_check_dataframe(tmp_path: Path) -> None:
    df = _make_whale_df(400, n_whales=2)
    p = write_csv_tmp(df, tmp_path, name="parity_w.csv")
    f_df = findings_by_code(check(df, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0]
    f_p = findings_by_code(check(p, group="variant", metric="spend", mode="ab", n_permutations=0), "OUTLIER_FLIP")[0]
    for key in ("full_diff", "trimmed_diff", "winsorized_diff", "full_p_value", "trimmed_p_value"):
        assert pytest.approx(f_df.details[key], rel=1e-9, abs=1e-12) == f_p.details[key]


def test_contract_mode_ab_vs_observational_both_detect_outlier_flip() -> None:
    df = _make_whale_df(400, n_whales=2)
    r_ab = check(df, group="variant", metric="spend", mode="ab", n_permutations=0)
    r_obs = check(df, group="variant", metric="spend", mode="observational", n_permutations=0)
    assert "OUTLIER_FLIP" in finding_codes(r_ab)
    assert "OUTLIER_FLIP" in finding_codes(r_obs)


def test_contract_cli_alpha_flag_controls_significance_loss_trigger(tmp_path: Path, capsys) -> None:
    df = _make_same_sign_borderline_whale_df(whale_val=120.0, n_per_arm=600, n_whales=5, seed=731)
    p = write_csv_tmp(df, tmp_path, name="alpha_w.csv")
    assert main(["check", str(p), "--group", "variant", "--metric", "spend", "--alpha", "0.05", "--format", "json", "--permutations", "0"]) == 0
    j05 = json.loads(capsys.readouterr().out)
    assert not any(f["code"] == "OUTLIER_FLIP" for f in j05["findings"])

    assert main(["check", str(p), "--group", "variant", "--metric", "spend", "--alpha", "0.10", "--format", "json", "--permutations", "0"]) == 0
    j10 = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "OUTLIER_FLIP" for f in j10["findings"])
