"""P14 dedicated test suite: Cross-Stratum HTE (Cochran's Q / I^2) & Uplift (Qini / RATE / Sleeping Dogs)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causallint import InputValidationError, Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks._stratify import OTHER_STRATUM
from causallint.checks.hte import run_hte_heterogeneity_check
from causallint.checks.uplift import _compute_qini_and_autoc, run_uplift_score_check
from causallint.cli import main
from causallint.stats import bh_fdr, evaluate_metric
from causallint.types import MetricKind, MetricSpec
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_hte_df(
    strata_effects: dict[str, float],
    n_per_arm_stratum: int = 120,
    noise_sd: float = 2.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a balanced randomized dataset with per-stratum heterogeneous treatment effects."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for seg, tau in strata_effects.items():
        for arm in ("control", "treatment"):
            vals = 10.0 + (tau if arm == "treatment" else 0.0) + rng.normal(0.0, noise_sd, size=n_per_arm_stratum)
            for v in vals:
                rows.append({"variant": arm, "segment": seg, "kpi": float(v)})
    return pd.DataFrame(rows)


def _make_uplift_df(
    n: int = 600,
    base_tau: float = 1.5,
    slope_tau: float = 2.5,
    score_noise: float = 0.25,
    y_noise: float = 1.0,
    invert_score: bool = False,
    pure_noise_score: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a randomized holdout with true CATE = base_tau + slope_tau * x and predicted uplift score."""
    rng = np.random.default_rng(seed)
    n_half = n // 2
    w = np.concatenate([np.zeros(n_half, dtype=float), np.ones(n - n_half, dtype=float)])
    x = rng.normal(0.0, 1.0, size=n)
    true_tau = base_tau + slope_tau * x
    y = 10.0 + 1.0 * x + true_tau * w + rng.normal(0.0, y_noise, size=n)
    if pure_noise_score:
        score = rng.normal(0.0, 1.0, size=n)
    elif invert_score:
        score = -true_tau + rng.normal(0.0, score_noise, size=n)
    else:
        score = true_tau + rng.normal(0.0, score_noise, size=n)
    return pd.DataFrame(
        {
            "variant": np.where(w == 1, "treatment", "control"),
            "outcome": y,
            "uplift_score": score,
        }
    )


# =============================================================================
# 1. TRUE-POSITIVE DETECTION REGIMES (28 tests)
# =============================================================================


def test_tp_hte_opposite_sign_significant_strata_is_warning() -> None:
    df = _make_hte_df({"seg_pos": 4.0, "seg_neg": -4.0}, n_per_arm_stratum=100, noise_sd=2.0, seed=1)
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["opposite_sig_signs"] is True
    assert hit.details["q_value"] < 0.01
    assert hit.details["i2_pct"] >= 50.0


def test_tp_hte_same_sign_magnitude_heterogeneity_is_info() -> None:
    df = _make_hte_df({"low_resp": 0.5, "high_resp": 6.0}, n_per_arm_stratum=120, noise_sd=2.0, seed=2)
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY")[0]
    assert hit.severity is Severity.INFO
    assert hit.details["opposite_sig_signs"] is False
    assert hit.details["i2_pct"] >= 50.0


def test_tp_hte_opposite_sign_with_q_between_001_and_005_is_info() -> None:
    # Two strata with modest opposing effects so each stratum is barely sig at alpha=0.10 and Q has 0.01 <= q < 0.05
    rng = np.random.default_rng(3)
    n = 60
    noise = rng.normal(0.0, 1.0, size=n)
    noise = (noise - noise.mean()) / noise.std(ddof=1) * 4.0
    # Per-stratum SE = sqrt(16/60 + 16/60) = 0.7303; diff = +1.0 and -1.0 -> Q = 2*(1/0.7303)^2 = 3.75 -> p=0.053
    # Use diff = +1.15 and -1.15 -> Q = 2*(1.15/0.7303)^2 = 4.96 -> p=0.0259 (in [0.01, 0.05])!
    # At alpha=0.15 both strata have p ~ 0.11 < 0.15 -> opp=True, while q=0.0259 >= 0.01 -> INFO (not WARNING)!
    rows = []
    for seg, eff in (("pos", 1.15), ("neg", -1.15)):
        for v in 10.0 + noise:
            rows.append({"variant": "control", "segment": seg, "kpi": float(v)})
        for v in 10.0 + eff + noise:
            rows.append({"variant": "treatment", "segment": seg, "kpi": float(v)})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    hits = run_hte_heterogeneity_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], ["segment"], spec, alpha=0.15)
    assert len(hits) == 1
    assert hits[0].details["opposite_sig_signs"] is True
    assert 0.01 <= hits[0].details["q_value"] < 0.05
    assert hits[0].severity is Severity.INFO


def test_tp_hte_continuous_covariate_quantile_binned() -> None:
    rng = np.random.default_rng(4)
    n = 800
    w = np.concatenate([np.zeros(400), np.ones(400)])
    age = rng.uniform(18.0, 70.0, size=n)
    tau = 0.25 * (age - 44.0)  # negative for young, positive for old
    y = 20.0 + tau * w + rng.normal(0.0, 2.0, size=n)
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "age": age, "kpi": y})
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY")[0]
    assert hit.dimension == "age"
    assert hit.details["k_strata"] == 4
    assert hit.severity is Severity.WARNING


def test_tp_hte_five_graded_segments() -> None:
    df = _make_hte_df({"s1": -4.0, "s2": -2.0, "s3": 0.0, "s4": 2.0, "s5": 4.0}, n_per_arm_stratum=80, noise_sd=2.0, seed=5)
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY")[0]
    assert hit.details["k_strata"] == 5
    assert hit.severity is Severity.WARNING
    assert hit.details["i2_pct"] > 90.0


def test_tp_hte_binary_metric_opposite_signs() -> None:
    rng = np.random.default_rng(6)
    rows = []
    for seg, pc, pt in (("mobile", 0.40, 0.15), ("desktop", 0.15, 0.45)):
        for v in rng.binomial(1, pc, size=200):
            rows.append({"variant": "control", "device": seg, "conv": int(v)})
        for v in rng.binomial(1, pt, size=200):
            rows.append({"variant": "treatment", "device": seg, "conv": int(v)})
    report = check(pd.DataFrame(rows), group="variant", metric="conv", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["opposite_sig_signs"] is True


def test_tp_hte_ratio_metric_heterogeneity() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for reg, rc, rt in (("north", 0.40, 0.15), ("south", 0.15, 0.45)):
        for _ in range(150):
            vc = int(rng.integers(5, 20))
            vt = int(rng.integers(5, 20))
            rows.append({"variant": "control", "region": reg, "orders": int(rng.binomial(vc, rc)), "visits": vc})
            rows.append({"variant": "treatment", "region": reg, "orders": int(rng.binomial(vt, rt)), "visits": vt})
    report = check(pd.DataFrame(rows), group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY")[0]
    assert hit.severity is Severity.WARNING


def test_tp_hte_with_unit_clustering() -> None:
    rng = np.random.default_rng(8)
    rows = []
    for seg, tau in (("A", 5.0), ("B", -5.0)):
        for arm in ("control", "treatment"):
            for u in range(40):
                mu = 10.0 + (tau if arm == "treatment" else 0.0) + float(rng.normal(0.0, 1.5))
                for _ in range(3):
                    rows.append({"variant": arm, "segment": seg, "uid": f"{seg}_{arm[0]}_{u}", "kpi": mu + float(rng.normal(0.0, 0.3))})
    report = check(pd.DataFrame(rows), group="variant", metric="kpi", unit="uid", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY")[0]
    assert hit.severity is Severity.WARNING


def test_tp_hte_multiple_dimensions_sorted_descending_by_cochran_q() -> None:
    rng = np.random.default_rng(9)
    n = 600
    w = np.concatenate([np.zeros(300), np.ones(300)])
    d_strong = rng.choice(["hi", "lo"], size=n)
    d_mild = rng.choice(["x", "y"], size=n)
    tau = np.where(d_strong == "hi", 5.0, -5.0) + np.where(d_mild == "x", 1.5, -1.5)
    y = 10.0 + tau * w + rng.normal(0.0, 2.0, size=n)
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "d_strong": d_strong, "d_mild": d_mild, "kpi": y})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    hits = run_hte_heterogeneity_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], ["d_mild", "d_strong"], spec)
    assert len(hits) == 2
    assert hits[0].dimension == "d_strong"
    assert hits[0].details["cochran_q"] > hits[1].details["cochran_q"]


def test_tp_hte_missing_stratum_participates_and_triggers() -> None:
    rng = np.random.default_rng(10)
    rows = []
    # Include >=2 non-null categories so detect_candidate_dimensions auto-includes 'tier', plus None -> '(missing)'
    for seg, tau in (("tier_a", 4.0), ("tier_b", 0.5), (None, -4.0)):
        for arm in ("control", "treatment"):
            for v in 10.0 + (tau if arm == "treatment" else 0.0) + rng.normal(0.0, 2.0, size=100):
                rows.append({"variant": arm, "tier": seg, "kpi": float(v)})
    report = check(pd.DataFrame(rows), group="variant", metric="kpi", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY")[0]
    strata_names = {s["stratum"] for s in hit.details["strata"]}
    assert "(missing)" in strata_names
    assert hit.severity is Severity.WARNING


def test_tp_uplift_calibrated_monotonic_positive_emits_summary_info() -> None:
    # Strictly positive true CATE across the whole support (no sleeping dogs!)
    rng = np.random.default_rng(11)
    n = 600
    w = np.concatenate([np.zeros(300), np.ones(300)])
    x = rng.uniform(0.0, 1.0, size=n)
    true_tau = 1.0 + 6.0 * x
    y = 10.0 + true_tau * w + rng.normal(0.0, 1.0, size=n)
    score = true_tau + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "outcome": y, "uplift_score": score})
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UPLIFT_SCORE_SUMMARY")[0]
    assert hit.severity is Severity.INFO
    assert hit.details["autoc"] > 0.5
    assert hit.details["qini_norm"] > 0.1
    assert hit.details["autoc_p_value"] < 0.01
    assert hit.details["spearman_rho"] > 0.8
    assert report.verdict == "LOOKS_SOUND"


def test_tp_uplift_pure_noise_score_emits_no_signal() -> None:
    df = _make_uplift_df(n=500, pure_noise_score=True, seed=12)
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UPLIFT_NO_SIGNAL")[0]
    assert hit.severity is Severity.WARNING
    assert "UPLIFT_SCORE_SUMMARY" not in finding_codes(report)


def test_tp_uplift_inverted_anticorrelated_score_emits_no_signal_negative_autoc() -> None:
    df = _make_uplift_df(n=600, base_tau=4.0, slope_tau=3.0, invert_score=True, seed=13)
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UPLIFT_NO_SIGNAL")[0]
    assert hit.details["autoc"] < 0
    assert hit.details["qini_norm"] < 0


def test_tp_uplift_constant_score_emits_no_signal() -> None:
    df = _make_uplift_df(n=300, seed=14)
    df["uplift_score"] = 0.42
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UPLIFT_NO_SIGNAL")[0]
    assert "constant" in hit.summary.lower()


def test_tp_uplift_small_sample_under_30_emits_no_signal() -> None:
    df = _make_uplift_df(n=40, seed=15)  # 20 per arm < 30
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UPLIFT_NO_SIGNAL")[0]
    assert hit.details["n_control"] == 20
    assert hit.details["n_treatment"] == 20


def test_tp_uplift_non_monotonic_low_spearman_rho_with_positive_autoc() -> None:
    # 5 buckets with realized ATEs: [4.0, 2.0, 0.5, 0.5, 10.0] -> top bucket huge so AUTOC > 0 & sig,
    # while buckets 1..4 decrease so Spearman rho < 0.30 -> UPLIFT_NON_MONOTONIC!
    rng = np.random.default_rng(16)
    rows = []
    bucket_taus = [4.0, 2.0, 0.5, 0.5, 10.0]
    for b, tau in enumerate(bucket_taus):
        for arm in ("control", "treatment"):
            s_vals = rng.uniform(b, b + 0.9, size=60)
            y_vals = 10.0 + (tau if arm == "treatment" else 0.0) + rng.normal(0.0, 0.8, size=60)
            for s, y in zip(s_vals, y_vals, strict=True):
                rows.append({"variant": arm, "outcome": float(y), "uplift_score": float(s)})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UPLIFT_NON_MONOTONIC")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["autoc"] > 0 and hit.details["autoc_p_value"] < 0.05
    assert hit.details["spearman_rho"] < 0.30


def test_tp_uplift_non_monotonic_top_bucket_below_bottom_bucket_with_positive_autoc() -> None:
    # 5 buckets with ATEs: [2.0, 0.1, 0.1, 9.0, 1.5]
    # Top 20% = 1.5, Top 40% = 5.25, Top 60% = 3.53, Top 80% = 2.68, Overall = 2.54 -> AUTOC > 0, ates[-1] < ates[0]!
    rng = np.random.default_rng(17)
    rows = []
    bucket_taus = [2.2, 0.1, 0.1, 9.0, 1.5]
    for b, tau in enumerate(bucket_taus):
        for arm in ("control", "treatment"):
            s_vals = rng.uniform(b, b + 0.9, size=60)
            y_vals = 10.0 + (tau if arm == "treatment" else 0.0) + rng.normal(0.0, 0.6, size=60)
            for s, y in zip(s_vals, y_vals, strict=True):
                rows.append({"variant": arm, "outcome": float(y), "uplift_score": float(s)})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    hits = run_uplift_score_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "uplift_score", spec, n_bootstrap=80)
    hit = [h for h in hits if h.code == "UPLIFT_NON_MONOTONIC"][0]
    ates = [b["ate"] for b in hit.details["buckets"]]
    assert ates[-1] < ates[0]


def test_tp_uplift_sleeping_dogs_detected_with_positive_overall_lift() -> None:
    # Bottom bucket strongly negative (-3.5), upper buckets strongly positive (+5.0), overall ATE > 0
    df = _make_uplift_df(n=800, base_tau=1.2, slope_tau=3.5, score_noise=0.2, y_noise=1.0, seed=18)
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    codes = finding_codes(report)
    assert "SLEEPING_DOGS_DETECTED" in codes
    assert "UPLIFT_SCORE_SUMMARY" not in codes
    hit = findings_by_code(report, "SLEEPING_DOGS_DETECTED")[0]
    assert hit.severity is Severity.WARNING
    assert len(hit.details["negative_buckets"]) >= 1
    assert all(b["ate"] < 0 and b["q_value"] < 0.05 for b in hit.details["negative_buckets"])


def test_tp_uplift_multiple_sleeping_dog_buckets() -> None:
    rng = np.random.default_rng(19)
    rows = []
    # 5 buckets: first two strongly negative (-4, -3), top three strongly positive (+3, +5, +8) -> overall +1.8 >= 0
    for b, tau in enumerate((-4.0, -3.0, 3.0, 5.0, 8.0)):
        for arm in ("control", "treatment"):
            s_vals = rng.uniform(b, b + 0.9, size=60)
            y_vals = 10.0 + (tau if arm == "treatment" else 0.0) + rng.normal(0.0, 1.0, size=60)
            for s, y in zip(s_vals, y_vals, strict=True):
                rows.append({"variant": arm, "outcome": float(y), "uplift_score": float(s)})
    report = check(pd.DataFrame(rows), group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "SLEEPING_DOGS_DETECTED")[0]
    assert len(hit.details["negative_buckets"]) >= 2


def test_tp_uplift_sleeping_dogs_cooccurs_with_no_signal_on_inverted_score() -> None:
    # Inverted score with sleeping dogs in TOP bucket -> AUTOC < 0 (UPLIFT_NO_SIGNAL) AND SLEEPING_DOGS_DETECTED!
    df = _make_uplift_df(n=800, base_tau=1.2, slope_tau=3.5, invert_score=True, score_noise=0.2, y_noise=1.0, seed=20)
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    codes = finding_codes(report)
    assert "UPLIFT_NO_SIGNAL" in codes
    assert "SLEEPING_DOGS_DETECTED" in codes


def test_tp_uplift_sleeping_dogs_cooccurs_with_non_monotonic() -> None:
    # 5 buckets: [3.5, 2.0, -4.0, 0.5, 10.0] -> overall +2.4 >= 0, AUTOC > 0, Spearman rho ~ 0.10 < 0.30, bucket 3 sleeping dog!
    rng = np.random.default_rng(21)
    rows = []
    for b, tau in enumerate((3.5, 2.0, -4.0, 0.5, 10.0)):
        for arm in ("control", "treatment"):
            s_vals = rng.uniform(b, b + 0.9, size=60)
            y_vals = 10.0 + (tau if arm == "treatment" else 0.0) + rng.normal(0.0, 0.8, size=60)
            for s, y in zip(s_vals, y_vals, strict=True):
                rows.append({"variant": arm, "outcome": float(y), "uplift_score": float(s)})
    report = check(pd.DataFrame(rows), group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    codes = finding_codes(report)
    assert "UPLIFT_NON_MONOTONIC" in codes
    assert "SLEEPING_DOGS_DETECTED" in codes


def test_tp_uplift_binary_metric_valid_summary() -> None:
    rng = np.random.default_rng(22)
    n = 800
    w = np.concatenate([np.zeros(400), np.ones(400)])
    x = rng.uniform(0.0, 1.0, size=n)
    p_c = 0.15
    p_t = np.clip(0.18 + 0.65 * x, 0.01, 0.99)
    y = rng.binomial(1, np.where(w == 1, p_t, p_c))
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "conv": y, "uplift_score": x})
    report = check(df, group="variant", metric="conv", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_tp_uplift_binary_metric_sleeping_dogs() -> None:
    rng = np.random.default_rng(23)
    rows = []
    for b, pc, pt in ((0, 0.45, 0.08), (1, 0.25, 0.28), (2, 0.20, 0.35), (3, 0.15, 0.55), (4, 0.10, 0.75)):
        for _ in range(80):
            rows.append({"variant": "control", "conv": int(rng.binomial(1, pc)), "uplift_score": float(rng.uniform(b, b + 0.9))})
            rows.append({"variant": "treatment", "conv": int(rng.binomial(1, pt)), "uplift_score": float(rng.uniform(b, b + 0.9))})
    report = check(pd.DataFrame(rows), group="variant", metric="conv", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "SLEEPING_DOGS_DETECTED" in finding_codes(report)


def test_tp_uplift_ratio_metric_valid_summary() -> None:
    rng = np.random.default_rng(24)
    n = 600
    w = np.concatenate([np.zeros(300), np.ones(300)])
    x = rng.uniform(0.0, 1.0, size=n)
    vis = rng.integers(10, 30, size=n)
    rate = np.where(w == 1, np.clip(0.20 + 0.55 * x, 0.01, 0.99), 0.18)
    ord_n = rng.binomial(vis, rate)
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "orders": ord_n, "visits": vis, "uplift_score": x})
    report = check(df, group="variant", num="orders", den="visits", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_tp_uplift_ratio_metric_noise_score_no_signal() -> None:
    rng = np.random.default_rng(25)
    n = 500
    vis = rng.integers(10, 30, size=n)
    ord_n = rng.binomial(vis, 0.25)
    df = pd.DataFrame({"variant": ["control"] * 250 + ["treatment"] * 250, "orders": ord_n, "visits": vis, "uplift_score": rng.normal(0.0, 1.0, size=n)})
    report = check(df, group="variant", num="orders", den="visits", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "UPLIFT_NO_SIGNAL" in finding_codes(report)


def test_tp_uplift_n_ge_800_uses_10_decile_buckets() -> None:
    df = _make_uplift_df(n=900, base_tau=4.0, slope_tau=1.5, seed=26)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    hits = run_uplift_score_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "uplift_score", spec, n_bootstrap=60)
    assert len(hits[0].details["buckets"]) == 10


def test_tp_uplift_n_lt_800_uses_5_quintile_buckets() -> None:
    df = _make_uplift_df(n=400, base_tau=4.0, slope_tau=1.5, seed=27)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    hits = run_uplift_score_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "uplift_score", spec, n_bootstrap=60)
    assert len(hits[0].details["buckets"]) == 5


def test_tp_combined_hte_and_uplift_sleeping_dogs_in_single_report() -> None:
    rng = np.random.default_rng(28)
    n = 800
    w = np.concatenate([np.zeros(400), np.ones(400)])
    seg = rng.choice(["high", "low"], size=n)
    x = np.where(seg == "high", rng.uniform(0.5, 1.5, size=n), rng.uniform(-1.5, -0.5, size=n))
    true_tau = 3.0 * x + 0.8
    y = 10.0 + true_tau * w + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "segment": seg, "outcome": y, "uplift_score": true_tau})
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    codes = finding_codes(report)
    assert "HTE_SIGNIFICANT_HETEROGENEITY" in codes
    assert "SLEEPING_DOGS_DETECTED" in codes


# =============================================================================
# 2. TRUE-NEGATIVE & BOUNDARY ANTI-FALSE-POSITIVE REGIMES (20 tests)
# =============================================================================


def test_tn_hte_homogeneous_positive_effect_no_heterogeneity() -> None:
    df = _make_hte_df({"s1": 3.0, "s2": 3.0, "s3": 3.0}, n_per_arm_stratum=100, noise_sd=2.0, seed=31)
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    assert "HTE_SIGNIFICANT_HETEROGENEITY" not in finding_codes(report)
    assert "hte" in report.passed_checks


def test_tn_hte_homogeneous_null_effect_no_heterogeneity() -> None:
    df = _make_hte_df({"s1": 0.0, "s2": 0.0, "s3": 0.0}, n_per_arm_stratum=100, noise_sd=2.0, seed=32)
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    assert "HTE_SIGNIFICANT_HETEROGENEITY" not in finding_codes(report)


def test_tn_hte_single_valid_stratum_k_lt_2_skipped() -> None:
    df = _make_hte_df({"only_one": 5.0}, n_per_arm_stratum=60, seed=33)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    assert run_hte_heterogeneity_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], ["segment"], spec) == []


def test_tn_hte_zero_overlap_strata_skipped() -> None:
    rng = np.random.default_rng(34)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 50 + ["treatment"] * 50,
            "segment": ["A"] * 50 + ["B"] * 50,
            "kpi": rng.normal(10.0, 2.0, size=100),
        }
    )
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    assert run_hte_heterogeneity_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], ["segment"], spec) == []


def test_tn_hte_min_stratum_n_enforced() -> None:
    # 8 rows per arm per stratum -> skipped when min_stratum_n=10, detected when min_stratum_n=5
    df = _make_hte_df({"pos": 8.0, "neg": -8.0}, n_per_arm_stratum=8, noise_sd=1.0, seed=35)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    assert run_hte_heterogeneity_check(dc, dt, ["segment"], spec, min_stratum_n=10) == []
    hits = run_hte_heterogeneity_check(dc, dt, ["segment"], spec, min_stratum_n=5)
    assert len(hits) == 1


def test_tn_hte_i2_below_50_percent_not_flagged() -> None:
    # 2 strata (df=1): choose Q ~ 1.6 -> I^2 = (1.6 - 1)/1.6 = 37.5% < 50% (and p ~ 0.20)
    rng = np.random.default_rng(36)
    n = 100
    noise = rng.normal(0.0, 1.0, size=n)
    noise = (noise - noise.mean()) / noise.std(ddof=1) * 5.0
    # SE = sqrt(25/100 + 25/100) = 0.7071; diffs 0.0 and 1.25 -> Q = 0.5*(1.25/0.7071)^2 = 1.56 -> I^2 = 36% < 50%
    rows = []
    for seg, eff in (("a", 0.0), ("b", 1.25)):
        for v in 10.0 + noise:
            rows.append({"variant": "control", "segment": seg, "kpi": float(v)})
        for v in 10.0 + eff + noise:
            rows.append({"variant": "treatment", "segment": seg, "kpi": float(v)})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    # Even at permissive alpha=0.50, I^2 < 50% blocks HTE_SIGNIFICANT_HETEROGENEITY!
    assert run_hte_heterogeneity_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], ["segment"], spec, alpha=0.50) == []


def test_tn_hte_bh_fdr_multiplicity_suppresses_borderline_dim_among_many_noise_dims() -> None:
    # 1 dim with raw p ~ 0.025 (Q ~ 5.0, df=1, I^2=80%) plus 19 pure-null dims -> BH q ~ 20*0.025 = 0.50 >= 0.05!
    rng = np.random.default_rng(37)
    n = 60
    noise = rng.normal(0.0, 1.0, size=n)
    noise = (noise - noise.mean()) / noise.std(ddof=1) * 4.0
    rows = []
    for seg, eff in (("a", 1.15), ("b", -1.15)):
        for v in 10.0 + noise:
            rows.append({"variant": "control", "borderline_dim": seg, "kpi": float(v)})
        for v in 10.0 + eff + noise:
            rows.append({"variant": "treatment", "borderline_dim": seg, "kpi": float(v)})
    df = pd.DataFrame(rows)
    # Add 19 balanced noise dimensions (identical mean across strata)
    for j in range(19):
        df[f"noise_{j}"] = np.tile(["x", "y"], len(df) // 2)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    # Alone it triggers:
    assert len(run_hte_heterogeneity_check(dc, dt, ["borderline_dim"], spec)) == 1
    # Alongside 19 null dimensions, BH-FDR suppresses it:
    all_dims = ["borderline_dim"] + [f"noise_{j}" for j in range(19)]
    assert run_hte_heterogeneity_check(dc, dt, all_dims, spec) == []


def test_tn_hte_zero_variance_strata_skipped_without_division_by_zero() -> None:
    df = pd.DataFrame(
        {
            "variant": ["control"] * 40 + ["treatment"] * 40,
            "segment": (["A"] * 20 + ["B"] * 20) * 2,
            "kpi": [5.0] * 40 + [5.0] * 20 + [10.0] * 20,  # zero within-stratum variance -> se == 0
        }
    )
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    assert run_hte_heterogeneity_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], ["segment"], spec) == []


def test_tn_hte_other_stratum_sentinel_excluded() -> None:
    df = _make_hte_df({OTHER_STRATUM: -10.0, "real_only": 5.0}, n_per_arm_stratum=40, seed=39)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    # Only 1 non-OTHER stratum remains -> k < 2 -> returns []
    assert run_hte_heterogeneity_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], ["segment"], spec) == []


def test_tn_hte_skips_leakage_columns_in_engine() -> None:
    rng = np.random.default_rng(40)
    n = 400
    w = np.concatenate([np.zeros(200), np.ones(200)])
    y = 10.0 + 2.0 * w + rng.normal(0.0, 2.0, size=n)
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "leak_col": y, "kpi": y})
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" in finding_codes(report)
    assert all(f.dimension != "leak_col" for f in findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY"))


def test_tn_uplift_negative_bucket_when_overall_ate_negative_not_sleeping_dogs() -> None:
    # Sleeping dogs specifically checks `overall_ate >= 0`! If overall treatment is harmful (overall_ate < 0), no SLEEPING_DOGS_DETECTED.
    df = _make_uplift_df(n=600, base_tau=-5.0, slope_tau=2.0, score_noise=0.2, y_noise=1.0, seed=41)
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert report.overall.abs_diff < 0
    assert "SLEEPING_DOGS_DETECTED" not in finding_codes(report)


def test_tn_uplift_mild_negative_bucket_failing_bh_fdr_not_sleeping_dogs() -> None:
    # Bottom bucket has tiny insignificant negative diff (-0.1 with noise_sd=3.0) -> q >= 0.05 -> NO SLEEPING_DOGS_DETECTED
    rng = np.random.default_rng(42)
    rows = []
    for b, tau in enumerate((-0.1, 1.0, 2.5, 4.5, 7.0)):
        for arm in ("control", "treatment"):
            s_vals = rng.uniform(b, b + 0.9, size=60)
            y_vals = 10.0 + (tau if arm == "treatment" else 0.0) + rng.normal(0.0, 2.5, size=60)
            for s, y in zip(s_vals, y_vals, strict=True):
                rows.append({"variant": arm, "outcome": float(y), "uplift_score": float(s)})
    report = check(pd.DataFrame(rows), group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "SLEEPING_DOGS_DETECTED" not in finding_codes(report)


def test_tn_uplift_clean_positive_monotonic_keeps_looks_sound() -> None:
    rng = np.random.default_rng(43)
    n = 500
    w = np.concatenate([np.zeros(250), np.ones(250)])
    x = rng.uniform(0.0, 1.0, size=n)
    y = 10.0 + (1.0 + 5.0 * x) * w + rng.normal(0.0, 0.8, size=n)
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "outcome": y, "uplift_score": x})
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert report.verdict == "LOOKS_SOUND"
    assert "uplift_score" in report.passed_checks


def test_tn_uplift_constant_outcome_y_returns_no_signal_without_warning() -> None:
    rng = np.random.default_rng(44)
    df = pd.DataFrame({"variant": ["control"] * 100 + ["treatment"] * 100, "outcome": np.full(200, 5.0), "uplift_score": rng.normal(0.0, 1.0, 200)})
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    hit = findings_by_code(report, "UPLIFT_NO_SIGNAL")[0]
    assert hit.details["autoc"] == 0.0


def test_tn_compute_qini_and_autoc_fewer_than_5_per_arm_returns_zeros() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    w = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    s = np.arange(8, dtype=float)
    assert _compute_qini_and_autoc(y, w, s) == (0.0, 0.0)


def test_tn_uplift_boundary_29_vs_30_rows_per_arm() -> None:
    df29 = _make_uplift_df(n=58, base_tau=2.0, slope_tau=4.0, seed=46)  # 29 per arm
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    h29 = run_uplift_score_check(df29[df29["variant"] == "control"], df29[df29["variant"] == "treatment"], "uplift_score", spec, n_bootstrap=40)
    assert h29[0].code == "UPLIFT_NO_SIGNAL"
    assert "n_control" in h29[0].details and "autoc" not in h29[0].details

    df30 = _make_uplift_df(n=60, base_tau=2.0, slope_tau=4.0, seed=46)  # 30 per arm -> runs full Qini/AUTOC
    h30 = run_uplift_score_check(df30[df30["variant"] == "control"], df30[df30["variant"] == "treatment"], "uplift_score", spec, n_bootstrap=40)
    assert "autoc" in h30[0].details


def test_tn_score_col_excluded_from_candidate_dims_and_hte() -> None:
    df = _make_uplift_df(n=400, base_tau=2.0, slope_tau=3.0, seed=47)
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert all(bd.dimension != "uplift_score" for bd in report.mix_shifts)
    assert all(f.dimension != "uplift_score" for f in findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY"))


def test_tn_uplift_strict_alpha_00001_rejects_weak_signal() -> None:
    df = _make_uplift_df(n=300, base_tau=1.0, slope_tau=0.6, y_noise=2.5, seed=48)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    hits = run_uplift_score_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], "uplift_score", spec, alpha=1e-5, n_bootstrap=80)
    assert hits[0].code == "UPLIFT_NO_SIGNAL"


def test_tn_hte_strict_alpha_0001_suppresses_moderate_heterogeneity() -> None:
    rng = np.random.default_rng(49)
    n = 60
    noise = rng.normal(0.0, 1.0, size=n)
    noise = (noise - noise.mean()) / noise.std(ddof=1) * 4.0
    rows = []
    for seg, eff in (("a", 1.15), ("b", -1.15)):  # p ~ 0.025
        for v in 10.0 + noise:
            rows.append({"variant": "control", "segment": seg, "kpi": float(v)})
        for v in 10.0 + eff + noise:
            rows.append({"variant": "treatment", "segment": seg, "kpi": float(v)})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    assert run_hte_heterogeneity_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], ["segment"], spec, alpha=0.001) == []


def test_tn_hte_no_dims_passed_returns_empty() -> None:
    df = _make_hte_df({"a": 5.0, "b": -5.0}, seed=50)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    assert run_hte_heterogeneity_check(df[df["variant"] == "control"], df[df["variant"] == "treatment"], [], spec) == []


# =============================================================================
# 3. MATHEMATICAL INVARIANTS & EXACT NUMERICAL CROSS-CHECKS (20 tests)
# =============================================================================


def test_math_hte_cochran_q_and_i2_exact_manual_cross_check() -> None:
    df = _make_hte_df({"s1": -3.0, "s2": 0.5, "s3": 4.0}, n_per_arm_stratum=80, noise_sd=2.0, seed=101)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hit = run_hte_heterogeneity_check(dc, dt, ["segment"], spec)[0]

    diffs, ws = [], []
    for seg in ("s1", "s2", "s3"):
        r = evaluate_metric(dc[dc["segment"] == seg], dt[dt["segment"] == seg], spec)
        diffs.append(r.abs_diff)
        ws.append(1.0 / (r.se**2))
    d_arr, w_arr = np.asarray(diffs), np.asarray(ws)
    pooled = float(np.sum(w_arr * d_arr) / np.sum(w_arr))
    q_exp = float(np.sum(w_arr * (d_arr - pooled) ** 2))
    p_exp = float(stats.chi2.sf(q_exp, 2))
    i2_exp = max(0.0, (q_exp - 2.0) / q_exp) * 100.0

    assert hit.details["cochran_q"] == pytest.approx(q_exp, rel=1e-12)
    assert hit.details["p_value"] == pytest.approx(p_exp, rel=1e-12)
    assert hit.details["q_value"] == pytest.approx(p_exp, rel=1e-12)
    assert hit.details["i2_pct"] == pytest.approx(i2_exp, rel=1e-12)


def test_math_hte_q_value_matches_bh_fdr_across_dimensions() -> None:
    rng = np.random.default_rng(102)
    n = 600
    w = np.concatenate([np.zeros(300), np.ones(300)])
    d1 = rng.choice(["a", "b"], size=n)
    d2 = rng.choice(["c", "d"], size=n)
    d3 = rng.choice(["e", "f"], size=n)
    y = 10.0 + (np.where(d1 == "a", 4.0, -4.0) + np.where(d2 == "c", 2.0, -2.0)) * w + rng.normal(0.0, 2.0, size=n)
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "d1": d1, "d2": d2, "d3": d3, "kpi": y})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    # Get individual raw p-values
    raw_ps = []
    for dim in ("d1", "d2", "d3"):
        h = run_hte_heterogeneity_check(dc, dt, [dim], spec, alpha=1.0)
        raw_ps.append(h[0].details["p_value"] if h else 1.0)
    # Run together
    hits = run_hte_heterogeneity_check(dc, dt, ["d1", "d2", "d3"], spec)
    hit_map = {h.dimension: h for h in hits}
    expected_qs = bh_fdr(raw_ps)
    assert hit_map["d1"].details["q_value"] == pytest.approx(expected_qs[0], rel=1e-12)
    assert hit_map["d2"].details["q_value"] == pytest.approx(expected_qs[1], rel=1e-12)


def test_math_hte_bounds_cochran_q_i2_and_p_le_q() -> None:
    df = _make_hte_df({"a": 5.0, "b": -2.0, "c": 1.0}, seed=103)
    hit = findings_by_code(check(df, group="variant", metric="kpi", mode="ab", n_permutations=0), "HTE_SIGNIFICANT_HETEROGENEITY")[0]
    d = hit.details
    assert d["cochran_q"] >= 0.0
    assert 0.0 <= d["i2_pct"] < 100.0
    assert 0.0 <= d["p_value"] <= d["q_value"] <= 1.0


def test_math_hte_outcome_shift_invariance() -> None:
    df = _make_hte_df({"a": 4.0, "b": -4.0}, seed=104)
    h1 = findings_by_code(check(df, group="variant", metric="kpi", mode="ab", n_permutations=0), "HTE_SIGNIFICANT_HETEROGENEITY")[0].details
    h2 = findings_by_code(check(df.assign(kpi=df["kpi"] + 999.0), group="variant", metric="kpi", mode="ab", n_permutations=0), "HTE_SIGNIFICANT_HETEROGENEITY")[0].details
    assert h1["cochran_q"] == pytest.approx(h2["cochran_q"], rel=1e-10)
    assert h1["i2_pct"] == pytest.approx(h2["i2_pct"], rel=1e-10)


def test_math_hte_outcome_scale_invariance() -> None:
    df = _make_hte_df({"a": 4.0, "b": -4.0}, seed=105)
    h1 = findings_by_code(check(df, group="variant", metric="kpi", mode="ab", n_permutations=0), "HTE_SIGNIFICANT_HETEROGENEITY")[0].details
    h2 = findings_by_code(check(df.assign(kpi=df["kpi"] * 25.0), group="variant", metric="kpi", mode="ab", n_permutations=0), "HTE_SIGNIFICANT_HETEROGENEITY")[0].details
    assert h1["cochran_q"] == pytest.approx(h2["cochran_q"], rel=1e-11)
    assert h1["p_value"] == pytest.approx(h2["p_value"], rel=1e-11)


def test_math_hte_arm_swap_symmetry() -> None:
    df = _make_hte_df({"a": 4.0, "b": -4.0}, seed=106)
    h1 = findings_by_code(check(df, group="variant", control="control", treatment="treatment", metric="kpi", mode="ab", n_permutations=0), "HTE_SIGNIFICANT_HETEROGENEITY")[0].details
    h2 = findings_by_code(check(df, group="variant", control="treatment", treatment="control", metric="kpi", mode="ab", n_permutations=0), "HTE_SIGNIFICANT_HETEROGENEITY")[0].details
    assert h1["cochran_q"] == pytest.approx(h2["cochran_q"], rel=1e-12)
    assert h1["opposite_sig_signs"] == h2["opposite_sig_signs"]
    for s1, s2 in zip(h1["strata"], h2["strata"], strict=True):
        assert s1["abs_diff"] == pytest.approx(-s2["abs_diff"], abs=1e-12)


def test_math_qini_and_autoc_exact_manual_reference() -> None:
    rng = np.random.default_rng(107)
    n = 120
    w = np.concatenate([np.zeros(60), np.ones(60)])
    score = rng.uniform(0.0, 10.0, size=n)
    y = 5.0 + score * w + rng.normal(0.0, 0.5, size=n)
    qini, autoc = _compute_qini_and_autoc(y, w, score)

    # Independent manual reference
    idx = np.argsort(-score, kind="mergesort")
    ys, ws = y[idx], w[idx]
    nt = np.cumsum(ws)
    nc = np.cumsum(1.0 - ws)
    yt = np.cumsum(ys * ws)
    yc = np.cumsum(ys * (1.0 - ws))
    g = np.where((nt >= 1) & (nc >= 1), yt - yc * (nt / np.maximum(nc, 1.0)), 0.0)
    g_rand = (np.arange(1, n + 1) / n) * g[-1]
    qini_exp = float(np.mean(g - g_rand) / nt[-1])
    ate_all = float(yt[-1] / nt[-1] - yc[-1] / nc[-1])
    tocs = []
    for q in np.linspace(0.05, 1.0, 20):
        k = max(1, min(n, int(round(q * n)))) - 1
        if nt[k] >= 5 and nc[k] >= 5:
            tocs.append(float(yt[k] / nt[k] - yc[k] / nc[k] - ate_all))
    autoc_exp = float(np.mean(tocs))
    assert qini == pytest.approx(qini_exp, rel=1e-12, abs=1e-12)
    assert autoc == pytest.approx(autoc_exp, rel=1e-12, abs=1e-12)


def test_math_qini_and_autoc_strict_monotone_score_transform_invariance() -> None:
    df = _make_uplift_df(n=400, seed=108)
    y = df["outcome"].to_numpy()
    w = (df["variant"] == "treatment").astype(float).to_numpy()
    s = df["uplift_score"].to_numpy()
    q1, a1 = _compute_qini_and_autoc(y, w, s)
    q2, a2 = _compute_qini_and_autoc(y, w, np.exp(s * 0.2) + 500.0)
    assert q1 == pytest.approx(q2, rel=1e-12, abs=1e-12)
    assert a1 == pytest.approx(a2, rel=1e-12, abs=1e-12)


def test_math_qini_and_autoc_score_negation_flips_sign() -> None:
    df = _make_uplift_df(n=600, base_tau=2.0, slope_tau=3.0, score_noise=0.1, y_noise=0.5, seed=109)
    y = df["outcome"].to_numpy()
    w = (df["variant"] == "treatment").astype(float).to_numpy()
    s = df["uplift_score"].to_numpy()
    q_pos, a_pos = _compute_qini_and_autoc(y, w, s)
    q_neg, a_neg = _compute_qini_and_autoc(y, w, -s)
    assert q_pos > 0 and q_neg < 0
    assert a_pos > 0 and a_neg < 0


def test_math_qini_and_autoc_outcome_shift_invariance() -> None:
    df = _make_uplift_df(n=400, seed=110)
    y = df["outcome"].to_numpy()
    w = (df["variant"] == "treatment").astype(float).to_numpy()
    s = df["uplift_score"].to_numpy()
    q1, a1 = _compute_qini_and_autoc(y, w, s)
    q2, a2 = _compute_qini_and_autoc(y + 1000.0, w, s)
    assert q1 == pytest.approx(q2, rel=1e-10, abs=1e-10)
    assert a1 == pytest.approx(a2, rel=1e-10, abs=1e-10)


def test_math_qini_and_autoc_outcome_positive_scale_equivariance() -> None:
    k = 13.0
    df = _make_uplift_df(n=400, seed=111)
    y = df["outcome"].to_numpy()
    w = (df["variant"] == "treatment").astype(float).to_numpy()
    s = df["uplift_score"].to_numpy()
    q1, a1 = _compute_qini_and_autoc(y, w, s)
    q2, a2 = _compute_qini_and_autoc(y * k, w, s)
    assert q2 == pytest.approx(k * q1, rel=1e-12)
    assert a2 == pytest.approx(k * a1, rel=1e-12)


def test_math_qini_and_autoc_zero_under_noiseless_constant_effect() -> None:
    rng = np.random.default_rng(112)
    n = 400
    w = np.tile([0.0, 1.0], n // 2)
    s = np.arange(n, dtype=float)
    y = 10.0 + 3.0 * w  # exact constant treatment effect +3.0 everywhere -> zero heterogeneity!
    _, autoc = _compute_qini_and_autoc(y, w, s)
    assert autoc == pytest.approx(0.0, abs=1e-12)
    # Also check small Qini under balanced alternating w
    qini, _ = _compute_qini_and_autoc(y, w, rng.permutation(s))
    assert abs(qini) < 0.2


def test_math_uplift_bootstrap_reproducible_for_fixed_seed() -> None:
    df = _make_uplift_df(n=400, base_tau=3.0, slope_tau=2.0, seed=113)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    h1 = run_uplift_score_check(dc, dt, "uplift_score", spec, seed=77, n_bootstrap=60)[0].details
    h2 = run_uplift_score_check(dc, dt, "uplift_score", spec, seed=77, n_bootstrap=60)[0].details
    assert h1["autoc_se"] == h2["autoc_se"]
    assert h1["autoc_p_value"] == h2["autoc_p_value"]


def test_math_uplift_bucket_counts_sum_to_arm_totals() -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=114)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    buckets = run_uplift_score_check(dc, dt, "uplift_score", spec, n_bootstrap=50)[0].details["buckets"]
    assert sum(b["n_control"] for b in buckets) == len(dc)
    assert sum(b["n_treatment"] for b in buckets) == len(dt)


def test_math_uplift_bucket_mean_scores_strictly_increasing() -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=115)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    buckets = run_uplift_score_check(dc, dt, "uplift_score", spec, n_bootstrap=50)[0].details["buckets"]
    means = [b["mean_score"] for b in buckets]
    assert all(means[i] < means[i + 1] for i in range(len(means) - 1))


def test_math_uplift_spearman_rho_exact_cross_check() -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=116)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    d = run_uplift_score_check(dc, dt, "uplift_score", spec, n_bootstrap=50)[0].details
    ates = [b["ate"] for b in d["buckets"]]
    expected_rho, _ = stats.spearmanr(np.arange(len(ates)), ates)
    assert d["spearman_rho"] == pytest.approx(float(expected_rho), rel=1e-12)
    assert -1.0 <= d["spearman_rho"] <= 1.0


def test_math_row_shuffle_invariance_hte_and_qini_unique_scores() -> None:
    df_hte = _make_hte_df({"a": 4.0, "b": -4.0}, seed=117)
    r1 = check(df_hte, group="variant", metric="kpi", mode="ab", n_permutations=0)
    r2 = check(df_hte.sample(frac=1.0, random_state=99).reset_index(drop=True), group="variant", metric="kpi", mode="ab", n_permutations=0)
    assert findings_by_code(r1, "HTE_SIGNIFICANT_HETEROGENEITY")[0].details["cochran_q"] == pytest.approx(
        findings_by_code(r2, "HTE_SIGNIFICANT_HETEROGENEITY")[0].details["cochran_q"], rel=1e-12
    )

    df_up = _make_uplift_df(n=400, seed=117)
    y = df_up["outcome"].to_numpy()
    w = (df_up["variant"] == "treatment").astype(float).to_numpy()
    s = df_up["uplift_score"].to_numpy()
    perm = np.random.default_rng(99).permutation(len(y))
    q1, a1 = _compute_qini_and_autoc(y, w, s)
    q2, a2 = _compute_qini_and_autoc(y[perm], w[perm], s[perm])
    assert q1 == pytest.approx(q2, rel=1e-12, abs=1e-12)
    assert a1 == pytest.approx(a2, rel=1e-12, abs=1e-12)


def test_math_determinism_repeated_full_check_runs() -> None:
    df = _make_uplift_df(n=500, base_tau=1.2, slope_tau=3.5, seed=118)
    j1 = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", seed=42, n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", seed=42, n_permutations=0).to_json()
    assert j1 == j2


def test_math_bucket_q_values_match_bh_fdr_exact() -> None:
    df = _make_uplift_df(n=500, base_tau=1.2, slope_tau=3.5, seed=119)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="outcome")
    dc, dt = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    buckets = run_uplift_score_check(dc, dt, "uplift_score", spec, n_bootstrap=50)[0].details["buckets"]
    expected_q = bh_fdr([b["p_value"] for b in buckets])
    for b, eq in zip(buckets, expected_q, strict=True):
        assert b["q_value"] == pytest.approx(eq, rel=1e-12)


def test_math_exact_details_schemas_hte_and_uplift() -> None:
    df_h = _make_hte_df({"a": 4.0, "b": -4.0}, seed=120)
    dh = findings_by_code(check(df_h, group="variant", metric="kpi", mode="ab", n_permutations=0), "HTE_SIGNIFICANT_HETEROGENEITY")[0].details
    assert set(dh.keys()) == {"dimension", "k_strata", "cochran_q", "p_value", "q_value", "i2_pct", "opposite_sig_signs", "strata"}

    df_u = _make_uplift_df(n=600, base_tau=1.2, slope_tau=3.5, seed=120)
    du = findings_by_code(check(df_u, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0), "SLEEPING_DOGS_DETECTED")[0].details
    assert set(du.keys()) == {
        "negative_buckets",
        "score_col",
        "qini_norm",
        "autoc",
        "autoc_se",
        "autoc_p_value",
        "spearman_rho",
        "buckets",
    }


# =============================================================================
# 4. DIRTY / HOSTILE DATA RESILIENCE (18 tests)
# =============================================================================


def test_dirty_partial_nan_in_score_col_handled() -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=301)
    df.loc[df.index[::5], "uplift_score"] = np.nan
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_dirty_all_nan_score_col_emits_no_signal_without_warning() -> None:
    df = _make_uplift_df(n=200, seed=302)
    df["uplift_score"] = np.nan
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    hit = findings_by_code(report, "UPLIFT_NO_SIGNAL")[0]
    assert hit.details["n_control"] == 0 and hit.details["n_treatment"] == 0


def test_dirty_inf_in_score_col_cleaned_without_warning() -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=303)
    df.loc[0, "uplift_score"] = float("inf")
    df.loc[1, "uplift_score"] = float("-inf")
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert any("infinite" in w.lower() for w in report.warnings_meta)


def test_dirty_inf_in_hte_continuous_dimension_handled() -> None:
    rng = np.random.default_rng(304)
    n = 600
    w = np.concatenate([np.zeros(300), np.ones(300)])
    x = rng.uniform(0.0, 100.0, size=n)
    y = 10.0 + 0.1 * (x - 50.0) * w + rng.normal(0.0, 1.5, size=n)
    x[0] = float("inf")
    x[300] = float("-inf")
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "score_x": x, "kpi": y})
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "HTE_SIGNIFICANT_HETEROGENEITY" in finding_codes(report)


def test_dirty_percentage_formatted_score_col() -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=305)
    df["uplift_score"] = df["uplift_score"].map(lambda v: f"{v:.2f}%")
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_dirty_currency_formatted_score_col() -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=306)
    df["uplift_score"] = df["uplift_score"].map(lambda v: f"${v:.2f}" if v >= 0 else f"-${abs(v):.2f}")
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_dirty_commas_and_garbage_tokens_in_score_col() -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=307)
    s = (df["uplift_score"] * 1000.0).map(lambda v: f"{v:,.2f}").astype(object)
    s.iloc[0], s.iloc[1], s.iloc[2] = "N/A", "bad_score", "-"
    df["uplift_score"] = s
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_dirty_ratio_metric_zero_and_negative_denominators_with_score_col() -> None:
    rng = np.random.default_rng(308)
    n = 500
    w = np.concatenate([np.zeros(250), np.ones(250)])
    x = rng.uniform(0.0, 1.0, size=n)
    vis = rng.integers(10, 30, size=n).astype(float)
    rate = np.where(w == 1, np.clip(0.20 + 0.55 * x, 0.01, 0.99), 0.18)
    ord_n = rng.binomial(vis.astype(int), rate).astype(float)
    vis[0], vis[1], vis[250] = 0.0, -5.0, 0.0
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "orders": ord_n, "visits": vis, "uplift_score": x})
    report = check(df, group="variant", num="orders", den="visits", score_col="uplift_score", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_dirty_heavily_tied_discrete_two_level_score() -> None:
    rng = np.random.default_rng(309)
    n = 400
    w = np.concatenate([np.zeros(200), np.ones(200)])
    s = rng.choice([0.0, 1.0], size=n)
    y = 10.0 + (1.0 + 4.0 * s) * w + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame({"variant": np.where(w == 1, "treatment", "control"), "outcome": y, "uplift_score": s})
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_dirty_utf8_bom_csv_with_hte_and_score(tmp_path: Path) -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=310)
    p = write_csv_tmp(df, tmp_path, name="bom_uplift.csv", bom=True)
    report = check(p, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_dirty_gbk_csv_chinese_segments_for_hte(tmp_path: Path) -> None:
    df = _make_hte_df({"华东": 4.5, "华北": -4.5}, n_per_arm_stratum=100, seed=311)
    df = df.rename(columns={"variant": "分组", "segment": "区域", "kpi": "收益"})
    p = write_csv_tmp(df, tmp_path, name="gbk_hte.csv", encoding="gbk")
    report = check(p, group="分组", metric="收益", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY")[0]
    assert hit.dimension == "区域"
    assert hit.severity is Severity.WARNING


def test_dirty_semicolon_csv_with_score(tmp_path: Path) -> None:
    df = _make_uplift_df(n=400, pure_noise_score=True, seed=312)
    p = write_csv_tmp(df, tmp_path, name="semi_up.csv", sep=";")
    report = check(p, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "UPLIFT_NO_SIGNAL" in finding_codes(report)


def test_dirty_tab_tsv_with_score(tmp_path: Path) -> None:
    df = _make_uplift_df(n=400, base_tau=4.0, slope_tau=2.0, seed=313)
    p = write_csv_tmp(df, tmp_path, name="tab_up.tsv", sep="\t")
    report = check(p, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_dirty_pipe_csv_with_hte(tmp_path: Path) -> None:
    df = _make_hte_df({"a": 4.0, "b": -4.0}, seed=314)
    p = write_csv_tmp(df, tmp_path, name="pipe_hte.csv", sep="|")
    report = check(p, group="variant", metric="kpi", mode="ab", n_permutations=0)
    assert "HTE_SIGNIFICANT_HETEROGENEITY" in finding_codes(report)


def test_dirty_at_csv_with_score(tmp_path: Path) -> None:
    df = _make_uplift_df(n=400, base_tau=4.0, slope_tau=2.0, seed=315)
    p = write_csv_tmp(df, tmp_path, name="at_up.csv", sep="@")
    report = check(p, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_dirty_multi_arm_with_control_treatment_and_score() -> None:
    df_ab = _make_uplift_df(n=400, base_tau=4.0, slope_tau=2.0, seed=316)
    df_ab["arm"] = np.where(df_ab["variant"] == "control", "A", "B")
    df_c = pd.DataFrame({"arm": ["C"] * 100, "outcome": np.full(100, -999.0), "uplift_score": np.full(100, 999.0)})
    df_all = pd.concat([df_ab.drop(columns=["variant"]), df_c], ignore_index=True)
    report = check(df_all, group="arm", control="A", treatment="B", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


def test_dirty_boolean_group_labels_with_score_and_hte() -> None:
    df = _make_hte_df({"a": 4.5, "b": -4.5}, seed=317)
    df["is_t"] = df["variant"] == "treatment"
    report = check(df.drop(columns=["variant"]), group="is_t", metric="kpi", mode="ab", n_permutations=0)
    assert "HTE_SIGNIFICANT_HETEROGENEITY" in finding_codes(report)


def test_dirty_float_group_labels_with_score() -> None:
    df = _make_uplift_df(n=400, base_tau=4.0, slope_tau=2.0, seed=318)
    df["arm_f"] = np.where(df["variant"] == "treatment", 1.0, 0.0)
    report = check(df.drop(columns=["variant"]), group="arm_f", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "UPLIFT_SCORE_SUMMARY" in finding_codes(report)


# =============================================================================
# 5. API / CLI / FORMATTER / CATALOG / CONFIG CONTRACTS (18 tests)
# =============================================================================


def test_contract_omitting_score_col_adds_skipped_check_with_unlock_hint() -> None:
    df = _make_hte_df({"a": 2.0, "b": 2.0}, seed=401)
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    sk = [s for s in report.skipped_checks if s.check == "uplift_score"]
    assert len(sk) == 1
    assert sk[0].unlock_hint is not None and "--score" in sk[0].unlock_hint


def test_contract_valid_uplift_score_removes_skipped_and_passes_check() -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=402)
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert all(s.check != "uplift_score" for s in report.skipped_checks)
    assert "uplift_score" in report.passed_checks
    assert report.verdict == "LOOKS_SOUND"


def test_contract_warning_uplift_findings_set_proceed_with_caution() -> None:
    df = _make_uplift_df(n=500, pure_noise_score=True, seed=403)
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert not report.has_critical
    assert report.verdict == "PROCEED_WITH_CAUTION"
    assert "uplift_score" not in report.passed_checks


def test_contract_warning_hte_sets_proceed_with_caution() -> None:
    df = _make_hte_df({"a": 4.5, "b": -4.5}, seed=404)
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    assert not report.has_critical
    assert report.verdict == "PROCEED_WITH_CAUTION"
    assert "hte" not in report.passed_checks


def test_contract_info_hte_keeps_looks_sound_and_hte_in_passed_checks() -> None:
    df = _make_hte_df({"low": 1.0, "high": 6.0}, n_per_arm_stratum=120, noise_sd=2.0, seed=405)
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    assert findings_by_code(report, "HTE_SIGNIFICANT_HETEROGENEITY")[0].severity is Severity.INFO
    assert "hte" in report.passed_checks
    assert report.verdict == "LOOKS_SOUND"


def test_contract_next_question_populated_on_all_five_p14_codes() -> None:
    df_h = _make_hte_df({"a": 4.0, "b": -4.0}, seed=406)
    assert findings_by_code(check(df_h, group="variant", metric="kpi", mode="ab", n_permutations=0), "HTE_SIGNIFICANT_HETEROGENEITY")[0].next_question

    df_sum = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=406)
    assert findings_by_code(check(df_sum, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0), "UPLIFT_SCORE_SUMMARY")[0].next_question

    df_ns = _make_uplift_df(n=400, pure_noise_score=True, seed=406)
    assert findings_by_code(check(df_ns, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0), "UPLIFT_NO_SIGNAL")[0].next_question

    df_sd = _make_uplift_df(n=800, base_tau=1.2, slope_tau=3.5, seed=406)
    assert findings_by_code(check(df_sd, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0), "SLEEPING_DOGS_DETECTED")[0].next_question


def test_contract_strict_report_invariants_across_hte_and_uplift() -> None:
    df = _make_uplift_df(n=600, base_tau=1.2, slope_tau=3.5, seed=407)
    df["segment"] = np.where(df["uplift_score"] > 0, "hi", "lo")
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(report)
    assert any(f["code"] == "SLEEPING_DOGS_DETECTED" for f in parsed["findings"])


def test_contract_text_formatter_shows_info_uplift_summary_in_compact_mode() -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=408)
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    assert "UPLIFT_SCORE_SUMMARY" in report.to_text(verbose=False)
    assert "UPLIFT_SCORE_SUMMARY" in report.to_text(verbose=True)


def test_contract_markdown_formatter_renders_hte_and_sleeping_dogs() -> None:
    df = _make_uplift_df(n=700, base_tau=1.2, slope_tau=3.5, seed=409)
    df["segment"] = np.where(df["uplift_score"] > 0, "hi", "lo")
    report = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", n_permutations=0)
    md = report.to_markdown()
    assert "SLEEPING_DOGS_DETECTED" in md
    assert "HTE_SIGNIFICANT_HETEROGENEITY" in md


def test_contract_cli_check_score_text_json_md_formats(tmp_path: Path, capsys) -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=410)
    p = write_csv_tmp(df, tmp_path, name="cli_score.csv")
    base = ["check", str(p), "--group", "variant", "--metric", "outcome", "--score", "uplift_score", "--permutations", "0"]

    assert main(base) == 0
    assert "UPLIFT_SCORE_SUMMARY" in capsys.readouterr().out

    assert main([*base, "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "UPLIFT_SCORE_SUMMARY" for f in payload["findings"])

    assert main([*base, "--format", "md"]) == 0
    assert "UPLIFT_SCORE_SUMMARY" in capsys.readouterr().out


def test_contract_cli_strict_exits_0_on_warning_only_sleeping_dogs(tmp_path: Path, capsys) -> None:
    df = _make_uplift_df(n=700, base_tau=1.2, slope_tau=3.5, seed=411)
    p = write_csv_tmp(df, tmp_path, name="strict_sd.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "outcome", "--score", "uplift_score", "--permutations", "0", "--strict"])
    capsys.readouterr()
    assert rc == 0


def test_contract_cli_explain_all_five_p14_codes(capsys) -> None:
    expected_probes = {
        "HTE_SIGNIFICANT_HETEROGENEITY": "hte",
        "UPLIFT_NO_SIGNAL": "uplift",
        "UPLIFT_NON_MONOTONIC": "uplift",
        "SLEEPING_DOGS_DETECTED": "uplift",
        "UPLIFT_SCORE_SUMMARY": "uplift",
    }
    for code, probe in expected_probes.items():
        assert main(["explain", code]) == 0
        assert f"Code: {code}" in capsys.readouterr().out
        assert main(["explain", code, "--format", "json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["code"] == code and payload["probe"] == probe


def test_contract_cli_list_checks_includes_all_five_p14_codes(capsys) -> None:
    assert main(["list-checks", "--format", "json"]) == 0
    items = {d["code"]: d for d in json.loads(capsys.readouterr().out)}
    assert items["HTE_SIGNIFICANT_HETEROGENEITY"]["probe"] == "hte"
    for code in ("UPLIFT_NO_SIGNAL", "UPLIFT_NON_MONOTONIC", "SLEEPING_DOGS_DETECTED", "UPLIFT_SCORE_SUMMARY"):
        assert items[code]["probe"] == "uplift"


def test_contract_missing_score_col_raises_validation_error_with_typo_hint() -> None:
    df = _make_uplift_df(n=100, seed=414)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="variant", metric="outcome", score_col="uplift_scor", n_permutations=0)
    assert exc_info.value.hint is not None and "uplift_score" in exc_info.value.hint


def test_contract_check_path_vs_dataframe_parity_hte_and_uplift(tmp_path: Path) -> None:
    df = _make_uplift_df(n=500, base_tau=4.0, slope_tau=2.0, seed=415)
    p = write_csv_tmp(df, tmp_path, name="parity_up.csv")
    r_df = check(df, group="variant", metric="outcome", score_col="uplift_score", mode="ab", seed=42, n_permutations=0)
    r_path = check(p, group="variant", metric="outcome", score_col="uplift_score", mode="ab", seed=42, n_permutations=0)
    assert r_df.verdict == r_path.verdict
    assert finding_codes(r_df) == finding_codes(r_path)
    d1 = findings_by_code(r_df, "UPLIFT_SCORE_SUMMARY")[0].details
    d2 = findings_by_code(r_path, "UPLIFT_SCORE_SUMMARY")[0].details
    assert d1["autoc"] == pytest.approx(d2["autoc"], rel=1e-10)
    assert d1["qini_norm"] == pytest.approx(d2["qini_norm"], rel=1e-10)


def test_contract_zero_arg_guide_autodetects_score_column(tmp_path: Path, capsys) -> None:
    df = _make_uplift_df(n=100, seed=416)
    p = write_csv_tmp(df, tmp_path, name="guide_score.csv")
    assert main([str(p), "--format", "json"]) == 0
    guide = json.loads(capsys.readouterr().out)
    assert guide["score_col"] == "uplift_score"
    assert any("--score uplift_score" in cmd for cmd in guide["commands"])


def test_contract_explicit_dims_restricts_hte_scan() -> None:
    df = _make_hte_df({"a": 5.0, "b": -5.0}, seed=417)
    df["flat_dim"] = np.tile(["x", "y"], len(df) // 2)
    r_only_flat = check(df, group="variant", metric="kpi", dims=["flat_dim"], mode="ab", n_permutations=0)
    assert "HTE_SIGNIFICANT_HETEROGENEITY" not in finding_codes(r_only_flat)
    r_seg = check(df, group="variant", metric="kpi", dims=["segment"], mode="ab", n_permutations=0)
    assert "HTE_SIGNIFICANT_HETEROGENEITY" in finding_codes(r_seg)


def test_contract_catalog_entries_complete_for_all_five_p14_codes() -> None:
    for code in (
        "HTE_SIGNIFICANT_HETEROGENEITY",
        "UPLIFT_NO_SIGNAL",
        "UPLIFT_NON_MONOTONIC",
        "SLEEPING_DOGS_DETECTED",
        "UPLIFT_SCORE_SUMMARY",
    ):
        doc = CHECK_CATALOG[code]
        assert len(doc.what_it_checks) > 20
        assert len(doc.false_positive_boundary) > 10
        assert len(doc.agent_guidance) > 20
