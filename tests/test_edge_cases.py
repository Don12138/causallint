"""Comprehensive adversarial edge-case and Monte Carlo FPR regression tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causallint import CausalLintError, check


def _reject_json_constant(token: str) -> None:
    raise AssertionError(f"Non-standard JSON constant token emitted: {token}")


def _assert_valid_report(report) -> dict:
    raw = report.to_json()
    parsed = json.loads(raw, parse_constant=_reject_json_constant)
    _ = report.to_text(verbose=True)
    _ = report.to_markdown()
    for bd in report.mix_shifts:
        err = abs((bd.rate_effect + bd.mix_effect + bd.support_gap_effect) - bd.total_delta)
        assert err < 1e-8
    return parsed


def test_tiny_samples_and_zero_variance_edge_cases() -> None:
    # 2 vs 2 minimal valid table
    r2 = check(pd.DataFrame({"g": ["c", "c", "t", "t"], "y": [1.0, 2.0, 3.0, 4.0]}), group="g", metric="y")
    _assert_valid_report(r2)

    # 1 vs 50 must raise controlled InputValidationError
    with pytest.raises(CausalLintError):
        check(pd.DataFrame({"g": ["c"] + ["t"] * 50, "y": np.arange(51, dtype=float)}), group="g", metric="y")

    # Constant continuous and constant binary metrics
    r_const = check(pd.DataFrame({"g": ["c"] * 50 + ["t"] * 50, "y": [5.0] * 100, "d": ["a", "b"] * 50}), group="g", metric="y", mode="ab")
    assert r_const.verdict == "LOOKS_SOUND"
    _assert_valid_report(r_const)

    r_bin0 = check(pd.DataFrame({"g": ["c"] * 100 + ["t"] * 100, "y": [0] * 200}), group="g", metric="y", mode="ab")
    assert r_bin0.verdict == "LOOKS_SOUND"
    _assert_valid_report(r_bin0)

    # Rare 0 vs 1 binary event
    r_rare = check(pd.DataFrame({"g": ["c"] * 500 + ["t"] * 500, "y": [0] * 999 + [1]}), group="g", metric="y", mode="ab")
    _assert_valid_report(r_rare)


def test_extreme_scales_negative_and_inf_values() -> None:
    rng = np.random.default_rng(77)

    # All-negative values
    r_neg = check(
        pd.DataFrame({"g": ["c"] * 100 + ["t"] * 100, "y": np.concatenate([rng.normal(-50, 5, 100), rng.normal(-40, 5, 100)])}),
        group="g",
        metric="y",
        mode="observational",
    )
    _assert_valid_report(r_neg)

    # Exact zero control mean (rel_diff must serialize as null, not Infinity)
    r_zero = check(pd.DataFrame({"g": ["c"] * 100 + ["t"] * 100, "y": [-1.0, 1.0] * 50 + [0.5] * 100}), group="g", metric="y")
    parsed = _assert_valid_report(r_zero)
    assert parsed["overall"]["rel_diff"] is None

    # Huge (1e12) and tiny (1e-9) magnitudes
    for scale in (1e12, 1e-9):
        df = pd.DataFrame({
            "g": ["c"] * 100 + ["t"] * 100,
            "y": np.concatenate([rng.normal(scale, 0.1 * scale, 100), rng.normal(1.05 * scale, 0.1 * scale, 100)]),
        })
        _assert_valid_report(check(df, group="g", metric="y"))

    # ±inf in metric AND continuous covariate must not trigger RuntimeWarning
    df_inf = pd.DataFrame({
        "g": ["c"] * 60 + ["t"] * 60,
        "y": [np.inf, -np.inf] + list(rng.normal(10, 2, 118)),
        "x": [np.inf, -np.inf] + list(rng.normal(0, 1, 118)),
    })
    r_inf = check(df_inf, group="g", metric="y")
    _assert_valid_report(r_inf)
    assert any("infinite" in w.lower() for w in r_inf.warnings_meta)


def test_utf8_bom_currency_and_quoted_commas(tmp_path: Path) -> None:
    p = tmp_path / "bom_currency.csv"
    rows = [" variant , Gross Revenue ($) , region "]
    for i in range(60):
        arm = " control " if i % 2 == 0 else "treatment"
        val = '"$1,234.50"' if i % 2 == 0 else '"$1,450.75"'
        rows.append(f'{arm},{val},"North, US"')
    p.write_bytes(("\ufeff" + "\n".join(rows) + "\n").encode("utf-8"))

    rep = check(p, group="variant", metric="Gross Revenue ($)", mode="ab")
    _assert_valid_report(rep)
    assert pytest.approx(rep.overall.control_value, abs=1e-6) == 1234.50
    assert pytest.approx(rep.overall.treatment_value, abs=1e-6) == 1450.75
    assert any("currency" in w.lower() for w in rep.warnings_meta)


def test_sorted_row_index_skipped_and_leakage_excluded_from_overlap() -> None:
    rng = np.random.default_rng(11)
    # R/pandas exported sequential row indices sorted by group must NOT trigger fake overlap/imbalance
    df_idx = pd.DataFrame({
        "rownames": np.arange(1, 401),
        "Unnamed: 0": np.arange(400),
        "variant": ["control"] * 200 + ["treatment"] * 200,
        "y": np.concatenate([rng.normal(10, 2, 200), rng.normal(11, 2, 200)]),
    })
    r_idx = check(df_idx, group="variant", metric="y", mode="ab")
    assert r_idx.verdict == "LOOKS_SOUND"
    assert not r_idx.mix_shifts

    # Redundant group alias triggers POTENTIAL_LEAKAGE but must NOT trigger fake OVERLAP_VIOLATION
    df_alias = pd.DataFrame({
        "variant": ["control"] * 300 + ["treatment"] * 300,
        "variant_copy": [0] * 300 + [1] * 300,
        "region": rng.choice(["N", "S", "E"], 600),
        "y": np.concatenate([rng.normal(10, 2, 300), rng.normal(11, 2, 300)]),
    })
    r_alias = check(df_alias, group="variant", metric="y", mode="ab")
    codes = {f.code for f in r_alias.findings}
    assert "POTENTIAL_LEAKAGE" in codes
    assert "OVERLAP_VIOLATION" not in codes


def test_ratio_and_stratification_hostile_edge_cases() -> None:
    rng = np.random.default_rng(33)

    # Zero denominators + negative numerators + negative denominators
    df_neg = pd.DataFrame({
        "g": ["c"] * 100 + ["t"] * 100,
        "num": np.concatenate([rng.normal(-5, 2, 100), rng.normal(-2, 2, 100)]),
        "den": [-2.0] * 4 + [0.0] * 6 + list(rng.integers(1, 10, 190).astype(float)),
        "seg": ["A", "B"] * 100,
    })
    r_neg = check(df_neg, group="g", num="num", den="den", mode="observational")
    _assert_valid_report(r_neg)
    assert "NEGATIVE_DENOMINATOR" in {f.code for f in r_neg.findings}

    # All-zero denominator must raise controlled error
    with pytest.raises(CausalLintError):
        check(pd.DataFrame({"g": ["c"] * 30 + ["t"] * 30, "num": np.ones(60), "den": np.zeros(60)}), group="g", num="num", den="den")

    # 100% crossover unit flickering
    df_cross = pd.DataFrame({
        "uid": [f"u{i}" for i in range(50)] * 2,
        "g": ["c"] * 50 + ["t"] * 50,
        "num": rng.integers(0, 5, 100).astype(float),
        "den": rng.integers(1, 10, 100).astype(float),
    })
    r_cross = check(df_cross, group="g", num="num", den="den", unit="uid", mode="ab")
    assert "UNIT_FLICKERING" in {f.code for f in r_cross.findings}

    # Two-sided zero-support + 15 tiny strata merged into __OTHER__ + 90% tied continuous dim
    c_cats = ["bigA"] * 60 + ["bigB"] * 60 + ["onlyC"] * 20 + [f"tiny_{i}" for i in range(15) for _ in range(3)]
    t_cats = ["bigA"] * 60 + ["bigB"] * 60 + ["onlyT"] * 20 + [f"tiny_{i}" for i in range(15) for _ in range(3)]
    n_tot = len(c_cats) + len(t_cats)
    df_mix = pd.DataFrame({
        "g": ["c"] * len(c_cats) + ["t"] * len(t_cats),
        "cat": c_cats + t_cats,
        "tied_x": [0.0] * int(0.9 * n_tot) + list(rng.uniform(1, 10, n_tot - int(0.9 * n_tot))),
        "y": rng.normal(10, 2, n_tot),
    })
    r_mix = check(df_mix, group="g", metric="y", mode="observational")
    _assert_valid_report(r_mix)
    assert "SUPPORT_GAP" in {f.code for f in r_mix.findings}


def test_temporal_pre_metric_and_uplift_hostile_inputs() -> None:
    rng = np.random.default_rng(55)

    # ISO dates, garbage time strings, out-of-range event-time
    df_iso = pd.DataFrame({
        "dt": [f"2026-01-{d:02d}" for d in range(1, 21) for _ in range(10)],
        "g": ["c", "t"] * 100,
        "y": rng.normal(10, 2, 200),
    })
    _assert_valid_report(check(df_iso, group="g", metric="y", time_col="dt", event_time="2026-01-11"))

    df_bad_t = pd.DataFrame({"dt": ["invalid"] * 100, "g": ["c"] * 50 + ["t"] * 50, "y": rng.normal(10, 2, 100)})
    _assert_valid_report(check(df_bad_t, group="g", metric="y", time_col="dt", event_time="bad"))

    # Constant & mostly-missing pre-metric
    df_pre = pd.DataFrame({
        "g": ["c"] * 100 + ["t"] * 100,
        "y": rng.normal(10, 2, 200),
        "pre": [5.0] * 100 + [np.nan] * 90 + [5.0] * 10,
    })
    _assert_valid_report(check(df_pre, group="g", metric="y", pre_metric="pre"))

    # Constant and all-NaN uplift score must explicitly warn UPLIFT_NO_SIGNAL
    for sc_vals in ([0.5] * 200, [np.nan] * 200):
        df_sc = pd.DataFrame({"g": ["c"] * 100 + ["t"] * 100, "y": rng.normal(0, 1, 200), "sc": sc_vals})
        r_sc = check(df_sc, group="g", metric="y", score_col="sc")
        _assert_valid_report(r_sc)
        assert "UPLIFT_NO_SIGNAL" in {f.code for f in r_sc.findings}


def test_monte_carlo_clean_ab_false_positive_rate_is_controlled() -> None:
    """Across 20 clean randomized A/B experiments, false CRITICAL rate must stay <= 5% and WARNING <= 20%."""
    crit_count = 0
    warn_count = 0
    for trial in range(20):
        rng = np.random.default_rng(5000 + trial)
        n_arm = 400
        n = 2 * n_arm
        df = pd.DataFrame({
            "variant": ["control"] * n_arm + ["treatment"] * n_arm,
            "c1": rng.choice(["A", "B", "C"], n),
            "c2": rng.choice(["X", "Y"], n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(5, 2, n),
            "y": np.concatenate([rng.normal(10, 2, n_arm), rng.normal(10.4, 2, n_arm)]),
        })
        rep = check(df, group="variant", metric="y", mode="ab", n_permutations=0)
        if rep.has_critical:
            crit_count += 1
        if any(f.severity.value == "WARNING" for f in rep.findings):
            warn_count += 1
    assert crit_count <= 1
    assert warn_count <= 4


def test_regression_perfect_compliance_inf_cohort_near_zero_outlier_and_sparse_indicator() -> None:
    rng = np.random.default_rng(91)

    # 1. 100% perfect RCT compliance must emit IV_ESTIMATE_SUMMARY, not WEAK_INSTRUMENT
    z = np.array([0] * 60 + [1] * 60)
    df_perf = pd.DataFrame({
        "variant": np.where(z == 1, "treatment", "control"),
        "received": z,
        "outcome": 10.0 + 3.0 * z + rng.normal(0.0, 1.0, size=120),
    })
    r_perf = check(df_perf, group="variant", metric="outcome", received_col="received", mode="ab", n_permutations=0)
    codes_perf = {f.code for f in r_perf.findings}
    assert "WEAK_INSTRUMENT" not in codes_perf
    assert "IV_ESTIMATE_SUMMARY" in codes_perf

    # 2. np.inf never-treated sentinel in a single-cohort 2x2 DiD must NOT trigger STAGGERED_ADOPTION_TWFE_RISK
    df_stag = pd.DataFrame({
        "treated": [0] * 40 + [1] * 40,
        "cohort_year": [np.inf] * 40 + [2020.0] * 40,
        "outcome": rng.normal(10.0, 1.0, size=80),
    })
    r_stag = check(df_stag, group="treated", metric="outcome", cohort_time_col="cohort_year", mode="observational", n_permutations=0)
    assert "STAGGERED_ADOPTION_TWFE_RISK" not in {f.code for f in r_stag.findings}

    # 3. Exact equal arm means with IEEE-754 ~1e-17 rounding must NOT trigger spurious OUTLIER_FLIP
    yc = rng.normal(0.0, 1.0, size=300)
    yt = rng.normal(0.0, 1.0, size=300)
    yc -= yc.mean()
    yt -= yt.mean()
    df_eq = pd.DataFrame({"variant": ["control"] * 300 + ["treatment"] * 300, "y": np.concatenate([yc, yt])})
    r_eq = check(df_eq, group="variant", metric="y", mode="ab", n_permutations=0)
    assert "OUTLIER_FLIP" not in {f.code for f in r_eq.findings}

    # 4. Sparse 1-non-null + NaN indicator column is auto-detected as a 2-stratum dimension
    df_sparse = pd.DataFrame({
        "period": ["before"] * 100 + ["after"] * 100,
        "flag_sparse": ["flagged"] * 80 + [np.nan] * 20 + ["flagged"] * 20 + [np.nan] * 80,
        "y": rng.normal(10.0, 1.0, size=200),
    })
    r_sparse = check(df_sparse, group="period", metric="y", mode="observational", n_permutations=0)
    assert any(bd.dimension == "flag_sparse" for bd in r_sparse.mix_shifts)
