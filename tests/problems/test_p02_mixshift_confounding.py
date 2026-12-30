"""Dedicated unit test suite for P02: Kitagawa Mix-Shift, Confounding Attenuation & Support Gap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causallint import Severity, check
from causallint.checks.mixshift import compute_mixshift_for_dim, run_mixshift_checks
from causallint.cli import main as cli_main
from causallint.types import MetricKind, MetricSpec, OverallEffect
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)

# ---------------------------------------------------------------------------
# Deterministic synthetic builders for Kitagawa mix-shift, attenuation, support
# ---------------------------------------------------------------------------


def _make_mixshift_continuous(
    rate_eff: float = 2.0,
    w_c_high: float = 0.25,
    w_t_high: float = 0.55,
    base_low: float = 10.0,
    base_high: float = 50.0,
    n_per_arm: int = 200,
    noise_sd: float = 2.0,
    seed: int = 19,
) -> pd.DataFrame:
    """Exact 2-stratum continuous generator with controllable rate vs mix share."""
    rng = np.random.default_rng(seed)
    nc_hi = int(round(n_per_arm * w_c_high))
    nc_lo = n_per_arm - nc_hi
    nt_hi = int(round(n_per_arm * w_t_high))
    nt_lo = n_per_arm - nt_hi

    def _blk(arm: str, tier: str, n: int, mean: float) -> pd.DataFrame:
        if noise_sd > 0 and n >= 2:
            y = rng.normal(mean, noise_sd, size=n)
            y = y - np.mean(y) + mean
        else:
            y = np.full(n, mean, dtype=float)
        return pd.DataFrame({"period": arm, "tier": tier, "revenue": y})

    return pd.concat(
        [
            _blk("before", "low", nc_lo, base_low),
            _blk("before", "high", nc_hi, base_high),
            _blk("after", "low", nt_lo, base_low + rate_eff),
            _blk("after", "high", nt_hi, base_high + rate_eff),
        ],
        ignore_index=True,
    )


def _make_attenuation_45pct(positive: bool = True, n_per_arm: int = 200) -> pd.DataFrame:
    """Construct exact 45% confounding attenuation (40% <= attenuation < 50%, so CONFOUNDING_ATTENUATION fires, not MIX_SHIFT_DOMINANT).

    With w_c_high=0.40, w_t_high=0.55 (Δw=0.15, modest covariate skew so AUC < 0.72):
      mix_effect = (base_high - base_low) * 0.15
    Set base_low=10, base_high=40 -> mix_effect = 30 * 0.15 = +4.5
    Set rate_eff = +5.5 -> total_delta = 10.0 -> mix_share = 45.0% -> attenuation = 45.0%!
    """
    if positive:
        return _make_mixshift_continuous(
            rate_eff=5.5, w_c_high=0.40, w_t_high=0.55, base_low=10.0, base_high=40.0, n_per_arm=n_per_arm, noise_sd=2.5
        )
    return _make_mixshift_continuous(
        rate_eff=-5.5, w_c_high=0.55, w_t_high=0.40, base_low=10.0, base_high=40.0, n_per_arm=n_per_arm, noise_sd=2.5
    )


def _make_binary_mixshift(
    n_c_lo: int, k_c_lo: int, n_c_hi: int, k_c_hi: int, n_t_lo: int, k_t_lo: int, n_t_hi: int, k_t_hi: int
) -> pd.DataFrame:
    def _blk(arm: str, tier: str, n: int, k: int) -> pd.DataFrame:
        return pd.DataFrame({"period": arm, "tier": tier, "converted": np.array([1] * k + [0] * (n - k), dtype=int)})

    return pd.concat(
        [
            _blk("before", "low", n_c_lo, k_c_lo),
            _blk("before", "high", n_c_hi, k_c_hi),
            _blk("after", "low", n_t_lo, k_t_lo),
            _blk("after", "high", n_t_hi, k_t_hi),
        ],
        ignore_index=True,
    )


def _make_ratio_mixshift(
    nc_lo: int = 160,
    nc_hi: int = 40,
    nt_lo: int = 80,
    nt_hi: int = 120,
    r_c_lo: float = 0.10,
    r_c_hi: float = 0.50,
    r_t_lo: float = 0.12,
    r_t_hi: float = 0.52,
    v_c_lo: int = 10,
    v_c_hi: int = 10,
    v_t_lo: int = 10,
    v_t_hi: int = 10,
) -> pd.DataFrame:
    def _blk(arm: str, seg: str, n: int, visits: int, rate: float) -> pd.DataFrame:
        total_o = int(round(n * visits * rate))
        base = total_o // n
        rem = total_o - base * n
        o = np.full(n, float(base))
        o[:rem] += 1.0
        if n >= 4:
            o[0] += 1.0
            o[-1] -= 1.0
        return pd.DataFrame({"period": arm, "segment": seg, "orders": o, "visits": np.full(n, float(visits))})

    return pd.concat(
        [
            _blk("before", "low", nc_lo, v_c_lo, r_c_lo),
            _blk("before", "high", nc_hi, v_c_hi, r_c_hi),
            _blk("after", "low", nt_lo, v_t_lo, r_t_lo),
            _blk("after", "high", nt_hi, v_t_hi, r_t_hi),
        ],
        ignore_index=True,
    )


def _make_support_gap_df(
    n_exclusive: int = 20,
    in_arm: str = "after",
    n_common_per_arm: int = 180,
    exclusive_mean: float = 35.0,
    common_mean_c: float = 10.0,
    common_mean_t: float = 10.0,
    seed: int = 29,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    def _blk(arm: str, ch: str, n: int, mean: float) -> pd.DataFrame:
        y = rng.normal(mean, 1.5, size=n)
        if n >= 2:
            y = y - np.mean(y) + mean
        return pd.DataFrame({"period": arm, "channel": ch, "revenue": y})

    parts = [
        _blk("before", "organic", n_common_per_arm // 2, common_mean_c),
        _blk("before", "direct", n_common_per_arm - n_common_per_arm // 2, common_mean_c + 2.0),
        _blk("after", "organic", n_common_per_arm // 2, common_mean_t),
        _blk("after", "direct", n_common_per_arm - n_common_per_arm // 2, common_mean_t + 2.0),
    ]
    if n_exclusive > 0:
        parts.append(_blk(in_arm, "exclusive_only", n_exclusive, exclusive_mean))
    return pd.concat(parts, ignore_index=True)


# ===========================================================================
# GROUP A: True-Positive Detection Regimes (26 tests)
# ===========================================================================


def test_tp_mix_shift_dominant_positive_binary() -> None:
    # Control: 300 low (10%), 100 high (50%) -> 0.20; Treatment: 150 low (12%), 250 high (52%) -> 0.37
    # total=+0.17, rate=+0.02, mix=+0.15 (~88%)
    df = _make_binary_mixshift(300, 30, 100, 50, 150, 18, 250, 130)
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].details["mix_share_pct"] > 50.0


def test_tp_mix_shift_dominant_negative_binary() -> None:
    df = _make_binary_mixshift(150, 18, 250, 130, 300, 30, 100, 50)
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    assert hits[0].details["total_delta"] < 0
    assert hits[0].details["mix_effect"] < 0
    assert hits[0].details["mix_share_pct"] > 50.0


def test_tp_mix_shift_dominant_positive_continuous() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.35, w_t_high=0.60, base_low=10.0, base_high=50.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    assert hits[0].details["mix_effect"] == pytest.approx(10.0, abs=1e-9)
    assert hits[0].details["rate_effect"] == pytest.approx(2.0, abs=1e-9)


def test_tp_mix_shift_dominant_negative_continuous() -> None:
    df = _make_mixshift_continuous(rate_eff=-2.0, w_c_high=0.60, w_t_high=0.35, base_low=10.0, base_high=50.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    assert hits[0].details["total_delta"] < 0
    assert hits[0].details["mix_share_pct"] > 50.0


def test_tp_mix_shift_dominant_ratio_metric() -> None:
    df = _make_ratio_mixshift()
    rep = check(df, group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    assert hits[0].details["mix_share_pct"] > 50.0


def test_tp_mix_shift_dominant_ratio_unequal_denominators_only() -> None:
    df = _make_ratio_mixshift(
        nc_lo=100, nc_hi=100, nt_lo=100, nt_hi=100, v_c_lo=20, v_c_hi=5, v_t_lo=5, v_t_hi=20
    )
    rep = check(df, group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    assert hits[0].details["mix_share_pct"] > 50.0


def test_tp_mix_shift_dominant_unit_clustered() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60)
    df["user_id"] = [f"u_{i}" for i in range(len(df))]
    df_rep = pd.concat([df, df], ignore_index=True)
    rep = check(df_rep, group="period", metric="revenue", unit="user_id", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)


def test_tp_mix_shift_dominant_pure_mix_zero_rate_effect() -> None:
    df = _make_mixshift_continuous(rate_eff=0.0, w_c_high=0.30, w_t_high=0.60)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    assert hits[0].details["rate_effect"] == pytest.approx(0.0, abs=1e-9)
    assert hits[0].details["mix_share_pct"] == pytest.approx(100.0, abs=1e-9)


def test_tp_mix_shift_opposes_rate_suppression_confounding() -> None:
    # Rate effect = +8, mix effect = -6 -> total_delta = +2 (mix opposes rate with |mix| >= 0.5*|rate|)
    df = _make_mixshift_continuous(rate_eff=8.0, w_c_high=0.55, w_t_high=0.40, base_low=10.0, base_high=50.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    assert hits[0].details["rate_effect"] > 0
    assert hits[0].details["mix_effect"] < 0
    assert hits[0].details["total_delta"] > 0


def test_tp_mix_shift_opposes_rate_reversing_sign() -> None:
    df = _make_mixshift_continuous(rate_eff=-2.0, w_c_high=0.30, w_t_high=0.65, base_low=10.0, base_high=50.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    assert hits[0].details["mix_share_pct"] > 100.0


def test_tp_mix_shift_continuous_covariate_binned() -> None:
    rng = np.random.default_rng(44)
    xc = rng.normal(20.0, 4.0, size=200)
    xt = rng.normal(24.0, 4.0, size=200)
    # Keep |r(tenure, y)| < 0.95 so tenure is a genuine confounder rather than target leakage
    yc = 3.0 * xc + rng.normal(0.0, 10.0, size=200)
    yt = 3.0 * xt + 1.0 + rng.normal(0.0, 10.0, size=200)
    df = pd.DataFrame(
        {"period": ["before"] * 200 + ["after"] * 200, "tenure": np.concatenate([xc, xt]), "y": np.concatenate([yc, yt])}
    )
    rep = check(df, group="period", metric="y", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    assert hits[0].dimension == "tenure"


def test_tp_mix_shift_boolean_dimension() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60)
    df["is_high"] = df["tier"] == "high"
    rep = check(df[["period", "is_high", "revenue"]], group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    assert hits[0].dimension == "is_high"


def test_tp_mix_shift_six_strata_categorical() -> None:
    rows: list[pd.DataFrame] = []
    for i in range(6):
        nc = 60 - 8 * i
        nt = 20 + 8 * i
        base = 10.0 + 15.0 * i
        rows.append(pd.DataFrame({"period": "before", "city": f"c{i}", "y": np.linspace(base - 1, base + 1, nc)}))
        rows.append(pd.DataFrame({"period": "after", "city": f"c{i}", "y": np.linspace(base, base + 2, nt)}))
    df = pd.concat(rows, ignore_index=True)
    rep = check(df, group="period", metric="y", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "MIX_SHIFT_DOMINANT")
    assert len(hits) == 1
    bd = next(b for b in rep.mix_shifts if b.dimension == "city")
    assert len(bd.strata) == 6


def test_tp_mix_shift_missing_stratum_imbalance() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60)
    df["tier"] = df["tier"].replace({"low": np.nan})
    rep = check(df, group="period", metric="revenue", dims=["tier"], mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)
    bd = next(b for b in rep.mix_shifts if b.dimension == "tier")
    assert any(s.stratum == "(missing)" for s in bd.strata)


def test_tp_confounding_attenuation_40_to_50_pct_continuous() -> None:
    df = _make_attenuation_45pct(positive=True)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "CONFOUNDING_ATTENUATION" in codes
    assert "MIX_SHIFT_DOMINANT" not in codes
    hit = findings_by_code(rep, "CONFOUNDING_ATTENUATION")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["attenuation_pct"] == pytest.approx(45.0, abs=1e-6)


def test_tp_confounding_attenuation_40_to_50_pct_binary() -> None:
    # Control: 240 low (0.10 -> 24), 160 high (0.50 -> 80) -> overall = 104/400 = 0.26; w_c_hi = 0.40
    # Treatment: 180 low (0.18 -> 32), 220 high (0.58 -> 128) -> ~0.40; exact:
    # Let low: 0.10 -> 0.18 (+0.08), high: 0.50 -> 0.58 (+0.08) -> rate = +0.08
    # Δw_hi = 0.55 - 0.40 = 0.15; Δr_mid = 0.54 - 0.14 = 0.40 -> mix = 0.06
    # total = 0.14 -> attenuation = 0.06 / 0.14 = 42.86% in [40%, 50%)!
    df = _make_binary_mixshift(240, 24, 160, 80, 180, 32, 220, 128)
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "CONFOUNDING_ATTENUATION" in codes
    assert "MIX_SHIFT_DOMINANT" not in codes
    hit = findings_by_code(rep, "CONFOUNDING_ATTENUATION")[0]
    assert 40.0 <= hit.details["attenuation_pct"] < 50.0


def test_tp_confounding_attenuation_negative_direction() -> None:
    df = _make_attenuation_45pct(positive=False)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "CONFOUNDING_ATTENUATION")
    assert len(hits) == 1
    assert hits[0].details["crude_diff"] < 0
    assert hits[0].details["standardized_diff"] < 0
    assert hits[0].details["attenuation_pct"] == pytest.approx(45.0, abs=1e-6)


def test_tp_confounding_attenuation_ratio_metric() -> None:
    # w_c_hi = 0.40, w_t_hi = 0.55, r_c=(0.10, 0.50), r_t=(0.18, 0.58) -> mix=0.06, rate=0.08, total=0.14 (~42.9%)
    df = _make_ratio_mixshift(
        nc_lo=120, nc_hi=80, nt_lo=90, nt_hi=110, r_c_lo=0.10, r_c_hi=0.50, r_t_lo=0.18, r_t_hi=0.58
    )
    rep = check(df, group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    assert "CONFOUNDING_ATTENUATION" in finding_codes(rep)
    assert "MIX_SHIFT_DOMINANT" not in finding_codes(rep)


def test_tp_support_gap_warning_treatment_only_stratum() -> None:
    # 20 exclusive rows out of 200 treatment rows -> wt = 0.10 -> unsupported_weight = 0.05 in [0.02, 0.15)
    df = _make_support_gap_df(n_exclusive=20, in_arm="after", n_common_per_arm=180, exclusive_mean=30.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SUPPORT_GAP")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].details["unsupported_strata"] == ["exclusive_only"]
    assert hits[0].details["unsupported_weight"] == pytest.approx(0.05, abs=1e-9)
    assert hits[0].details["support_gap_effect"] > 0


def test_tp_support_gap_warning_control_only_stratum() -> None:
    df = _make_support_gap_df(n_exclusive=20, in_arm="before", n_common_per_arm=180, exclusive_mean=30.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SUPPORT_GAP")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].details["support_gap_effect"] < 0


def test_tp_support_gap_critical_large_weight_ge_15pct() -> None:
    # 80 exclusive rows out of 260 treatment rows -> wt = 80/260 = 0.3077 -> unsupported_weight = 0.1538 >= 0.15 -> CRITICAL
    df = _make_support_gap_df(n_exclusive=80, in_arm="after", n_common_per_arm=180, exclusive_mean=35.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SUPPORT_GAP")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["unsupported_weight"] >= 0.15


def test_tp_support_gap_both_arms_disjoint_strata() -> None:
    df = _make_support_gap_df(n_exclusive=20, in_arm="after", n_common_per_arm=160, exclusive_mean=30.0)
    ctrl_only = pd.DataFrame({"period": ["before"] * 20, "channel": ["ctrl_only"] * 20, "revenue": np.linspace(4.0, 6.0, 20)})
    df = pd.concat([df, ctrl_only], ignore_index=True)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SUPPORT_GAP")
    assert len(hits) == 1
    assert set(hits[0].details["unsupported_strata"]) == {"ctrl_only", "exclusive_only"}


def test_tp_support_gap_triggered_by_10pct_delta_share_despite_small_weight() -> None:
    # 2 exclusive rows out of 200 -> wt = 0.01 -> unsupported_weight = 0.005 (< 0.02),
    # BUT exclusive_mean = 500 -> support_gap_effect = +5.0 vs total_delta ~ 5.0 -> >= 10% of total_delta!
    df = _make_support_gap_df(n_exclusive=2, in_arm="after", n_common_per_arm=198, exclusive_mean=500.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SUPPORT_GAP")
    assert len(hits) == 1
    assert hits[0].details["unsupported_weight"] < 0.02
    assert hits[0].severity is Severity.WARNING


def test_tp_support_gap_even_when_overall_null() -> None:
    # Exclusive stratum has mean equal to common mean -> total_delta ~ 0 (p > 0.5), yet unsupported_weight >= 0.02!
    df = _make_support_gap_df(n_exclusive=25, in_arm="after", n_common_per_arm=175, exclusive_mean=11.0, common_mean_c=10.0, common_mean_t=10.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert rep.overall.p_value > 0.2
    assert "SUPPORT_GAP" in finding_codes(rep)


def test_tp_support_gap_ratio_metric_zero_denom_stratum() -> None:
    df = _make_ratio_mixshift(nc_lo=100, nc_hi=100, nt_lo=100, nt_hi=100)
    extra = pd.DataFrame({"period": ["after"] * 30, "segment": ["new_channel"] * 30, "orders": [4.0] * 30, "visits": [10.0] * 30})
    df2 = pd.concat([df, extra], ignore_index=True)
    rep = check(df2, group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    assert "SUPPORT_GAP" in finding_codes(rep)
    bd = next(b for b in rep.mix_shifts if b.dimension == "segment")
    assert abs((bd.rate_effect + bd.mix_effect + bd.support_gap_effect) - bd.total_delta) < 1e-12


def test_tp_multi_dimension_sorted_by_abs_mix_effect() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.25, w_t_high=0.65)
    df["clean_dim"] = np.tile(["a", "b"], len(df) // 2)
    # Mildly correlated dimension
    df["mid_dim"] = np.where((df["tier"] == "high") & (np.arange(len(df)) % 2 == 0), "m1", "m0")
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    abs_mix = [abs(b.mix_effect) for b in rep.mix_shifts]
    assert abs_mix == sorted(abs_mix, reverse=True)
    assert rep.mix_shifts[0].dimension == "tier"


# ===========================================================================
# GROUP B: True-Negative & Boundary Anti-False-Positive Regimes (22 tests)
# ===========================================================================


def test_tn_clean_balanced_null_ab_no_mixshift() -> None:
    df = _make_mixshift_continuous(rate_eff=0.0, w_c_high=0.50, w_t_high=0.50)
    df = df.rename(columns={"period": "variant"}).replace({"before": "control", "after": "treatment"})
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert not (codes & {"MIX_SHIFT_DOMINANT", "CONFOUNDING_ATTENUATION", "SUPPORT_GAP"})


def test_tn_clean_balanced_lift_ab_no_mixshift() -> None:
    df = _make_mixshift_continuous(rate_eff=5.0, w_c_high=0.50, w_t_high=0.50)
    df = df.rename(columns={"period": "variant"}).replace({"before": "control", "after": "treatment"})
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert not (codes & {"MIX_SHIFT_DOMINANT", "CONFOUNDING_ATTENUATION", "SUPPORT_GAP"})
    assert rep.mix_shifts[0].mix_effect == pytest.approx(0.0, abs=1e-9)


def test_tn_balanced_binary_lift_no_mixshift() -> None:
    df = _make_binary_mixshift(200, 30, 200, 100, 200, 50, 200, 120)
    rep = check(df, group="period", metric="converted", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"MIX_SHIFT_DOMINANT", "CONFOUNDING_ATTENUATION", "SUPPORT_GAP"})


def test_tn_balanced_ratio_lift_no_mixshift() -> None:
    df = _make_ratio_mixshift(nc_lo=100, nc_hi=100, nt_lo=100, nt_hi=100, r_c_lo=0.10, r_c_hi=0.50, r_t_lo=0.16, r_t_hi=0.56)
    rep = check(df, group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"MIX_SHIFT_DOMINANT", "CONFOUNDING_ATTENUATION", "SUPPORT_GAP"})


def test_tn_attenuation_below_40pct_no_finding() -> None:
    # mix = 30 * 0.10 = 3.0, rate = 7.0 -> total = 10.0 -> attenuation = 30% < 40%
    df = _make_mixshift_continuous(rate_eff=7.0, w_c_high=0.45, w_t_high=0.55, base_low=10.0, base_high=40.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "MIX_SHIFT_DOMINANT" not in codes
    assert "CONFOUNDING_ATTENUATION" not in codes


def test_tn_attenuation_45pct_but_overall_not_significant() -> None:
    # High noise so overall p > 0.05 even with 45% attenuation
    df = _make_mixshift_continuous(rate_eff=0.55, w_c_high=0.40, w_t_high=0.55, base_low=10.0, base_high=13.0, noise_sd=15.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert rep.overall.p_value >= 0.05
    assert "CONFOUNDING_ATTENUATION" not in finding_codes(rep)


def test_tn_mix_opposes_rate_below_half_rate_no_finding() -> None:
    # rate = +10.0, mix = -3.0 (|mix| = 0.3*|rate| < 0.5*|rate|, mix/total < 0)
    df = _make_mixshift_continuous(rate_eff=10.0, w_c_high=0.55, w_t_high=0.45, base_low=10.0, base_high=40.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" not in finding_codes(rep)
    assert "CONFOUNDING_ATTENUATION" not in finding_codes(rep)


def test_tn_nontrivial_delta_guard_pure_noise() -> None:
    # Direct test: high p-value (0.80) and |mix_effect| < 1.5 * se -> nontrivial_delta is False
    df = _make_mixshift_continuous(rate_eff=0.0, w_c_high=0.49, w_t_high=0.51, base_low=10.0, base_high=12.0, noise_sd=20.0)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="revenue")
    df_c = df[df["period"] == "before"]
    df_t = df[df["period"] == "after"]
    overall = OverallEffect("before", "after", len(df_c), len(df_t), 11.0, 11.04, 0.04, 0.003, 2.0, 0.98, -3.9, 4.0, "welch_t")
    _, findings = run_mixshift_checks(df_c, df_t, ["tier"], spec, overall)
    assert findings == []


def test_tn_tiny_unsupported_weight_below_2pct_and_small_effect() -> None:
    # 2 exclusive rows in 400 -> wt=0.005 -> unsupported_weight=0.0025 < 0.02,
    # and support_gap_effect = 0.005 * 10 = 0.05 vs total_delta ~ 5.0 -> 1% < 10%
    df = _make_support_gap_df(
        n_exclusive=2, in_arm="after", n_common_per_arm=398, exclusive_mean=10.0, common_mean_c=10.0, common_mean_t=15.0
    )
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "SUPPORT_GAP" not in finding_codes(rep)


def test_tn_small_strata_present_in_both_arms_not_support_gap() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.50, w_t_high=0.50, n_per_arm=100)
    small = pd.DataFrame(
        {
            "period": ["before"] * 6 + ["after"] * 6,
            "tier": ["tiny1"] * 3 + ["tiny2"] * 3 + ["tiny1"] * 3 + ["tiny2"] * 3,
            "revenue": [15.0] * 12,
        }
    )
    df2 = pd.concat([df, small], ignore_index=True)
    rep = check(df2, group="period", metric="revenue", min_stratum_n=10, mode="observational", n_permutations=0)
    assert "SUPPORT_GAP" not in finding_codes(rep)
    bd = next(b for b in rep.mix_shifts if b.dimension == "tier")
    other = [s for s in bd.strata if s.is_merged_other]
    assert len(other) == 1
    assert other[0].stratum == "__OTHER__"
    assert other[0].n_control == 6 and other[0].n_treatment == 6


def test_tn_single_small_stratum_not_merged_into_other() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.50, w_t_high=0.50, n_per_arm=100)
    small = pd.DataFrame(
        {"period": ["before"] * 4 + ["after"] * 4, "tier": ["rare_solo"] * 8, "revenue": [20.0] * 8}
    )
    df2 = pd.concat([df, small], ignore_index=True)
    rep = check(df2, group="period", metric="revenue", min_stratum_n=10, mode="observational", n_permutations=0)
    bd = next(b for b in rep.mix_shifts if b.dimension == "tier")
    names = {s.stratum for s in bd.strata}
    assert "rare_solo" in names
    assert "__OTHER__" not in names


def test_tn_zero_support_never_hidden_in_other() -> None:
    df = _make_support_gap_df(n_exclusive=15, in_arm="after", n_common_per_arm=100, exclusive_mean=25.0)
    small = pd.DataFrame(
        {
            "period": ["before"] * 6 + ["after"] * 6,
            "channel": ["tinyA"] * 3 + ["tinyB"] * 3 + ["tinyA"] * 3 + ["tinyB"] * 3,
            "revenue": [12.0] * 12,
        }
    )
    df2 = pd.concat([df, small], ignore_index=True)
    rep = check(df2, group="period", metric="revenue", min_stratum_n=10, mode="observational", n_permutations=0)
    bd = next(b for b in rep.mix_shifts if b.dimension == "channel")
    by_name = {s.stratum: s for s in bd.strata}
    assert "__OTHER__" in by_name and by_name["__OTHER__"].is_merged_other
    assert "exclusive_only" in by_name and by_name["exclusive_only"].is_zero_support


def test_tn_post_treatment_excluded_from_mixshift() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.25, w_t_high=0.70)
    rep = check(df, group="period", metric="revenue", post_treatment=["tier"], mode="observational", n_permutations=0)
    assert rep.mix_shifts == []
    assert "MIX_SHIFT_DOMINANT" not in finding_codes(rep)


def test_tn_explicit_dims_only_scans_requested() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.25, w_t_high=0.70)
    df["clean"] = np.tile(["x", "y"], len(df) // 2)
    rep = check(df, group="period", metric="revenue", dims=["clean"], mode="observational", n_permutations=0)
    assert [b.dimension for b in rep.mix_shifts] == ["clean"]
    assert "MIX_SHIFT_DOMINANT" not in finding_codes(rep)


def test_tn_constant_metric_zero_delta_no_mixshift() -> None:
    df = pd.DataFrame(
        {
            "period": ["before"] * 100 + ["after"] * 100,
            "tier": ["low"] * 80 + ["high"] * 20 + ["low"] * 30 + ["high"] * 70,
            "y": [10.0] * 200,
        }
    )
    rep = check(df, group="period", metric="y", mode="observational", n_permutations=0)
    assert not (finding_codes(rep) & {"MIX_SHIFT_DOMINANT", "CONFOUNDING_ATTENUATION"})
    bd = rep.mix_shifts[0]
    assert bd.total_delta == 0.0
    assert bd.mix_share_pct is None


def test_tn_high_cardinality_id_column_skipped() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.50, w_t_high=0.50)
    df["txn_id"] = [f"tx_{i}" for i in range(len(df))]
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert all(b.dimension != "txn_id" for b in rep.mix_shifts)


def test_tn_monotonic_index_skipped() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.50, w_t_high=0.50)
    df["idx_col"] = np.arange(1, len(df) + 1)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert all(b.dimension != "idx_col" for b in rep.mix_shifts)


def test_tn_constant_dimension_skipped() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.50, w_t_high=0.50)
    df["const_str"] = "same"
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert all(b.dimension != "const_str" for b in rep.mix_shifts)


def test_tn_empty_arm_after_dropna_returns_none() -> None:
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")
    df_c = pd.DataFrame({"tier": ["a", "b"], "y": [np.nan, np.nan]})
    df_t = pd.DataFrame({"tier": ["a", "b"], "y": [1.0, 2.0]})
    assert compute_mixshift_for_dim(df_c, df_t, "tier", spec) is None


def test_tn_ratio_zero_total_denom_returns_none() -> None:
    spec = MetricSpec(kind=MetricKind.RATIO, numerator="o", denominator="v")
    df_c = pd.DataFrame({"tier": ["a", "b"], "o": [0.0, 0.0], "v": [0.0, 0.0]})
    df_t = pd.DataFrame({"tier": ["a", "b"], "o": [1.0, 2.0], "v": [10.0, 10.0]})
    assert compute_mixshift_for_dim(df_c, df_t, "tier", spec) is None


def test_tn_small_stratum_n_equals_1_gets_no_stratum_p_value() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.50, w_t_high=0.50, n_per_arm=50)
    solo = pd.DataFrame({"period": ["before", "after", "after"], "tier": ["one_c"] * 3, "revenue": [5.0, 6.0, 7.0]})
    df2 = pd.concat([df, solo], ignore_index=True)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="revenue")
    bd = compute_mixshift_for_dim(df2[df2["period"] == "before"], df2[df2["period"] == "after"], "tier", spec)
    assert bd is not None
    row = next(s for s in bd.strata if s.stratum == "one_c")
    assert row.p_value is None


def test_tn_merged_other_stratum_p_value_is_none() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.50, w_t_high=0.50, n_per_arm=60)
    small = pd.DataFrame(
        {
            "period": ["before"] * 6 + ["after"] * 6,
            "tier": ["t1"] * 3 + ["t2"] * 3 + ["t1"] * 3 + ["t2"] * 3,
            "revenue": [10.0] * 6 + [20.0] * 6,
        }
    )
    df2 = pd.concat([df, small], ignore_index=True)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="revenue")
    bd = compute_mixshift_for_dim(df2[df2["period"] == "before"], df2[df2["period"] == "after"], "tier", spec, min_stratum_n=10)
    assert bd is not None
    other = next(s for s in bd.strata if s.is_merged_other)
    assert other.p_value is None


# ===========================================================================
# GROUP C: Mathematical Invariants & Exact Numerical Checks (21 tests)
# ===========================================================================


def test_inv_kitagawa_3term_exact_with_zero_support() -> None:
    df = _make_support_gap_df(n_exclusive=30, in_arm="after", n_common_per_arm=150, exclusive_mean=42.0)
    ctrl_only = pd.DataFrame({"period": ["before"] * 25, "channel": ["legacy"] * 25, "revenue": np.linspace(3.0, 9.0, 25)})
    df = pd.concat([df, ctrl_only], ignore_index=True)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    bd = next(b for b in rep.mix_shifts if b.dimension == "channel")
    assert bd.support_gap_effect != 0.0
    assert abs((bd.rate_effect + bd.mix_effect + bd.support_gap_effect) - bd.total_delta) < 1e-12


def test_inv_kitagawa_exact_with_merged_other() -> None:
    df = _make_mixshift_continuous(rate_eff=3.0, w_c_high=0.30, w_t_high=0.60, n_per_arm=100)
    small = pd.DataFrame(
        {
            "period": ["before"] * 8 + ["after"] * 8,
            "tier": ["s1"] * 4 + ["s2"] * 4 + ["s1"] * 4 + ["s2"] * 4,
            "revenue": [5.0] * 4 + [90.0] * 4 + [8.0] * 4 + [95.0] * 4,
        }
    )
    df2 = pd.concat([df, small], ignore_index=True)
    rep = check(df2, group="period", metric="revenue", min_stratum_n=10, mode="observational", n_permutations=0)
    bd = next(b for b in rep.mix_shifts if b.dimension == "tier")
    assert any(s.is_merged_other for s in bd.strata)
    assert abs((bd.rate_effect + bd.mix_effect + bd.support_gap_effect) - bd.total_delta) < 1e-12


def test_inv_kitagawa_exact_with_missing_stratum() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.30, w_t_high=0.60)
    df.loc[:25, "tier"] = np.nan
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    bd = next(b for b in rep.mix_shifts if b.dimension == "tier")
    assert abs((bd.rate_effect + bd.mix_effect + bd.support_gap_effect) - bd.total_delta) < 1e-12


def test_inv_kitagawa_exact_with_continuous_binned_dim() -> None:
    rng = np.random.default_rng(51)
    df = pd.DataFrame(
        {
            "period": ["before"] * 150 + ["after"] * 150,
            "age": np.concatenate([rng.normal(30.0, 5.0, 150), rng.normal(36.0, 5.0, 150)]),
            "y": rng.normal(50.0, 10.0, 300),
        }
    )
    rep = check(df, group="period", metric="y", mode="observational", n_permutations=0)
    bd = next(b for b in rep.mix_shifts if b.dimension == "age")
    assert abs((bd.rate_effect + bd.mix_effect + bd.support_gap_effect) - bd.total_delta) < 1e-12


def test_inv_kitagawa_exact_ratio_with_support_gap_and_other() -> None:
    df = _make_ratio_mixshift(nc_lo=80, nc_hi=40, nt_lo=40, nt_hi=80)
    extra = pd.DataFrame(
        {
            "period": ["before"] * 6 + ["after"] * 26,
            "segment": ["t1"] * 3 + ["t2"] * 3 + ["t1"] * 3 + ["t2"] * 3 + ["only_t"] * 20,
            "orders": [2.0] * 6 + [3.0] * 6 + [7.0] * 20,
            "visits": [10.0] * 32,
        }
    )
    df2 = pd.concat([df, extra], ignore_index=True)
    rep = check(df2, group="period", num="orders", den="visits", min_stratum_n=10, mode="observational", n_permutations=0)
    bd = next(b for b in rep.mix_shifts if b.dimension == "segment")
    assert any(s.is_merged_other for s in bd.strata)
    assert any(s.is_zero_support for s in bd.strata)
    assert abs((bd.rate_effect + bd.mix_effect + bd.support_gap_effect) - bd.total_delta) < 1e-12


def test_inv_swap_control_treatment_antisymmetry_all_3_terms() -> None:
    df = _make_support_gap_df(n_exclusive=20, in_arm="after", n_common_per_arm=120, exclusive_mean=35.0, common_mean_t=13.0)
    r1 = check(df, group="period", metric="revenue", control="before", treatment="after", mode="observational", n_permutations=0)
    r2 = check(df, group="period", metric="revenue", control="after", treatment="before", mode="observational", n_permutations=0)
    b1, b2 = r1.mix_shifts[0], r2.mix_shifts[0]
    assert b2.total_delta == pytest.approx(-b1.total_delta, abs=1e-12)
    assert b2.rate_effect == pytest.approx(-b1.rate_effect, abs=1e-12)
    assert b2.mix_effect == pytest.approx(-b1.mix_effect, abs=1e-12)
    assert b2.support_gap_effect == pytest.approx(-b1.support_gap_effect, abs=1e-12)
    assert b2.standardized_diff == pytest.approx(-b1.standardized_diff, abs=1e-12)
    assert b2.mix_share_pct == pytest.approx(b1.mix_share_pct, abs=1e-10)
    assert b2.attenuation_pct == pytest.approx(b1.attenuation_pct, abs=1e-10)


def test_inv_scale_invariance_positive_constant() -> None:
    df = _make_support_gap_df(n_exclusive=20, in_arm="after", n_common_per_arm=120, exclusive_mean=35.0, common_mean_t=14.0)
    k = 4.25
    df_s = df.copy()
    df_s["revenue"] = df_s["revenue"] * k
    b1 = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    b2 = check(df_s, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    assert b2.total_delta == pytest.approx(k * b1.total_delta, abs=1e-10)
    assert b2.rate_effect == pytest.approx(k * b1.rate_effect, abs=1e-10)
    assert b2.mix_effect == pytest.approx(k * b1.mix_effect, abs=1e-10)
    assert b2.support_gap_effect == pytest.approx(k * b1.support_gap_effect, abs=1e-10)
    assert b2.mix_share_pct == pytest.approx(b1.mix_share_pct, abs=1e-10)
    assert b2.attenuation_pct == pytest.approx(b1.attenuation_pct, abs=1e-10)


def test_inv_shift_invariance_rate_and_mix_no_support_gap() -> None:
    df = _make_attenuation_45pct(positive=True)
    df_sh = df.copy()
    df_sh["revenue"] = df_sh["revenue"] + 500.0
    b1 = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    b2 = check(df_sh, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    assert b2.total_delta == pytest.approx(b1.total_delta, abs=1e-10)
    assert b2.rate_effect == pytest.approx(b1.rate_effect, abs=1e-10)
    assert b2.mix_effect == pytest.approx(b1.mix_effect, abs=1e-10)
    assert b2.mix_share_pct == pytest.approx(b1.mix_share_pct, abs=1e-10)
    assert b2.attenuation_pct == pytest.approx(b1.attenuation_pct, abs=1e-10)


def test_inv_shift_changes_support_gap_and_mix_preserving_sum() -> None:
    df = _make_support_gap_df(n_exclusive=20, in_arm="after", n_common_per_arm=120, exclusive_mean=30.0)
    df_sh = df.copy()
    df_sh["revenue"] = df_sh["revenue"] + 100.0
    b1 = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    b2 = check(df_sh, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    assert b2.total_delta == pytest.approx(b1.total_delta, abs=1e-10)
    assert b2.rate_effect == pytest.approx(b1.rate_effect, abs=1e-10)
    assert b2.support_gap_effect > b1.support_gap_effect
    assert abs((b2.rate_effect + b2.mix_effect + b2.support_gap_effect) - b2.total_delta) < 1e-11


def test_inv_exact_closed_form_kitagawa_numbers() -> None:
    # Control: low(120, mean=10), high(80, mean=40) -> wc=(0.6, 0.4), mean_c = 22.0
    # Treatment: low(90, mean=15.5), high(110, mean=45.5) -> wt=(0.45, 0.55), mean_t = 32.0
    # total_delta = 10.0, rate_effect = 5.5, mix_effect = 4.5, mix_share = 45.0, standardized_diff = 5.5, atten = 45.0
    df = _make_attenuation_45pct(positive=True, n_per_arm=200)
    bd = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    assert bd.total_delta == pytest.approx(10.0, abs=1e-12)
    assert bd.rate_effect == pytest.approx(5.5, abs=1e-12)
    assert bd.mix_effect == pytest.approx(4.5, abs=1e-12)
    assert bd.support_gap_effect == pytest.approx(0.0, abs=1e-12)
    assert bd.mix_share_pct == pytest.approx(45.0, abs=1e-12)
    assert bd.standardized_diff == pytest.approx(5.5, abs=1e-12)
    assert bd.attenuation_pct == pytest.approx(45.0, abs=1e-12)


def test_inv_standardized_diff_equals_rate_effect_over_common_mid_weight() -> None:
    df = _make_support_gap_df(n_exclusive=40, in_arm="after", n_common_per_arm=160, exclusive_mean=40.0, common_mean_t=13.0)
    bd = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    common_w = sum(0.5 * (s.weight_control + s.weight_treatment) for s in bd.strata if not s.is_zero_support)
    assert common_w < 1.0
    assert bd.standardized_diff == pytest.approx(bd.rate_effect / common_w, abs=1e-12)


def test_inv_attenuation_pct_none_when_sign_flips() -> None:
    df = _make_mixshift_continuous(rate_eff=-2.0, w_c_high=0.25, w_t_high=0.70, base_low=10.0, base_high=50.0)
    bd = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    assert bd.total_delta > 0 and bd.standardized_diff is not None and bd.standardized_diff < 0
    assert bd.attenuation_pct is None


def test_inv_attenuation_pct_negative_when_confounding_masks_effect() -> None:
    # Rate = +8, mix = -6 -> total = +2, standardized = +8 -> attenuation = 100*(1 - 8/2) = -300%
    df = _make_mixshift_continuous(rate_eff=8.0, w_c_high=0.55, w_t_high=0.40, base_low=10.0, base_high=50.0)
    bd = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    assert bd.attenuation_pct == pytest.approx(-300.0, abs=1e-9)


def test_inv_mix_share_pct_none_when_total_delta_zero() -> None:
    # Exact cancellation: rate = -4.0, mix = +4.0 -> total_delta = 0.0
    df = _make_mixshift_continuous(rate_eff=-4.0, w_c_high=0.40, w_t_high=0.50, base_low=10.0, base_high=50.0)
    bd = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    assert bd.total_delta == pytest.approx(0.0, abs=1e-12)
    assert bd.mix_share_pct is None
    assert bd.attenuation_pct is None


def test_inv_row_order_permutation_invariance() -> None:
    df = _make_support_gap_df(n_exclusive=20, in_arm="after", n_common_per_arm=120, exclusive_mean=30.0)
    df_p = df.sample(frac=1.0, random_state=123).reset_index(drop=True)
    b1 = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    b2 = check(df_p, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    assert b1.total_delta == pytest.approx(b2.total_delta, abs=1e-12)
    assert b1.rate_effect == pytest.approx(b2.rate_effect, abs=1e-12)
    assert b1.mix_effect == pytest.approx(b2.mix_effect, abs=1e-12)
    assert b1.support_gap_effect == pytest.approx(b2.support_gap_effect, abs=1e-12)


def test_inv_determinism_identical_json() -> None:
    df = _make_attenuation_45pct(positive=True)
    j1 = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).to_json()
    j2 = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).to_json()
    assert j1 == j2


def test_inv_mix_effect_monotonic_with_proportion_shift() -> None:
    vals = []
    for wt_hi in (0.30, 0.45, 0.60, 0.75):
        df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.30, w_t_high=wt_hi)
        bd = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
        vals.append(bd.mix_effect)
    assert vals == sorted(vals)
    assert all(b > a for a, b in zip(vals[:-1], vals[1:], strict=True))


def test_inv_support_gap_monotonic_with_exclusive_stratum_weight() -> None:
    sevs: list[Severity | None] = []
    weights: list[float] = []
    for n_ex in (2, 20, 80):
        df = _make_support_gap_df(n_exclusive=n_ex, in_arm="after", n_common_per_arm=180, exclusive_mean=15.0, common_mean_c=10.0, common_mean_t=15.0)
        rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
        hits = findings_by_code(rep, "SUPPORT_GAP")
        sevs.append(hits[0].severity if hits else None)
        bd = rep.mix_shifts[0]
        zs = [s for s in bd.strata if s.is_zero_support]
        weights.append(sum(s.weight_control + s.weight_treatment for s in zs) / 2.0)
    assert weights == sorted(weights)
    assert sevs == [None, Severity.WARNING, Severity.CRITICAL]


def test_inv_weights_sum_to_one_all_strata() -> None:
    df = _make_support_gap_df(n_exclusive=20, in_arm="after", n_common_per_arm=120)
    df.loc[:5, "channel"] = np.nan
    bd = check(df, group="period", metric="revenue", mode="observational", n_permutations=0).mix_shifts[0]
    assert sum(s.weight_control for s in bd.strata) == pytest.approx(1.0, abs=1e-12)
    assert sum(s.weight_treatment for s in bd.strata) == pytest.approx(1.0, abs=1e-12)


def test_inv_stratum_counts_sum_to_valid_arm_n() -> None:
    df = _make_support_gap_df(n_exclusive=15, in_arm="after", n_common_per_arm=100)
    df.loc[[0, 1, 2], "revenue"] = np.nan
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    bd = rep.mix_shifts[0]
    assert sum(s.n_control for s in bd.strata) == rep.overall.n_control
    assert sum(s.n_treatment for s in bd.strata) == rep.overall.n_treatment


def test_inv_details_schemas_all_three_finding_codes() -> None:
    r_mix = check(_make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60), group="period", metric="revenue", mode="observational", n_permutations=0)
    d_mix = findings_by_code(r_mix, "MIX_SHIFT_DOMINANT")[0].details
    assert set(d_mix.keys()) == {"total_delta", "rate_effect", "mix_effect", "support_gap_effect", "mix_share_pct"}

    r_att = check(_make_attenuation_45pct(True), group="period", metric="revenue", mode="observational", n_permutations=0)
    d_att = findings_by_code(r_att, "CONFOUNDING_ATTENUATION")[0].details
    assert set(d_att.keys()) == {"crude_diff", "standardized_diff", "attenuation_pct"}

    r_gap = check(_make_support_gap_df(n_exclusive=25), group="period", metric="revenue", mode="observational", n_permutations=0)
    d_gap = findings_by_code(r_gap, "SUPPORT_GAP")[0].details
    assert set(d_gap.keys()) == {"unsupported_strata", "unsupported_weight", "support_gap_effect"}


# ===========================================================================
# GROUP D: Dirty / Hostile Data Resilience (19 tests)
# ===========================================================================


def test_dirty_nan_in_group_column() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60)
    extra = pd.DataFrame({"period": [np.nan, None], "tier": ["low", "high"], "revenue": [10.0, 50.0]})
    rep = check(pd.concat([df, extra], ignore_index=True), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_nan_in_metric_column() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60)
    df.loc[[0, 1, 200, 201], "revenue"] = np.nan
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_nan_in_dimension_only_one_arm() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.50, w_t_high=0.50, n_per_arm=120)
    # Set 20 treatment rows' tier to NaN -> "(missing)" appears ONLY in treatment -> SUPPORT_GAP!
    t_idx = df.index[df["period"] == "after"][:20]
    df.loc[t_idx, "tier"] = np.nan
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SUPPORT_GAP")
    assert len(hits) == 1
    assert "(missing)" in hits[0].details["unsupported_strata"]


def test_dirty_inf_in_metric_coerced_cleanly() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60)
    df.loc[0, "revenue"] = np.inf
    df.loc[len(df) - 1, "revenue"] = -np.inf
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_inf_in_continuous_dim() -> None:
    rng = np.random.default_rng(61)
    xc = rng.normal(10.0, 2.0, 150)
    xt = rng.normal(13.0, 2.0, 150)
    xc[0] = np.inf
    xt[0] = -np.inf
    df = pd.DataFrame(
        {"period": ["before"] * 150 + ["after"] * 150, "x": np.concatenate([xc, xt]), "y": np.concatenate([rng.normal(20, 2, 150), rng.normal(30, 2, 150)])}
    )
    rep = check(df, group="period", metric="y", mode="observational", n_permutations=0)
    assert_strict_report_invariants(rep)


def test_dirty_percentage_string_metric() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60)
    df["pct"] = df["revenue"].map(lambda v: f"{v:.1f}%")
    rep = check(df[["period", "tier", "pct"]], group="period", metric="pct", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_currency_metric_with_commas() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60)
    df["usd"] = (df["revenue"] * 100.0).map(lambda v: f"${v:,.2f}")
    rep = check(df[["period", "tier", "usd"]], group="period", metric="usd", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_utf8_bom_csv(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60), tmp_path, name="bom.csv", bom=True)
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)


def test_dirty_gbk_csv_chinese_strata(tmp_path: Path) -> None:
    df = _make_support_gap_df(n_exclusive=20)
    df["channel"] = df["channel"].replace({"organic": "自然流量", "direct": "直接访问", "exclusive_only": "新增渠道"})
    p = write_csv_tmp(df, tmp_path, name="gbk.csv", encoding="gbk")
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "SUPPORT_GAP" in finding_codes(rep)


def test_dirty_semicolon_csv(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_attenuation_45pct(True), tmp_path, name="semi.csv", sep=";")
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "CONFOUNDING_ATTENUATION" in finding_codes(rep)


def test_dirty_tab_tsv(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_attenuation_45pct(True), tmp_path, name="tab.tsv", sep="\t")
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "CONFOUNDING_ATTENUATION" in finding_codes(rep)


def test_dirty_pipe_csv(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_support_gap_df(n_exclusive=20), tmp_path, name="pipe.csv", sep="|")
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "SUPPORT_GAP" in finding_codes(rep)


def test_dirty_at_delimiter_csv(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60), tmp_path, name="at.csv", sep="@")
    rep = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)


def test_dirty_whitespace_padded_group_labels() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60)
    df["period"] = df["period"].map(lambda s: f" {s}  ")
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)


def test_dirty_boolean_group_labels() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60)
    df["period"] = df["period"] == "after"
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)


def test_dirty_multi_arm_explicit_selection() -> None:
    df = _make_attenuation_45pct(True)
    extra = pd.DataFrame({"period": ["third"] * 50, "tier": ["low"] * 50, "revenue": [99.0] * 50})
    rep = check(
        pd.concat([df, extra], ignore_index=True),
        group="period",
        metric="revenue",
        control="before",
        treatment="after",
        mode="observational",
        n_permutations=0,
    )
    assert "CONFOUNDING_ATTENUATION" in finding_codes(rep)
    assert rep.overall.n_control == 200 and rep.overall.n_treatment == 200


def test_dirty_negative_metric_values() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.30, w_t_high=0.60, base_low=-80.0, base_high=-20.0)
    assert (df["revenue"] < 0).all()
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_zero_control_mean_and_negative_ratio_denom_warning() -> None:
    df = _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.30, w_t_high=0.60)
    c_mean = float(df.loc[df["period"] == "before", "revenue"].mean())
    df["revenue"] = df["revenue"] - c_mean
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert rep.overall.rel_diff is None
    assert_strict_report_invariants(rep)

    df_r = _make_ratio_mixshift()
    df_r.loc[0, "visits"] = -2.0
    rep_r = check(df_r, group="period", num="orders", den="visits", mode="observational", n_permutations=0)
    assert "NEGATIVE_DENOMINATOR" in finding_codes(rep_r)
    assert_strict_report_invariants(rep_r)


def test_dirty_high_tie_continuous_dim_qcut_drop() -> None:
    rng = np.random.default_rng(73)
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.35, w_t_high=0.60)
    x = np.zeros(len(df), dtype=float)
    x[:25] = rng.uniform(1.0, 20.0, size=25)
    df["mostly_zero"] = x
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert_strict_report_invariants(rep)


# ===========================================================================
# GROUP E: API / CLI / Formatter / Catalog / Config Contracts (20 tests)
# ===========================================================================


def test_contract_verdict_warning_on_mix_shift_dominant() -> None:
    # Moderate covariate shift (AUC < 0.72) in observational mode -> WARNING only
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.40, w_t_high=0.55, base_low=10.0, base_high=60.0)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "MIX_SHIFT_DOMINANT" in finding_codes(rep)
    assert rep.has_critical is False
    assert rep.verdict == "PROCEED_WITH_CAUTION"


def test_contract_verdict_warning_on_confounding_attenuation() -> None:
    rep = check(_make_attenuation_45pct(True), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "CONFOUNDING_ATTENUATION" in finding_codes(rep)
    assert rep.has_critical is False
    assert rep.verdict == "PROCEED_WITH_CAUTION"


def test_contract_verdict_critical_on_severe_support_gap() -> None:
    rep = check(_make_support_gap_df(n_exclusive=80, n_common_per_arm=180), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert any(f.code == "SUPPORT_GAP" and f.severity is Severity.CRITICAL for f in rep.findings)
    assert rep.has_critical is True
    assert rep.verdict == "DO_NOT_TRUST_YET"


def test_contract_verdict_warning_on_mild_support_gap() -> None:
    rep = check(_make_support_gap_df(n_exclusive=20, n_common_per_arm=180), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert any(f.code == "SUPPORT_GAP" and f.severity is Severity.WARNING for f in rep.findings)
    assert rep.has_critical is False
    assert rep.verdict == "PROCEED_WITH_CAUTION"


def test_contract_passed_checks_includes_mixshift_when_clean() -> None:
    df = _make_mixshift_continuous(rate_eff=3.0, w_c_high=0.50, w_t_high=0.50)
    r_clean = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "mixshift" in r_clean.passed_checks

    r_att = check(_make_attenuation_45pct(True), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "mixshift" not in r_att.passed_checks


def test_contract_skipped_checks_no_dims() -> None:
    df = _make_mixshift_continuous(rate_eff=2.0)[["period", "revenue"]]
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    assert rep.mix_shifts == []
    assert any(sk.check == "simpson_mixshift_overlap_multiplicity" for sk in rep.skipped_checks)


def test_contract_guardrails_include_mixshift_temporal_prompt() -> None:
    rep = check(_make_mixshift_continuous(rate_eff=1.0, w_c_high=0.35, w_t_high=0.60), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert any("BEFORE or AFTER" in g for g in rep.interpretation_guardrails)


def test_contract_next_question_populated_all_three_codes() -> None:
    r1 = check(_make_mixshift_continuous(rate_eff=1.0, w_c_high=0.35, w_t_high=0.60), group="period", metric="revenue", mode="observational", n_permutations=0)
    r2 = check(_make_attenuation_45pct(True), group="period", metric="revenue", mode="observational", n_permutations=0)
    r3 = check(_make_support_gap_df(n_exclusive=20), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert findings_by_code(r1, "MIX_SHIFT_DOMINANT")[0].next_question
    assert findings_by_code(r2, "CONFOUNDING_ATTENUATION")[0].next_question
    assert findings_by_code(r3, "SUPPORT_GAP")[0].next_question


def test_contract_strict_json_serialization_all_codes() -> None:
    for df in (
        _make_mixshift_continuous(rate_eff=1.0, w_c_high=0.35, w_t_high=0.60),
        _make_attenuation_45pct(True),
        _make_support_gap_df(n_exclusive=25),
    ):
        rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
        parsed = assert_strict_report_invariants(rep)
        assert isinstance(parsed["mix_shifts"], list) and len(parsed["mix_shifts"]) >= 1


def test_contract_to_text_verbose_shows_kitagawa_equation() -> None:
    rep = check(_make_support_gap_df(n_exclusive=25), group="period", metric="revenue", mode="observational", n_permutations=0)
    verbose = rep.to_text(verbose=True)
    assert "rate(" in verbose and "mix(" in verbose and "support_gap(" in verbose


def test_contract_to_markdown_includes_breakdown_table_for_mixshift() -> None:
    rep = check(_make_mixshift_continuous(rate_eff=1.0, w_c_high=0.35, w_t_high=0.60), group="period", metric="revenue", mode="observational", n_permutations=0)
    md = rep.to_markdown()
    assert "MIX_SHIFT_DOMINANT" in md
    assert "#### Stratification Breakdown: `tier`" in md
    assert "Kitagawa decomposition:" in md


def test_contract_cli_check_exit_0_on_mixshift_and_support_gap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_support_gap_df(n_exclusive=80, n_common_per_arm=180), tmp_path)
    rc = cli_main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0"])
    assert rc == 0
    assert "SUPPORT_GAP" in capsys.readouterr().out


def test_contract_cli_strict_exit_0_on_warning_mixshift(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    df = _make_mixshift_continuous(rate_eff=2.0, w_c_high=0.40, w_t_high=0.55, base_low=10.0, base_high=60.0)
    p = write_csv_tmp(df, tmp_path)
    rc = cli_main(
        ["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0", "--strict"]
    )
    assert rc == 0
    assert "MIX_SHIFT_DOMINANT" in capsys.readouterr().out


def test_contract_cli_strict_exit_2_on_critical_support_gap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_support_gap_df(n_exclusive=80, n_common_per_arm=180), tmp_path)
    rc = cli_main(
        ["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0", "--strict"]
    )
    assert rc == 2
    assert "SUPPORT_GAP" in capsys.readouterr().out


def test_contract_cli_format_json_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_attenuation_45pct(True), tmp_path)
    assert cli_main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "CONFOUNDING_ATTENUATION" for f in payload["findings"])

    assert cli_main(["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0", "--format", "md"]) == 0
    assert "CONFOUNDING_ATTENUATION" in capsys.readouterr().out


def test_contract_cli_shorthand_routing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_attenuation_45pct(True), tmp_path)
    rc = cli_main([str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0"])
    assert rc == 0
    assert "CONFOUNDING_ATTENUATION" in capsys.readouterr().out


def test_contract_cli_explain_all_three_codes_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    for code in ("MIX_SHIFT_DOMINANT", "CONFOUNDING_ATTENUATION", "SUPPORT_GAP"):
        assert cli_main(["explain", code]) == 0
        assert f"Code: {code}" in capsys.readouterr().out
        assert cli_main(["explain", code, "--format", "json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["code"] == code and doc["probe"] == "mixshift"


def test_contract_cli_list_checks_contains_all_three_codes(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list-checks", "--format", "json"]) == 0
    by_code = {item["code"]: item for item in json.loads(capsys.readouterr().out)}
    for code in ("MIX_SHIFT_DOMINANT", "CONFOUNDING_ATTENUATION", "SUPPORT_GAP"):
        assert by_code[code]["probe"] == "mixshift"


def test_contract_custom_alpha_controls_confounding_attenuation() -> None:
    # Construct dataset with attenuation=45% and overall p in (0.001, 0.05)
    df = _make_mixshift_continuous(rate_eff=0.55, w_c_high=0.40, w_t_high=0.55, base_low=10.0, base_high=13.0, n_per_arm=200, noise_sd=3.8)
    r_loose = check(df, group="period", metric="revenue", alpha=0.05, mode="observational", n_permutations=0)
    r_tight = check(df, group="period", metric="revenue", alpha=0.0001, mode="observational", n_permutations=0)
    assert 0.0001 < r_loose.overall.p_value < 0.05
    assert "CONFOUNDING_ATTENUATION" in finding_codes(r_loose)
    assert "CONFOUNDING_ATTENUATION" not in finding_codes(r_tight)


def test_contract_check_path_matches_dataframe_mixshifts(tmp_path: Path) -> None:
    df = _make_support_gap_df(n_exclusive=25)
    p = write_csv_tmp(df, tmp_path)
    r_df = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    r_p = check(p, group="period", metric="revenue", mode="observational", n_permutations=0)
    b1, b2 = r_df.mix_shifts[0], r_p.mix_shifts[0]
    assert b1.total_delta == pytest.approx(b2.total_delta, abs=1e-12)
    assert b1.rate_effect == pytest.approx(b2.rate_effect, abs=1e-12)
    assert b1.mix_effect == pytest.approx(b2.mix_effect, abs=1e-12)
    assert b1.support_gap_effect == pytest.approx(b2.support_gap_effect, abs=1e-12)
