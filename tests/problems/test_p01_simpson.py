"""Dedicated unit test suite for P01: Simpson's Paradox & Aggregation Reversal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causallint import Severity, check
from causallint.checks.mixshift import compute_mixshift_for_dim
from causallint.checks.simpson import run_simpson_check
from causallint.cli import main as cli_main
from causallint.types import MetricKind, MetricSpec, MixShiftBreakdown, OverallEffect, StratumRow
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)

# ---------------------------------------------------------------------------
# Deterministic synthetic builders (fast, exact, zero randomness unless needed)
# ---------------------------------------------------------------------------


def _binary_block(arm: str, stratum: str, n: int, k: int, dim_col: str = "tier") -> pd.DataFrame:
    arr = np.array([1] * k + [0] * (n - k), dtype=int)
    return pd.DataFrame({"variant": arm, dim_col: stratum, "converted": arr})


def _make_binary_simpson(positive_overall: bool = True, dim_col: str = "tier") -> pd.DataFrame:
    """2-stratum binary Simpson: exact counts with guaranteed reversal."""
    if positive_overall:
        # Control: 400 low (15%=60) + 100 high (55%=55) -> 115/500 = 0.230
        # Treatment: 250 low (10%=25) + 250 high (50%=125) -> 150/500 = 0.300 (+0.070 overall, -0.05 in BOTH strata)
        blocks = [
            _binary_block("control", "low", 400, 60, dim_col),
            _binary_block("control", "high", 100, 55, dim_col),
            _binary_block("treatment", "low", 250, 25, dim_col),
            _binary_block("treatment", "high", 250, 125, dim_col),
        ]
    else:
        # Control: 250 low (10%=25) + 250 high (50%=125) -> 0.300
        # Treatment: 400 low (15%=60) + 100 high (55%=55) -> 0.230 (-0.070 overall, +0.05 in BOTH strata)
        blocks = [
            _binary_block("control", "low", 250, 25, dim_col),
            _binary_block("control", "high", 250, 125, dim_col),
            _binary_block("treatment", "low", 400, 60, dim_col),
            _binary_block("treatment", "high", 100, 55, dim_col),
        ]
    return pd.concat(blocks, ignore_index=True)


def _make_continuous_simpson(
    positive_overall: bool = True,
    n_strata: int = 2,
    dim_col: str = "segment",
    noise_sd: float = 1.5,
    seed: int = 11,
) -> pd.DataFrame:
    """Multi-stratum continuous Simpson where all k strata oppose overall delta."""
    rng = np.random.default_rng(seed)
    rows: list[pd.DataFrame] = []
    within_effect = -3.0 if positive_overall else 3.0
    # Weight schedule: control concentrated in low-base strata, treatment in high-base strata (or vice versa)
    for idx in range(n_strata):
        frac = idx / max(n_strata - 1, 1)
        base = 10.0 + 100.0 * frac
        if positive_overall:
            nc = int(round(80 - 60 * frac))
            nt = int(round(20 + 60 * frac))
        else:
            nc = int(round(20 + 60 * frac))
            nt = int(round(80 - 60 * frac))
        yc = base + rng.normal(0.0, noise_sd, size=nc)
        yt = base + within_effect + rng.normal(0.0, noise_sd, size=nt)
        if noise_sd > 0:
            # Center noise so stratum means are exact
            yc = yc - np.mean(yc) + base
            yt = yt - np.mean(yt) + (base + within_effect)
        label = f"s{idx:02d}"
        rows.append(pd.DataFrame({"variant": "control", dim_col: label, "revenue": yc}))
        rows.append(pd.DataFrame({"variant": "treatment", dim_col: label, "revenue": yt}))
    return pd.concat(rows, ignore_index=True)


def _make_ratio_simpson(positive_overall: bool = True, unequal_denom_only: bool = False) -> pd.DataFrame:
    """Ratio metric orders/visits Simpson reversal."""
    def _blk(arm: str, reg: str, n: int, visits: int, rate: float) -> pd.DataFrame:
        v = np.full(n, visits, dtype=float)
        # Small deterministic variation across rows so SE > 0
        total_o = int(round(n * visits * rate))
        base = total_o // n
        rem = total_o - base * n
        o = np.full(n, float(base))
        o[:rem] += 1.0
        if n >= 4:
            o[0] += 1.0
            o[-1] -= 1.0
        return pd.DataFrame({"variant": arm, "region": reg, "orders": o, "visits": v})

    if unequal_denom_only:
        # Equal row counts (100/100 in both strata), but denominator per row shifts weights
        # Control: low has visits=20 (rate 0.10), high has visits=5 (rate 0.50) -> (200+250)/2500 = 0.18
        # Treatment: low has visits=5 (rate 0.08), high has visits=20 (rate 0.46) -> (40+920)/2500 = 0.384
        return pd.concat(
            [
                _blk("control", "low", 100, 20, 0.10),
                _blk("control", "high", 100, 5, 0.50),
                _blk("treatment", "low", 100, 5, 0.08),
                _blk("treatment", "high", 100, 20, 0.46),
            ],
            ignore_index=True,
        )

    if positive_overall:
        return pd.concat(
            [
                _blk("control", "low", 200, 10, 0.10),
                _blk("control", "high", 50, 10, 0.50),
                _blk("treatment", "low", 125, 10, 0.08),
                _blk("treatment", "high", 125, 10, 0.46),
            ],
            ignore_index=True,
        )
    return pd.concat(
        [
            _blk("control", "low", 125, 10, 0.08),
            _blk("control", "high", 125, 10, 0.46),
            _blk("treatment", "low", 200, 10, 0.10),
            _blk("treatment", "high", 50, 10, 0.50),
        ],
        ignore_index=True,
    )


def _make_partial_simpson(positive_overall: bool = True, clean_warning_only: bool = True) -> pd.DataFrame:
    """3-stratum partial Simpson: ~82% opposing weight, 1 agreeing stratum.

    When clean_warning_only=True, covariate skew is moderate (propensity AUC < 0.72)
    so in observational mode ONLY warning-level findings appear (no CRITICAL).
    """
    rng = np.random.default_rng(23)

    def _blk(arm: str, s: str, n: int, mean: float) -> pd.DataFrame:
        y = rng.normal(mean, 2.0, size=n)
        y = y - np.mean(y) + mean
        return pd.DataFrame({"period": arm, "tier": s, "revenue": y})

    if clean_warning_only:
        # Moderate weight shift: control (150, 70, 30), treatment (90, 130, 30) -> AUC ~ 0.62
        # Base levels: A=10, B=90, C=20
        # If positive_overall: within diffs A=-2.0, B=-2.0, C=+0.5
        # Control mean = (150*10 + 70*90 + 30*20)/250 = 8400/250 = 33.6
        # Treatment mean = (90*8 + 130*88 + 30*20.5)/250 = 12775/250 = 51.1 (+17.5 overall)
        # Opposing strata A+B weight = 0.5*(220/250 + 220/250) = 0.88 >= 0.70, rate_effect < 0
        if positive_overall:
            return pd.concat(
                [
                    _blk("before", "A", 150, 10.0),
                    _blk("before", "B", 70, 90.0),
                    _blk("before", "C", 30, 20.0),
                    _blk("after", "A", 90, 8.0),
                    _blk("after", "B", 130, 88.0),
                    _blk("after", "C", 30, 20.5),
                ],
                ignore_index=True,
            )
        return pd.concat(
            [
                _blk("before", "A", 90, 8.0),
                _blk("before", "B", 130, 88.0),
                _blk("before", "C", 30, 20.5),
                _blk("after", "A", 150, 10.0),
                _blk("after", "B", 70, 90.0),
                _blk("after", "C", 30, 20.0),
            ],
            ignore_index=True,
        )
    return pd.concat(
        [
            _blk("before", "A", 180, 10.0),
            _blk("before", "B", 40, 100.0),
            _blk("before", "C", 30, 30.0),
            _blk("after", "A", 80, 6.0),
            _blk("after", "B", 140, 96.0),
            _blk("after", "C", 30, 31.0),
        ],
        ignore_index=True,
    )


def _make_clean_df(effect: float = 0.0, n_per_arm: int = 200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 2 * n_per_arm
    arm = np.array(["control"] * n_per_arm + ["treatment"] * n_per_arm)
    seg = np.tile(["north", "south"], n // 2)
    is_t = (arm == "treatment").astype(float)
    base = np.where(seg == "north", 20.0, 40.0)
    y = base + effect * is_t + rng.normal(0.0, 3.0, size=n)
    return pd.DataFrame({"variant": arm, "region": seg, "revenue": y})


# ===========================================================================
# GROUP A: True-Positive Detection Regimes (26 tests)
# ===========================================================================


def test_tp_binary_positive_overall_negative_strata() -> None:
    df = _make_binary_simpson(positive_overall=True)
    rep = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].dimension == "tier"
    assert hits[0].details["total_delta"] > 0
    assert hits[0].details["rate_effect"] < 0


def test_tp_binary_negative_overall_positive_strata() -> None:
    df = _make_binary_simpson(positive_overall=False)
    rep = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert hits[0].details["total_delta"] < 0
    assert hits[0].details["rate_effect"] > 0


def test_tp_continuous_positive_overall_negative_strata() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=2)
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["total_delta"] > 0
    assert hits[0].details["rate_effect"] < 0


def test_tp_continuous_negative_overall_positive_strata() -> None:
    df = _make_continuous_simpson(positive_overall=False, n_strata=2)
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert hits[0].details["total_delta"] < 0
    assert hits[0].details["rate_effect"] > 0


def test_tp_ratio_positive_overall_negative_strata() -> None:
    df = _make_ratio_simpson(positive_overall=True)
    rep = check(df, group="variant", num="orders", den="visits", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert rep.metric_spec.kind is MetricKind.RATIO
    assert hits[0].details["total_delta"] > 0
    assert hits[0].details["rate_effect"] < 0


def test_tp_ratio_negative_overall_positive_strata() -> None:
    df = _make_ratio_simpson(positive_overall=False)
    rep = check(df, group="variant", num="orders", den="visits", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert hits[0].details["total_delta"] < 0
    assert hits[0].details["rate_effect"] > 0


def test_tp_ratio_unequal_denominators_driving_reversal() -> None:
    df = _make_ratio_simpson(unequal_denom_only=True)
    rep = check(df, group="variant", num="orders", den="visits", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    # Row counts are 100/100 in both strata, yet ratio weights are 80%/20% vs 20%/80%
    bd = next(b for b in rep.mix_shifts if b.dimension == "region")
    assert all(s.n_control == 100 and s.n_treatment == 100 for s in bd.strata)
    assert hits[0].details["total_delta"] > 0
    assert hits[0].details["rate_effect"] < 0


def test_tp_unit_clustered_continuous_simpson() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=2)
    # Replicate each unit 3 times with distinct unit IDs
    df["user_id"] = [f"u_{i}" for i in range(len(df))]
    df_rep = pd.concat([df, df, df], ignore_index=True)
    rep = check(df_rep, group="variant", metric="revenue", unit="user_id", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert rep.overall.test_name == "cluster_welch_t"


def test_tp_unit_clustered_ratio_simpson() -> None:
    df = _make_ratio_simpson(positive_overall=True)
    df["user_id"] = [f"u_{i}" for i in range(len(df))]
    df_rep = pd.concat([df, df], ignore_index=True)
    rep = check(
        df_rep, group="variant", num="orders", den="visits", unit="user_id", mode="observational", n_permutations=0
    )
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert rep.overall.test_name == "delta_method_ratio"
    assert rep.overall.n_units_control == 250
    assert rep.overall.n_units_treatment == 250


def test_tp_three_strata_full_reversal() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=3)
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert hits[0].details["n_valid_strata"] == 3


def test_tp_four_strata_full_reversal() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=4)
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert hits[0].details["n_valid_strata"] == 4


def test_tp_six_strata_full_reversal() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=6)
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert hits[0].details["n_valid_strata"] == 6


def test_tp_ten_strata_full_reversal() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=10)
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert hits[0].details["n_valid_strata"] == 10


def test_tp_continuous_covariate_quantile_binned_reversal() -> None:
    rng = np.random.default_rng(101)
    # Continuous confounder x (>10 unique -> 4 quantile bins); all 4 bins have >= 15 rows/arm and reverse overall +7.2
    xc = rng.normal(10.0, 2.5, size=300)
    xt = rng.normal(13.2, 2.5, size=300)
    yc = 6.0 * xc + rng.normal(0.0, 6.0, size=300)
    yt = 6.0 * xt - 12.0 + rng.normal(0.0, 6.0, size=300)
    df = pd.DataFrame(
        {
            "period": ["before"] * 300 + ["after"] * 300,
            "score_x": np.concatenate([xc, xt]),
            "outcome": np.concatenate([yc, yt]),
        }
    )
    rep = check(df, group="period", metric="outcome", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert hits[0].dimension == "score_x"
    assert hits[0].details["n_valid_strata"] == 4


def test_tp_boolean_dimension_reversal() -> None:
    df = _make_binary_simpson(positive_overall=True, dim_col="is_vip")
    df["is_vip"] = df["is_vip"] == "high"
    assert pd.api.types.is_bool_dtype(df["is_vip"])
    rep = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    assert hits[0].dimension == "is_vip"


def test_tp_missing_stratum_driven_reversal() -> None:
    df = _make_binary_simpson(positive_overall=True, dim_col="tier")
    df["tier"] = df["tier"].replace({"low": np.nan})
    # Pass dims=["tier"] because detect_candidate_dimensions skips 1-non-null + NaN columns
    rep = check(df, group="variant", metric="converted", dims=["tier"], mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert len(hits) == 1
    strata_names = {s["stratum"] for s in hits[0].details["strata"]}
    assert "(missing)" in strata_names
    assert "high" in strata_names


def test_tp_partial_simpson_high_opposing_weight_share() -> None:
    df = _make_partial_simpson(positive_overall=True, clean_warning_only=True)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "PARTIAL_SIMPSON" in codes
    assert "SIMPSON_REVERSAL" not in codes
    hit = findings_by_code(rep, "PARTIAL_SIMPSON")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["opposing_weight_share"] >= 0.70
    assert hit.details["n_opposing_strata"] == 2
    assert hit.details["n_valid_strata"] == 3


def test_tp_partial_simpson_via_large_rate_effect_over_1_5_se() -> None:
    """Trigger PARTIAL_SIMPSON via the second branch: opposing_weight_share < 0.70 but |rate_effect| > 1.5 * se."""
    bd = MixShiftBreakdown(
        dimension="region",
        total_delta=1.0,
        rate_effect=-2.0,
        mix_effect=3.0,
        support_gap_effect=0.0,
        mix_share_pct=300.0,
        standardized_diff=-2.0,
        attenuation_pct=None,
        strata=[
            StratumRow("A", 100, 100, 0.55, 0.55, 10.0, 5.0, -5.0),
            StratumRow("B", 100, 100, 0.45, 0.45, 20.0, 21.6667, 1.6667),
        ],
    )
    overall = OverallEffect("c", "t", 200, 200, 14.5, 15.5, 1.0, 0.069, 0.5, 0.04, 0.02, 1.98, "welch_t")
    findings = run_simpson_check([bd], overall, min_stratum_n=10)
    assert len(findings) == 1
    assert findings[0].code == "PARTIAL_SIMPSON"
    assert findings[0].details["opposing_weight_share"] == pytest.approx(0.55, abs=1e-9)


def test_tp_partial_simpson_four_strata_three_oppose() -> None:
    rng = np.random.default_rng(31)

    def _blk(arm: str, s: str, n: int, mean: float) -> pd.DataFrame:
        y = rng.normal(mean, 1.0, size=n)
        y = y - np.mean(y) + mean
        return pd.DataFrame({"period": arm, "tier": s, "y": y})

    df = pd.concat(
        [
            _blk("before", "S1", 120, 10.0),
            _blk("before", "S2", 80, 40.0),
            _blk("before", "S3", 40, 100.0),
            _blk("before", "S4", 20, 25.0),
            _blk("after", "S1", 60, 7.0),
            _blk("after", "S2", 60, 37.0),
            _blk("after", "S3", 120, 97.0),
            _blk("after", "S4", 20, 26.0),
        ],
        ignore_index=True,
    )
    rep = check(df, group="period", metric="y", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "PARTIAL_SIMPSON")
    assert len(hits) == 1
    assert hits[0].details["n_opposing_strata"] == 3
    assert hits[0].details["n_valid_strata"] == 4


def test_tp_partial_simpson_negative_overall_positive_majority() -> None:
    df = _make_partial_simpson(positive_overall=False, clean_warning_only=True)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "PARTIAL_SIMPSON")
    assert len(hits) == 1
    assert hits[0].details["total_delta"] < 0
    assert hits[0].details["rate_effect"] > 0


def test_tp_multi_dimension_both_reversing() -> None:
    df = _make_binary_simpson(positive_overall=True, dim_col="tier")
    # Second independent-named copy with distinct labels also reversing
    df["channel"] = np.where(df["tier"] == "high", "direct", "organic")
    rep = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    hits = findings_by_code(rep, "SIMPSON_REVERSAL")
    assert {h.dimension for h in hits} == {"tier", "channel"}


def test_tp_multi_dimension_one_full_one_partial_one_clean() -> None:
    rng = np.random.default_rng(55)
    df = _make_partial_simpson(positive_overall=True, clean_warning_only=False)
    # Add a clean unconfounded dimension
    df["noise_dim"] = np.tile(["X", "Y"], len(df) // 2)
    # Add a dimension that collapses A and C into "low" and keeps B as "high" (2 strata, both reverse!)
    # Wait: make C mean drop slightly or build explicit 2-stratum full reversal on dim_full:
    # Let's check: in df, A has before(180, 10) vs after(80, 6); C has before(30, 30) vs after(30, 31)
    # Combined A+C: before=(180*10+30*30)/210=12.86, after=(80*6+30*31)/110=12.818 (slightly negative!)
    # And B: before=100, after=96 (negative!) -> dim_full reverses in BOTH strata!
    df["dim_full"] = np.where(df["tier"] == "B", "high", "low")
    # Add tiny jitter to noise_dim check
    assert len(rng.random(2)) == 2
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    full_dims = {f.dimension for f in findings_by_code(rep, "SIMPSON_REVERSAL")}
    partial_dims = {f.dimension for f in findings_by_code(rep, "PARTIAL_SIMPSON")}
    assert "dim_full" in full_dims
    assert "tier" in partial_dims
    assert "noise_dim" not in full_dims and "noise_dim" not in partial_dims


def test_tp_asymmetric_arm_sizes_observational_reversal() -> None:
    # Control n=200 (180 low, 20 high), Treatment n=600 (150 low, 450 high) -> 25/75 arm split
    df = pd.concat(
        [
            _binary_block("before", "low", 180, 27),
            _binary_block("before", "high", 20, 12),
            _binary_block("after", "low", 150, 15),
            _binary_block("after", "high", 450, 225),
        ],
        ignore_index=True,
    )
    rep = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert "SRM_DETECTED" not in finding_codes(rep)


def test_tp_zero_variance_deterministic_strata_reversal() -> None:
    """Exact zero within-stratum variance (se_ref == 0 when arms constant? No, overall se > 0, or direct se=0)."""
    bd = MixShiftBreakdown(
        dimension="tier",
        total_delta=2.0,
        rate_effect=-1.0,
        mix_effect=3.0,
        support_gap_effect=0.0,
        mix_share_pct=150.0,
        standardized_diff=-1.0,
        attenuation_pct=None,
        strata=[
            StratumRow("low", 50, 25, 0.67, 0.33, 10.0, 9.0, -1.0),
            StratumRow("high", 25, 50, 0.33, 0.67, 30.0, 29.0, -1.0),
        ],
    )
    overall = OverallEffect("c", "t", 75, 75, 16.6, 18.6, 2.0, 0.12, 0.0, 1.0, 2.0, 2.0, "welch_t")
    findings = run_simpson_check([bd], overall, min_stratum_n=10)
    assert len(findings) == 1
    assert findings[0].code == "SIMPSON_REVERSAL"


def test_tp_overall_borderline_p_between_0_05_and_0_10_still_detected() -> None:
    bd = MixShiftBreakdown(
        dimension="tier",
        total_delta=0.8,
        rate_effect=-0.4,
        mix_effect=1.2,
        support_gap_effect=0.0,
        mix_share_pct=150.0,
        standardized_diff=-0.4,
        attenuation_pct=None,
        strata=[
            StratumRow("low", 50, 30, 0.625, 0.375, 10.0, 9.6, -0.4),
            StratumRow("high", 30, 50, 0.375, 0.625, 20.0, 19.6, -0.4),
        ],
    )
    overall = OverallEffect("c", "t", 80, 80, 13.75, 14.55, 0.8, 0.058, 0.45, 0.08, -0.1, 1.7, "welch_t")
    findings = run_simpson_check([bd], overall, min_stratum_n=10)
    assert len(findings) == 1
    assert findings[0].code == "SIMPSON_REVERSAL"


def test_tp_overall_p_ge_0_10_but_se_guard_triggered() -> None:
    """When p >= 0.10, overall_meaningful still passes if |total_delta| > 0.5*se and |rate_effect| > se."""
    bd = MixShiftBreakdown(
        dimension="tier",
        total_delta=0.6,
        rate_effect=-1.2,
        mix_effect=1.8,
        support_gap_effect=0.0,
        mix_share_pct=300.0,
        standardized_diff=-1.2,
        attenuation_pct=None,
        strata=[
            StratumRow("low", 50, 30, 0.625, 0.375, 10.0, 8.8, -1.2),
            StratumRow("high", 30, 50, 0.375, 0.625, 20.0, 18.8, -1.2),
        ],
    )
    overall = OverallEffect("c", "t", 80, 80, 13.75, 14.35, 0.6, 0.044, 1.0, 0.55, -1.4, 2.6, "welch_t")
    findings = run_simpson_check([bd], overall, min_stratum_n=10)
    assert len(findings) == 1
    assert findings[0].code == "SIMPSON_REVERSAL"


# ===========================================================================
# GROUP B: True-Negative & Boundary Anti-False-Positive Regimes (22 tests)
# ===========================================================================


def test_tn_clean_null_ab_no_simpson() -> None:
    df = _make_clean_df(effect=0.0)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "SIMPSON_REVERSAL" not in codes
    assert "PARTIAL_SIMPSON" not in codes


def test_tn_clean_positive_lift_no_simpson() -> None:
    df = _make_clean_df(effect=4.0)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "SIMPSON_REVERSAL" not in codes
    assert "PARTIAL_SIMPSON" not in codes


def test_tn_clean_negative_lift_no_simpson() -> None:
    df = _make_clean_df(effect=-4.0)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "SIMPSON_REVERSAL" not in codes
    assert "PARTIAL_SIMPSON" not in codes


def test_tn_clean_ratio_metric_no_simpson() -> None:
    df = pd.DataFrame(
        {
            "variant": ["control"] * 100 + ["treatment"] * 100,
            "region": ["A", "B"] * 100,
            "orders": ([1, 3] * 50) + ([2, 4] * 50),
            "visits": [10] * 200,
        }
    )
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "SIMPSON_REVERSAL" not in codes
    assert "PARTIAL_SIMPSON" not in codes


def test_tn_confounding_attenuation_same_sign_no_simpson() -> None:
    # Mix shift inflates lift from +2 to +10, but both strata are still positive (+2)
    df = pd.DataFrame(
        {
            "period": ["before"] * 200 + ["after"] * 200,
            "tier": ["low"] * 150 + ["high"] * 50 + ["low"] * 70 + ["high"] * 130,
            "y": [10.0] * 150 + [30.0] * 50 + [12.0] * 70 + [32.0] * 130,
        }
    )
    rep = check(df, group="period", metric="y", mode="observational", n_permutations=0)
    codes = finding_codes(rep)
    assert "MIX_SHIFT_DOMINANT" in codes
    assert "SIMPSON_REVERSAL" not in codes
    assert "PARTIAL_SIMPSON" not in codes


def test_tn_heterogeneous_effects_same_sign_no_simpson() -> None:
    rng = np.random.default_rng(13)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 200 + ["treatment"] * 200,
            "seg": ["A"] * 100 + ["B"] * 100 + ["A"] * 100 + ["B"] * 100,
            "y": np.concatenate(
                [
                    rng.normal(10.0, 2.0, 100),
                    rng.normal(10.0, 2.0, 100),
                    rng.normal(11.5, 2.0, 100),
                    rng.normal(22.0, 2.0, 100),
                ]
            ),
        }
    )
    rep = check(df, group="variant", metric="y", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "SIMPSON_REVERSAL" not in codes
    assert "PARTIAL_SIMPSON" not in codes


def test_tn_zero_overall_delta_no_simpson() -> None:
    bd = MixShiftBreakdown(
        dimension="tier",
        total_delta=0.0,
        rate_effect=-2.0,
        mix_effect=2.0,
        support_gap_effect=0.0,
        mix_share_pct=None,
        standardized_diff=-2.0,
        attenuation_pct=None,
        strata=[
            StratumRow("low", 50, 30, 0.625, 0.375, 10.0, 8.0, -2.0),
            StratumRow("high", 30, 50, 0.375, 0.625, 18.0, 16.0, -2.0),
        ],
    )
    overall = OverallEffect("c", "t", 80, 80, 13.0, 13.0, 0.0, 0.0, 0.5, 1.0, -1.0, 1.0, "welch_t")
    assert run_simpson_check([bd], overall) == []


def test_tn_tiny_noise_overall_not_meaningful_guarded() -> None:
    bd = MixShiftBreakdown(
        dimension="tier",
        total_delta=0.1,
        rate_effect=-0.2,
        mix_effect=0.3,
        support_gap_effect=0.0,
        mix_share_pct=300.0,
        standardized_diff=-0.2,
        attenuation_pct=None,
        strata=[
            StratumRow("low", 50, 50, 0.5, 0.5, 10.0, 9.8, -0.2),
            StratumRow("high", 50, 50, 0.5, 0.5, 20.0, 19.8, -0.2),
        ],
    )
    overall = OverallEffect("c", "t", 100, 100, 15.0, 15.1, 0.1, 0.0067, 1.0, 0.92, -1.9, 2.1, "welch_t")
    assert run_simpson_check([bd], overall) == []


def test_tn_partial_just_below_70pct_and_small_rate_effect() -> None:
    bd = MixShiftBreakdown(
        dimension="tier",
        total_delta=1.0,
        rate_effect=-0.5,
        mix_effect=1.5,
        support_gap_effect=0.0,
        mix_share_pct=150.0,
        standardized_diff=-0.5,
        attenuation_pct=None,
        strata=[
            StratumRow("low", 65, 65, 0.65, 0.65, 10.0, 9.0, -1.0),
            StratumRow("high", 35, 35, 0.35, 0.35, 20.0, 20.43, 0.43),
        ],
    )
    # opposing_weight_share = 0.65 < 0.70 and |rate_effect|=0.5 <= 1.5*0.5=0.75
    overall = OverallEffect("c", "t", 100, 100, 13.5, 14.5, 1.0, 0.074, 0.5, 0.04, 0.02, 1.98, "welch_t")
    assert run_simpson_check([bd], overall) == []


def test_tn_opposing_strata_but_rate_effect_does_not_flip() -> None:
    bd = MixShiftBreakdown(
        dimension="tier",
        total_delta=2.0,
        rate_effect=0.5,  # Same sign as total_delta!
        mix_effect=1.5,
        support_gap_effect=0.0,
        mix_share_pct=75.0,
        standardized_diff=0.5,
        attenuation_pct=75.0,
        strata=[
            StratumRow("A", 80, 80, 0.8, 0.8, 10.0, 9.5, -0.5),
            StratumRow("B", 20, 20, 0.2, 0.2, 20.0, 24.5, 4.5),
        ],
    )
    overall = OverallEffect("c", "t", 100, 100, 12.0, 14.0, 2.0, 0.167, 0.5, 0.001, 1.0, 3.0, "welch_t")
    assert run_simpson_check([bd], overall) == []


def test_tn_single_valid_stratum_skipped() -> None:
    bd = MixShiftBreakdown(
        dimension="tier",
        total_delta=2.0,
        rate_effect=-1.0,
        mix_effect=3.0,
        support_gap_effect=0.0,
        mix_share_pct=150.0,
        standardized_diff=-1.0,
        attenuation_pct=None,
        strata=[
            StratumRow("big", 100, 100, 0.95, 0.95, 10.0, 9.0, -1.0),
            StratumRow("tiny", 5, 5, 0.05, 0.05, 30.0, 29.0, -1.0),
        ],
    )
    overall = OverallEffect("c", "t", 105, 105, 11.0, 13.0, 2.0, 0.18, 0.4, 0.001, 1.2, 2.8, "welch_t")
    assert run_simpson_check([bd], overall, min_stratum_n=10) == []


def test_tn_min_stratum_n_cutoff_excludes_small_strata() -> None:
    df = _make_binary_simpson(positive_overall=True)
    # Smallest cell in _make_binary_simpson is n=100; raising min_stratum_n to 120 excludes "high"
    rep = check(df, group="variant", metric="converted", min_stratum_n=120, mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" not in finding_codes(rep)
    assert "PARTIAL_SIMPSON" not in finding_codes(rep)


def test_tn_merged_other_stratum_excluded_from_valid() -> None:
    bd = MixShiftBreakdown(
        dimension="tier",
        total_delta=2.0,
        rate_effect=-1.0,
        mix_effect=3.0,
        support_gap_effect=0.0,
        mix_share_pct=150.0,
        standardized_diff=-1.0,
        attenuation_pct=None,
        strata=[
            StratumRow("main", 80, 80, 0.8, 0.8, 10.0, 9.0, -1.0, is_merged_other=False),
            StratumRow("__OTHER__", 20, 20, 0.2, 0.2, 30.0, 29.0, -1.0, is_merged_other=True),
        ],
    )
    overall = OverallEffect("c", "t", 100, 100, 14.0, 16.0, 2.0, 0.14, 0.4, 0.001, 1.2, 2.8, "welch_t")
    assert run_simpson_check([bd], overall, min_stratum_n=10) == []


def test_tn_zero_support_stratum_excluded_from_valid() -> None:
    bd = MixShiftBreakdown(
        dimension="tier",
        total_delta=2.0,
        rate_effect=-1.0,
        mix_effect=0.0,
        support_gap_effect=3.0,
        mix_share_pct=0.0,
        standardized_diff=-1.0,
        attenuation_pct=None,
        strata=[
            StratumRow("common", 80, 80, 1.0, 0.8, 10.0, 9.0, -1.0, is_zero_support=False),
            StratumRow("trt_only", 0, 20, 0.0, 0.2, None, 30.0, None, is_zero_support=True),
        ],
    )
    overall = OverallEffect("c", "t", 80, 100, 10.0, 12.0, 2.0, 0.2, 0.4, 0.001, 1.2, 2.8, "welch_t")
    assert run_simpson_check([bd], overall, min_stratum_n=10) == []


def test_tn_post_treatment_exclusion_suppresses_simpson() -> None:
    df = _make_binary_simpson(positive_overall=True)
    rep = check(
        df,
        group="variant",
        metric="converted",
        post_treatment=["tier"],
        mode="observational",
        n_permutations=0,
    )
    assert "SIMPSON_REVERSAL" not in finding_codes(rep)
    assert "BAD_CONTROL_RISK" in finding_codes(rep)


def test_tn_explicit_dims_omitting_confounder_no_simpson() -> None:
    df = _make_binary_simpson(positive_overall=True)
    df["clean_dim"] = np.tile(["east", "west"], len(df) // 2)
    rep = check(
        df, group="variant", metric="converted", dims=["clean_dim"], mode="observational", n_permutations=0
    )
    assert "SIMPSON_REVERSAL" not in finding_codes(rep)
    assert [b.dimension for b in rep.mix_shifts] == ["clean_dim"]


def test_tn_high_cardinality_id_column_skipped() -> None:
    df = _make_clean_df(effect=1.0)
    df["order_id"] = [f"ord_{i:05d}" for i in range(len(df))]
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert all(b.dimension != "order_id" for b in rep.mix_shifts)
    assert "SIMPSON_REVERSAL" not in finding_codes(rep)


def test_tn_monotonic_row_index_column_skipped() -> None:
    df = _make_clean_df(effect=1.0)
    df["row_num"] = np.arange(len(df))
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert all(b.dimension != "row_num" for b in rep.mix_shifts)


def test_tn_constant_dimension_skipped() -> None:
    df = _make_clean_df(effect=2.0)
    df["const_col"] = "only_one"
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert all(b.dimension != "const_col" for b in rep.mix_shifts)
    assert "SIMPSON_REVERSAL" not in finding_codes(rep)


def test_tn_zero_effect_in_one_stratum_not_full_simpson() -> None:
    bd = MixShiftBreakdown(
        dimension="tier",
        total_delta=3.0,
        rate_effect=-0.5,
        mix_effect=3.5,
        support_gap_effect=0.0,
        mix_share_pct=116.7,
        standardized_diff=-0.5,
        attenuation_pct=None,
        strata=[
            StratumRow("A", 50, 50, 0.5, 0.5, 10.0, 9.0, -1.0),
            StratumRow("B", 50, 50, 0.5, 0.5, 30.0, 30.0, 0.0),
        ],
    )
    overall = OverallEffect("c", "t", 100, 100, 20.0, 23.0, 3.0, 0.15, 0.5, 0.001, 2.0, 4.0, "welch_t")
    findings = run_simpson_check([bd], overall)
    assert all(f.code != "SIMPSON_REVERSAL" for f in findings)


def test_tn_observational_vs_ab_mode_both_clean_on_unconfounded() -> None:
    df = _make_clean_df(effect=2.5)
    for m in ("ab", "observational"):
        rep = check(df, group="variant", metric="revenue", mode=m, n_permutations=0)
        assert "SIMPSON_REVERSAL" not in finding_codes(rep)
        assert "PARTIAL_SIMPSON" not in finding_codes(rep)


def test_tn_tiny_sample_below_min_stratum_n_default() -> None:
    # 8 rows per stratum per arm (< default min_stratum_n=10)
    df = pd.concat(
        [
            _binary_block("control", "low", 8, 2),
            _binary_block("control", "high", 2, 2),
            _binary_block("treatment", "low", 2, 0),
            _binary_block("treatment", "high", 8, 6),
        ],
        ignore_index=True,
    )
    rep = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" not in finding_codes(rep)
    assert "PARTIAL_SIMPSON" not in finding_codes(rep)


# ===========================================================================
# GROUP C: Mathematical Invariants & Exact Numerical Checks (21 tests)
# ===========================================================================


def test_inv_swap_control_treatment_preserves_simpson_and_flips_signs() -> None:
    df = _make_binary_simpson(positive_overall=True)
    r1 = check(
        df, group="variant", metric="converted", control="control", treatment="treatment", mode="observational", n_permutations=0
    )
    r2 = check(
        df, group="variant", metric="converted", control="treatment", treatment="control", mode="observational", n_permutations=0
    )
    f1 = findings_by_code(r1, "SIMPSON_REVERSAL")[0]
    f2 = findings_by_code(r2, "SIMPSON_REVERSAL")[0]
    assert f2.details["total_delta"] == pytest.approx(-f1.details["total_delta"], abs=1e-12)
    assert f2.details["rate_effect"] == pytest.approx(-f1.details["rate_effect"], abs=1e-12)
    assert f2.details["mix_effect"] == pytest.approx(-f1.details["mix_effect"], abs=1e-12)
    s1 = {s["stratum"]: s["abs_diff"] for s in f1.details["strata"]}
    s2 = {s["stratum"]: s["abs_diff"] for s in f2.details["strata"]}
    for k in s1:
        assert s2[k] == pytest.approx(-s1[k], abs=1e-12)


def test_inv_swap_control_treatment_preserves_partial_simpson() -> None:
    df = _make_partial_simpson(positive_overall=True, clean_warning_only=True)
    r1 = check(
        df, group="period", metric="revenue", control="before", treatment="after", mode="observational", n_permutations=0
    )
    r2 = check(
        df, group="period", metric="revenue", control="after", treatment="before", mode="observational", n_permutations=0
    )
    f1 = findings_by_code(r1, "PARTIAL_SIMPSON")[0]
    f2 = findings_by_code(r2, "PARTIAL_SIMPSON")[0]
    assert f2.details["opposing_weight_share"] == pytest.approx(f1.details["opposing_weight_share"], abs=1e-12)
    assert f2.details["total_delta"] == pytest.approx(-f1.details["total_delta"], abs=1e-12)


def test_inv_positive_scale_invariance_continuous() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=3)
    df_scaled = df.copy()
    k = 7.5
    df_scaled["revenue"] = df_scaled["revenue"] * k
    r1 = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    r2 = check(df_scaled, group="variant", metric="revenue", mode="observational", n_permutations=0)
    f1 = findings_by_code(r1, "SIMPSON_REVERSAL")[0]
    f2 = findings_by_code(r2, "SIMPSON_REVERSAL")[0]
    assert f2.details["total_delta"] == pytest.approx(k * f1.details["total_delta"], abs=1e-9)
    assert f2.details["rate_effect"] == pytest.approx(k * f1.details["rate_effect"], abs=1e-9)
    assert f2.details["mix_effect"] == pytest.approx(k * f1.details["mix_effect"], abs=1e-9)


def test_inv_negative_scale_flips_signs_preserves_simpson() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=2)
    df_neg = df.copy()
    df_neg["revenue"] = -3.0 * df_neg["revenue"]
    r1 = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    r2 = check(df_neg, group="variant", metric="revenue", mode="observational", n_permutations=0)
    f1 = findings_by_code(r1, "SIMPSON_REVERSAL")[0]
    f2 = findings_by_code(r2, "SIMPSON_REVERSAL")[0]
    assert f2.details["total_delta"] == pytest.approx(-3.0 * f1.details["total_delta"], abs=1e-9)
    assert f2.details["rate_effect"] == pytest.approx(-3.0 * f1.details["rate_effect"], abs=1e-9)


def test_inv_additive_shift_invariance_continuous() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=3)
    df_shifted = df.copy()
    df_shifted["revenue"] = df_shifted["revenue"] + 1000.0
    r1 = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    r2 = check(df_shifted, group="variant", metric="revenue", mode="observational", n_permutations=0)
    f1 = findings_by_code(r1, "SIMPSON_REVERSAL")[0]
    f2 = findings_by_code(r2, "SIMPSON_REVERSAL")[0]
    assert f2.details["total_delta"] == pytest.approx(f1.details["total_delta"], abs=1e-9)
    assert f2.details["rate_effect"] == pytest.approx(f1.details["rate_effect"], abs=1e-9)
    assert f2.details["mix_effect"] == pytest.approx(f1.details["mix_effect"], abs=1e-9)


def test_inv_ratio_numerator_scaling_invariance() -> None:
    df = _make_ratio_simpson(positive_overall=True)
    df_s = df.copy()
    df_s["orders"] = df_s["orders"] * 10.0
    r1 = check(df, group="variant", num="orders", den="visits", mode="observational", n_permutations=0)
    r2 = check(df_s, group="variant", num="orders", den="visits", mode="observational", n_permutations=0)
    f1 = findings_by_code(r1, "SIMPSON_REVERSAL")[0]
    f2 = findings_by_code(r2, "SIMPSON_REVERSAL")[0]
    assert f2.details["total_delta"] == pytest.approx(10.0 * f1.details["total_delta"], abs=1e-9)
    assert f2.details["rate_effect"] == pytest.approx(10.0 * f1.details["rate_effect"], abs=1e-9)


def test_inv_ratio_denominator_scaling_invariance() -> None:
    df = _make_ratio_simpson(positive_overall=True)
    df_s = df.copy()
    df_s["visits"] = df_s["visits"] * 5.0
    r1 = check(df, group="variant", num="orders", den="visits", mode="observational", n_permutations=0)
    r2 = check(df_s, group="variant", num="orders", den="visits", mode="observational", n_permutations=0)
    f1 = findings_by_code(r1, "SIMPSON_REVERSAL")[0]
    f2 = findings_by_code(r2, "SIMPSON_REVERSAL")[0]
    assert f2.details["total_delta"] == pytest.approx(f1.details["total_delta"] / 5.0, abs=1e-9)
    assert f2.details["rate_effect"] == pytest.approx(f1.details["rate_effect"] / 5.0, abs=1e-9)


def test_inv_kitagawa_additivity_exact_under_simpson_mean() -> None:
    df = _make_binary_simpson(positive_overall=True)
    rep = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    bd = next(b for b in rep.mix_shifts if b.dimension == "tier")
    assert abs((bd.rate_effect + bd.mix_effect + bd.support_gap_effect) - bd.total_delta) < 1e-12


def test_inv_kitagawa_additivity_exact_under_simpson_ratio() -> None:
    df = _make_ratio_simpson(positive_overall=True)
    rep = check(df, group="variant", num="orders", den="visits", mode="observational", n_permutations=0)
    bd = next(b for b in rep.mix_shifts if b.dimension == "region")
    assert abs((bd.rate_effect + bd.mix_effect + bd.support_gap_effect) - bd.total_delta) < 1e-12


def test_inv_mix_effect_dominates_and_opposes_rate_in_simpson() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=4)
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "SIMPSON_REVERSAL")[0]
    assert np.sign(f.details["mix_effect"]) == np.sign(f.details["total_delta"])
    assert np.sign(f.details["mix_effect"]) == -np.sign(f.details["rate_effect"])
    assert abs(f.details["mix_effect"]) > abs(f.details["rate_effect"])


def test_inv_opposing_weight_share_equals_one_for_full_simpson() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=5)
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "SIMPSON_REVERSAL")[0]
    assert f.details["opposing_weight_share"] == pytest.approx(1.0, abs=1e-12)


def test_inv_opposing_weight_share_bounded_zero_one_partial() -> None:
    df = _make_partial_simpson(positive_overall=True, clean_warning_only=True)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "PARTIAL_SIMPSON")[0]
    assert 0.0 < f.details["opposing_weight_share"] < 1.0


def test_inv_row_order_permutation_invariance() -> None:
    df = _make_binary_simpson(positive_overall=True)
    df_perm = df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    r1 = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    r2 = check(df_perm, group="variant", metric="converted", mode="observational", n_permutations=0)
    f1 = findings_by_code(r1, "SIMPSON_REVERSAL")[0]
    f2 = findings_by_code(r2, "SIMPSON_REVERSAL")[0]
    assert f1.details["total_delta"] == pytest.approx(f2.details["total_delta"], abs=1e-12)
    assert f1.details["rate_effect"] == pytest.approx(f2.details["rate_effect"], abs=1e-12)
    assert f1.details["mix_effect"] == pytest.approx(f2.details["mix_effect"], abs=1e-12)


def test_inv_determinism_repeated_runs() -> None:
    df = _make_binary_simpson(positive_overall=True)
    j1 = check(df, group="variant", metric="converted", mode="observational", n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="converted", mode="observational", n_permutations=0).to_json()
    assert j1 == j2


def test_inv_exact_numerical_values_berkeley_style_2x2() -> None:
    # Control: low(400, 0.15), high(100, 0.55) -> overall = 0.23; wc=(0.8, 0.2)
    # Treatment: low(250, 0.10), high(250, 0.50) -> overall = 0.30; wt=(0.5, 0.5)
    # total_delta = +0.07
    # rate_effect = 0.65*(-0.05) + 0.35*(-0.05) = -0.05
    # mix_effect = 0.125*(0.5 - 0.8) + 0.525*(0.5 - 0.2) = -0.0375 + 0.1575 = +0.12
    df = _make_binary_simpson(positive_overall=True)
    rep = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "SIMPSON_REVERSAL")[0]
    assert f.details["total_delta"] == pytest.approx(0.07, abs=1e-12)
    assert f.details["rate_effect"] == pytest.approx(-0.05, abs=1e-12)
    assert f.details["mix_effect"] == pytest.approx(0.12, abs=1e-12)


def test_inv_full_simpson_details_schema_and_types() -> None:
    df = _make_binary_simpson(positive_overall=True)
    rep = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "SIMPSON_REVERSAL")[0].details
    assert set(d.keys()) == {
        "total_delta",
        "rate_effect",
        "mix_effect",
        "n_valid_strata",
        "opposing_weight_share",
        "strata",
    }
    assert isinstance(d["n_valid_strata"], int)
    assert isinstance(d["strata"], list) and len(d["strata"]) == 2
    expected_s_keys = {
        "stratum",
        "n_control",
        "n_treatment",
        "control_value",
        "treatment_value",
        "abs_diff",
        "weight_control",
        "weight_treatment",
    }
    for row in d["strata"]:
        assert set(row.keys()) == expected_s_keys


def test_inv_partial_simpson_details_schema_and_types() -> None:
    df = _make_partial_simpson(positive_overall=True, clean_warning_only=True)
    rep = check(df, group="period", metric="revenue", mode="observational", n_permutations=0)
    d = findings_by_code(rep, "PARTIAL_SIMPSON")[0].details
    assert set(d.keys()) == {
        "total_delta",
        "rate_effect",
        "mix_effect",
        "opposing_weight_share",
        "n_opposing_strata",
        "n_valid_strata",
    }
    assert isinstance(d["n_opposing_strata"], int)
    assert isinstance(d["n_valid_strata"], int)
    assert isinstance(d["opposing_weight_share"], float)


def test_inv_mix_effect_monotonic_in_weight_imbalance() -> None:
    mix_effects: list[float] = []
    reversals: list[bool] = []
    for n_high_t in (100, 150, 200, 250):
        n_low_t = 500 - n_high_t
        df = pd.concat(
            [
                _binary_block("control", "low", 400, 60),
                _binary_block("control", "high", 100, 55),
                _binary_block("treatment", "low", n_low_t, int(round(0.10 * n_low_t))),
                _binary_block("treatment", "high", n_high_t, int(round(0.50 * n_high_t))),
            ],
            ignore_index=True,
        )
        rep = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
        bd = next(b for b in rep.mix_shifts if b.dimension == "tier")
        mix_effects.append(bd.mix_effect)
        reversals.append("SIMPSON_REVERSAL" in finding_codes(rep))
    assert mix_effects == sorted(mix_effects)
    assert mix_effects[-1] > mix_effects[0]
    assert reversals[0] is False and reversals[-1] is True


def test_inv_rate_effect_weighted_average_of_stratum_diffs() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=4)
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    bd = next(b for b in rep.mix_shifts if b.dimension == "segment")
    recomputed = sum(0.5 * (s.weight_control + s.weight_treatment) * s.abs_diff for s in bd.strata if s.abs_diff is not None)
    assert bd.rate_effect == pytest.approx(recomputed, abs=1e-12)


def test_inv_stratum_weights_sum_to_one() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=5)
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    bd = next(b for b in rep.mix_shifts if b.dimension == "segment")
    assert sum(s.weight_control for s in bd.strata) == pytest.approx(1.0, abs=1e-12)
    assert sum(s.weight_treatment for s in bd.strata) == pytest.approx(1.0, abs=1e-12)


def test_inv_sample_duplication_preserves_point_estimates() -> None:
    df = _make_binary_simpson(positive_overall=True)
    df2 = pd.concat([df, df], ignore_index=True)
    r1 = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    r2 = check(df2, group="variant", metric="converted", mode="observational", n_permutations=0)
    f1 = findings_by_code(r1, "SIMPSON_REVERSAL")[0]
    f2 = findings_by_code(r2, "SIMPSON_REVERSAL")[0]
    assert f2.details["total_delta"] == pytest.approx(f1.details["total_delta"], abs=1e-12)
    assert f2.details["rate_effect"] == pytest.approx(f1.details["rate_effect"], abs=1e-12)


# ===========================================================================
# GROUP D: Dirty / Hostile Data Resilience (20 tests)
# ===========================================================================


def test_dirty_nan_in_group_column_dropped_cleanly() -> None:
    df = _make_binary_simpson(positive_overall=True)
    extra = pd.DataFrame({"variant": [np.nan, None, np.nan], "tier": ["low", "high", "low"], "converted": [1, 0, 1]})
    rep = check(pd.concat([df, extra], ignore_index=True), group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert rep.overall.n_control == 500
    assert rep.overall.n_treatment == 500


def test_dirty_nan_in_metric_column_handled() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=2)
    df.loc[[0, 1, 2, len(df) - 1], "revenue"] = np.nan
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)


def test_dirty_nan_in_dimension_creates_missing_stratum() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=3)
    df.loc[df["segment"] == "s00", "segment"] = np.nan
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    bd = next(b for b in rep.mix_shifts if b.dimension == "segment")
    assert any(s.stratum == "(missing)" for s in bd.strata)


def test_dirty_nan_in_ratio_num_and_den() -> None:
    df = _make_ratio_simpson(positive_overall=True)
    df.loc[[0, 1], "orders"] = np.nan
    df.loc[[2, 3], "visits"] = np.nan
    rep = check(df, group="variant", num="orders", den="visits", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)


def test_dirty_inf_and_neg_inf_in_metric_coerced_to_nan() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=2)
    df.loc[0, "revenue"] = np.inf
    df.loc[1, "revenue"] = -np.inf
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert any("infinite" in w.lower() for w in rep.warnings_meta)
    assert_strict_report_invariants(rep)


def test_dirty_inf_in_continuous_dimension_no_runtime_warning() -> None:
    rng = np.random.default_rng(77)
    xc = rng.normal(10.0, 2.5, size=250)
    xt = rng.normal(14.0, 2.5, size=250)
    yc = 6.0 * xc + rng.normal(0.0, 6.0, size=250)
    yt = 6.0 * xt - 12.0 + rng.normal(0.0, 6.0, size=250)
    xc[0] = np.inf
    xt[0] = -np.inf
    df = pd.DataFrame(
        {"period": ["before"] * 250 + ["after"] * 250, "x_cont": np.concatenate([xc, xt]), "y": np.concatenate([yc, yt])}
    )
    rep = check(df, group="period", metric="y", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_percentage_string_metric() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=2)
    df["rate_str"] = df["revenue"].map(lambda v: f"{v:.2f}%")
    rep = check(df[["variant", "segment", "rate_str"]], group="variant", metric="rate_str", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert any("percentage" in w.lower() for w in rep.warnings_meta)


def test_dirty_currency_and_commas_metric() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=2)
    df["rev_usd"] = (df["revenue"] * 100.0).map(lambda v: f"${v:,.2f}")
    rep = check(df[["variant", "segment", "rev_usd"]], group="variant", metric="rev_usd", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert any("currency" in w.lower() for w in rep.warnings_meta)


def test_dirty_utf8_bom_csv_file(tmp_path: Path) -> None:
    df = _make_binary_simpson(positive_overall=True)
    p = write_csv_tmp(df, tmp_path, name="bom.csv", bom=True)
    rep = check(p, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)


def test_dirty_gbk_encoded_csv_with_chinese_strata(tmp_path: Path) -> None:
    df = _make_binary_simpson(positive_overall=True)
    df["tier"] = df["tier"].replace({"low": "低活用户", "high": "高活用户"})
    p = write_csv_tmp(df, tmp_path, name="gbk.csv", encoding="gbk")
    rep = check(p, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert any("gbk" in w.lower() for w in rep.warnings_meta)


def test_dirty_semicolon_delimiter_csv(tmp_path: Path) -> None:
    df = _make_binary_simpson(positive_overall=True)
    p = write_csv_tmp(df, tmp_path, name="semi.csv", sep=";")
    rep = check(p, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)


def test_dirty_tab_delimiter_tsv(tmp_path: Path) -> None:
    df = _make_binary_simpson(positive_overall=True)
    p = write_csv_tmp(df, tmp_path, name="tab.tsv", sep="\t")
    rep = check(p, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)


def test_dirty_pipe_delimiter_csv(tmp_path: Path) -> None:
    df = _make_binary_simpson(positive_overall=True)
    p = write_csv_tmp(df, tmp_path, name="pipe.csv", sep="|")
    rep = check(p, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)


def test_dirty_at_delimiter_csv(tmp_path: Path) -> None:
    df = _make_binary_simpson(positive_overall=True)
    p = write_csv_tmp(df, tmp_path, name="at.csv", sep="@")
    rep = check(p, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)


def test_dirty_whitespace_padded_group_and_column_names(tmp_path: Path) -> None:
    df = _make_binary_simpson(positive_overall=True)
    df["variant"] = df["variant"].map(lambda v: f"  {v} ")
    df = df.rename(columns={"variant": " variant ", "tier": " tier ", "converted": " converted "})
    p = write_csv_tmp(df, tmp_path, name="padded.csv")
    rep = check(p, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)


def test_dirty_boolean_and_float_group_labels() -> None:
    df = _make_binary_simpson(positive_overall=True)
    df_bool = df.copy()
    df_bool["variant"] = df_bool["variant"] == "treatment"
    r_bool = check(df_bool, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(r_bool)

    df_flt = df.copy()
    df_flt["variant"] = np.where(df_flt["variant"] == "treatment", 1.0, 0.0)
    r_flt = check(df_flt, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(r_flt)


def test_dirty_multi_arm_group_with_explicit_control_treatment() -> None:
    df = _make_binary_simpson(positive_overall=True)
    extra = _binary_block("arm_c", "low", 50, 25)
    df3 = pd.concat([df, extra], ignore_index=True)
    rep = check(
        df3,
        group="variant",
        metric="converted",
        control="control",
        treatment="treatment",
        mode="observational",
        n_permutations=0,
    )
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert rep.overall.n_control == 500
    assert rep.overall.n_treatment == 500


def test_dirty_negative_continuous_metric_values() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=2)
    df["revenue"] = df["revenue"] - 500.0
    assert (df["revenue"] < 0).all()
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)


def test_dirty_exact_zero_control_mean_rel_diff_none() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=2)
    c_mean = float(df.loc[df["variant"] == "control", "revenue"].mean())
    df["revenue"] = df["revenue"] - c_mean
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    assert rep.overall.rel_diff is None
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_high_tie_continuous_dimension_qcut_fallback() -> None:
    rng = np.random.default_rng(88)
    # >10 unique numeric values, 85% tied at 0.0 -> qcut(..., duplicates="drop") merges bins cleanly
    df = _make_continuous_simpson(positive_overall=True, n_strata=2)
    n = len(df)
    x = np.zeros(n, dtype=float)
    pos_idx = np.where(df["segment"] == "s01")[0]
    x[pos_idx[:30]] = rng.uniform(1.0, 50.0, size=30)
    df["tied_x"] = x
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    assert "SIMPSON_REVERSAL" in finding_codes(rep)
    assert_strict_report_invariants(rep)


# ===========================================================================
# GROUP E: API / CLI / Formatter / Catalog / Config Contracts (19 tests)
# ===========================================================================


def test_contract_report_verdict_critical_on_full_simpson() -> None:
    rep = check(_make_binary_simpson(True), group="variant", metric="converted", mode="observational", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert rep.has_critical is True


def test_contract_report_verdict_warning_on_partial_simpson() -> None:
    rep = check(_make_partial_simpson(True, clean_warning_only=True), group="period", metric="revenue", mode="observational", n_permutations=0)
    assert "PARTIAL_SIMPSON" in finding_codes(rep)
    assert rep.has_critical is False
    assert rep.verdict == "PROCEED_WITH_CAUTION"


def test_contract_passed_checks_includes_simpson_when_clean() -> None:
    r_clean = check(_make_clean_df(effect=2.0), group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "simpson" in r_clean.passed_checks

    r_bad = check(_make_binary_simpson(True), group="variant", metric="converted", mode="observational", n_permutations=0)
    assert "simpson" not in r_bad.passed_checks


def test_contract_skipped_checks_when_no_dims() -> None:
    df = _make_clean_df(effect=2.0)[["variant", "revenue"]]
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert any(sk.check == "simpson_mixshift_overlap_multiplicity" for sk in rep.skipped_checks)
    assert "simpson" not in rep.passed_checks


def test_contract_next_question_and_remediation_nonempty() -> None:
    rep = check(_make_binary_simpson(True), group="variant", metric="converted", mode="observational", n_permutations=0)
    f = findings_by_code(rep, "SIMPSON_REVERSAL")[0]
    assert f.next_question and "BEFORE" in f.next_question
    assert f.remediation and "--verbose" in f.remediation


def test_contract_interpretation_guardrails_includes_simpson_prompt() -> None:
    rep = check(_make_binary_simpson(True), group="variant", metric="converted", mode="observational", n_permutations=0)
    assert len(rep.interpretation_guardrails) >= 3
    assert any("BEFORE or AFTER" in g for g in rep.interpretation_guardrails)


def test_contract_strict_json_and_to_dict_invariants() -> None:
    for df, grp, met in (
        (_make_binary_simpson(True), "variant", "converted"),
        (_make_partial_simpson(True, clean_warning_only=True), "period", "revenue"),
    ):
        rep = check(df, group=grp, metric=met, mode="observational", n_permutations=0)
        parsed = assert_strict_report_invariants(rep)
        d = rep.to_dict()
        assert parsed["verdict"] == d["verdict"]


def test_contract_to_text_compact_and_verbose() -> None:
    rep = check(_make_binary_simpson(True), group="variant", metric="converted", mode="observational", n_permutations=0)
    compact = rep.to_text(verbose=False)
    verbose = rep.to_text(verbose=True)
    assert "SIMPSON_REVERSAL" in compact
    assert "Next question:" in compact
    assert "Stratum" in verbose
    assert "Mix-Shift & Stratified Breakdowns" in verbose


def test_contract_to_markdown_includes_stratification_table() -> None:
    rep = check(_make_binary_simpson(True), group="variant", metric="converted", mode="observational", n_permutations=0)
    md = rep.to_markdown()
    assert "SIMPSON_REVERSAL" in md
    assert "#### Stratification Breakdown: `tier`" in md
    assert "| Stratum |" in md


def test_contract_cli_check_exit_0_default(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_binary_simpson(True), tmp_path)
    rc = cli_main(["check", str(p), "--group", "variant", "--metric", "converted", "--mode", "observational", "--permutations", "0"])
    assert rc == 0
    assert "SIMPSON_REVERSAL" in capsys.readouterr().out


def test_contract_cli_strict_exit_2_on_full_simpson(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_binary_simpson(True), tmp_path)
    rc = cli_main(
        ["check", str(p), "--group", "variant", "--metric", "converted", "--mode", "observational", "--permutations", "0", "--strict"]
    )
    assert rc == 2
    assert "DO_NOT_TRUST_YET" in capsys.readouterr().out


def test_contract_cli_strict_exit_0_on_partial_simpson_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_partial_simpson(True, clean_warning_only=True), tmp_path)
    rc = cli_main(
        ["check", str(p), "--group", "period", "--metric", "revenue", "--mode", "observational", "--permutations", "0", "--strict"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "PARTIAL_SIMPSON" in out
    assert "PROCEED_WITH_CAUTION" in out


def test_contract_cli_format_json_parses_strictly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_binary_simpson(True), tmp_path)
    rc = cli_main(
        ["check", str(p), "--group", "variant", "--metric", "converted", "--mode", "observational", "--permutations", "0", "--format", "json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "SIMPSON_REVERSAL" for f in payload["findings"])


def test_contract_cli_format_md_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_binary_simpson(True), tmp_path)
    rc = cli_main(
        ["check", str(p), "--group", "variant", "--metric", "converted", "--mode", "observational", "--permutations", "0", "--format", "md"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "### causallint Verdict:" in out
    assert "SIMPSON_REVERSAL" in out


def test_contract_cli_shorthand_without_check_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_binary_simpson(True), tmp_path)
    rc = cli_main([str(p), "--group", "variant", "--metric", "converted", "--mode", "observational", "--permutations", "0"])
    assert rc == 0
    assert "SIMPSON_REVERSAL" in capsys.readouterr().out


def test_contract_cli_explain_simpson_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    for code in ("SIMPSON_REVERSAL", "PARTIAL_SIMPSON"):
        assert cli_main(["explain", code]) == 0
        txt = capsys.readouterr().out
        assert f"Code: {code}" in txt

        assert cli_main(["explain", code, "--format", "json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["code"] == code
        assert doc["probe"] == "simpson"


def test_contract_cli_list_checks_contains_simpson_codes(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list-checks", "--format", "json"]) == 0
    items = json.loads(capsys.readouterr().out)
    by_code = {item["code"]: item for item in items}
    assert by_code["SIMPSON_REVERSAL"]["probe"] == "simpson"
    assert by_code["PARTIAL_SIMPSON"]["probe"] == "simpson"


def test_contract_check_path_equals_check_dataframe(tmp_path: Path) -> None:
    df = _make_binary_simpson(True)
    p = write_csv_tmp(df, tmp_path)
    r_df = check(df, group="variant", metric="converted", mode="observational", n_permutations=0)
    r_path = check(p, group="variant", metric="converted", mode="observational", n_permutations=0)
    assert finding_codes(r_df) == finding_codes(r_path)
    f_df = findings_by_code(r_df, "SIMPSON_REVERSAL")[0]
    f_path = findings_by_code(r_path, "SIMPSON_REVERSAL")[0]
    assert f_df.details["total_delta"] == pytest.approx(f_path.details["total_delta"], abs=1e-12)
    assert f_df.details["rate_effect"] == pytest.approx(f_path.details["rate_effect"], abs=1e-12)


def test_contract_custom_min_stratum_n_and_dims_via_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    df = _make_binary_simpson(True)
    df["other_dim"] = np.tile(["x", "y"], len(df) // 2)
    p = write_csv_tmp(df, tmp_path)
    # Restricting --dims to other_dim suppresses SIMPSON_REVERSAL
    rc = cli_main(
        [
            "check",
            str(p),
            "--group",
            "variant",
            "--metric",
            "converted",
            "--dims",
            "other_dim",
            "--mode",
            "observational",
            "--permutations",
            "0",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert all(f["code"] != "SIMPSON_REVERSAL" for f in payload["findings"])

    # Raising --min-stratum-n to 150 suppresses SIMPSON_REVERSAL on tier
    rc2 = cli_main(
        [
            "check",
            str(p),
            "--group",
            "variant",
            "--metric",
            "converted",
            "--min-stratum-n",
            "150",
            "--mode",
            "observational",
            "--permutations",
            "0",
            "--format",
            "json",
        ]
    )
    assert rc2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert all(f["code"] != "SIMPSON_REVERSAL" for f in payload2["findings"])


def test_contract_compute_mixshift_feeds_simpson_check_directly() -> None:
    df = _make_continuous_simpson(positive_overall=True, n_strata=3)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="revenue")
    df_c = df[df["variant"] == "control"]
    df_t = df[df["variant"] == "treatment"]
    bd = compute_mixshift_for_dim(df_c, df_t, "segment", spec, min_stratum_n=10)
    assert bd is not None
    overall = OverallEffect("control", "treatment", len(df_c), len(df_t), 40.0, 75.0, bd.total_delta, 0.8, 1.0, 1e-6, 30.0, 40.0, "welch_t")
    findings = run_simpson_check([bd], overall, min_stratum_n=10)
    assert len(findings) == 1
    assert findings[0].code == "SIMPSON_REVERSAL"
