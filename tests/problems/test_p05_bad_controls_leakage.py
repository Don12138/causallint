"""Dedicated unit test suite for P05: Bad Controls, Suspected Post-Treatment Mediators & Leakage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causallint import InputValidationError, Severity, check
from causallint.checks.multiplicity import run_multiplicity_and_bad_control_checks
from causallint.checks.srm import _cramers_v, run_srm_and_balance_checks
from causallint.cli import main as cli_main
from causallint.types import Finding, MetricKind, MetricSpec, OverallEffect
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)

# ---------------------------------------------------------------------------
# Deterministic builders for post-treatment mediators, colliders, and leakage
# ---------------------------------------------------------------------------


def _exact_normal(mean: float, sd: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=n)
    x = (x - np.mean(x)) / np.std(x, ddof=1)
    return mean + sd * x


def _make_clean_ab_base(n_per_arm: int = 300, effect: float = 3.0, seed: int = 11) -> pd.DataFrame:
    """Clean 50/50 AB test with 3 perfectly balanced baseline covariates and homogeneous treatment effect."""
    rng = np.random.default_rng(seed + 100)
    variant = np.array(["control"] * n_per_arm + ["treatment"] * n_per_arm)
    country = np.concatenate([np.tile(["US", "DE", "JP"], n_per_arm // 3), np.tile(["US", "DE", "JP"], n_per_arm // 3)])
    platform = np.concatenate([np.tile(["web", "ios"], n_per_arm // 2), np.tile(["web", "ios"], n_per_arm // 2)])
    tenure_arm = _exact_normal(100.0, 20.0, n_per_arm, seed)
    tenure = np.concatenate([tenure_arm, tenure_arm])
    # Independent noise draw mirrored across arms guarantees zero artificial baseline HTE on any covariate
    eps_arm = rng.normal(0.0, 6.0, size=n_per_arm)
    revenue = np.concatenate([30.0 + eps_arm, 30.0 + effect + eps_arm])
    return pd.DataFrame(
        {
            "variant": variant,
            "country": country,
            "platform": platform,
            "tenure": tenure,
            "revenue": revenue,
        }
    )


def _make_mediator_ab(
    mediator_smd: float = 1.5,
    n_per_arm: int = 300,
    effect: float = 3.0,
    seed: int = 17,
) -> pd.DataFrame:
    df = _make_clean_ab_base(n_per_arm=n_per_arm, effect=effect, seed=seed)
    mc = _exact_normal(5.0, 2.0, n_per_arm, seed + 10)
    mt = _exact_normal(5.0 + 2.0 * mediator_smd, 2.0, n_per_arm, seed + 11)
    df["post_clicks"] = np.concatenate([mc, mt])
    return df


# ===========================================================================
# GROUP A: True-Positive Detection Regimes (26 tests)
# ===========================================================================


def test_tp_suspected_post_treatment_single_numeric_mediator() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SUSPECTED_POST_TREATMENT")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].dimension == "post_clicks"
    assert hits[0].details["metric"] == "smd"
    assert hits[0].details["value"] == pytest.approx(1.5, abs=1e-6)


def test_tp_suspected_post_treatment_single_numeric_negative_shift() -> None:
    df = _make_mediator_ab(mediator_smd=-1.2, n_per_arm=300)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SUSPECTED_POST_TREATMENT")
    assert len(hits) == 1
    assert hits[0].details["value"] == pytest.approx(-1.2, abs=1e-6)


def test_tp_suspected_post_treatment_single_categorical_mediator() -> None:
    df = _make_clean_ab_base(n_per_arm=300)
    # 75/25 vs 25/75 -> V = 0.50, p << 1e-6
    df["post_stage"] = ["browse"] * 225 + ["checkout"] * 75 + ["browse"] * 75 + ["checkout"] * 225
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SUSPECTED_POST_TREATMENT")
    assert len(hits) == 1
    assert hits[0].dimension == "post_stage"
    assert hits[0].details["metric"] == "cramers_v"


def test_tp_suspected_post_treatment_boolean_mediator() -> None:
    df = _make_clean_ab_base(n_per_arm=300)
    df["activated"] = [False] * 240 + [True] * 60 + [False] * 90 + [True] * 210
    assert pd.api.types.is_bool_dtype(df["activated"])
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SUSPECTED_POST_TREATMENT")
    assert len(hits) == 1
    assert hits[0].dimension == "activated"


def test_tp_suspected_post_treatment_two_mediators_both_flagged() -> None:
    df = _make_mediator_ab(mediator_smd=1.4, n_per_arm=300)
    df["post_cart"] = np.concatenate([_exact_normal(2.0, 1.0, 300, 41), _exact_normal(3.2, 1.0, 300, 42)])
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SUSPECTED_POST_TREATMENT")
    assert {h.dimension for h in hits} == {"post_clicks", "post_cart"}


def test_tp_suspected_post_treatment_mixed_one_numeric_one_categorical() -> None:
    df = _make_mediator_ab(mediator_smd=1.2, n_per_arm=300)
    df["post_stage"] = ["low"] * 225 + ["high"] * 75 + ["low"] * 75 + ["high"] * 225
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SUSPECTED_POST_TREATMENT")
    assert {h.dimension for h in hits} == {"post_clicks", "post_stage"}


def test_tp_suspected_post_treatment_mild_smd_0_22_large_n_p_lt_1e6() -> None:
    # SMD=0.22 (>= 0.10 extreme_threshold) with n=1200/arm -> p ~ 7e-8 < 1e-6 -> triggers SUSPECTED_POST_TREATMENT!
    df = _make_mediator_ab(mediator_smd=0.22, n_per_arm=1200)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SUSPECTED_POST_TREATMENT")
    assert len(hits) == 1
    assert hits[0].dimension == "post_clicks"
    assert hits[0].details["p_value"] < 1e-6


def test_tp_suspected_post_treatment_mild_cramers_v_0_16_p_lt_1e6() -> None:
    # V ~ 0.16 (>= 0.08 extreme_threshold) with n=600/arm -> chi2 ~ 30, p < 1e-6
    df = _make_clean_ab_base(n_per_arm=600)
    df["post_flag"] = ["no"] * 300 + ["yes"] * 300 + ["no"] * 204 + ["yes"] * 396
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "SUSPECTED_POST_TREATMENT")
    assert len(hits) == 1
    assert hits[0].dimension == "post_flag"


def test_tp_suspected_post_treatment_binary_outcome() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    df["converted"] = (df["revenue"] > 31.0).astype(int)
    rep = check(df.drop(columns=["revenue"]), group="variant", metric="converted", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(rep)


def test_tp_suspected_post_treatment_ratio_outcome() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    df["orders"] = np.clip(np.round(df["revenue"] / 10.0), 1.0, 10.0)
    df["visits"] = 10.0
    rep = check(df.drop(columns=["revenue"]), group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(rep)


def test_tp_suspected_post_treatment_unit_clustered() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    df["user_id"] = [f"u_{i}" for i in range(len(df))]
    df_rep = pd.concat([df, df], ignore_index=True)
    rep = check(df_rep, group="variant", metric="revenue", unit="user_id", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(rep)


def test_tp_suspected_post_treatment_with_custom_expected_ratio() -> None:
    # 80/20 split with expected_ratio=0.2 passes SRM -> SUSPECTED_POST_TREATMENT still fires!
    n_c, n_t = 480, 120
    rng = np.random.default_rng(29)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n_c + ["treatment"] * n_t,
            "country": np.concatenate([np.tile(["US", "DE", "JP"], n_c // 3), np.tile(["US", "DE", "JP"], n_t // 3)]),
            "platform": np.concatenate([np.tile(["web", "ios"], n_c // 2), np.tile(["web", "ios"], n_t // 2)]),
            "post_clicks": np.concatenate([_exact_normal(5.0, 1.5, n_c, 1), _exact_normal(8.0, 1.5, n_t, 2)]),
            "revenue": rng.normal(30.0, 4.0, size=n_c + n_t),
        }
    )
    rep = check(df, group="variant", metric="revenue", expected_ratio=0.2, n_permutations=0)
    assert "SRM_DETECTED" not in finding_codes(rep)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(rep)


def test_tp_mediator_inducing_spurious_simpson_and_overlap_before_exclusion() -> None:
    """Post-treatment mediator creates fake Simpson reversal + imbalance; --post-treatment clears all of them."""
    rng = np.random.default_rng(33)
    # Control: 240 low (mean=15), 60 high (mean=55) -> overall = 23.0
    # Treatment: 150 low (mean=11), 150 high (mean=51) -> overall = 31.0 (+8.0 ITT lift, -4 inside both strata!)
    y_c = np.concatenate([rng.normal(15.0, 1.5, 240), rng.normal(55.0, 1.5, 60)])
    y_t = np.concatenate([rng.normal(11.0, 1.5, 150), rng.normal(51.0, 1.5, 150)])
    df = pd.DataFrame(
        {
            "variant": ["control"] * 300 + ["treatment"] * 300,
            "country": np.tile(["US", "DE", "JP"], 200),
            "platform": np.tile(["web", "ios"], 300),
            "post_tier": ["low"] * 240 + ["high"] * 60 + ["low"] * 150 + ["high"] * 150,
            "revenue": np.concatenate([y_c, y_t]),
        }
    )
    r_before = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    c_before = finding_codes(r_before)
    assert "SIMPSON_REVERSAL" in c_before
    assert "SUSPECTED_POST_TREATMENT" in c_before
    assert "COVARIATE_IMBALANCE" in c_before

    r_after = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_tier"], n_permutations=0)
    c_after = finding_codes(r_after)
    assert "SIMPSON_REVERSAL" not in c_after
    assert "SUSPECTED_POST_TREATMENT" not in c_after
    assert "COVARIATE_IMBALANCE" not in c_after
    assert "BAD_CONTROL_RISK" in c_after
    assert r_after.verdict == "LOOKS_SOUND"


def test_tp_collider_variable_flagged_and_neutralized_by_post_treatment() -> None:
    df = _make_clean_ab_base(n_per_arm=300, effect=0.0, seed=39)
    rng = np.random.default_rng(39)
    is_t = (df["variant"] == "treatment").to_numpy(dtype=float)
    # Collider depends on BOTH treatment AND outcome
    df["post_collider"] = 4.0 * is_t + 0.5 * (df["revenue"].to_numpy() - 30.0) + rng.normal(0.0, 1.0, len(df))

    r_raw = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(r_raw)
    assert any(b.dimension == "post_collider" for b in r_raw.mix_shifts)

    r_clean = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_collider"], n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(r_clean)
    assert all(b.dimension != "post_collider" for b in r_clean.mix_shifts)
    assert "BAD_CONTROL_RISK" in finding_codes(r_clean)


def test_tp_leakage_numeric_exact_group_alias_0_1() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["is_trt_num"] = (df["variant"] == "treatment").astype(float)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "POTENTIAL_LEAKAGE")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].dimension == "is_trt_num"
    assert hits[0].details["corr_group"] == pytest.approx(1.0, abs=1e-12)


def test_tp_leakage_numeric_inverted_group_alias() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["is_ctrl_num"] = (df["variant"] == "control").astype(float)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "POTENTIAL_LEAKAGE")
    assert len(hits) == 1
    assert hits[0].details["corr_group"] == pytest.approx(1.0, abs=1e-12)


def test_tp_leakage_numeric_noisy_group_proxy_r_ge_0_95() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    rng = np.random.default_rng(43)
    df["noisy_group"] = (df["variant"] == "treatment").astype(float) + rng.normal(0.0, 0.10, size=len(df))
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "POTENTIAL_LEAKAGE")
    assert len(hits) == 1
    assert hits[0].dimension == "noisy_group"
    assert hits[0].details["corr_group"] >= 0.95


def test_tp_leakage_numeric_exact_metric_copy() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["rev_copy"] = df["revenue"]
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "POTENTIAL_LEAKAGE")
    assert len(hits) == 1
    assert hits[0].dimension == "rev_copy"
    assert hits[0].details["corr_metric"] == pytest.approx(1.0, abs=1e-12)
    assert "target metric" in hits[0].summary


def test_tp_leakage_numeric_affine_metric_leakage() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["tax_derived"] = 0.18 * df["revenue"] + 5.0
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "POTENTIAL_LEAKAGE")
    assert len(hits) == 1
    assert hits[0].dimension == "tax_derived"
    assert hits[0].details["corr_metric"] == pytest.approx(1.0, abs=1e-12)


def test_tp_leakage_numeric_noisy_metric_proxy_r_ge_0_98() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    rng = np.random.default_rng(47)
    df["rev_noisy"] = df["revenue"] + rng.normal(0.0, 0.5, size=len(df))
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "POTENTIAL_LEAKAGE")
    assert len(hits) == 1
    assert hits[0].details["corr_metric"] >= 0.98


def test_tp_leakage_categorical_exact_group_alias() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["arm_alias"] = np.where(df["variant"] == "treatment", "grp_B", "grp_A")
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "POTENTIAL_LEAKAGE")
    assert len(hits) == 1
    assert hits[0].dimension == "arm_alias"
    assert hits[0].details["cramers_v"] >= 0.95


def test_tp_leakage_categorical_near_1to1_v_ge_0_95() -> None:
    df = _make_clean_ab_base(n_per_arm=300)
    alias = np.where(df["variant"] == "treatment", "grp_B", "grp_A")
    # Flip 2 out of 600 rows (~99.7% agreement -> Cramer's V > 0.98 >= 0.95)
    alias[0] = "grp_B"
    alias[300] = "grp_A"
    df["near_alias"] = alias
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "POTENTIAL_LEAKAGE")
    assert len(hits) == 1
    assert hits[0].details["cramers_v"] >= 0.95


def test_tp_leakage_boolean_group_alias() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["is_trt_bool"] = df["variant"] == "treatment"
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "POTENTIAL_LEAKAGE")
    assert len(hits) == 1
    assert hits[0].dimension == "is_trt_bool"
    assert hits[0].details["cramers_v"] >= 0.95


def test_tp_bad_control_risk_info_when_post_treatment_marked() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    rep = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0)
    hits = findings_by_code(rep, "BAD_CONTROL_RISK")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert hits[0].dimension == "post_clicks"
    assert hits[0].details["post_treatment_columns"] == ["post_clicks"]
    assert hits[0].details["triggered_in_other_checks"] == []


def test_tp_bad_control_risk_multiple_post_treatment_columns() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    df["post_cart"] = df["post_clicks"] * 0.5
    rep = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks", "post_cart"], n_permutations=0)
    hits = findings_by_code(rep, "BAD_CONTROL_RISK")
    assert len(hits) == 1
    assert hits[0].dimension == "post_clicks, post_cart"
    assert hits[0].details["post_treatment_columns"] == ["post_clicks", "post_cart"]
    assert all(b.dimension not in {"post_clicks", "post_cart"} for b in rep.mix_shifts)


def test_tp_bad_control_risk_warning_when_triggered_in_existing_findings() -> None:
    """Direct call to run_multiplicity_and_bad_control_checks escalates BAD_CONTROL_RISK to WARNING."""
    existing = [
        Finding(
            code="SIMPSON_REVERSAL",
            check="simpson",
            severity=Severity.CRITICAL,
            dimension="post_clicks",
            summary="Synthetic finding on post_clicks",
        )
    ]
    overall = OverallEffect("control", "treatment", 300, 300, 30.0, 33.0, 3.0, 0.1, 0.5, 1e-8, 2.0, 4.0, "welch_t")
    findings = run_multiplicity_and_bad_control_checks([], existing, overall, post_treatment=["post_clicks"])
    assert len(findings) == 1
    assert findings[0].code == "BAD_CONTROL_RISK"
    assert findings[0].severity is Severity.WARNING
    assert findings[0].details["triggered_in_other_checks"] == ["post_clicks"]


# ===========================================================================
# GROUP B: True-Negative & Boundary Anti-False-Positive Regimes (22 tests)
# ===========================================================================


def test_tn_clean_ab_no_post_treatment_no_leakage() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert not (codes & {"SUSPECTED_POST_TREATMENT", "POTENTIAL_LEAKAGE", "BAD_CONTROL_RISK"})
    assert rep.verdict == "LOOKS_SOUND"


def test_tn_observational_mode_never_emits_suspected_post_treatment() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    rep = check(df, group="variant", metric="revenue", mode="observational", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(rep)


def test_tn_srm_failed_suppresses_suspected_post_treatment() -> None:
    # Broken randomization (200 vs 400 -> SRM CRITICAL) + 2 balanced dims + 1 shifted dim -> SRM suppresses mediator heuristic!
    rng = np.random.default_rng(51)
    n_c, n_t = 240, 360
    df = pd.DataFrame(
        {
            "variant": ["control"] * n_c + ["treatment"] * n_t,
            "country": np.concatenate([np.tile(["US", "DE", "JP"], n_c // 3), np.tile(["US", "DE", "JP"], n_t // 3)]),
            "platform": np.concatenate([np.tile(["web", "ios"], n_c // 2), np.tile(["web", "ios"], n_t // 2)]),
            "post_clicks": np.concatenate([_exact_normal(5.0, 1.5, n_c, 1), _exact_normal(8.0, 1.5, n_t, 2)]),
            "revenue": rng.normal(30.0, 4.0, size=n_c + n_t),
        }
    )
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "SRM_DETECTED" in finding_codes(rep)
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(rep)


def test_tn_fewer_than_2_balanced_dims_suppresses_suspected_post_treatment() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)[["variant", "country", "post_clicks", "revenue"]]
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "COVARIATE_IMBALANCE" in finding_codes(rep)
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(rep)


def test_tn_zero_balanced_dims_suppresses_suspected_post_treatment() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)[["variant", "post_clicks", "revenue"]]
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(rep)


def test_tn_three_shifted_dims_suppresses_suspected_post_treatment() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    df["shift2"] = np.concatenate([_exact_normal(0.0, 1.0, 300, 1), _exact_normal(1.2, 1.0, 300, 2)])
    df["shift3"] = np.concatenate([_exact_normal(0.0, 1.0, 300, 3), _exact_normal(1.2, 1.0, 300, 4)])
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "COVARIATE_IMBALANCE" in finding_codes(rep)
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(rep)


def test_tn_shifted_dim_with_p_above_1e6_not_suspected_post_treatment() -> None:
    # SMD=0.28 with n=300/arm -> t = 0.28 / sqrt(2/300) = 3.43 -> p ~ 0.00065 (> 1e-6!) -> COVARIATE_IMBALANCE only
    df = _make_mediator_ab(mediator_smd=0.28, n_per_arm=300)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "COVARIATE_IMBALANCE" in finding_codes(rep)
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(rep)


def test_tn_post_treatment_arg_suppresses_suspected_post_treatment() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    rep = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(rep)
    assert "COVARIATE_IMBALANCE" not in finding_codes(rep)


def test_tn_explicit_dims_intersected_with_post_treatment_still_excluded() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    rep = check(
        df,
        group="variant",
        metric="revenue",
        dims=["country", "platform", "post_clicks"],
        post_treatment=["post_clicks"],
        mode="ab",
        n_permutations=0,
    )
    assert all(b.dimension != "post_clicks" for b in rep.mix_shifts)
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(rep)


def test_tn_leakage_numeric_group_corr_below_0_95_not_leakage() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    rng = np.random.default_rng(57)
    # sigma=0.30 -> |r_group| ~ 0.85 < 0.95
    df["strong_but_not_leak"] = (df["variant"] == "treatment").astype(float) + rng.normal(0.0, 0.30, size=len(df))
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" not in finding_codes(rep)


def test_tn_leakage_numeric_metric_corr_below_0_98_not_leakage() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    rng = np.random.default_rng(59)
    # Strong prognostic covariate with |r_metric| ~ 0.90 < 0.98 -> NOT leakage
    df["strong_baseline"] = df["revenue"] + rng.normal(0.0, 3.0, size=len(df))
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" not in finding_codes(rep)


def test_tn_leakage_categorical_v_below_0_95_not_leakage() -> None:
    df = _make_clean_ab_base(n_per_arm=300)
    # 90/10 vs 10/90 -> Cramer's V ~ 0.80 < 0.95 -> NOT leakage
    df["skewed_cat"] = ["A"] * 270 + ["B"] * 30 + ["A"] * 30 + ["B"] * 270
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" not in finding_codes(rep)


def test_tn_leakage_ratio_metric_does_not_check_corr_y() -> None:
    # For ratio metrics, target_series is None, so a baseline covariate matching numerator is not flagged as target leakage
    df = _make_clean_ab_base(n_per_arm=240)
    rng = np.random.default_rng(61)
    orders = rng.uniform(1.0, 20.0, size=len(df))
    df["orders"] = orders
    df["visits"] = 10.0
    df["prev_orders"] = orders  # exact match to numerator, balanced across arms
    rep = check(df.drop(columns=["revenue"]), group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" not in finding_codes(rep)


def test_tn_leakage_tiny_sample_below_10_finite_not_flagged() -> None:
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")
    df_c = pd.DataFrame({"leak": [0.0, 0.0, 0.0, 0.0, np.nan, np.nan], "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    df_t = pd.DataFrame({"leak": [1.0, 1.0, 1.0, 1.0, np.nan, np.nan], "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    findings = run_srm_and_balance_checks(df_c, df_t, ["leak"], spec, resolved_mode="ab")
    assert all(f.code != "POTENTIAL_LEAKAGE" for f in findings)


def test_tn_constant_numeric_column_zero_std_no_leakage() -> None:
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")
    df_c = pd.DataFrame({"const": [5.0] * 30, "y": np.linspace(1, 30, 30)})
    df_t = pd.DataFrame({"const": [5.0] * 30, "y": np.linspace(1, 30, 30)})
    findings = run_srm_and_balance_checks(df_c, df_t, ["const"], spec, resolved_mode="ab")
    assert all(f.code != "POTENTIAL_LEAKAGE" for f in findings)


def test_tn_single_category_column_no_leakage() -> None:
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")
    df_c = pd.DataFrame({"const_c": ["A"] * 30, "y": np.linspace(1, 30, 30)})
    df_t = pd.DataFrame({"const_c": ["A"] * 30, "y": np.linspace(1, 30, 30)})
    findings = run_srm_and_balance_checks(df_c, df_t, ["const_c"], spec, resolved_mode="ab")
    assert all(f.code != "POTENTIAL_LEAKAGE" for f in findings)


def test_tn_leakage_column_excluded_from_mixshift_simpson_overlap_hte() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["group_alias"] = (df["variant"] == "treatment").astype(float)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "POTENTIAL_LEAKAGE" in codes
    assert all(b.dimension != "group_alias" for b in rep.mix_shifts)
    assert "SIMPSON_REVERSAL" not in codes
    assert "OVERLAP_VIOLATION" not in codes
    assert "OVERLAP_THIN" not in codes


def test_tn_bad_control_risk_absent_when_post_treatment_empty_or_none() -> None:
    df = _make_clean_ab_base(n_per_arm=180)
    r1 = check(df, group="variant", metric="revenue", post_treatment=None, mode="ab", n_permutations=0)
    r2 = check(df, group="variant", metric="revenue", post_treatment=[], mode="ab", n_permutations=0)
    assert "BAD_CONTROL_RISK" not in finding_codes(r1)
    assert "BAD_CONTROL_RISK" not in finding_codes(r2)


def test_tn_all_candidate_dims_marked_post_treatment_still_emits_bad_control_risk() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)[["variant", "post_clicks", "revenue"]]
    rep = check(df, group="variant", metric="revenue", post_treatment=["post_clicks"], mode="ab", n_permutations=0)
    assert rep.mix_shifts == []
    assert any(sk.check == "simpson_mixshift_overlap_multiplicity" for sk in rep.skipped_checks)
    assert "BAD_CONTROL_RISK" in finding_codes(rep)


def test_tn_all_candidate_dims_are_leakage_skips_stratification_cleanly() -> None:
    df = _make_clean_ab_base(n_per_arm=240)[["variant", "revenue"]]
    df["group_alias"] = (df["variant"] == "treatment").astype(float)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" in finding_codes(rep)
    assert rep.mix_shifts == []
    assert any(sk.check == "simpson_mixshift_overlap_multiplicity" for sk in rep.skipped_checks)


def test_tn_srm_warning_also_suppresses_suspected_post_treatment() -> None:
    # 455 vs 545 -> SRM WARNING (still sets srm_failed=True!) -> suppresses SUSPECTED_POST_TREATMENT
    n_c, n_t = 455, 545
    rng = np.random.default_rng(67)
    df = pd.DataFrame(
        {
            "variant": ["control"] * n_c + ["treatment"] * n_t,
            "country": np.concatenate([np.tile(["US", "DE"], 228)[:n_c], np.tile(["US", "DE"], 273)[:n_t]]),
            "platform": np.concatenate([np.tile(["web", "ios"], 228)[:n_c], np.tile(["web", "ios"], 273)[:n_t]]),
            "post_clicks": np.concatenate([_exact_normal(5.0, 1.5, n_c, 1), _exact_normal(8.0, 1.5, n_t, 2)]),
            "revenue": rng.normal(30.0, 4.0, size=n_c + n_t),
        }
    )
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert any(f.code == "SRM_DETECTED" and f.severity is Severity.WARNING for f in rep.findings)
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(rep)


def test_tn_pre_metric_excluded_from_leakage_scan() -> None:
    df = _make_clean_ab_base(n_per_arm=240, effect=0.0)
    # pre_metric almost identical to post revenue -> must NOT trigger POTENTIAL_LEAKAGE when passed via pre_metric!
    df["rev_pre"] = df["revenue"] + np.linspace(-0.01, 0.01, len(df))
    rep = check(df, group="variant", metric="revenue", pre_metric="rev_pre", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" not in finding_codes(rep)


# ===========================================================================
# GROUP C: Mathematical Invariants & Exact Numerical Checks (21 tests)
# ===========================================================================


def test_inv_leakage_corr_group_exact_pearson_r() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    rng = np.random.default_rng(71)
    g = (df["variant"] == "treatment").to_numpy(dtype=float)
    x = g + rng.normal(0.0, 0.08, size=len(df))
    df["proxy_g"] = x
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "POTENTIAL_LEAKAGE")[0].details
    expected = float(abs(np.corrcoef(x, g)[0, 1]))
    assert d["corr_group"] == pytest.approx(expected, abs=1e-12)


def test_inv_leakage_corr_metric_exact_pearson_r() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    rng = np.random.default_rng(73)
    y = df["revenue"].to_numpy(dtype=float)
    x = 2.0 * y + rng.normal(0.0, 0.5, size=len(df))
    df["proxy_y"] = x
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "POTENTIAL_LEAKAGE")[0].details
    expected = float(abs(np.corrcoef(x, y)[0, 1]))
    assert d["corr_metric"] == pytest.approx(expected, abs=1e-12)


def test_inv_leakage_cramers_v_exact() -> None:
    df = _make_clean_ab_base(n_per_arm=300)
    alias = np.where(df["variant"] == "treatment", "B", "A")
    alias[0] = "B"
    alias[300] = "A"
    df["cat_leak"] = alias
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "POTENTIAL_LEAKAGE")[0].details
    tbl = np.array([[299.0, 1.0], [1.0, 299.0]])
    chi2_stat, _, _, _ = stats.chi2_contingency(tbl)
    assert d["cramers_v"] == pytest.approx(_cramers_v(tbl, float(chi2_stat)), abs=1e-12)


def test_inv_leakage_corr_and_v_bounded_0_to_1() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["num_leak"] = (df["variant"] == "treatment").astype(float)
    df["cat_leak"] = np.where(df["variant"] == "treatment", "T", "C")
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    by_dim = {f.dimension: f.details for f in findings_by_code(rep, "POTENTIAL_LEAKAGE")}
    assert 0.0 <= by_dim["num_leak"]["corr_group"] <= 1.0
    assert 0.0 <= by_dim["num_leak"]["corr_metric"] <= 1.0
    assert 0.0 <= by_dim["cat_leak"]["cramers_v"] <= 1.0


def test_inv_leakage_affine_invariance_numeric() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    rng = np.random.default_rng(79)
    base_x = (df["variant"] == "treatment").to_numpy(dtype=float) + rng.normal(0.0, 0.08, size=len(df))
    df1 = df.copy()
    df1["leak"] = base_x
    df2 = df.copy()
    df2["leak"] = -5.0 * base_x + 200.0
    d1 = findings_by_code(check(df1, group="variant", metric="revenue", mode="ab", n_permutations=0), "POTENTIAL_LEAKAGE")[0].details
    d2 = findings_by_code(check(df2, group="variant", metric="revenue", mode="ab", n_permutations=0), "POTENTIAL_LEAKAGE")[0].details
    assert d2["corr_group"] == pytest.approx(d1["corr_group"], abs=1e-12)
    assert d2["corr_metric"] == pytest.approx(d1["corr_metric"], abs=1e-12)


def test_inv_leakage_swap_control_treatment_invariance() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    rng = np.random.default_rng(81)
    df["num_leak"] = (df["variant"] == "treatment").to_numpy(dtype=float) + rng.normal(0.0, 0.08, size=len(df))
    df["cat_leak"] = np.where(df["variant"] == "treatment", "T", "C")
    r1 = check(df, group="variant", metric="revenue", control="control", treatment="treatment", mode="ab", n_permutations=0)
    r2 = check(df, group="variant", metric="revenue", control="treatment", treatment="control", mode="ab", n_permutations=0)
    b1 = {f.dimension: f.details for f in findings_by_code(r1, "POTENTIAL_LEAKAGE")}
    b2 = {f.dimension: f.details for f in findings_by_code(r2, "POTENTIAL_LEAKAGE")}
    assert b2["num_leak"]["corr_group"] == pytest.approx(b1["num_leak"]["corr_group"], abs=1e-12)
    assert b2["cat_leak"]["cramers_v"] == pytest.approx(b1["cat_leak"]["cramers_v"], abs=1e-12)


def test_inv_suspected_post_treatment_swap_arms_flips_smd_sign() -> None:
    df = _make_mediator_ab(mediator_smd=1.4, n_per_arm=300)
    df["post_stage"] = ["A"] * 225 + ["B"] * 75 + ["A"] * 75 + ["B"] * 225
    r1 = check(df, group="variant", metric="revenue", control="control", treatment="treatment", mode="ab", n_permutations=0)
    r2 = check(df, group="variant", metric="revenue", control="treatment", treatment="control", mode="ab", n_permutations=0)
    b1 = {f.dimension: f.details for f in findings_by_code(r1, "SUSPECTED_POST_TREATMENT")}
    b2 = {f.dimension: f.details for f in findings_by_code(r2, "SUSPECTED_POST_TREATMENT")}
    assert b2["post_clicks"]["value"] == pytest.approx(-b1["post_clicks"]["value"], abs=1e-12)
    assert b2["post_stage"]["value"] == pytest.approx(b1["post_stage"]["value"], abs=1e-12)


def test_inv_suspected_post_treatment_scale_shift_invariance() -> None:
    df1 = _make_mediator_ab(mediator_smd=1.4, n_per_arm=300)
    df2 = df1.copy()
    df2["post_clicks"] = 4.0 * df2["post_clicks"] - 99.0
    d1 = findings_by_code(check(df1, group="variant", metric="revenue", mode="ab", n_permutations=0), "SUSPECTED_POST_TREATMENT")[0].details
    d2 = findings_by_code(check(df2, group="variant", metric="revenue", mode="ab", n_permutations=0), "SUSPECTED_POST_TREATMENT")[0].details
    assert d2["value"] == pytest.approx(d1["value"], abs=1e-12)
    assert d2["p_value"] == pytest.approx(d1["p_value"], abs=1e-12)


def test_inv_post_treatment_exclusion_leaves_overall_effect_unchanged() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    r1 = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    r2 = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0)
    assert r1.overall.abs_diff == pytest.approx(r2.overall.abs_diff, abs=1e-15)
    assert r1.overall.se == pytest.approx(r2.overall.se, abs=1e-15)
    assert r1.overall.p_value == pytest.approx(r2.overall.p_value, abs=1e-15)


def test_inv_leakage_exclusion_leaves_overall_effect_unchanged() -> None:
    df_clean = _make_clean_ab_base(n_per_arm=240)
    df_leak = df_clean.copy()
    df_leak["alias"] = (df_leak["variant"] == "treatment").astype(float)
    r1 = check(df_clean, group="variant", metric="revenue", mode="ab", n_permutations=0)
    r2 = check(df_leak, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert r1.overall.abs_diff == pytest.approx(r2.overall.abs_diff, abs=1e-15)
    assert [b.dimension for b in r1.mix_shifts] == [b.dimension for b in r2.mix_shifts]


def test_inv_leakage_metric_corr_monotonic_with_noise_reduction() -> None:
    df_base = _make_clean_ab_base(n_per_arm=240)
    rng = np.random.default_rng(83)
    unit_noise = rng.normal(0.0, 1.0, size=len(df_base))
    flagged = []
    for sigma in (5.0, 2.0, 0.5, 0.05):
        df = df_base.copy()
        df["proxy_y"] = df["revenue"] + sigma * unit_noise
        rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
        flagged.append("POTENTIAL_LEAKAGE" in finding_codes(rep))
    assert flagged[0] is False and flagged[-1] is True
    # Monotone False -> True transition
    assert flagged == sorted(flagged)


def test_inv_leakage_group_corr_monotonic_with_noise_reduction() -> None:
    df_base = _make_clean_ab_base(n_per_arm=240)
    rng = np.random.default_rng(85)
    unit_noise = rng.normal(0.0, 1.0, size=len(df_base))
    g = (df_base["variant"] == "treatment").to_numpy(dtype=float)
    flagged = []
    for sigma in (0.5, 0.25, 0.10, 0.01):
        df = df_base.copy()
        df["proxy_g"] = g + sigma * unit_noise
        rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
        flagged.append("POTENTIAL_LEAKAGE" in finding_codes(rep))
    assert flagged[0] is False and flagged[-1] is True
    assert flagged == sorted(flagged)


def test_inv_row_order_permutation_invariance_p05() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    df["leak_g"] = (df["variant"] == "treatment").astype(float)
    df_p = df.sample(frac=1.0, random_state=91).reset_index(drop=True)
    r1 = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    r2 = check(df_p, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert finding_codes(r1) == finding_codes(r2)
    assert findings_by_code(r1, "SUSPECTED_POST_TREATMENT")[0].details["value"] == pytest.approx(
        findings_by_code(r2, "SUSPECTED_POST_TREATMENT")[0].details["value"], abs=1e-12
    )


def test_inv_determinism_repeated_runs_p05() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    j1 = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0).to_json()
    assert j1 == j2


def test_inv_suspected_post_treatment_details_schema_and_types() -> None:
    rep = check(_make_mediator_ab(mediator_smd=1.5, n_per_arm=240), group="variant", metric="revenue", mode="ab", n_permutations=0)
    d = findings_by_code(rep, "SUSPECTED_POST_TREATMENT")[0].details
    assert set(d.keys()) == {"dimension", "metric", "value", "p_value", "q_value"}
    assert isinstance(d["dimension"], str) and isinstance(d["value"], float)


def test_inv_potential_leakage_numeric_details_schema_and_types() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["leak_y"] = df["revenue"]
    d = findings_by_code(check(df, group="variant", metric="revenue", mode="ab", n_permutations=0), "POTENTIAL_LEAKAGE")[0].details
    assert set(d.keys()) == {"corr_group", "corr_metric"}
    assert isinstance(d["corr_group"], float) and isinstance(d["corr_metric"], float)


def test_inv_potential_leakage_categorical_details_schema_and_types() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["cat_leak"] = np.where(df["variant"] == "treatment", "T", "C")
    d = findings_by_code(check(df, group="variant", metric="revenue", mode="ab", n_permutations=0), "POTENTIAL_LEAKAGE")[0].details
    assert set(d.keys()) == {"cramers_v", "p_value"}
    assert isinstance(d["cramers_v"], float) and isinstance(d["p_value"], float)


def test_inv_bad_control_risk_details_schema_and_types() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    d = findings_by_code(
        check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0),
        "BAD_CONTROL_RISK",
    )[0].details
    assert set(d.keys()) == {"post_treatment_columns", "triggered_in_other_checks"}
    assert isinstance(d["post_treatment_columns"], list) and isinstance(d["triggered_in_other_checks"], list)


def test_inv_post_treatment_whitespace_trimmed_and_empties_dropped() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    rep = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["  post_clicks  ", "", "   "], n_permutations=0)
    d = findings_by_code(rep, "BAD_CONTROL_RISK")[0].details
    assert d["post_treatment_columns"] == ["post_clicks"]
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(rep)


def test_inv_srm_direct_post_set_parameter_suppresses_candidate() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="revenue")
    df_c = df[df["variant"] == "control"]
    df_t = df[df["variant"] == "treatment"]
    dims = ["country", "platform", "tenure", "post_clicks"]
    f_without = run_srm_and_balance_checks(df_c, df_t, dims, spec, resolved_mode="ab", post_treatment=None)
    f_with = run_srm_and_balance_checks(df_c, df_t, dims, spec, resolved_mode="ab", post_treatment=["post_clicks"])
    assert any(f.code == "SUSPECTED_POST_TREATMENT" for f in f_without)
    assert all(f.code != "SUSPECTED_POST_TREATMENT" for f in f_with)


def test_inv_leakage_takes_precedence_over_balance_and_suspected_post() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["exact_g"] = (df["variant"] == "treatment").astype(float)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "POTENTIAL_LEAKAGE" in codes
    assert "COVARIATE_IMBALANCE" not in codes
    assert "SUSPECTED_POST_TREATMENT" not in codes


# ===========================================================================
# GROUP D: Dirty / Hostile Data Resilience (19 tests)
# ===========================================================================


def test_dirty_nan_in_leaked_numeric_column_still_detected() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["leak_g"] = (df["variant"] == "treatment").astype(float)
    df.loc[df.index % 5 == 0, "leak_g"] = np.nan
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" in finding_codes(rep)


def test_dirty_inf_in_leaked_numeric_column_handled_no_warning() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["leak_g"] = (df["variant"] == "treatment").astype(float)
    df.loc[0, "leak_g"] = np.inf
    df.loc[1, "leak_g"] = -np.inf
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_nan_in_metric_with_metric_leakage() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["rev_copy"] = df["revenue"]
    df.loc[df.index % 7 == 0, "revenue"] = np.nan
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" in finding_codes(rep)
    assert_strict_report_invariants(rep)


def test_dirty_nan_in_mediator_column_still_detected() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    df.loc[df.index % 6 == 0, "post_clicks"] = np.nan
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(rep)


def test_dirty_nan_in_categorical_mediator_still_detected() -> None:
    df = _make_clean_ab_base(n_per_arm=300)
    # 2 non-null values + NaN so auto-detection includes post_stage and treats NaN as "(missing)"
    df["post_stage"] = ["browse"] * 180 + ["cart"] * 45 + [np.nan] * 75 + ["browse"] * 60 + ["cart"] * 15 + [np.nan] * 225
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(rep)


def test_dirty_nan_in_group_column_p05() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    extra = df.iloc[:10].copy()
    extra["variant"] = np.nan
    rep = check(pd.concat([df, extra], ignore_index=True), group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(rep)


def test_dirty_percentage_string_metric_with_mediator() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    df["pct"] = df["revenue"].map(lambda v: f"{v:.1f}%")
    rep = check(df.drop(columns=["revenue"]), group="variant", metric="pct", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(rep)


def test_dirty_currency_metric_with_leakage() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["rev_copy"] = df["revenue"]
    df["usd"] = df["revenue"].map(lambda v: f"${v:,.2f}")
    rep = check(df.drop(columns=["revenue"]), group="variant", metric="usd", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" in finding_codes(rep)


def test_dirty_utf8_bom_csv_p05(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_mediator_ab(mediator_smd=1.5, n_per_arm=300), tmp_path, name="bom.csv", bom=True)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(check(p, group="variant", metric="revenue", mode="ab", n_permutations=0))
    assert "BAD_CONTROL_RISK" in finding_codes(
        check(p, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0)
    )


def test_dirty_gbk_csv_chinese_mediator_and_leakage(tmp_path: Path) -> None:
    df = _make_clean_ab_base(n_per_arm=300)
    df["点击阶段"] = ["未点击"] * 225 + ["已下单"] * 75 + ["未点击"] * 75 + ["已下单"] * 225
    df["分组别名"] = np.where(df["variant"] == "treatment", "实验组", "对照组")
    p = write_csv_tmp(df, tmp_path, name="gbk.csv", encoding="gbk")
    rep = check(p, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(rep)
    assert "POTENTIAL_LEAKAGE" in finding_codes(rep)


def test_dirty_semicolon_csv_p05(tmp_path: Path) -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["leak_g"] = (df["variant"] == "treatment").astype(float)
    p = write_csv_tmp(df, tmp_path, name="semi.csv", sep=";")
    assert "POTENTIAL_LEAKAGE" in finding_codes(check(p, group="variant", metric="revenue", mode="ab", n_permutations=0))


def test_dirty_tab_tsv_p05(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_mediator_ab(mediator_smd=1.5, n_per_arm=300), tmp_path, name="tab.tsv", sep="\t")
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(check(p, group="variant", metric="revenue", mode="ab", n_permutations=0))


def test_dirty_pipe_csv_p05(tmp_path: Path) -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["leak_y"] = df["revenue"]
    p = write_csv_tmp(df, tmp_path, name="pipe.csv", sep="|")
    assert "POTENTIAL_LEAKAGE" in finding_codes(check(p, group="variant", metric="revenue", mode="ab", n_permutations=0))


def test_dirty_at_delimiter_csv_p05(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_mediator_ab(mediator_smd=1.5, n_per_arm=300), tmp_path, name="at.csv", sep="@")
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(check(p, group="variant", metric="revenue", mode="ab", n_permutations=0))


def test_dirty_whitespace_padded_group_labels_p05() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    df["variant"] = df["variant"].map(lambda s: f" {s} ")
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(check(df, group="variant", metric="revenue", mode="ab", n_permutations=0))


def test_dirty_boolean_and_float_group_labels_p05() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    df_b = df.copy()
    df_b["variant"] = df_b["variant"] == "treatment"
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(check(df_b, group="variant", metric="revenue", mode="ab", n_permutations=0))

    df_f = df.copy()
    df_f["variant"] = np.where(df_f["variant"] == "treatment", 1.0, 0.0)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(check(df_f, group="variant", metric="revenue", mode="ab", n_permutations=0))


def test_dirty_multi_arm_group_explicit_selection_p05() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    arm_c = df.iloc[:100].copy()
    arm_c["variant"] = "holdout"
    rep = check(
        pd.concat([df, arm_c], ignore_index=True),
        group="variant",
        metric="revenue",
        control="control",
        treatment="treatment",
        mode="ab",
        n_permutations=0,
    )
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(rep)


def test_dirty_nonexistent_post_treatment_col_raises_validation_error() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=120)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_click"], n_permutations=0)
    assert exc_info.value.hint and "post_clicks" in exc_info.value.hint


def test_dirty_zero_control_mean_and_negative_metric_p05() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    c_mean = float(df.loc[df["variant"] == "control", "revenue"].mean())
    df["revenue"] = df["revenue"] - c_mean
    df["leak_y"] = df["revenue"]
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert rep.overall.rel_diff is None
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(rep)
    assert "POTENTIAL_LEAKAGE" in finding_codes(rep)
    assert_strict_report_invariants(rep)


# ===========================================================================
# GROUP E: API / CLI / Formatter / Catalog / Config Contracts (20 tests)
# ===========================================================================


def test_contract_verdict_after_marking_post_treatment_becomes_looks_sound() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=300)
    r1 = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert r1.verdict == "DO_NOT_TRUST_YET"
    assert r1.has_critical is True

    r2 = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0)
    assert r2.verdict == "LOOKS_SOUND"
    assert r2.has_critical is False
    assert "BAD_CONTROL_RISK" in finding_codes(r2)


def test_contract_verdict_warning_on_potential_leakage_only() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["alias_g"] = (df["variant"] == "treatment").astype(float)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "POTENTIAL_LEAKAGE" in finding_codes(rep)
    assert rep.has_critical is False
    assert rep.verdict == "PROCEED_WITH_CAUTION"


def test_contract_passed_checks_multiplicity_passes_on_info_bad_control() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    rep = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0)
    assert "BAD_CONTROL_RISK" in finding_codes(rep)
    assert "multiplicity" in rep.passed_checks


def test_contract_passed_checks_omits_srm_balance_on_leakage() -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["alias_g"] = (df["variant"] == "treatment").astype(float)
    rep = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "srm_balance" not in rep.passed_checks


def test_contract_next_question_suggests_post_treatment_flag() -> None:
    rep = check(_make_mediator_ab(mediator_smd=1.5, n_per_arm=300), group="variant", metric="revenue", mode="ab", n_permutations=0)
    q = findings_by_code(rep, "SUSPECTED_POST_TREATMENT")[0].next_question
    assert q is not None and "--post-treatment post_clicks" in q


def test_contract_next_question_populated_leakage_and_bad_control() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    df["leak_g"] = (df["variant"] == "treatment").astype(float)
    rep = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0)
    assert findings_by_code(rep, "POTENTIAL_LEAKAGE")[0].next_question
    assert findings_by_code(rep, "BAD_CONTROL_RISK")[0].next_question


def test_contract_strict_json_invariants_all_p05_codes() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    df["leak_g"] = (df["variant"] == "treatment").astype(float)
    assert_strict_report_invariants(check(df, group="variant", metric="revenue", mode="ab", n_permutations=0))
    assert_strict_report_invariants(
        check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0)
    )


def test_contract_to_text_compact_and_verbose_p05() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    r1 = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" in r1.to_text(verbose=True)

    r2 = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0)
    assert "BAD_CONTROL_RISK" in r2.to_text(verbose=False)
    assert "BAD_CONTROL_RISK" in r2.to_text(verbose=True)


def test_contract_to_markdown_p05() -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    df["leak_g"] = (df["variant"] == "treatment").astype(float)
    md1 = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0).to_markdown()
    assert "SUSPECTED_POST_TREATMENT" in md1 and "POTENTIAL_LEAKAGE" in md1
    md2 = check(df, group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0).to_markdown()
    assert "BAD_CONTROL_RISK" in md2


def test_contract_cli_check_exit_0_default_p05(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_mediator_ab(mediator_smd=1.5, n_per_arm=240), tmp_path)
    assert cli_main(["check", str(p), "--group", "variant", "--metric", "revenue", "--mode", "ab", "--permutations", "0"]) == 0
    assert "SUSPECTED_POST_TREATMENT" in capsys.readouterr().out


def test_contract_cli_strict_exit_0_on_leakage_warning(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    df = _make_clean_ab_base(n_per_arm=240)
    df["alias_g"] = (df["variant"] == "treatment").astype(float)
    p = write_csv_tmp(df, tmp_path)
    assert cli_main(["check", str(p), "--group", "variant", "--metric", "revenue", "--mode", "ab", "--permutations", "0", "--strict"]) == 0
    assert "POTENTIAL_LEAKAGE" in capsys.readouterr().out


def test_contract_cli_strict_exit_2_before_and_exit_0_after_post_treatment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = write_csv_tmp(_make_mediator_ab(mediator_smd=1.5, n_per_arm=300), tmp_path)
    assert cli_main(["check", str(p), "--group", "variant", "--metric", "revenue", "--mode", "ab", "--permutations", "0", "--strict"]) == 2
    _ = capsys.readouterr()

    assert cli_main(
        [
            "check",
            str(p),
            "--group",
            "variant",
            "--metric",
            "revenue",
            "--mode",
            "ab",
            "--post-treatment",
            "post_clicks",
            "--permutations",
            "0",
            "--strict",
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "LOOKS_SOUND" in out and "BAD_CONTROL_RISK" in out


def test_contract_cli_post_treatment_comma_separated_multiple(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    df["post_cart"] = df["post_clicks"] * 2.0
    p = write_csv_tmp(df, tmp_path)
    rc = cli_main(
        [
            "check",
            str(p),
            "--group",
            "variant",
            "--metric",
            "revenue",
            "--mode",
            "ab",
            "--post-treatment",
            "post_clicks, post_cart",
            "--permutations",
            "0",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    bc = next(f for f in payload["findings"] if f["code"] == "BAD_CONTROL_RISK")
    assert bc["details"]["post_treatment_columns"] == ["post_clicks", "post_cart"]


def test_contract_cli_invalid_post_treatment_exits_1_with_hint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_mediator_ab(mediator_smd=1.5, n_per_arm=120), tmp_path)
    rc = cli_main(
        ["check", str(p), "--group", "variant", "--metric", "revenue", "--post-treatment", "post_click", "--permutations", "0"]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "not found" in err and "post_clicks" in err


def test_contract_cli_format_json_and_md_p05(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    df["leak_g"] = (df["variant"] == "treatment").astype(float)
    p = write_csv_tmp(df, tmp_path)
    assert cli_main(
        ["check", str(p), "--group", "variant", "--metric", "revenue", "--mode", "ab", "--post-treatment", "post_clicks", "--permutations", "0", "--format", "json"]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    codes = {f["code"] for f in payload["findings"]}
    assert "BAD_CONTROL_RISK" in codes and "POTENTIAL_LEAKAGE" in codes

    assert cli_main(
        ["check", str(p), "--group", "variant", "--metric", "revenue", "--mode", "ab", "--post-treatment", "post_clicks", "--permutations", "0", "--format", "md"]
    ) == 0
    md = capsys.readouterr().out
    assert "BAD_CONTROL_RISK" in md and "POTENTIAL_LEAKAGE" in md


def test_contract_cli_shorthand_with_post_treatment(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = write_csv_tmp(_make_mediator_ab(mediator_smd=1.5, n_per_arm=240), tmp_path)
    rc = cli_main([str(p), "--group", "variant", "--metric", "revenue", "--mode", "ab", "--post-treatment", "post_clicks", "--permutations", "0"])
    assert rc == 0
    assert "BAD_CONTROL_RISK" in capsys.readouterr().out


def test_contract_cli_explain_all_three_p05_codes_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    expected_probes = {
        "SUSPECTED_POST_TREATMENT": "srm",
        "POTENTIAL_LEAKAGE": "srm",
        "BAD_CONTROL_RISK": "multiplicity",
    }
    for code, probe in expected_probes.items():
        assert cli_main(["explain", code]) == 0
        assert f"Code: {code}" in capsys.readouterr().out
        assert cli_main(["explain", code, "--format", "json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["code"] == code and doc["probe"] == probe


def test_contract_cli_list_checks_contains_all_three_p05_codes(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list-checks", "--format", "json"]) == 0
    by_code = {item["code"]: item for item in json.loads(capsys.readouterr().out)}
    assert by_code["SUSPECTED_POST_TREATMENT"]["probe"] == "srm"
    assert by_code["POTENTIAL_LEAKAGE"]["probe"] == "srm"
    assert by_code["BAD_CONTROL_RISK"]["probe"] == "multiplicity"


def test_contract_check_path_matches_dataframe_p05(tmp_path: Path) -> None:
    df = _make_mediator_ab(mediator_smd=1.5, n_per_arm=240)
    df["leak_g"] = (df["variant"] == "treatment").astype(float)
    p = write_csv_tmp(df, tmp_path)
    r_df = check(df, group="variant", metric="revenue", mode="ab", n_permutations=0)
    r_p = check(p, group="variant", metric="revenue", mode="ab", n_permutations=0)
    assert finding_codes(r_df) == finding_codes(r_p)
    assert findings_by_code(r_df, "SUSPECTED_POST_TREATMENT")[0].details["value"] == pytest.approx(
        findings_by_code(r_p, "SUSPECTED_POST_TREATMENT")[0].details["value"], abs=1e-10
    )


def test_contract_post_treatment_also_excludes_from_hte_probe() -> None:
    """Marking a downstream variable in --post-treatment stops it from triggering HTE heterogeneity too."""
    rng = np.random.default_rng(97)
    n = 300
    # Downstream variable where effect differs massively between strata (A: -5, B: +10)
    post_seg = ["A"] * 150 + ["B"] * 150 + ["A"] * 150 + ["B"] * 150
    y = np.concatenate(
        [
            rng.normal(20.0, 2.0, 150),
            rng.normal(20.0, 2.0, 150),
            rng.normal(15.0, 2.0, 150),
            rng.normal(30.0, 2.0, 150),
        ]
    )
    df = pd.DataFrame({"variant": ["control"] * n + ["treatment"] * n, "post_seg": post_seg, "y": y})
    r_before = check(df, group="variant", metric="y", mode="ab", n_permutations=0)
    assert "HTE_SIGNIFICANT_HETEROGENEITY" in finding_codes(r_before)

    r_after = check(df, group="variant", metric="y", mode="ab", post_treatment=["post_seg"], n_permutations=0)
    assert "HTE_SIGNIFICANT_HETEROGENEITY" not in finding_codes(r_after)
    assert "BAD_CONTROL_RISK" in finding_codes(r_after)
