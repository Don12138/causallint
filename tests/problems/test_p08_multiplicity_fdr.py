"""Problem P08: Multiple Testing / Post-Hoc Subgroup Fishing (BH-FDR) & Bad Control test suite.

Covers ``src/causallint/checks/multiplicity.py`` (``FDR_NOISE_SUBGROUPS``,
``FDR_SUBGROUP_CAUTION``, ``BAD_CONTROL_RISK``) and ``bh_fdr`` in ``src/causallint/stats.py``,
exact cross-checks against ``scipy.stats.false_discovery_control``, dirty inputs, and CLI contracts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causallint import InputValidationError, Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks.multiplicity import run_multiplicity_and_bad_control_checks
from causallint.cli import main
from causallint.stats import bh_fdr
from causallint.types import Finding, MixShiftBreakdown, OverallEffect, StratumRow
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _dummy_overall(p_value: float = 0.50, abs_diff: float = 0.05) -> OverallEffect:
    return OverallEffect(
        control_label="control",
        treatment_label="treatment",
        n_control=500,
        n_treatment=500,
        control_value=10.0,
        treatment_value=10.0 + abs_diff,
        abs_diff=abs_diff,
        rel_diff=abs_diff / 10.0,
        se=0.2,
        p_value=p_value,
        ci_low=abs_diff - 0.392,
        ci_high=abs_diff + 0.392,
        test_name="welch_t",
    )


def _make_breakdown(
    dim: str,
    p_values: list[float | None],
    *,
    merged_flags: list[bool] | None = None,
    zero_support_flags: list[bool] | None = None,
) -> MixShiftBreakdown:
    n = len(p_values)
    m_flags = merged_flags or [False] * n
    z_flags = zero_support_flags or [False] * n
    strata = [
        StratumRow(
            stratum=f"s_{i}",
            n_control=0 if z_flags[i] else 50,
            n_treatment=50,
            weight_control=0.0 if z_flags[i] else 1.0 / max(n, 1),
            weight_treatment=1.0 / max(n, 1),
            control_value=None if z_flags[i] else 10.0,
            treatment_value=10.5,
            abs_diff=None if z_flags[i] else 0.5,
            p_value=p_values[i],
            q_value=None,
            is_merged_other=m_flags[i],
            is_zero_support=z_flags[i],
        )
        for i in range(n)
    ]
    return MixShiftBreakdown(
        dimension=dim,
        total_delta=0.1,
        rate_effect=0.1,
        mix_effect=0.0,
        support_gap_effect=0.0,
        mix_share_pct=0.0,
        standardized_diff=0.1,
        attenuation_pct=0.0,
        strata=strata,
    )


def _make_fishing_df(
    n_per_arm: int = 500,
    n_dims: int = 25,
    *,
    effect: float = 0.0,
    kind: str = "continuous",
    seed: int = 42,
) -> pd.DataFrame:
    """Create a multi-dimension table for end-to-end subgroup fishing tests."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_arm
    data: dict[str, object] = {"variant": ["control"] * n_per_arm + ["treatment"] * n_per_arm}
    for i in range(n_dims):
        data[f"dim_{i:02d}"] = rng.choice(["A", "B", "C"], size=n)

    if kind == "binary":
        yc = rng.binomial(1, 0.30, size=n_per_arm)
        yt = rng.binomial(1, min(0.95, 0.30 + effect), size=n_per_arm)
        data["outcome"] = np.concatenate([yc, yt])
    elif kind == "ratio":
        dc = rng.integers(2, 10, size=n_per_arm).astype(float)
        dt = rng.integers(2, 10, size=n_per_arm).astype(float)
        nc = rng.binomial(dc.astype(int), 0.25).astype(float)
        nt = rng.binomial(dt.astype(int), min(0.95, 0.25 + effect)).astype(float)
        data["orders"] = np.concatenate([nc, nt])
        data["visits"] = np.concatenate([dc, dt])
    else:
        yc = rng.normal(0.0, 1.0, size=n_per_arm)
        yt = rng.normal(0.0, 1.0, size=n_per_arm)
        yc = yc - np.mean(yc)
        # Small non-zero offset (+0.02) when effect==0 keeps overall strictly null (p > 0.7)
        # without floating-point ±1e-16 zero-mean cancellation.
        yt = yt - np.mean(yt) + (0.02 if effect == 0.0 else effect)
        data["outcome"] = np.concatenate([yc, yt])
    return pd.DataFrame(data)


# =============================================================================
# Section 1: True-Positive Detection Regimes (25 tests)
# =============================================================================


def test_tp_fdr_noise_subgroups_warning_3plus_hits_null_overall() -> None:
    df = _make_fishing_df(600, n_dims=30, effect=0.0, seed=42)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert rep.overall.p_value >= 0.05
    hits = findings_by_code(rep, "FDR_NOISE_SUBGROUPS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.WARNING
    assert hits[0].details["fdr_failed_count"] >= 3


def test_tp_fdr_noise_subgroups_info_exact_1_hit_null_overall() -> None:
    bd = _make_breakdown("d1", [0.02, 0.30, 0.45, 0.60, 0.80])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.40), alpha=0.05)
    assert len(hits) == 1
    assert hits[0].code == "FDR_NOISE_SUBGROUPS"
    assert hits[0].severity is Severity.INFO
    assert hits[0].details["fdr_failed_count"] == 1


def test_tp_fdr_noise_subgroups_info_exact_2_hits_null_overall() -> None:
    bd = _make_breakdown("d1", [0.02, 0.03, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.35), alpha=0.05)
    assert len(hits) == 1
    assert hits[0].code == "FDR_NOISE_SUBGROUPS"
    assert hits[0].severity is Severity.INFO
    assert hits[0].details["fdr_failed_count"] == 2


def test_tp_fdr_noise_subgroups_exact_3_hits_escalates_to_warning() -> None:
    bd = _make_breakdown("d1", [0.015, 0.025, 0.04, 0.30, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05)
    assert len(hits) == 1
    assert hits[0].code == "FDR_NOISE_SUBGROUPS"
    assert hits[0].severity is Severity.WARNING
    assert hits[0].details["fdr_failed_count"] == 3


def test_tp_fdr_noise_subgroups_continuous_metric_end_to_end() -> None:
    df = _make_fishing_df(500, n_dims=35, effect=0.0, kind="continuous", seed=801)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_tp_fdr_noise_subgroups_binary_metric_end_to_end() -> None:
    df = _make_fishing_df(600, n_dims=35, effect=0.0, kind="binary", seed=802)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_tp_fdr_noise_subgroups_ratio_metric_end_to_end() -> None:
    df = _make_fishing_df(500, n_dims=35, effect=0.0, kind="ratio", seed=803)
    rep = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_tp_fdr_noise_subgroups_continuous_covariate_quantile_bins() -> None:
    rng = np.random.default_rng(804)
    n = 1000
    data: dict[str, object] = {
        "variant": ["control"] * 500 + ["treatment"] * 500,
        "outcome": rng.normal(0.0, 1.0, size=n),
    }
    for i in range(20):
        data[f"cont_{i:02d}"] = rng.normal(0.0, 1.0, size=n)
    rep = check(pd.DataFrame(data), group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)
    assert any(len(bd.strata) == 4 for bd in rep.mix_shifts)


def test_tp_fdr_noise_subgroups_mixed_categorical_and_continuous_dims() -> None:
    rng = np.random.default_rng(809)
    n = 800
    yc = rng.normal(0.0, 1.0, size=400)
    yt = rng.normal(0.0, 1.0, size=400)
    yc -= np.mean(yc)
    yt -= np.mean(yt)
    data: dict[str, object] = {
        "variant": ["control"] * 400 + ["treatment"] * 400,
        "outcome": np.concatenate([yc, yt]),
    }
    for i in range(12):
        data[f"cat_{i:02d}"] = rng.choice(["X", "Y", "Z"], size=n)
        data[f"num_{i:02d}"] = rng.uniform(0.0, 100.0, size=n)
    rep = check(pd.DataFrame(data), group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_tp_fdr_noise_subgroups_with_unit_clustering() -> None:
    rng = np.random.default_rng(806)
    n_u = 250
    rows = []
    dims_u = {f"d_{k:02d}": rng.choice(["A", "B", "C"], size=2 * n_u) for k in range(25)}
    y_u = rng.normal(0.0, 1.0, size=2 * n_u)
    for idx in range(2 * n_u):
        arm = "control" if idx < n_u else "treatment"
        uid = f"u_{idx}"
        for rep_i in range(2):
            row = {"user_id": uid, "variant": arm, "outcome": float(y_u[idx] + 0.1 * rep_i)}
            for k in range(25):
                row[f"d_{k:02d}"] = str(dims_u[f"d_{k:02d}"][idx])
            rows.append(row)
    rep = check(pd.DataFrame(rows), group="variant", metric="outcome", unit="user_id", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_tp_fdr_subgroup_caution_significant_overall_exact_2_failed_strata() -> None:
    bd = _make_breakdown("d1", [0.02, 0.03, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.01), alpha=0.05)
    assert len(hits) == 1
    assert hits[0].code == "FDR_SUBGROUP_CAUTION"
    assert hits[0].severity is Severity.INFO
    assert hits[0].details["fdr_failed_count"] == 2


def test_tp_fdr_subgroup_caution_significant_overall_many_failed_stays_info() -> None:
    bd = _make_breakdown("d1", [0.015, 0.02, 0.025, 0.03, 0.04, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.005), alpha=0.05)
    assert len(hits) == 1
    assert hits[0].code == "FDR_SUBGROUP_CAUTION"
    assert hits[0].severity is Severity.INFO
    assert hits[0].details["fdr_failed_count"] == 5


def test_tp_fdr_subgroup_caution_end_to_end_weak_true_effect_many_dims() -> None:
    # Weak real effect (p < 0.05 overall) sliced across 25 dims so multiple strata have raw p < 0.05 but q >= 0.05
    df = _make_fishing_df(600, n_dims=25, effect=0.14, kind="continuous", seed=813)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert rep.overall.p_value < 0.05
    hits = findings_by_code(rep, "FDR_SUBGROUP_CAUTION")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO


def test_tp_examples_capped_at_5_and_sorted_by_p_value() -> None:
    pvals = [0.045, 0.018, 0.035, 0.012, 0.041, 0.022, 0.029, 0.038] + [0.60] * 30
    bd = _make_breakdown("d1", pvals)
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05)
    examples = hits[0].details["examples"]
    assert len(examples) == 5
    ex_p = [e["p_value"] for e in examples]
    assert ex_p == sorted(ex_p)
    assert ex_p == [0.012, 0.018, 0.022, 0.029, 0.035]


def test_tp_summary_includes_top_3_examples_and_counts() -> None:
    bd = _make_breakdown("region", [0.015, 0.025, 0.035, 0.045, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.40), alpha=0.05)
    summary = hits[0].summary
    assert "4 of 10" in summary
    assert "region=s_0" in summary and "region=s_1" in summary and "region=s_2" in summary
    assert "region=s_3" not in summary


def test_tp_partial_survival_some_strata_pass_fdr_others_fail() -> None:
    # 1e-5 survives BH-FDR (q = 1e-4 < 0.05), while 0.02, 0.03, 0.04 fail (q >= 0.05)
    bd = _make_breakdown("d1", [1e-5, 0.02, 0.03, 0.04, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05)
    d = hits[0].details
    assert d["total_subgroups_tested"] == 10
    assert d["raw_significant_count"] == 4
    assert d["fdr_failed_count"] == 3


def test_tp_bad_control_risk_info_single_post_treatment_col() -> None:
    df = _make_fishing_df(200, n_dims=2, effect=0.5, seed=817)
    df["post_clicks"] = np.where(df["variant"] == "treatment", 10.0, 2.0)
    rep = check(df, group="variant", metric="outcome", post_treatment=["post_clicks"], mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "BAD_CONTROL_RISK")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert hits[0].dimension == "post_clicks"
    assert all(bd.dimension != "post_clicks" for bd in rep.mix_shifts)


def test_tp_bad_control_risk_info_multiple_post_treatment_cols() -> None:
    df = _make_fishing_df(200, n_dims=1, effect=0.5, seed=818)
    df["p1"] = np.arange(len(df), dtype=float) % 5
    df["p2"] = np.arange(len(df), dtype=float) % 3
    rep = check(df, group="variant", metric="outcome", post_treatment=["p1", "p2"], mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "BAD_CONTROL_RISK")
    assert len(hits) == 1
    assert hits[0].dimension == "p1, p2"
    assert hits[0].details["post_treatment_columns"] == ["p1", "p2"]


def test_tp_bad_control_risk_warning_when_col_triggered_in_existing_findings() -> None:
    prior = [Finding(code="COVARIATE_IMBALANCE", check="srm", severity=Severity.WARNING, dimension="mediator", summary="shifted")]
    hits = run_multiplicity_and_bad_control_checks([], prior, _dummy_overall(), post_treatment=["mediator", "clean_post"])
    assert len(hits) == 1
    assert hits[0].code == "BAD_CONTROL_RISK"
    assert hits[0].severity is Severity.WARNING
    assert hits[0].details["triggered_in_other_checks"] == ["mediator"]


def test_tp_bad_control_risk_runs_even_when_no_other_candidate_dims_exist() -> None:
    rng = np.random.default_rng(820)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 100 + ["treatment"] * 100,
            "post_m": rng.normal(0, 1, 200),
            "outcome": rng.normal(0, 1, 200),
        }
    )
    rep = check(df, group="variant", metric="outcome", post_treatment=["post_m"], mode="ab", n_permutations=0)
    assert rep.mix_shifts == []
    assert "BAD_CONTROL_RISK" in finding_codes(rep)


def test_tp_bad_control_suppresses_suspected_post_treatment_flag() -> None:
    rng = np.random.default_rng(821)
    n = 1000
    is_t = np.array([0] * 500 + [1] * 500)
    df = pd.DataFrame(
        {
            "variant": np.where(is_t == 1, "treatment", "control"),
            "c1": rng.choice(["A", "B"], size=n),
            "c2": rng.choice(["X", "Y"], size=n),
            "post_eng": 2.0 + 4.0 * is_t + rng.normal(0, 1, n),
            "outcome": 10.0 + 1.0 * is_t + rng.normal(0, 3, n),
        }
    )
    r_before = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" in finding_codes(r_before)

    r_after = check(df, group="variant", metric="outcome", post_treatment=["post_eng"], mode="ab", n_permutations=0)
    assert "SUSPECTED_POST_TREATMENT" not in finding_codes(r_after)
    assert "BAD_CONTROL_RISK" in finding_codes(r_after)


def test_tp_custom_alpha_010_expands_raw_sig_pool() -> None:
    bd = _make_breakdown("d1", [0.07, 0.30, 0.50, 0.70, 0.90])
    assert run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05) == []
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.10)
    assert len(hits) == 1 and hits[0].code == "FDR_NOISE_SUBGROUPS"


def test_tp_custom_alpha_001_stricter_fdr_threshold() -> None:
    # p=0.005 across 5 tests -> q=0.025: passes at alpha=0.05, fails at alpha=0.01
    bd = _make_breakdown("d1", [0.005, 0.30, 0.50, 0.70, 0.90])
    assert run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05) == []
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.01)
    assert len(hits) == 1 and hits[0].code == "FDR_NOISE_SUBGROUPS"


def test_tp_global_fdr_pooling_across_dimensions_causes_failure() -> None:
    # Alone: d1 has 2 strata [0.02, 0.50] -> q = [0.04, 0.50] -> passes FDR
    bd1 = _make_breakdown("d1", [0.02, 0.50])
    assert run_multiplicity_and_bad_control_checks([bd1], [], _dummy_overall(p_value=0.50), alpha=0.05) == []

    # Pooled with 3 more null dims (8 strata total): q for 0.02 becomes 0.16 >= 0.05 -> fails FDR!
    bds = [
        _make_breakdown("d1", [0.02, 0.50]),
        _make_breakdown("d2", [0.40, 0.60]),
        _make_breakdown("d3", [0.55, 0.70]),
        _make_breakdown("d4", [0.80, 0.90]),
    ]
    hits = run_multiplicity_and_bad_control_checks(bds, [], _dummy_overall(p_value=0.50), alpha=0.05)
    assert len(hits) == 1 and hits[0].code == "FDR_NOISE_SUBGROUPS"
    assert pytest.approx(bds[0].strata[0].q_value, abs=1e-12) == 0.16


def test_tp_both_fdr_noise_and_bad_control_emitted_together() -> None:
    df = _make_fishing_df(500, n_dims=30, effect=0.0, seed=42)
    df["post_col"] = np.arange(len(df), dtype=float)
    rep = check(df, group="variant", metric="outcome", post_treatment=["post_col"], mode="ab", n_permutations=0)
    codes = finding_codes(rep)
    assert "FDR_NOISE_SUBGROUPS" in codes
    assert "BAD_CONTROL_RISK" in codes


# =============================================================================
# Section 2: True-Negative & Boundary Anti-False-Positive Regimes (20 tests)
# =============================================================================


def test_tn_no_raw_significant_subgroups_null_overall() -> None:
    bd = _make_breakdown("d1", [0.12, 0.35, 0.58, 0.89])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05)
    assert hits == []


def test_tn_all_raw_sig_subgroups_survive_fdr_null_overall() -> None:
    bd = _make_breakdown("d1", [0.001, 0.002, 0.50, 0.70])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.60), alpha=0.05)
    assert hits == []
    assert bd.strata[0].q_value is not None and bd.strata[0].q_value < 0.05


def test_tn_all_raw_sig_subgroups_survive_fdr_significant_overall() -> None:
    bd = _make_breakdown("d1", [1e-5, 2e-5, 3e-5, 4e-5])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=1e-6), alpha=0.05)
    assert hits == []


def test_tn_sig_overall_single_failed_stratum_no_caution() -> None:
    bd = _make_breakdown("d1", [0.02, 0.30, 0.50, 0.70, 0.90])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.001), alpha=0.05)
    assert hits == []


def test_tn_single_stratum_tested_q_equals_p_never_fails_fdr() -> None:
    bd = _make_breakdown("d1", [0.03])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05)
    assert hits == []
    assert pytest.approx(bd.strata[0].q_value, abs=1e-12) == 0.03


def test_tn_merged_other_stratum_excluded_from_fdr() -> None:
    bd = _make_breakdown("d1", [0.02, 0.40, 0.60, 0.80], merged_flags=[True, False, False, False])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05)
    assert hits == []
    assert bd.strata[0].q_value is None
    assert bd.strata[1].q_value is not None


def test_tn_zero_support_stratum_excluded_from_fdr() -> None:
    bd = _make_breakdown("d1", [None, 0.40, 0.60], zero_support_flags=[True, False, False])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05)
    assert hits == []
    assert bd.strata[0].q_value is None


def test_tn_none_pvalue_stratum_excluded_without_crashing() -> None:
    bd = _make_breakdown("d1", [None, None, 0.50])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05)
    assert hits == []
    assert bd.strata[0].q_value is None and bd.strata[2].q_value == pytest.approx(0.50)


def test_tn_empty_breakdowns_no_post_treatment_returns_empty() -> None:
    assert run_multiplicity_and_bad_control_checks([], [], _dummy_overall()) == []


def test_tn_no_candidate_dims_skips_multiplicity_in_engine() -> None:
    rng = np.random.default_rng(830)
    df = pd.DataFrame({"variant": ["control"] * 100 + ["treatment"] * 100, "outcome": rng.normal(0, 1, 200)})
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert any(sk.check == "simpson_mixshift_overlap_multiplicity" for sk in rep.skipped_checks)
    assert "FDR_NOISE_SUBGROUPS" not in finding_codes(rep)


def test_tn_high_cardinality_id_column_excluded_from_fdr_pool() -> None:
    rng = np.random.default_rng(831)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 150 + ["treatment"] * 150,
            "raw_id": [f"id_{i}" for i in range(300)],
            "seg": rng.choice(["A", "B"], size=300),
            "outcome": rng.normal(0, 1, 300),
        }
    )
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert [bd.dimension for bd in rep.mix_shifts] == ["seg"]


def test_tn_leakage_column_excluded_from_fdr_pool() -> None:
    rng = np.random.default_rng(832)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 150 + ["treatment"] * 150,
            "variant_alias": [0] * 150 + [1] * 150,
            "seg": rng.choice(["A", "B"], size=300),
            "outcome": rng.normal(0, 1, 300),
        }
    )
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert all(bd.dimension != "variant_alias" for bd in rep.mix_shifts)


def test_tn_explicit_dims_restricts_fdr_testing_scope() -> None:
    df = _make_fishing_df(400, n_dims=25, effect=0.0, seed=42)
    rep = check(df, group="variant", metric="outcome", dims=["dim_00"], mode="ab", n_permutations=0)
    assert [bd.dimension for bd in rep.mix_shifts] == ["dim_00"]


def test_tn_exact_boundary_raw_p_equals_alpha_not_raw_sig() -> None:
    bd = _make_breakdown("d1", [0.05, 0.50, 0.60, 0.70])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05)
    assert hits == []


def test_tn_exact_boundary_q_just_below_alpha_passes_fdr() -> None:
    # 0.0124 * 4 / 1 = 0.0496 < 0.05
    bd = _make_breakdown("d1", [0.0124, 0.50, 0.60, 0.70])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05)
    assert hits == []
    assert bd.strata[0].q_value == pytest.approx(0.0496, abs=1e-12)


def test_tn_exact_boundary_overall_p_equals_alpha_uses_null_branch() -> None:
    bd = _make_breakdown("d1", [0.02, 0.03, 0.40, 0.60, 0.80])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.05), alpha=0.05)
    assert len(hits) == 1 and hits[0].code == "FDR_NOISE_SUBGROUPS"


def test_tn_1_or_2_noise_hits_stay_info_looks_sound() -> None:
    # Construct end-to-end table with 1 dim having 2 noise hits? Use direct check + engine contract
    bd = _make_breakdown("d1", [0.02, 0.03, 0.50, 0.60, 0.70, 0.80])
    hits = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50), alpha=0.05)
    assert len(hits) == 1 and hits[0].severity is Severity.INFO


def test_tn_no_post_treatment_flag_emits_no_bad_control() -> None:
    bd = _make_breakdown("d1", [0.40, 0.60])
    assert run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(), post_treatment=None) == []
    assert run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(), post_treatment=[]) == []


def test_tn_clean_ab_two_dims_no_false_fdr_warning() -> None:
    df = _make_fishing_df(400, n_dims=2, effect=0.5, seed=839)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" not in finding_codes(rep)
    assert "multiplicity" in rep.passed_checks


def test_tn_bh_fdr_empty_list_returns_empty() -> None:
    assert bh_fdr([]) == []


# =============================================================================
# Section 3: Mathematical Invariants & Exact Numerical Cross-Checks (23 tests)
# =============================================================================


def test_math_bh_fdr_exact_match_scipy_random_pvalues() -> None:
    rng = np.random.default_rng(840)
    pvals = rng.uniform(0.0, 1.0, size=50).tolist()
    q_ours = bh_fdr(pvals)
    q_ref = stats.false_discovery_control(pvals, method="bh")
    assert np.allclose(q_ours, q_ref, atol=1e-12)


def test_math_bh_fdr_exact_match_scipy_extreme_pvalues() -> None:
    pvals = [1e-300, 1e-15, 0.001, 0.049, 0.05, 0.999, 1.0]
    q_ours = bh_fdr(pvals)
    q_ref = stats.false_discovery_control(pvals, method="bh")
    assert np.allclose(q_ours, q_ref, atol=1e-12)


def test_math_bh_fdr_single_element_identity() -> None:
    for p in (0.0, 0.001, 0.05, 0.42, 1.0):
        assert bh_fdr([p]) == [pytest.approx(p, abs=1e-15)]


def test_math_bh_fdr_all_zeros() -> None:
    assert bh_fdr([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]


def test_math_bh_fdr_all_ones() -> None:
    assert bh_fdr([1.0, 1.0, 1.0, 1.0]) == [1.0, 1.0, 1.0, 1.0]


def test_math_bh_fdr_tied_pvalues_receive_identical_qvalues() -> None:
    q = bh_fdr([0.02, 0.50, 0.02, 0.02])
    expected = 0.02 * 4 / 3
    assert pytest.approx(q[0], abs=1e-12) == expected
    assert pytest.approx(q[2], abs=1e-12) == expected
    assert pytest.approx(q[3], abs=1e-12) == expected
    assert pytest.approx(q[1], abs=1e-12) == 0.50


def test_math_bh_fdr_step_up_monotonicity_enforcement() -> None:
    # raw_q = [0.03, 0.0585, 0.04] -> right-to-left min pulls index 1 down to 0.04
    q = bh_fdr([0.01, 0.039, 0.04])
    assert pytest.approx(q[0], abs=1e-12) == 0.03
    assert pytest.approx(q[1], abs=1e-12) == 0.04
    assert pytest.approx(q[2], abs=1e-12) == 0.04


def test_math_bh_fdr_order_preservation_under_permutation() -> None:
    pvals = [0.004, 0.22, 0.019, 0.88, 0.041, 0.13, 0.0005]
    perm = [3, 0, 6, 2, 5, 1, 4]
    q_orig = bh_fdr(pvals)
    q_perm = bh_fdr([pvals[i] for i in perm])
    assert np.allclose(q_perm, [q_orig[i] for i in perm], atol=1e-15)


def test_math_bh_fdr_q_ge_p_everywhere() -> None:
    rng = np.random.default_rng(848)
    pvals = rng.uniform(0.0, 1.0, size=40).tolist()
    q = bh_fdr(pvals)
    assert all(qi >= pi - 1e-15 for pi, qi in zip(pvals, q, strict=True))


def test_math_bh_fdr_q_bounded_in_unit_interval() -> None:
    pvals = [0.0, 0.25, 0.50, 0.75, 0.99, 1.0]
    q = bh_fdr(pvals)
    assert all(0.0 <= qi <= 1.0 for qi in q)


def test_math_bh_fdr_bonferroni_dominates_bh() -> None:
    rng = np.random.default_rng(850)
    pvals = rng.uniform(0.0, 1.0, size=30).tolist()
    m = len(pvals)
    q = bh_fdr(pvals)
    assert all(qi <= min(1.0, m * pi) + 1e-15 for pi, qi in zip(pvals, q, strict=True))


def test_math_bh_fdr_monotone_in_p_order() -> None:
    rng = np.random.default_rng(851)
    pvals = rng.uniform(0.0, 1.0, size=35).tolist()
    q = bh_fdr(pvals)
    pairs = sorted(zip(pvals, q, strict=True), key=lambda x: x[0])
    for i in range(len(pairs) - 1):
        assert pairs[i][1] <= pairs[i + 1][1] + 1e-15


def test_math_bh_fdr_largest_p_equals_largest_q() -> None:
    pvals = [0.002, 0.04, 0.17, 0.63, 0.29]
    q = bh_fdr(pvals)
    max_idx = int(np.argmax(pvals))
    assert pytest.approx(q[max_idx], abs=1e-15) == pvals[max_idx]


def test_math_bh_fdr_adding_null_tests_weakly_increases_q() -> None:
    base = [0.003, 0.015, 0.04, 0.25]
    q_small = bh_fdr(base)
    q_large = bh_fdr(base + [0.80, 0.85, 0.90, 0.95])[: len(base)]
    assert all(ql >= qs - 1e-15 for qs, ql in zip(q_small, q_large, strict=True))


def test_math_bh_fdr_decreasing_one_p_weakly_decreases_all_q() -> None:
    p1 = [0.02, 0.04, 0.10, 0.30, 0.70]
    p2 = [0.02, 0.005, 0.10, 0.30, 0.70]
    q1 = bh_fdr(p1)
    q2 = bh_fdr(p2)
    assert all(b <= a + 1e-15 for a, b in zip(q1, q2, strict=True))


def test_math_bh_fdr_hand_worked_textbook_example() -> None:
    # Sorted: [0.005, 0.011, 0.020, 0.045, 0.250], m=5
    # Raw: [0.025, 0.0275, 0.033333..., 0.05625, 0.250] (already non-decreasing)
    q = bh_fdr([0.045, 0.005, 0.250, 0.020, 0.011])
    assert np.allclose(q, [0.05625, 0.025, 0.250, 0.020 * 5 / 3, 0.0275], atol=1e-12)


def test_math_report_stratum_q_values_match_global_scipy_bh() -> None:
    df = _make_fishing_df(400, n_dims=12, effect=0.0, seed=856)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    valid_rows = [
        r
        for bd in rep.mix_shifts
        for r in bd.strata
        if not r.is_merged_other and not r.is_zero_support and r.p_value is not None
    ]
    assert len(valid_rows) == 36
    p_all = [r.p_value for r in valid_rows]
    q_obs = [r.q_value for r in valid_rows]
    q_ref = stats.false_discovery_control(p_all, method="bh")
    assert np.allclose(q_obs, q_ref, atol=1e-12)


def test_math_total_subgroups_tested_equals_valid_stratum_count() -> None:
    df = _make_fishing_df(250, n_dims=14, effect=0.0, seed=22)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    valid_count = sum(
        1
        for bd in rep.mix_shifts
        for r in bd.strata
        if not r.is_merged_other and not r.is_zero_support and r.p_value is not None
    )
    hit = findings_by_code(rep, "FDR_NOISE_SUBGROUPS")[0]
    assert hit.details["total_subgroups_tested"] == valid_count


def test_math_raw_sig_and_fdr_failed_counts_exact() -> None:
    df = _make_fishing_df(250, n_dims=14, effect=0.0, seed=22)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    valid_rows = [
        r
        for bd in rep.mix_shifts
        for r in bd.strata
        if not r.is_merged_other and not r.is_zero_support and r.p_value is not None
    ]
    raw_n = sum(1 for r in valid_rows if r.p_value < 0.05)
    fail_n = sum(1 for r in valid_rows if r.p_value < 0.05 and (r.q_value or 1.0) >= 0.05)
    d = findings_by_code(rep, "FDR_NOISE_SUBGROUPS")[0].details
    assert d["raw_significant_count"] == raw_n
    assert d["fdr_failed_count"] == fail_n
    assert 0 <= fail_n <= raw_n <= d["total_subgroups_tested"]


def test_math_row_shuffle_invariance_multiplicity() -> None:
    df = _make_fishing_df(250, n_dims=14, effect=0.0, seed=22)
    df_shuf = df.sample(frac=1.0, random_state=17).reset_index(drop=True)
    r1 = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    r2 = check(df_shuf, group="variant", metric="outcome", mode="ab", n_permutations=0)
    d1 = findings_by_code(r1, "FDR_NOISE_SUBGROUPS")[0].details
    d2 = findings_by_code(r2, "FDR_NOISE_SUBGROUPS")[0].details
    assert d1["total_subgroups_tested"] == d2["total_subgroups_tested"]
    assert d1["raw_significant_count"] == d2["raw_significant_count"]
    assert d1["fdr_failed_count"] == d2["fdr_failed_count"]


def test_math_arm_swap_invariance_multiplicity() -> None:
    df = _make_fishing_df(250, n_dims=14, effect=0.0, seed=22)
    r1 = check(df, group="variant", metric="outcome", control="control", treatment="treatment", mode="ab", n_permutations=0)
    r2 = check(df, group="variant", metric="outcome", control="treatment", treatment="control", mode="ab", n_permutations=0)
    d1 = findings_by_code(r1, "FDR_NOISE_SUBGROUPS")[0].details
    d2 = findings_by_code(r2, "FDR_NOISE_SUBGROUPS")[0].details
    assert d1["fdr_failed_count"] == d2["fdr_failed_count"]
    assert pytest.approx(d1["examples"][0]["p_value"], abs=1e-12) == d2["examples"][0]["p_value"]
    assert pytest.approx(d1["examples"][0]["abs_diff"], abs=1e-12) == -d2["examples"][0]["abs_diff"]


def test_math_metric_scale_and_shift_invariance_multiplicity() -> None:
    df = _make_fishing_df(250, n_dims=14, effect=0.0, seed=22)
    df2 = df.copy()
    df2["outcome"] = df2["outcome"] * 25.0 + 1000.0
    d1 = findings_by_code(check(df, group="variant", metric="outcome", mode="ab", n_permutations=0), "FDR_NOISE_SUBGROUPS")[0].details
    d2 = findings_by_code(check(df2, group="variant", metric="outcome", mode="ab", n_permutations=0), "FDR_NOISE_SUBGROUPS")[0].details
    assert d1["fdr_failed_count"] == d2["fdr_failed_count"]
    assert pytest.approx(d1["examples"][0]["q_value"], rel=1e-9, abs=1e-12) == d2["examples"][0]["q_value"]


def test_math_determinism_repeated_multiplicity_runs() -> None:
    df = _make_fishing_df(400, n_dims=20, effect=0.0, seed=42)
    j1 = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0).to_json()
    assert j1 == j2


# =============================================================================
# Section 4: Dirty / Hostile Data Resilience (18 tests)
# =============================================================================


def test_dirty_missing_values_in_dimension_columns_form_missing_stratum() -> None:
    df = _make_fishing_df(400, n_dims=10, effect=0.0, seed=864)
    df.loc[df.index[::10], "dim_00"] = None
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    bd0 = next(bd for bd in rep.mix_shifts if bd.dimension == "dim_00")
    miss_row = next(s for s in bd0.strata if s.stratum == "(missing)")
    assert miss_row.q_value is not None


def test_dirty_inf_in_continuous_covariate_and_metric_no_warning() -> None:
    rng = np.random.default_rng(865)
    df = _make_fishing_df(300, n_dims=5, effect=0.0, seed=865)
    df["x_cont"] = rng.normal(0.0, 1.0, size=len(df))
    df.loc[df.index[0], "x_cont"] = np.inf
    df.loc[df.index[1], "x_cont"] = -np.inf
    df.loc[df.index[2], "outcome"] = np.inf
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)


def test_dirty_currency_strings_metric_with_multiplicity_dims() -> None:
    df = _make_fishing_df(250, n_dims=14, effect=0.0, seed=22)
    df["outcome"] = (df["outcome"] + 100.0).map(lambda v: f"${v:,.2f}")
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_dirty_percentage_strings_metric_with_multiplicity_dims() -> None:
    df = _make_fishing_df(250, n_dims=14, effect=0.0, seed=22)
    df["outcome"] = (df["outcome"] + 50.0).map(lambda v: f"{v:.2f}%")
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_dirty_utf8_bom_csv_fdr_fishing(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_fishing_df(250, n_dims=14, effect=0.0, seed=22), tmp_path, name="bom_fdr.csv", bom=True)
    rep = check(p, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_dirty_gbk_csv_chinese_dim_names_fdr(tmp_path: Path) -> None:
    df = _make_fishing_df(250, n_dims=14, effect=0.0, seed=22)
    rename_map = {"variant": "实验组别", "outcome": "指标", "dim_00": "城市"}
    df = df.rename(columns=rename_map)
    df["城市"] = df["城市"].map({"A": "北京", "B": "上海", "C": "深圳"})
    p = write_csv_tmp(df, tmp_path, name="gbk_fdr.csv", encoding="gbk")
    rep = check(p, group="实验组别", metric="指标", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_dirty_semicolon_sep_fdr_fishing(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_fishing_df(250, n_dims=14, effect=0.0, seed=22), tmp_path, name="semi_fdr.csv", sep=";")
    rep = check(p, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_dirty_tab_sep_fdr_fishing(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_fishing_df(250, n_dims=14, effect=0.0, seed=22), tmp_path, name="tab_fdr.tsv", sep="\t")
    rep = check(p, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_dirty_pipe_sep_fdr_fishing(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_fishing_df(250, n_dims=14, effect=0.0, seed=22), tmp_path, name="pipe_fdr.csv", sep="|")
    rep = check(p, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_dirty_at_sep_fdr_fishing(tmp_path: Path) -> None:
    p = write_csv_tmp(_make_fishing_df(250, n_dims=14, effect=0.0, seed=22), tmp_path, name="at_fdr.csv", sep="@")
    rep = check(p, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_dirty_whitespace_in_dims_and_post_treatment_lists() -> None:
    df = _make_fishing_df(200, n_dims=3, effect=0.0, seed=874)
    rep = check(
        df,
        group="variant",
        metric="outcome",
        dims=[" dim_00 ", "", " dim_01 "],
        post_treatment=[" dim_02 ", ""],
        mode="ab",
        n_permutations=0,
    )
    assert {bd.dimension for bd in rep.mix_shifts} == {"dim_00", "dim_01"}
    assert findings_by_code(rep, "BAD_CONTROL_RISK")[0].details["post_treatment_columns"] == ["dim_02"]


def test_dirty_boolean_and_float_group_columns_multiplicity() -> None:
    df_b = _make_fishing_df(400, n_dims=25, effect=0.0, seed=42)
    df_b["variant"] = df_b["variant"] == "treatment"
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(check(df_b, group="variant", metric="outcome", mode="ab", n_permutations=0))

    df_f = _make_fishing_df(400, n_dims=25, effect=0.0, seed=42)
    df_f["variant"] = np.where(df_f["variant"] == "treatment", 1.0, 0.0)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(check(df_f, group="variant", metric="outcome", mode="ab", n_permutations=0))


def test_dirty_multi_arm_selected_pair_multiplicity() -> None:
    df = _make_fishing_df(400, n_dims=25, effect=0.0, seed=42)
    extra = df.iloc[:100].copy()
    extra["variant"] = "arm_extra"
    df3 = pd.concat([df, extra], ignore_index=True)
    rep = check(df3, group="variant", metric="outcome", control="control", treatment="treatment", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_dirty_many_tiny_strata_merged_into_other_excluded_from_fdr() -> None:
    rng = np.random.default_rng(877)
    c_cats = ["big1"] * 80 + ["big2"] * 80 + [f"small_{i}" for i in range(10) for _ in range(3)]
    t_cats = ["big1"] * 80 + ["big2"] * 80 + [f"small_{i}" for i in range(10) for _ in range(3)]
    n_tot = len(c_cats) + len(t_cats)
    df = pd.DataFrame(
        {
            "variant": ["control"] * len(c_cats) + ["treatment"] * len(t_cats),
            "cat": c_cats + t_cats,
            "outcome": rng.normal(0.0, 1.0, size=n_tot),
        }
    )
    rep = check(df, group="variant", metric="outcome", min_stratum_n=10, mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    bd = next(b for b in rep.mix_shifts if b.dimension == "cat")
    other = next(s for s in bd.strata if s.is_merged_other)
    assert other.q_value is None


def test_dirty_zero_support_stratum_alongside_fdr_dims() -> None:
    rng = np.random.default_rng(878)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 150 + ["treatment"] * 150,
            "seg": ["A"] * 75 + ["B"] * 75 + ["A"] * 50 + ["B"] * 50 + ["only_t"] * 50,
            "outcome": rng.normal(0.0, 1.0, size=300),
        }
    )
    rep = check(df, group="variant", metric="outcome", mode="observational", n_permutations=0)
    assert_strict_report_invariants(rep)
    bd = next(b for b in rep.mix_shifts if b.dimension == "seg")
    zs = next(s for s in bd.strata if s.is_zero_support)
    assert zs.q_value is None
    for s in bd.strata:
        if not s.is_zero_support:
            assert s.q_value is not None


def test_dirty_constant_and_all_nan_dimensions_skipped_cleanly() -> None:
    df = _make_fishing_df(200, n_dims=2, effect=0.0, seed=879)
    df["const_col"] = "same"
    df["nan_col"] = np.nan
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    dims = {bd.dimension for bd in rep.mix_shifts}
    assert "const_col" not in dims and "nan_col" not in dims


def test_dirty_negative_metric_and_zero_control_mean_multiplicity() -> None:
    df = _make_fishing_df(400, n_dims=25, effect=0.0, seed=42)
    mask_c = df["variant"] == "control"
    df.loc[mask_c, "outcome"] = df.loc[mask_c, "outcome"] - df.loc[mask_c, "outcome"].mean()
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    assert parsed["overall"]["rel_diff"] is None
    assert "FDR_NOISE_SUBGROUPS" in finding_codes(rep)


def test_dirty_small_n_strata_with_zero_variance_no_warning() -> None:
    df = pd.DataFrame(
        {
            "variant": ["control"] * 60 + ["treatment"] * 60,
            "seg": (["A"] * 30 + ["B"] * 30) * 2,
            "outcome": [5.0] * 120,
        }
    )
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert_strict_report_invariants(rep)
    for s in rep.mix_shifts[0].strata:
        assert s.p_value == 1.0 and s.q_value == 1.0


# =============================================================================
# Section 5: API / CLI / Formatter / Catalog / Config Contracts (19 tests)
# =============================================================================


def test_contract_warning_verdict_when_3plus_fdr_noise_hits() -> None:
    df = _make_fishing_df(600, n_dims=30, effect=0.0, seed=42)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert rep.verdict == "PROCEED_WITH_CAUTION"
    assert rep.has_critical is False
    assert "multiplicity" not in rep.passed_checks


def test_contract_info_verdict_when_1_or_2_fdr_noise_hits() -> None:
    # Engineered 1-dim fishing table yielding exactly 1 raw p<0.05 failing BH-FDR under null overall
    rng = np.random.default_rng(882)
    # 10 balanced strata across 2 dims (5 levels each) -> 1 stratum shifted gently so p≈0.025, q=0.25
    n_arm = 400
    d1 = np.repeat(["s0", "s1", "s2", "s3", "s4"], n_arm // 5)
    d2 = np.tile(["a", "b", "c", "d", "e"], n_arm // 5)
    yc = rng.normal(0.0, 1.0, size=n_arm)
    yt = rng.normal(0.0, 1.0, size=n_arm)
    # Center both arms to keep overall null
    yc -= yc.mean()
    yt -= yt.mean()
    yt[:80] += 0.35
    yt[80:] -= 0.35 / 4.0
    df = pd.DataFrame(
        {
            "variant": ["control"] * n_arm + ["treatment"] * n_arm,
            "d1": np.concatenate([d1, d1]),
            "d2": np.concatenate([d2, d2]),
            "outcome": np.concatenate([yc, yt]),
        }
    )
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    hits = findings_by_code(rep, "FDR_NOISE_SUBGROUPS")
    assert len(hits) == 1
    assert hits[0].severity is Severity.INFO
    assert "multiplicity" in rep.passed_checks


def test_contract_fdr_subgroup_caution_keeps_looks_sound() -> None:
    df = _make_fishing_df(600, n_dims=25, effect=0.14, kind="continuous", seed=813)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "FDR_SUBGROUP_CAUTION" in finding_codes(rep)
    assert "multiplicity" in rep.passed_checks


def test_contract_bad_control_info_keeps_looks_sound() -> None:
    df = _make_fishing_df(200, n_dims=1, effect=0.5, seed=884)
    df["post_x"] = np.where(df["variant"] == "treatment", 5.0, 1.0)
    rep = check(df, group="variant", metric="outcome", post_treatment=["post_x"], mode="ab", n_permutations=0)
    assert "BAD_CONTROL_RISK" in finding_codes(rep)
    assert "multiplicity" in rep.passed_checks


def test_contract_next_question_and_guardrails_all_three_codes() -> None:
    bd = _make_breakdown("d1", [0.02, 0.03, 0.4, 0.5, 0.6, 0.7])
    f_noise = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.50))[0]
    f_caut = run_multiplicity_and_bad_control_checks([bd], [], _dummy_overall(p_value=0.01))[0]
    f_bad = run_multiplicity_and_bad_control_checks([], [], _dummy_overall(), post_treatment=["p"])[0]
    assert f_noise.next_question and f_caut.next_question and f_bad.next_question


def test_contract_to_dict_and_strict_json_populates_stratum_q_values() -> None:
    df = _make_fishing_df(400, n_dims=15, effect=0.0, seed=42)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(rep)
    assert parsed["mix_shifts"]
    assert all(s["q_value"] is not None for bd in parsed["mix_shifts"] for s in bd["strata"])


def test_contract_to_text_compact_and_verbose_shows_p_and_q() -> None:
    df = _make_fishing_df(250, n_dims=14, effect=0.0, seed=22)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    assert "FDR_NOISE_SUBGROUPS" in rep.to_text(verbose=False)
    verb = rep.to_text(verbose=True)
    assert "FDR_NOISE_SUBGROUPS" in verb
    assert "p / q" in verb


def test_contract_to_markdown_renders_fdr_finding() -> None:
    df = _make_fishing_df(250, n_dims=14, effect=0.0, seed=22)
    rep = check(df, group="variant", metric="outcome", mode="ab", n_permutations=0)
    md = rep.to_markdown()
    assert "FDR_NOISE_SUBGROUPS" in md
    assert "*Next question*:" in md


def test_contract_cli_check_fdr_fishing_json_and_md(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_fishing_df(250, n_dims=14, effect=0.0, seed=22), tmp_path, name="fish.csv")
    assert main(["check", str(p), "--group", "variant", "--metric", "outcome", "--format", "json", "--permutations", "0"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "FDR_NOISE_SUBGROUPS" for f in payload["findings"])

    assert main(["check", str(p), "--group", "variant", "--metric", "outcome", "--format", "md", "--permutations", "0"]) == 0
    assert "FDR_NOISE_SUBGROUPS" in capsys.readouterr().out


def test_contract_cli_strict_exit_0_on_fdr_warning(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_fishing_df(500, n_dims=30, effect=0.0, seed=42), tmp_path, name="fish_s.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "outcome", "--mode", "ab", "--strict", "--permutations", "0"])
    assert rc == 0
    assert "FDR_NOISE_SUBGROUPS" in capsys.readouterr().out


def test_contract_cli_post_treatment_flag_comma_separated(tmp_path: Path, capsys) -> None:
    df = _make_fishing_df(200, n_dims=3, effect=0.0, seed=890)
    p = write_csv_tmp(df, tmp_path, name="post.csv")
    rc = main(
        [
            "check",
            str(p),
            "--group",
            "variant",
            "--metric",
            "outcome",
            "--post-treatment",
            "dim_01,dim_02",
            "--format",
            "json",
            "--permutations",
            "0",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    bad = next(f for f in payload["findings"] if f["code"] == "BAD_CONTROL_RISK")
    assert bad["details"]["post_treatment_columns"] == ["dim_01", "dim_02"]
    assert [bd["dimension"] for bd in payload["mix_shifts"]] == ["dim_00"]


def test_contract_cli_dims_flag_comma_separated(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_fishing_df(200, n_dims=5, effect=0.0, seed=891), tmp_path, name="dims.csv")
    rc = main(
        [
            "check",
            str(p),
            "--group",
            "variant",
            "--metric",
            "outcome",
            "--dims",
            "dim_00,dim_03",
            "--format",
            "json",
            "--permutations",
            "0",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert {bd["dimension"] for bd in payload["mix_shifts"]} == {"dim_00", "dim_03"}


def test_contract_cli_alpha_flag_forwarded_to_multiplicity(tmp_path: Path, capsys) -> None:
    p = write_csv_tmp(_make_fishing_df(400, n_dims=15, effect=0.0, seed=42), tmp_path, name="alpha_f.csv")
    assert main(["check", str(p), "--group", "variant", "--metric", "outcome", "--alpha", "0.20", "--format", "json", "--permutations", "0"]) == 0
    j20 = json.loads(capsys.readouterr().out)
    f20 = next(f for f in j20["findings"] if f["code"] == "FDR_NOISE_SUBGROUPS")
    assert main(["check", str(p), "--group", "variant", "--metric", "outcome", "--alpha", "0.05", "--format", "json", "--permutations", "0"]) == 0
    j05 = json.loads(capsys.readouterr().out)
    f05 = next((f for f in j05["findings"] if f["code"] == "FDR_NOISE_SUBGROUPS"), None)
    n05 = f05["details"]["fdr_failed_count"] if f05 else 0
    assert f20["details"]["fdr_failed_count"] >= n05


def test_contract_cli_min_stratum_n_controls_other_merging(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(893)
    cats = ["big"] * 80 + ["m1"] * 12 + ["m2"] * 12
    df = pd.DataFrame(
        {
            "variant": ["control"] * len(cats) + ["treatment"] * len(cats),
            "seg": cats * 2,
            "outcome": rng.normal(0.0, 1.0, size=2 * len(cats)),
        }
    )
    p = write_csv_tmp(df, tmp_path, name="minn.csv")
    assert main(["check", str(p), "--group", "variant", "--metric", "outcome", "--min-stratum-n", "20", "--format", "json", "--permutations", "0"]) == 0
    payload = json.loads(capsys.readouterr().out)
    other = [s for s in payload["mix_shifts"][0]["strata"] if s["is_merged_other"]]
    assert len(other) == 1 and other[0]["q_value"] is None


def test_contract_cli_explain_all_three_multiplicity_codes(capsys) -> None:
    for code in ("FDR_NOISE_SUBGROUPS", "FDR_SUBGROUP_CAUTION", "BAD_CONTROL_RISK"):
        assert main(["explain", code]) == 0
        assert code in capsys.readouterr().out
        assert main(["explain", code, "--format", "json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["code"] == code and payload["probe"] == "multiplicity"


def test_contract_cli_list_checks_includes_multiplicity_codes(capsys) -> None:
    assert main(["list-checks", "--format", "json"]) == 0
    items = {d["code"]: d for d in json.loads(capsys.readouterr().out)}
    for code in ("FDR_NOISE_SUBGROUPS", "FDR_SUBGROUP_CAUTION", "BAD_CONTROL_RISK"):
        assert items[code]["probe"] == "multiplicity"


def test_contract_catalog_entries_complete() -> None:
    for code in ("FDR_NOISE_SUBGROUPS", "FDR_SUBGROUP_CAUTION", "BAD_CONTROL_RISK"):
        doc = CHECK_CATALOG[code]
        assert doc.code == code and doc.probe == "multiplicity"
        assert doc.what_it_checks and doc.false_positive_boundary and doc.agent_guidance


def test_contract_check_path_equals_check_dataframe(tmp_path: Path) -> None:
    df = _make_fishing_df(400, n_dims=20, effect=0.0, seed=42)
    p = write_csv_tmp(df, tmp_path, name="parity_f.csv")
    d_df = findings_by_code(check(df, group="variant", metric="outcome", mode="ab", n_permutations=0), "FDR_NOISE_SUBGROUPS")[0].details
    d_p = findings_by_code(check(p, group="variant", metric="outcome", mode="ab", n_permutations=0), "FDR_NOISE_SUBGROUPS")[0].details
    assert d_df["total_subgroups_tested"] == d_p["total_subgroups_tested"]
    assert d_df["raw_significant_count"] == d_p["raw_significant_count"]
    assert d_df["fdr_failed_count"] == d_p["fdr_failed_count"]


def test_contract_invalid_post_treatment_col_raises_validation_error(tmp_path: Path, capsys) -> None:
    df = _make_fishing_df(100, n_dims=2, effect=0.0, seed=898)
    with pytest.raises(InputValidationError):
        check(df, group="variant", metric="outcome", post_treatment=["nonexistent_col"], n_permutations=0)
    p = write_csv_tmp(df, tmp_path, name="badpost.csv")
    assert main(["check", str(p), "--group", "variant", "--metric", "outcome", "--post-treatment", "nonexistent_col", "--permutations", "0"]) == 1
    assert "Error:" in capsys.readouterr().err
