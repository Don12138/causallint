"""P11 dedicated test suite: SUTVA Unit Flickering, Cluster Pseudo-Replication, ICC & N_eff."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causallint import InputValidationError, Severity, check
from causallint.catalog import CHECK_CATALOG
from causallint.checks.unit import _estimate_icc, run_unit_checks
from causallint.cli import main
from causallint.stats import evaluate_metric
from causallint.types import MetricKind, MetricSpec, OverallEffect
from tests.problems._helpers import (
    assert_strict_report_invariants,
    finding_codes,
    findings_by_code,
    write_csv_tmp,
)


def _make_clustered_df(
    n_units_per_arm: int = 40,
    rows_per_unit: int = 10,
    between_sd: float = 5.0,
    within_sd: float = 0.5,
    effect: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a two-arm clustered dataset with controllable between/within variance."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for arm, shift in (("control", 0.0), ("treatment", effect)):
        u_effects = rng.normal(10.0 + shift, between_sd, size=n_units_per_arm)
        for idx, mu in enumerate(u_effects):
            uid = f"{arm[0]}_{idx}"
            obs = mu + rng.normal(0.0, within_sd, size=rows_per_unit)
            for v in obs:
                rows.append({"variant": arm, "user_id": uid, "kpi": float(v)})
    return pd.DataFrame(rows)


def _make_flickering_df(
    n_only_c: int = 100,
    n_only_t: int = 100,
    n_overlap: int = 10,
    rows_per_unit: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a dataset with exact counts of control-only, treatment-only, and overlapping units."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for i in range(n_only_c):
        for _ in range(rows_per_unit):
            rows.append({"variant": "control", "user_id": f"c_{i}", "kpi": float(rng.normal(10.0, 2.0))})
    for i in range(n_only_t):
        for _ in range(rows_per_unit):
            rows.append({"variant": "treatment", "user_id": f"t_{i}", "kpi": float(rng.normal(10.0, 2.0))})
    for i in range(n_overlap):
        uid = f"both_{i}"
        for _ in range(rows_per_unit):
            rows.append({"variant": "control", "user_id": uid, "kpi": float(rng.normal(10.0, 2.0))})
            rows.append({"variant": "treatment", "user_id": uid, "kpi": float(rng.normal(10.0, 2.0))})
    return pd.DataFrame(rows)


def _make_overall(df_c: pd.DataFrame, df_t: pd.DataFrame, spec: MetricSpec, alpha: float = 0.05) -> OverallEffect:
    st = evaluate_metric(df_c, df_t, spec, alpha=alpha)
    return OverallEffect(
        control_label="control",
        treatment_label="treatment",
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
        n_units_control=st.n_units_control,
        n_units_treatment=st.n_units_treatment,
    )


# =============================================================================
# 1. TRUE-POSITIVE DETECTION REGIMES (26 tests)
# =============================================================================


def test_tp_high_overlap_flickering_is_critical() -> None:
    df = _make_flickering_df(n_only_c=90, n_only_t=90, n_overlap=20)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hits = findings_by_code(report, "UNIT_FLICKERING")
    assert len(hits) == 1
    assert hits[0].severity is Severity.CRITICAL
    assert hits[0].details["overlapping_units"] == 20
    assert hits[0].details["total_unique_units"] == 200
    assert abs(hits[0].details["overlap_share"] - 0.10) < 1e-12
    assert report.verdict == "DO_NOT_TRUST_YET"


def test_tp_exact_one_percent_overlap_threshold_is_critical() -> None:
    # 2 overlapping out of 200 total unique = exact 1.0% (>= 0.01 -> CRITICAL)
    df = _make_flickering_df(n_only_c=99, n_only_t=99, n_overlap=2)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.severity is Severity.CRITICAL
    assert abs(hit.details["overlap_share"] - 0.01) < 1e-12


def test_tp_five_overlapping_units_at_half_percent_is_critical() -> None:
    # 5 overlapping out of 1000 total unique = 0.5% and count >= 5 -> CRITICAL
    df = _make_flickering_df(n_only_c=498, n_only_t=497, n_overlap=5)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.severity is Severity.CRITICAL
    assert hit.details["overlapping_units"] == 5
    assert abs(hit.details["overlap_share"] - 0.005) < 1e-12


def test_tp_full_crossover_within_subject_design_is_critical() -> None:
    df = _make_flickering_df(n_only_c=0, n_only_t=0, n_overlap=50)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.severity is Severity.CRITICAL
    assert hit.details["overlap_share"] == 1.0
    assert hit.details["overlapping_units"] == 50


def test_tp_single_overlapping_unit_in_small_sample_is_critical() -> None:
    # 1/50 = 2% >= 1% -> CRITICAL even with count == 1
    df = _make_flickering_df(n_only_c=25, n_only_t=24, n_overlap=1)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.severity is Severity.CRITICAL
    assert abs(hit.details["overlap_share"] - 0.02) < 1e-12


def test_tp_single_overlapping_unit_in_large_sample_is_warning() -> None:
    # 1/200 = 0.5% < 1% and count=1 < 5 -> WARNING
    df = _make_flickering_df(n_only_c=100, n_only_t=99, n_overlap=1)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.severity is Severity.WARNING
    assert not report.has_critical
    assert report.verdict == "PROCEED_WITH_CAUTION"


def test_tp_four_overlapping_units_under_one_percent_is_warning() -> None:
    # 4/500 = 0.8% < 1% and count=4 < 5 -> WARNING
    df = _make_flickering_df(n_only_c=248, n_only_t=248, n_overlap=4)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["overlapping_units"] == 4


def test_tp_five_overlapping_units_below_half_percent_is_warning() -> None:
    # 5/1200 = 0.4167% < 0.5% -> WARNING even though count >= 5
    df = _make_flickering_df(n_only_c=598, n_only_t=597, n_overlap=5)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["overlap_share"] < 0.005


def test_tp_asymmetric_leakage_control_to_treatment() -> None:
    # Control units have 8 rows in control and 1 stray row leaked into treatment
    df = _make_clustered_df(n_units_per_arm=50, rows_per_unit=8, between_sd=1.0, within_sd=1.0, seed=11)
    leaked = df.loc[df["user_id"].isin([f"c_{i}" for i in range(5)])].groupby("user_id").head(1).copy()
    leaked["variant"] = "treatment"
    df_comb = pd.concat([df, leaked], ignore_index=True)
    report = check(df_comb, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.severity is Severity.CRITICAL
    assert hit.details["overlapping_units"] == 5


def test_tp_flickering_on_binary_metric() -> None:
    rng = np.random.default_rng(7)
    df = _make_flickering_df(n_only_c=80, n_only_t=80, n_overlap=10)
    df["converted"] = rng.binomial(1, 0.3, size=len(df))
    report = check(df, group="variant", metric="converted", unit="user_id", mode="ab", n_permutations=0)
    assert "UNIT_FLICKERING" in finding_codes(report)
    assert findings_by_code(report, "UNIT_FLICKERING")[0].severity is Severity.CRITICAL


def test_tp_flickering_on_ratio_metric() -> None:
    rng = np.random.default_rng(9)
    df = _make_flickering_df(n_only_c=70, n_only_t=70, n_overlap=8)
    df["visits"] = rng.integers(1, 10, size=len(df))
    df["orders"] = rng.binomial(df["visits"].to_numpy(), 0.2)
    report = check(df, group="variant", num="orders", den="visits", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.severity is Severity.CRITICAL
    assert hit.details["overlapping_units"] == 8


def test_tp_pseudo_replication_flips_naive_significance_to_null() -> None:
    # Construct cluster means with modest difference (t_cluster ~ 1.2, p_cluster > 0.20)
    # repeated 12 times per unit with tiny within-unit noise so naive t > 3.5, p_naive < 0.001
    rng = np.random.default_rng(101)
    n_u = 30
    u_c = rng.normal(0.0, 1.0, size=n_u)
    u_c = (u_c - u_c.mean()) / u_c.std(ddof=1) * 4.0 + 10.0
    u_t = rng.normal(0.0, 1.0, size=n_u)
    u_t = (u_t - u_t.mean()) / u_t.std(ddof=1) * 4.0 + 11.2
    rows = []
    for i, mu in enumerate(u_c):
        for v in mu + rng.normal(0.0, 0.2, size=12):
            rows.append({"variant": "control", "user_id": f"c_{i}", "kpi": float(v)})
    for i, mu in enumerate(u_t):
        for v in mu + rng.normal(0.0, 0.2, size=12):
            rows.append({"variant": "treatment", "user_id": f"t_{i}", "kpi": float(v)})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PSEUDO_REPLICATION")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["naive_p_value"] < 0.05
    assert hit.details["clustered_p_value"] >= 0.05
    assert hit.details["se_inflation_ratio"] > 2.5
    assert hit.details["icc"] is not None and hit.details["icc"] > 0.9


def test_tp_pseudo_replication_se_inflation_even_with_real_effect() -> None:
    # Both naive and clustered are highly significant (no sig flip), but SE inflation >= 1.50 triggers warning
    df = _make_clustered_df(n_units_per_arm=50, rows_per_unit=10, between_sd=4.0, within_sd=0.5, effect=6.0, seed=14)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PSEUDO_REPLICATION")[0]
    assert hit.severity is Severity.WARNING
    assert hit.details["naive_p_value"] < 0.001
    assert hit.details["clustered_p_value"] < 0.001
    assert hit.details["se_inflation_ratio"] >= 1.50


def test_tp_pseudo_replication_on_binary_repeated_sessions() -> None:
    # Users either always convert (p=0.95) or rarely convert (p=0.05) across 15 sessions -> high ICC
    rng = np.random.default_rng(22)
    rows = []
    for arm in ("control", "treatment"):
        for u in range(40):
            p_user = 0.95 if (u % 2 == 0) else 0.05
            conv = rng.binomial(1, p_user, size=15)
            for v in conv:
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "converted": int(v)})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="converted", unit="user_id", mode="ab", n_permutations=0)
    assert report.overall.test_name == "cluster_welch_t"
    hit = findings_by_code(report, "PSEUDO_REPLICATION")[0]
    assert hit.details["se_inflation_ratio"] >= 1.50
    assert hit.details["icc"] is not None and hit.details["icc"] > 0.5


def test_tp_pseudo_replication_on_ratio_metric_sets_icc_none() -> None:
    rng = np.random.default_rng(33)
    rows = []
    for arm in ("control", "treatment"):
        for u in range(40):
            rate = 0.8 if u % 2 == 0 else 0.1
            for _ in range(12):
                vis = int(rng.integers(5, 15))
                ord_n = int(rng.binomial(vis, rate))
                rows.append({"variant": arm, "store_id": f"{arm[0]}_{u}", "orders": ord_n, "visits": vis})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", num="orders", den="visits", unit="store_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PSEUDO_REPLICATION")[0]
    assert hit.details["se_inflation_ratio"] >= 1.50
    assert hit.details["icc"] is None
    assert hit.details["effective_sample_size"] is None


def test_tp_simultaneous_flickering_and_pseudo_replication() -> None:
    df = _make_clustered_df(n_units_per_arm=40, rows_per_unit=10, between_sd=5.0, within_sd=0.3, effect=0.0, seed=55)
    leak = df.loc[df["user_id"].isin([f"c_{i}" for i in range(6)])].groupby("user_id").head(2).copy()
    leak["variant"] = "treatment"
    df_both = pd.concat([df, leak], ignore_index=True)
    report = check(df_both, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    codes = finding_codes(report)
    assert "UNIT_FLICKERING" in codes
    assert "PSEUDO_REPLICATION" in codes
    assert report.verdict == "DO_NOT_TRUST_YET"


def test_tp_exact_duplicate_rows_per_unit_gives_icc_one() -> None:
    rng = np.random.default_rng(66)
    rows = []
    for arm in ("control", "treatment"):
        for u in range(30):
            val = float(rng.normal(20.0, 5.0))
            for _ in range(8):
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "kpi": val})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PSEUDO_REPLICATION")[0]
    assert abs(hit.details["icc"] - 1.0) < 1e-12
    assert abs(hit.details["effective_sample_size"] - 60.0) < 1e-9


def test_tp_heavy_tailed_unbalanced_cluster_sizes() -> None:
    # Power-law cluster sizes: 10 heavy users generate 50 rows each, 40 light users generate 2 rows each
    rng = np.random.default_rng(77)
    rows = []
    for arm in ("control", "treatment"):
        for u in range(50):
            m = 50 if u < 10 else 2
            mu = float(rng.normal(10.0, 6.0))
            for v in mu + rng.normal(0.0, 0.5, size=m):
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "kpi": float(v)})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PSEUDO_REPLICATION")[0]
    assert hit.details["se_inflation_ratio"] >= 1.50
    assert hit.details["effective_sample_size"] < hit.details["n_rows"]


def test_tp_custom_alpha_001_triggers_flipped_sig_without_large_se_ratio() -> None:
    # Construct modest clustering where se_ratio is ~1.35 (< 1.50), naive_p < 0.01, clustered_p >= 0.01
    rng = np.random.default_rng(123)
    n_u = 60
    # 2 rows per unit with high ICC -> se_ratio ~ sqrt(2) ~ 1.41 (< 1.50!)
    u_c = rng.normal(0.0, 1.0, size=n_u)
    u_c = (u_c - u_c.mean()) / u_c.std(ddof=1) * 2.0 + 10.0
    u_t = rng.normal(0.0, 1.0, size=n_u)
    u_t = (u_t - u_t.mean()) / u_t.std(ddof=1) * 2.0 + 10.80  # t_cluster ~ 2.19 (p~0.03), t_naive ~ 3.1 (p~0.002)
    rows = []
    for i, mu in enumerate(u_c):
        for v in mu + np.array([-0.05, 0.05]):
            rows.append({"variant": "control", "user_id": f"c_{i}", "kpi": float(v)})
    for i, mu in enumerate(u_t):
        for v in mu + np.array([-0.05, 0.05]):
            rows.append({"variant": "treatment", "user_id": f"t_{i}", "kpi": float(v)})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi", unit="user_id")
    df_c = df[df["variant"] == "control"]
    df_t = df[df["variant"] == "treatment"]
    ov = _make_overall(df_c, df_t, spec, alpha=0.01)
    hits = run_unit_checks(df_c, df_t, spec, ov, alpha=0.01)
    assert len(hits) == 1
    assert hits[0].code == "PSEUDO_REPLICATION"
    assert hits[0].details["se_inflation_ratio"] < 1.50
    assert hits[0].details["naive_p_value"] < 0.01 <= hits[0].details["clustered_p_value"]


def test_tp_custom_alpha_010_triggers_flipped_sig() -> None:
    rng = np.random.default_rng(124)
    n_u = 60
    u_c = rng.normal(0.0, 1.0, size=n_u)
    u_c = (u_c - u_c.mean()) / u_c.std(ddof=1) * 2.0 + 10.0
    u_t = rng.normal(0.0, 1.0, size=n_u)
    u_t = (u_t - u_t.mean()) / u_t.std(ddof=1) * 2.0 + 10.55  # t_cluster ~ 1.5 (p~0.13), t_naive ~ 2.13 (p~0.035)
    rows = []
    for i, mu in enumerate(u_c):
        for v in mu + np.array([-0.05, 0.05]):
            rows.append({"variant": "control", "user_id": f"c_{i}", "kpi": float(v)})
    for i, mu in enumerate(u_t):
        for v in mu + np.array([-0.05, 0.05]):
            rows.append({"variant": "treatment", "user_id": f"t_{i}", "kpi": float(v)})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", unit="user_id", alpha=0.10, mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PSEUDO_REPLICATION")[0]
    assert hit.details["naive_p_value"] < 0.10 <= hit.details["clustered_p_value"]


def test_tp_geo_store_cluster_randomization_pseudo_replication() -> None:
    df = _make_clustered_df(n_units_per_arm=12, rows_per_unit=30, between_sd=10.0, within_sd=2.0, effect=0.0, seed=19)
    df = df.rename(columns={"user_id": "store_id", "kpi": "order_value"})
    report = check(df, group="variant", metric="order_value", unit="store_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PSEUDO_REPLICATION")[0]
    assert hit.dimension == "store_id"
    assert hit.details["n_units"] == 24
    assert hit.details["n_rows"] == 720
    assert hit.details["se_inflation_ratio"] > 3.5


def test_tp_negative_treatment_effect_with_high_icc() -> None:
    df = _make_clustered_df(n_units_per_arm=35, rows_per_unit=10, between_sd=4.0, within_sd=0.4, effect=-5.0, seed=29)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert report.overall.abs_diff < 0
    assert "PSEUDO_REPLICATION" in finding_codes(report)


def test_tp_shared_guest_id_merge_pattern_detected() -> None:
    rng = np.random.default_rng(31)
    df = _make_flickering_df(n_only_c=150, n_only_t=150, n_overlap=0, seed=31)
    # 20 rows share a single "guest_0000" ID across both arms
    guest_rows = pd.DataFrame(
        {
            "variant": ["control"] * 10 + ["treatment"] * 10,
            "user_id": ["guest_0000"] * 20,
            "kpi": rng.normal(10.0, 2.0, size=20),
        }
    )
    df_comb = pd.concat([df, guest_rows], ignore_index=True)
    report = check(df_comb, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.details["overlapping_units"] == 1
    assert hit.details["total_unique_units"] == 301


def test_tp_direct_run_unit_checks_uuid_strings() -> None:
    rng = np.random.default_rng(41)
    uids_c = [f"550e8400-e29b-41d4-a716-{i:012d}" for i in range(60)]
    uids_t = [f"550e8400-e29b-41d4-a716-{i:012d}" for i in range(55, 115)]
    df_c = pd.DataFrame({"uid": uids_c, "y": rng.normal(0.0, 1.0, size=60)})
    df_t = pd.DataFrame({"uid": uids_t, "y": rng.normal(0.0, 1.0, size=60)})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y", unit="uid")
    hits = run_unit_checks(df_c, df_t, spec, _make_overall(df_c, df_t, spec))
    assert len(hits) == 1
    assert hits[0].code == "UNIT_FLICKERING"
    assert hits[0].details["overlapping_units"] == 5


def test_tp_direct_run_unit_checks_integer_ids() -> None:
    rng = np.random.default_rng(43)
    df_c = pd.DataFrame({"uid": np.arange(1, 51), "y": rng.normal(0.0, 1.0, size=50)})
    df_t = pd.DataFrame({"uid": np.arange(45, 95), "y": rng.normal(0.0, 1.0, size=50)})
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y", unit="uid")
    hits = run_unit_checks(df_c, df_t, spec, _make_overall(df_c, df_t, spec))
    assert len(hits) == 1
    assert hits[0].details["overlapping_units"] == 6
    assert hits[0].details["total_unique_units"] == 94


def test_tp_moderate_icc_large_cluster_size_triggers_pseudo_replication() -> None:
    # ICC ~ 0.35 with m=25 -> DEFF ~ 1 + 24*0.35 = 9.4 -> SE ratio ~ 3.0
    df = _make_clustered_df(n_units_per_arm=30, rows_per_unit=25, between_sd=1.5, within_sd=2.0, effect=0.0, seed=47)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "PSEUDO_REPLICATION")[0]
    assert 0.15 < hit.details["icc"] < 0.70
    assert hit.details["se_inflation_ratio"] >= 1.50


# =============================================================================
# 2. TRUE-NEGATIVE & BOUNDARY ANTI-FALSE-POSITIVE REGIMES (20 tests)
# =============================================================================


def test_tn_clean_single_row_per_unit_continuous_passes() -> None:
    df = _make_clustered_df(n_units_per_arm=200, rows_per_unit=1, between_sd=2.0, within_sd=1.0, effect=1.0, seed=51)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "UNIT_FLICKERING" not in finding_codes(report)
    assert "PSEUDO_REPLICATION" not in finding_codes(report)
    assert "unit" in report.passed_checks
    assert report.verdict == "LOOKS_SOUND"


def test_tn_clean_single_row_per_unit_binary_uses_two_prop_z() -> None:
    rng = np.random.default_rng(52)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 250 + ["treatment"] * 250,
            "user_id": [f"u_{i}" for i in range(500)],
            "converted": np.concatenate([rng.binomial(1, 0.2, 250), rng.binomial(1, 0.25, 250)]),
        }
    )
    report = check(df, group="variant", metric="converted", unit="user_id", mode="ab", n_permutations=0)
    assert report.overall.test_name == "two_proportion_z"
    assert "UNIT_FLICKERING" not in finding_codes(report)
    assert "PSEUDO_REPLICATION" not in finding_codes(report)
    assert "unit" in report.passed_checks


def test_tn_clean_single_row_per_unit_ratio_passes() -> None:
    rng = np.random.default_rng(53)
    vis = rng.integers(1, 10, size=400)
    ord_n = rng.binomial(vis, 0.25)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 200 + ["treatment"] * 200,
            "user_id": [f"u_{i}" for i in range(400)],
            "orders": ord_n,
            "visits": vis,
        }
    )
    report = check(df, group="variant", num="orders", den="visits", unit="user_id", mode="ab", n_permutations=0)
    assert report.overall.test_name == "delta_method_ratio"
    assert "UNIT_FLICKERING" not in finding_codes(report)
    assert "PSEUDO_REPLICATION" not in finding_codes(report)
    assert "unit" in report.passed_checks


def test_tn_repeated_rows_zero_icc_no_pseudo_replication() -> None:
    # Pure i.i.d. observations with zero between-unit variance -> SE ratio ~ 1.0, no false alarm
    df = _make_clustered_df(n_units_per_arm=60, rows_per_unit=5, between_sd=0.0, within_sd=2.0, effect=0.0, seed=54)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "PSEUDO_REPLICATION" not in finding_codes(report)
    assert "unit" in report.passed_checks


def test_tn_boundary_exact_1_1x_rows_to_units_does_not_trigger() -> None:
    # n_units_total = 100 -> int(1.1 * 100) = 110; n_rows_total == 110 fails strict '>' check
    rng = np.random.default_rng(55)
    rows = []
    for arm in ("control", "treatment"):
        for u in range(50):
            val = float(rng.normal(10.0, 5.0))
            reps = 2 if u < 5 else 1  # 55 rows per arm -> 110 total rows, 100 units
            for _ in range(reps):
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "kpi": val})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi", unit="user_id")
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    hits = run_unit_checks(df_c, df_t, spec, _make_overall(df_c, df_t, spec))
    assert hits == []


def test_tn_below_1_1x_repeat_threshold_skips_pseudo_replication() -> None:
    # 100 units, 104 rows -> skipped
    rng = np.random.default_rng(56)
    rows = []
    for arm in ("control", "treatment"):
        for u in range(50):
            val = float(rng.normal(10.0, 5.0))
            reps = 2 if u < 2 else 1
            for _ in range(reps):
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "kpi": val})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "PSEUDO_REPLICATION" not in finding_codes(report)


def test_tn_run_unit_checks_returns_empty_when_spec_unit_none() -> None:
    df = _make_flickering_df(n_only_c=20, n_only_t=20, n_overlap=10)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi", unit=None)
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    assert run_unit_checks(df_c, df_t, spec, _make_overall(df_c, df_t, spec)) == []


def test_tn_weak_icc_small_cluster_no_pseudo_replication() -> None:
    # m=2, between_sd=0.3, within_sd=2.0 -> ICC ~ 0.02, SE ratio ~ 1.01 < 1.50
    df = _make_clustered_df(n_units_per_arm=80, rows_per_unit=2, between_sd=0.3, within_sd=2.0, effect=0.0, seed=58)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "PSEUDO_REPLICATION" not in finding_codes(report)


def test_tn_se_ratio_below_150_without_sig_flip_no_pseudo_replication() -> None:
    # m=2 identical rows per unit -> SE ratio ~ sqrt(2) ~ 1.41 < 1.50; exact zero diff so no sig flip
    rng = np.random.default_rng(59)
    vals = rng.normal(10.0, 2.0, size=60)
    rows = []
    for arm in ("control", "treatment"):
        for i, v in enumerate(vals):
            for _ in range(2):
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{i}", "kpi": float(v)})
    df = pd.DataFrame(rows)
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="kpi", unit="user_id")
    df_c, df_t = df[df["variant"] == "control"], df[df["variant"] == "treatment"]
    ov = _make_overall(df_c, df_t, spec)
    naive = evaluate_metric(df_c, df_t, spec, ignore_unit=True)
    assert 1.35 < ov.se / naive.se < 1.49
    assert run_unit_checks(df_c, df_t, spec, ov) == []


def test_tn_zero_overlap_no_flickering() -> None:
    df = _make_flickering_df(n_only_c=100, n_only_t=100, n_overlap=0)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "UNIT_FLICKERING" not in finding_codes(report)


def test_tn_disjoint_integer_unit_ids_no_flickering() -> None:
    rng = np.random.default_rng(61)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 100 + ["treatment"] * 100,
            "user_id": np.arange(1, 201),
            "kpi": rng.normal(10.0, 2.0, size=200),
        }
    )
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "UNIT_FLICKERING" not in finding_codes(report)


def test_tn_similar_prefix_string_ids_not_confused_as_overlap() -> None:
    rng = np.random.default_rng(62)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 50 + ["treatment"] * 50,
            "user_id": [f"u_{i}" for i in range(50)] + [f"u_{i}0" for i in range(50, 100)],
            "kpi": rng.normal(10.0, 2.0, size=100),
        }
    )
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "UNIT_FLICKERING" not in finding_codes(report)


def test_tn_nan_units_in_both_arms_not_flagged_as_overlapping_entity() -> None:
    rng = np.random.default_rng(63)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 60 + ["treatment"] * 60,
            "user_id": [f"c_{i}" for i in range(50)] + [None] * 10 + [f"t_{i}" for i in range(50)] + [None] * 10,
            "kpi": rng.normal(10.0, 2.0, size=120),
        }
    )
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "UNIT_FLICKERING" not in finding_codes(report)


def test_tn_estimate_icc_returns_none_when_fewer_than_20_rows() -> None:
    df = pd.DataFrame({"u": ["a", "b", "c", "d", "e"] * 3, "y": np.arange(15, dtype=float)})
    assert _estimate_icc(df, "u", "y") == (None, None)


def test_tn_estimate_icc_returns_none_when_fewer_than_4_units() -> None:
    df = pd.DataFrame({"u": ["a"] * 10 + ["b"] * 10 + ["c"] * 10, "y": np.arange(30, dtype=float)})
    assert _estimate_icc(df, "u", "y") == (None, None)


def test_tn_estimate_icc_returns_none_when_single_row_per_unit() -> None:
    df = pd.DataFrame({"u": [f"u_{i}" for i in range(30)], "y": np.arange(30, dtype=float)})
    assert _estimate_icc(df, "u", "y") == (None, None)


def test_tn_estimate_icc_constant_metric_returns_zero_and_ntot() -> None:
    df = pd.DataFrame({"u": [f"u_{i // 5}" for i in range(50)], "y": np.full(50, 7.5)})
    icc, n_eff = _estimate_icc(df, "u", "y")
    assert icc == 0.0
    assert n_eff == 50.0


def test_tn_estimate_icc_clamps_negative_var_between_to_zero() -> None:
    # Identical within-unit spread and identical cluster means -> ms_between == 0 < ms_within
    rows = []
    for u in range(10):
        for v in (-3.0, -1.0, 1.0, 3.0):
            rows.append({"u": f"u_{u}", "y": v})
    df = pd.DataFrame(rows)
    icc, n_eff = _estimate_icc(df, "u", "y")
    assert icc == 0.0
    assert n_eff == 40.0


def test_tn_observational_mode_clean_disjoint_units_no_false_critical() -> None:
    df = _make_clustered_df(n_units_per_arm=80, rows_per_unit=1, between_sd=2.0, within_sd=1.0, effect=0.0, seed=69)
    # Unequal arm counts in observational mode
    df = df.iloc[20:].reset_index(drop=True)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="observational", n_permutations=0)
    assert not report.has_critical
    assert "UNIT_FLICKERING" not in finding_codes(report)


def test_tn_planned_unequal_ratio_clean_units_passes() -> None:
    rng = np.random.default_rng(70)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 400 + ["treatment"] * 100,
            "user_id": [f"u_{i}" for i in range(500)],
            "kpi": rng.normal(10.0, 2.0, size=500),
        }
    )
    report = check(
        df, group="variant", metric="kpi", unit="user_id", mode="ab", expected_ratio=0.2, n_permutations=0
    )
    assert not report.has_critical
    assert "unit" in report.passed_checks
    assert "srm_balance" in report.passed_checks


# =============================================================================
# 3. MATHEMATICAL INVARIANTS & EXACT NUMERICAL CROSS-CHECKS (21 tests)
# =============================================================================


def test_math_icc_matches_manual_balanced_anova_exact() -> None:
    rng = np.random.default_rng(201)
    k, m = 10, 5
    rows = []
    for u in range(k):
        mu = rng.normal(0.0, 4.0)
        for _ in range(m):
            rows.append({"u": f"u_{u}", "y": float(mu + rng.normal(0.0, 1.5))})
    df = pd.DataFrame(rows)
    icc, n_eff = _estimate_icc(df, "u", "y")
    assert icc is not None and n_eff is not None

    # Independent manual ANOVA
    grand = df["y"].mean()
    gmeans = df.groupby("u")["y"].mean()
    ss_b = float(sum(m * (gm - grand) ** 2 for gm in gmeans))
    ss_w = float(sum(((df.loc[df["u"] == u, "y"] - gmeans[u]) ** 2).sum() for u in gmeans.index))
    ms_b = ss_b / (k - 1)
    ms_w = ss_w / (k * m - k)
    var_b = max((ms_b - ms_w) / m, 0.0)
    expected_icc = var_b / (var_b + ms_w)
    expected_neff = (k * m) / (1.0 + (m - 1.0) * expected_icc)
    assert abs(icc - expected_icc) < 1e-12
    assert abs(n_eff - expected_neff) < 1e-10


def test_math_icc_matches_manual_unbalanced_kish_n0_exact() -> None:
    rng = np.random.default_rng(202)
    sizes = [2, 4, 6, 8, 10, 12]
    rows = []
    for u, m in enumerate(sizes):
        mu = rng.normal(0.0, 5.0)
        for _ in range(m):
            rows.append({"u": f"u_{u}", "y": float(mu + rng.normal(0.0, 1.0))})
    df = pd.DataFrame(rows)
    icc, n_eff = _estimate_icc(df, "u", "y")
    assert icc is not None and n_eff is not None

    k = len(sizes)
    n_tot = float(sum(sizes))
    n0 = (n_tot - sum(s * s for s in sizes) / n_tot) / (k - 1)
    grand = df["y"].mean()
    gmeans = df.groupby("u")["y"].mean()
    ss_b = float(sum(sizes[u] * (gmeans[f"u_{u}"] - grand) ** 2 for u in range(k)))
    ss_w = float(sum(((df.loc[df["u"] == f"u_{u}", "y"] - gmeans[f"u_{u}"]) ** 2).sum() for u in range(k)))
    ms_b = ss_b / (k - 1)
    ms_w = ss_w / (n_tot - k)
    var_b = max((ms_b - ms_w) / n0, 0.0)
    expected_icc = var_b / (var_b + ms_w)
    expected_neff = n_tot / (1.0 + (n_tot / k - 1.0) * expected_icc)
    assert abs(icc - expected_icc) < 1e-12
    assert abs(n_eff - expected_neff) < 1e-10


def test_math_icc_one_gives_neff_equals_cluster_count_k() -> None:
    k, m = 8, 6
    df = pd.DataFrame({"u": np.repeat(np.arange(k), m), "y": np.repeat(np.arange(k, dtype=float) * 3.0, m)})
    icc, n_eff = _estimate_icc(df, "u", "y")
    assert icc == pytest.approx(1.0, abs=1e-12)
    assert n_eff == pytest.approx(float(k), abs=1e-12)


def test_math_icc_zero_gives_neff_equals_total_rows() -> None:
    k, m = 6, 5
    base = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    df = pd.DataFrame({"u": np.repeat(np.arange(k), m), "y": np.tile(base, k)})
    icc, n_eff = _estimate_icc(df, "u", "y")
    assert icc == pytest.approx(0.0, abs=1e-12)
    assert n_eff == pytest.approx(float(k * m), abs=1e-12)


def test_math_icc_and_neff_bounds_invariant() -> None:
    for bsd, wsd in ((0.0, 1.0), (0.5, 2.0), (2.0, 2.0), (10.0, 0.5), (5.0, 0.0)):
        df = _make_clustered_df(n_units_per_arm=10, rows_per_unit=5, between_sd=bsd, within_sd=wsd, seed=205)
        icc, n_eff = _estimate_icc(df, "user_id", "kpi")
        assert icc is not None and n_eff is not None
        assert 0.0 <= icc <= 1.0
        assert 20.0 - 1e-9 <= n_eff <= 100.0 + 1e-9


def test_math_icc_shift_invariance() -> None:
    df = _make_clustered_df(n_units_per_arm=15, rows_per_unit=4, between_sd=3.0, within_sd=1.2, seed=206)
    icc1, neff1 = _estimate_icc(df, "user_id", "kpi")
    df_shifted = df.assign(kpi=df["kpi"] + 12345.67)
    icc2, neff2 = _estimate_icc(df_shifted, "user_id", "kpi")
    assert icc1 == pytest.approx(icc2, rel=1e-11, abs=1e-11)
    assert neff1 == pytest.approx(neff2, rel=1e-11, abs=1e-11)


def test_math_icc_positive_scale_invariance() -> None:
    df = _make_clustered_df(n_units_per_arm=15, rows_per_unit=4, between_sd=3.0, within_sd=1.2, seed=207)
    icc1, neff1 = _estimate_icc(df, "user_id", "kpi")
    df_scaled = df.assign(kpi=df["kpi"] * 42.5)
    icc2, neff2 = _estimate_icc(df_scaled, "user_id", "kpi")
    assert icc1 == pytest.approx(icc2, rel=1e-12, abs=1e-12)
    assert neff1 == pytest.approx(neff2, rel=1e-12, abs=1e-12)


def test_math_icc_negation_invariance() -> None:
    df = _make_clustered_df(n_units_per_arm=15, rows_per_unit=4, between_sd=3.0, within_sd=1.2, seed=208)
    icc1, neff1 = _estimate_icc(df, "user_id", "kpi")
    icc2, neff2 = _estimate_icc(df.assign(kpi=-df["kpi"]), "user_id", "kpi")
    assert icc1 == pytest.approx(icc2, rel=1e-12, abs=1e-12)
    assert neff1 == pytest.approx(neff2, rel=1e-12, abs=1e-12)


def test_math_se_inflation_ratio_exact_quotient() -> None:
    df = _make_clustered_df(n_units_per_arm=30, rows_per_unit=8, between_sd=4.0, within_sd=0.8, seed=209)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    d = findings_by_code(report, "PSEUDO_REPLICATION")[0].details
    assert d["se_inflation_ratio"] == pytest.approx(d["clustered_se"] / d["naive_se"], rel=1e-12)


def test_math_overlap_share_exact_set_cardinality() -> None:
    df = _make_flickering_df(n_only_c=63, n_only_t=71, n_overlap=11, rows_per_unit=2)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    d = findings_by_code(report, "UNIT_FLICKERING")[0].details
    assert d["overlapping_units"] == 11
    assert d["total_unique_units"] == 63 + 71 + 11
    assert d["overlap_share"] == pytest.approx(11 / (63 + 71 + 11), rel=1e-12)


def test_math_pseudo_replication_row_and_unit_totals_exact() -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=4.0, within_sd=0.5, seed=211)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    d = findings_by_code(report, "PSEUDO_REPLICATION")[0].details
    assert d["n_rows"] == 300
    assert d["n_units"] == 50
    assert d["n_rows"] == report.overall.n_control + report.overall.n_treatment
    assert d["n_units"] == (report.overall.n_units_control or 0) + (report.overall.n_units_treatment or 0)


def test_math_exact_se_inflation_formula_for_identical_copies() -> None:
    # For k units per arm, m identical copies per unit:
    # naive sample var = m*(k-1)/(m*k - 1) * s_u^2 => naive_se^2 = (k-1)/(k*(m*k-1)) * s_u^2
    # cluster_se^2 = s_u^2 / k => se_ratio = sqrt((m*k - 1) / (k - 1))
    rng = np.random.default_rng(212)
    k, m = 25, 9
    u_c = rng.normal(10.0, 3.0, size=k)
    u_t = rng.normal(10.0, 3.0, size=k)
    rows = []
    for i, v in enumerate(u_c):
        for _ in range(m):
            rows.append({"variant": "control", "user_id": f"c_{i}", "kpi": float(v)})
    for i, v in enumerate(u_t):
        for _ in range(m):
            rows.append({"variant": "treatment", "user_id": f"t_{i}", "kpi": float(v)})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    d = findings_by_code(report, "PSEUDO_REPLICATION")[0].details
    expected_ratio = math.sqrt((m * k - 1) / (k - 1))
    assert d["se_inflation_ratio"] == pytest.approx(expected_ratio, rel=1e-12)


def test_math_clustered_overall_diff_uses_unit_means_not_row_means() -> None:
    # Control: 10 units with 1 row at 0.0, 10 units with 10 rows at 10.0 -> unit mean = 5.0, row mean = 9.09
    # Treatment: 20 units with 1 row at 5.0 -> unit mean = 5.0, row mean = 5.0
    rows = []
    for u in range(10):
        rows.append({"variant": "control", "user_id": f"c_low_{u}", "kpi": 0.0})
    for u in range(10):
        for _ in range(10):
            rows.append({"variant": "control", "user_id": f"c_hi_{u}", "kpi": 10.0})
    for u in range(20):
        rows.append({"variant": "treatment", "user_id": f"t_{u}", "kpi": 5.0})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert report.overall.control_value == pytest.approx(5.0, abs=1e-12)
    assert report.overall.treatment_value == pytest.approx(5.0, abs=1e-12)
    assert report.overall.abs_diff == pytest.approx(0.0, abs=1e-12)


def test_math_ratio_point_estimate_invariant_under_unit_aggregation() -> None:
    rng = np.random.default_rng(214)
    rows = []
    for arm in ("control", "treatment"):
        for u in range(40):
            for _ in range(5):
                vis = int(rng.integers(1, 20))
                ord_n = int(rng.binomial(vis, 0.25 if arm == "control" else 0.30))
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "orders": ord_n, "visits": vis})
    df = pd.DataFrame(rows)
    r_unit = check(df, group="variant", num="orders", den="visits", unit="user_id", mode="ab", n_permutations=0)
    r_row = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)
    assert r_unit.overall.control_value == pytest.approx(r_row.overall.control_value, rel=1e-12)
    assert r_unit.overall.treatment_value == pytest.approx(r_row.overall.treatment_value, rel=1e-12)
    assert r_unit.overall.abs_diff == pytest.approx(r_row.overall.abs_diff, rel=1e-12)


def test_math_row_shuffle_invariance() -> None:
    df = _make_clustered_df(n_units_per_arm=30, rows_per_unit=8, between_sd=5.0, within_sd=0.6, seed=215)
    leak = df.loc[df["user_id"].isin(["c_0", "c_1", "c_2"])].groupby("user_id").head(1).copy()
    leak["variant"] = "treatment"
    df_orig = pd.concat([df, leak], ignore_index=True)
    df_shuf = df_orig.sample(frac=1.0, random_state=999).reset_index(drop=True)

    r1 = check(df_orig, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    r2 = check(df_shuf, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert finding_codes(r1) == finding_codes(r2)
    f1 = findings_by_code(r1, "PSEUDO_REPLICATION")[0].details
    f2 = findings_by_code(r2, "PSEUDO_REPLICATION")[0].details
    assert f1["icc"] == pytest.approx(f2["icc"], rel=1e-12)
    assert f1["effective_sample_size"] == pytest.approx(f2["effective_sample_size"], rel=1e-12)
    assert f1["se_inflation_ratio"] == pytest.approx(f2["se_inflation_ratio"], rel=1e-12)


def test_math_unit_id_bijection_invariance() -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=4.0, within_sd=0.7, seed=216)
    mapping = {u: f"anon_{idx:05d}" for idx, u in enumerate(df["user_id"].unique())}
    df_renamed = df.assign(user_id=df["user_id"].map(mapping))
    r1 = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    r2 = check(df_renamed, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    d1 = findings_by_code(r1, "PSEUDO_REPLICATION")[0].details
    d2 = findings_by_code(r2, "PSEUDO_REPLICATION")[0].details
    assert d1["icc"] == pytest.approx(d2["icc"], rel=1e-12)
    assert d1["clustered_se"] == pytest.approx(d2["clustered_se"], rel=1e-12)


def test_math_determinism_repeated_calls_identical_json() -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=4.0, within_sd=0.5, seed=217)
    j1 = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0).to_json()
    j2 = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0).to_json()
    assert j1 == j2


def test_math_icc_monotonically_increases_with_between_sd() -> None:
    rng = np.random.default_rng(218)
    k, m = 20, 6
    z_between = rng.normal(0.0, 1.0, size=k)
    z_within = rng.normal(0.0, 1.0, size=(k, m))
    iccs = []
    for bsd in (0.5, 1.5, 4.0, 12.0):
        vals = (bsd * z_between[:, None] + 1.0 * z_within).ravel()
        df = pd.DataFrame({"u": np.repeat(np.arange(k), m), "y": vals})
        icc, _ = _estimate_icc(df, "u", "y")
        assert icc is not None
        iccs.append(icc)
    assert iccs[0] < iccs[1] < iccs[2] < iccs[3]


def test_math_deff_monotonically_increases_with_cluster_size() -> None:
    # Fix ICC=0.5 analytically by using balanced zero-mean within noise scaled to match between variance
    rng = np.random.default_rng(219)
    k = 20
    u_means = rng.normal(0.0, 3.0, size=k)
    deffs = []
    for m in (2, 4, 8, 16):
        rows = []
        pattern = np.linspace(-1.0, 1.0, m)
        pattern = pattern / np.std(pattern, ddof=1) * 2.0
        for u, mu in enumerate(u_means):
            for v in mu + pattern:
                rows.append({"u": f"u_{u}", "y": float(v)})
        df = pd.DataFrame(rows)
        icc, n_eff = _estimate_icc(df, "u", "y")
        assert icc is not None and n_eff is not None and icc > 0.3
        deffs.append(len(df) / n_eff)
    assert deffs[0] < deffs[1] < deffs[2] < deffs[3]


def test_math_exact_details_schema_unit_flickering() -> None:
    df = _make_flickering_df(n_only_c=50, n_only_t=50, n_overlap=5)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    d = findings_by_code(report, "UNIT_FLICKERING")[0].details
    assert set(d.keys()) == {"unit_column", "overlapping_units", "total_unique_units", "overlap_share"}


def test_math_exact_details_schema_pseudo_replication() -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=8, between_sd=5.0, within_sd=0.5, seed=221)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    d = findings_by_code(report, "PSEUDO_REPLICATION")[0].details
    assert set(d.keys()) == {
        "n_rows",
        "n_units",
        "naive_p_value",
        "clustered_p_value",
        "naive_se",
        "clustered_se",
        "se_inflation_ratio",
        "icc",
        "effective_sample_size",
    }


# =============================================================================
# 4. DIRTY / HOSTILE DATA RESILIENCE (18 tests)
# =============================================================================


def test_dirty_partial_nan_in_unit_column_handled_safely() -> None:
    df = _make_clustered_df(n_units_per_arm=30, rows_per_unit=6, between_sd=5.0, within_sd=0.5, seed=301)
    df.loc[df.index[::10], "user_id"] = np.nan
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PSEUDO_REPLICATION" in finding_codes(report)


def test_dirty_all_nan_unit_column_no_crash_or_warning() -> None:
    rng = np.random.default_rng(302)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 30 + ["treatment"] * 30,
            "user_id": [np.nan] * 60,
            "kpi": rng.normal(10.0, 2.0, size=60),
        }
    )
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "UNIT_FLICKERING" not in finding_codes(report)
    assert "PSEUDO_REPLICATION" not in finding_codes(report)


def test_dirty_inf_values_in_metric_with_unit_cleaned() -> None:
    df = _make_clustered_df(n_units_per_arm=30, rows_per_unit=6, between_sd=5.0, within_sd=0.5, seed=303)
    df.loc[0, "kpi"] = float("inf")
    df.loc[1, "kpi"] = float("-inf")
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert any("infinite" in w.lower() for w in report.warnings_meta)
    assert "PSEUDO_REPLICATION" in finding_codes(report)


def test_dirty_currency_formatted_metric_with_unit() -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=5.0, within_sd=0.5, seed=304)
    df["kpi"] = df["kpi"].map(lambda v: f"${v:,.2f}" if v >= 0 else f"-${abs(v):,.2f}")
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PSEUDO_REPLICATION" in finding_codes(report)


def test_dirty_percentage_formatted_metric_with_unit() -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=5.0, within_sd=0.5, seed=305)
    df["kpi"] = df["kpi"].map(lambda v: f"{v:.2f}%")
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "PSEUDO_REPLICATION" in finding_codes(report)


def test_dirty_thousands_commas_metric_with_flickering() -> None:
    df = _make_flickering_df(n_only_c=60, n_only_t=60, n_overlap=8, seed=306)
    df["kpi"] = (df["kpi"] * 1000.0).map(lambda v: f"{v:,.2f}")
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "UNIT_FLICKERING" in finding_codes(report)


def test_dirty_utf8_bom_csv_with_flickering(tmp_path: Path) -> None:
    df = _make_flickering_df(n_only_c=50, n_only_t=50, n_overlap=6, seed=307)
    p = write_csv_tmp(df, tmp_path, name="bom_unit.csv", bom=True)
    report = check(p, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "UNIT_FLICKERING" in finding_codes(report)


def test_dirty_gbk_csv_chinese_unit_ids_with_flickering(tmp_path: Path) -> None:
    rng = np.random.default_rng(308)
    df = pd.DataFrame(
        {
            "分组": ["control"] * 50 + ["treatment"] * 50,
            "用户编号": [f"用户_{i}" for i in range(50)] + [f"用户_{i}" for i in range(45, 95)],
            "指标": rng.normal(10.0, 2.0, size=100),
        }
    )
    p = write_csv_tmp(df, tmp_path, name="gbk_unit.csv", encoding="gbk")
    report = check(p, group="分组", metric="指标", unit="用户编号", mode="ab", n_permutations=0)
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.details["overlapping_units"] == 5


def test_dirty_semicolon_csv_pseudo_replication(tmp_path: Path) -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=5.0, within_sd=0.5, seed=309)
    p = write_csv_tmp(df, tmp_path, name="semi_unit.csv", sep=";")
    report = check(p, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "PSEUDO_REPLICATION" in finding_codes(report)


def test_dirty_pipe_csv_unit_flickering(tmp_path: Path) -> None:
    df = _make_flickering_df(n_only_c=50, n_only_t=50, n_overlap=5, seed=310)
    p = write_csv_tmp(df, tmp_path, name="pipe_unit.csv", sep="|")
    report = check(p, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "UNIT_FLICKERING" in finding_codes(report)


def test_dirty_tab_tsv_pseudo_replication(tmp_path: Path) -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=5.0, within_sd=0.5, seed=311)
    p = write_csv_tmp(df, tmp_path, name="tab_unit.tsv", sep="\t")
    report = check(p, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "PSEUDO_REPLICATION" in finding_codes(report)


def test_dirty_at_delimited_csv_unit_flickering(tmp_path: Path) -> None:
    df = _make_flickering_df(n_only_c=50, n_only_t=50, n_overlap=5, seed=312)
    p = write_csv_tmp(df, tmp_path, name="at_unit.csv", sep="@")
    report = check(p, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "UNIT_FLICKERING" in finding_codes(report)


def test_dirty_multi_arm_excludes_third_arm_from_flickering() -> None:
    # Arm C shares unit IDs with Arm A, but comparing A vs B must NOT flag flickering
    rng = np.random.default_rng(313)
    df = pd.DataFrame(
        {
            "arm": ["A"] * 60 + ["B"] * 60 + ["C"] * 30,
            "user_id": [f"a_{i}" for i in range(60)] + [f"b_{i}" for i in range(60)] + [f"a_{i}" for i in range(30)],
            "kpi": rng.normal(10.0, 2.0, size=150),
        }
    )
    report = check(
        df, group="arm", control="A", treatment="B", metric="kpi", unit="user_id", mode="ab", n_permutations=0
    )
    assert "UNIT_FLICKERING" not in finding_codes(report)


def test_dirty_multi_arm_detects_exact_ab_overlap_only() -> None:
    rng = np.random.default_rng(314)
    df = pd.DataFrame(
        {
            "arm": ["A"] * 60 + ["B"] * 60 + ["C"] * 30,
            "user_id": [f"u_{i}" for i in range(60)]
            + [f"u_{i}" for i in range(55, 115)]
            + [f"u_{i}" for i in range(30)],
            "kpi": rng.normal(10.0, 2.0, size=150),
        }
    )
    report = check(
        df, group="arm", control="A", treatment="B", metric="kpi", unit="user_id", mode="ab", n_permutations=0
    )
    hit = findings_by_code(report, "UNIT_FLICKERING")[0]
    assert hit.details["overlapping_units"] == 5
    assert hit.details["total_unique_units"] == 115


def test_dirty_boolean_group_labels_with_unit() -> None:
    df = _make_flickering_df(n_only_c=50, n_only_t=50, n_overlap=5, seed=315)
    df["is_treated"] = df["variant"] == "treatment"
    report = check(df.drop(columns=["variant"]), group="is_treated", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert report.overall.control_label == "False"
    assert report.overall.treatment_label == "True"
    assert "UNIT_FLICKERING" in finding_codes(report)


def test_dirty_float_group_labels_with_unit() -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=5.0, within_sd=0.5, seed=316)
    df["arm_f"] = np.where(df["variant"] == "treatment", 1.0, 0.0)
    report = check(df.drop(columns=["variant"]), group="arm_f", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "PSEUDO_REPLICATION" in finding_codes(report)


def test_dirty_categorical_dtype_unit_column_with_unused_categories() -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=5.0, within_sd=0.5, seed=317)
    cats = list(df["user_id"].unique()) + ["ghost_unused_1", "ghost_unused_2"]
    df["user_id"] = pd.Categorical(df["user_id"], categories=cats)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    hit = findings_by_code(report, "PSEUDO_REPLICATION")[0]
    assert hit.details["n_units"] == 50
    assert hit.details["icc"] is not None and hit.details["icc"] > 0.8


def test_dirty_ratio_metric_with_zero_negative_den_and_nan_with_unit() -> None:
    rng = np.random.default_rng(318)
    rows = []
    for arm in ("control", "treatment"):
        for u in range(35):
            rate = 0.7 if u % 2 == 0 else 0.1
            for r in range(6):
                vis = 0 if (u == 0 and r == 0) else (-1 if (u == 1 and r == 0) else int(rng.integers(5, 15)))
                ord_n = float("nan") if (u == 2 and r == 0) else float(rng.binomial(max(vis, 1), rate))
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "orders": ord_n, "visits": float(vis)})
    df = pd.DataFrame(rows)
    report = check(df, group="variant", num="orders", den="visits", unit="user_id", mode="ab", n_permutations=0)
    assert_strict_report_invariants(report)
    assert "NEGATIVE_DENOMINATOR" in finding_codes(report)


# =============================================================================
# 5. API / CLI / FORMATTER / CATALOG / CONFIG CONTRACTS (19 tests)
# =============================================================================


def test_contract_omitting_unit_adds_skipped_check_with_unlock_hint() -> None:
    df = _make_flickering_df(n_only_c=50, n_only_t=50, n_overlap=0)
    report = check(df, group="variant", metric="kpi", mode="ab", n_permutations=0)
    sk = [s for s in report.skipped_checks if s.check == "unit_integrity"]
    assert len(sk) == 1
    assert sk[0].unlock_hint is not None and "--unit" in sk[0].unlock_hint


def test_contract_providing_unit_removes_skipped_check_and_marks_passed() -> None:
    df = _make_flickering_df(n_only_c=50, n_only_t=50, n_overlap=0)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert all(s.check != "unit_integrity" for s in report.skipped_checks)
    assert "unit" in report.passed_checks


def test_contract_critical_flickering_excludes_unit_from_passed_checks() -> None:
    df = _make_flickering_df(n_only_c=50, n_only_t=50, n_overlap=10)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "unit" not in report.passed_checks
    assert report.has_critical
    assert report.verdict == "DO_NOT_TRUST_YET"


def test_contract_warning_only_pseudo_replication_verdict_and_has_critical() -> None:
    df = _make_clustered_df(n_units_per_arm=30, rows_per_unit=8, between_sd=5.0, within_sd=0.5, seed=404)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert "unit" not in report.passed_checks
    assert not report.has_critical
    assert report.verdict == "PROCEED_WITH_CAUTION"


def test_contract_next_question_populated_on_both_unit_findings() -> None:
    df = _make_clustered_df(n_units_per_arm=30, rows_per_unit=8, between_sd=5.0, within_sd=0.5, seed=405)
    leak = df.loc[df["user_id"].isin(["c_0", "c_1", "c_2", "c_3", "c_4"])].groupby("user_id").head(1).copy()
    leak["variant"] = "treatment"
    report = check(pd.concat([df, leak], ignore_index=True), group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    f_flick = findings_by_code(report, "UNIT_FLICKERING")[0]
    f_pseudo = findings_by_code(report, "PSEUDO_REPLICATION")[0]
    assert f_flick.next_question and "SUTVA" in f_flick.next_question
    assert f_pseudo.next_question and "clustered" in f_pseudo.next_question.lower()


def test_contract_strict_report_invariants_on_unit_findings() -> None:
    df = _make_clustered_df(n_units_per_arm=30, rows_per_unit=8, between_sd=5.0, within_sd=0.5, seed=406)
    leak = df.loc[df["user_id"].isin(["c_0", "c_1", "c_2"])].groupby("user_id").head(1).copy()
    leak["variant"] = "treatment"
    report = check(pd.concat([df, leak], ignore_index=True), group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(report)
    assert parsed["overall"]["n_units_control"] == 30
    assert parsed["overall"]["n_units_treatment"] == 33


def test_contract_strict_json_serializes_none_icc_for_ratio_pseudo_replication() -> None:
    rng = np.random.default_rng(407)
    rows = []
    for arm in ("control", "treatment"):
        for u in range(30):
            rate = 0.8 if u % 2 == 0 else 0.1
            for _ in range(10):
                vis = int(rng.integers(5, 15))
                rows.append({"variant": arm, "user_id": f"{arm[0]}_{u}", "orders": int(rng.binomial(vis, rate)), "visits": vis})
    report = check(pd.DataFrame(rows), group="variant", num="orders", den="visits", unit="user_id", mode="ab", n_permutations=0)
    parsed = assert_strict_report_invariants(report)
    pr = [f for f in parsed["findings"] if f["code"] == "PSEUDO_REPLICATION"][0]
    assert pr["details"]["icc"] is None
    assert pr["details"]["effective_sample_size"] is None


def test_contract_text_formatter_compact_and_verbose_show_units() -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=5.0, within_sd=0.5, seed=408)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    txt_c = report.to_text(verbose=False)
    txt_v = report.to_text(verbose=True)
    assert "units=25/25" in txt_c
    assert "PSEUDO_REPLICATION" in txt_c
    assert "Passed check groups:" in txt_v
    assert "Skipped optional checks:" in txt_v


def test_contract_markdown_formatter_renders_unit_spec_and_findings() -> None:
    df = _make_flickering_df(n_only_c=50, n_only_t=50, n_overlap=5)
    report = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    md = report.to_markdown()
    assert "kpi (unit=user_id)" in md
    assert "UNIT_FLICKERING" in md


def test_contract_cli_check_unit_text_json_md_formats(tmp_path: Path, capsys) -> None:
    df = _make_flickering_df(n_only_c=50, n_only_t=50, n_overlap=5)
    p = write_csv_tmp(df, tmp_path, name="cli_unit.csv")

    assert main(["check", str(p), "--group", "variant", "--metric", "kpi", "--unit", "user_id", "--permutations", "0"]) == 0
    assert "UNIT_FLICKERING" in capsys.readouterr().out

    assert (
        main(
            [
                "check",
                str(p),
                "--group",
                "variant",
                "--metric",
                "kpi",
                "--unit",
                "user_id",
                "--permutations",
                "0",
                "--format",
                "json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert any(f["code"] == "UNIT_FLICKERING" for f in payload["findings"])

    assert (
        main(
            [
                "check",
                str(p),
                "--group",
                "variant",
                "--metric",
                "kpi",
                "--unit",
                "user_id",
                "--permutations",
                "0",
                "--format",
                "md",
            ]
        )
        == 0
    )
    assert "### causallint Verdict:" in capsys.readouterr().out


def test_contract_cli_strict_exits_2_on_critical_flickering(tmp_path: Path, capsys) -> None:
    df = _make_flickering_df(n_only_c=50, n_only_t=50, n_overlap=5)
    p = write_csv_tmp(df, tmp_path, name="strict_crit.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "kpi", "--unit", "user_id", "--permutations", "0", "--strict"])
    capsys.readouterr()
    assert rc == 2


def test_contract_cli_strict_exits_0_on_warning_only_pseudo_replication(tmp_path: Path, capsys) -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=5.0, within_sd=0.5, seed=412)
    p = write_csv_tmp(df, tmp_path, name="strict_warn.csv")
    rc = main(["check", str(p), "--group", "variant", "--metric", "kpi", "--unit", "user_id", "--permutations", "0", "--strict"])
    capsys.readouterr()
    assert rc == 0


def test_contract_cli_explain_unit_flickering_and_pseudo_replication(capsys) -> None:
    for code in ("UNIT_FLICKERING", "PSEUDO_REPLICATION"):
        assert main(["explain", code]) == 0
        out_txt = capsys.readouterr().out
        assert f"Code: {code}" in out_txt
        assert main(["explain", code, "--format", "json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["code"] == code
        assert payload["probe"] == "unit"


def test_contract_cli_list_checks_includes_unit_codes(capsys) -> None:
    assert main(["list-checks", "--format", "json"]) == 0
    items = {d["code"]: d for d in json.loads(capsys.readouterr().out)}
    assert "UNIT_FLICKERING" in items and items["UNIT_FLICKERING"]["probe"] == "unit"
    assert "PSEUDO_REPLICATION" in items and items["PSEUDO_REPLICATION"]["probe"] == "unit"


def test_contract_missing_unit_column_raises_validation_error_with_typo_hint() -> None:
    df = _make_flickering_df(n_only_c=20, n_only_t=20, n_overlap=0)
    with pytest.raises(InputValidationError) as exc_info:
        check(df, group="variant", metric="kpi", unit="usr_id", n_permutations=0)
    assert exc_info.value.hint is not None
    assert "user_id" in exc_info.value.hint


def test_contract_check_path_vs_dataframe_parity(tmp_path: Path) -> None:
    df = _make_clustered_df(n_units_per_arm=25, rows_per_unit=6, between_sd=5.0, within_sd=0.5, seed=416)
    p = write_csv_tmp(df, tmp_path, name="parity_unit.csv")
    r_df = check(df, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    r_path = check(p, group="variant", metric="kpi", unit="user_id", mode="ab", n_permutations=0)
    assert r_df.verdict == r_path.verdict
    assert finding_codes(r_df) == finding_codes(r_path)
    d1 = findings_by_code(r_df, "PSEUDO_REPLICATION")[0].details
    d2 = findings_by_code(r_path, "PSEUDO_REPLICATION")[0].details
    assert d1["icc"] == pytest.approx(d2["icc"], rel=1e-10)
    assert d1["se_inflation_ratio"] == pytest.approx(d2["se_inflation_ratio"], rel=1e-10)


def test_contract_zero_arg_guide_autodetects_unit_column(tmp_path: Path, capsys) -> None:
    df = _make_flickering_df(n_only_c=30, n_only_t=30, n_overlap=0)
    p = write_csv_tmp(df, tmp_path, name="guide_unit.csv")
    assert main([str(p), "--format", "json"]) == 0
    guide = json.loads(capsys.readouterr().out)
    assert guide["unit"] == "user_id"
    assert any("--unit user_id" in cmd for cmd in guide["commands"])


def test_contract_metric_spec_label_includes_unit() -> None:
    s_cont = MetricSpec(kind=MetricKind.CONTINUOUS, metric="revenue", unit="user_id")
    s_rat = MetricSpec(kind=MetricKind.RATIO, numerator="orders", denominator="visits", unit="store_id")
    assert s_cont.label == "revenue (unit=user_id)"
    assert s_rat.label == "orders/visits (unit=store_id)"


def test_contract_catalog_entries_for_unit_checks_complete() -> None:
    for code in ("UNIT_FLICKERING", "PSEUDO_REPLICATION"):
        doc = CHECK_CATALOG[code]
        assert doc.probe == "unit"
        assert "--unit" in doc.activation
        assert len(doc.what_it_checks) > 20
        assert len(doc.false_positive_boundary) > 20
        assert len(doc.agent_guidance) > 20
