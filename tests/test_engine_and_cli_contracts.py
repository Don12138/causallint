"""Comprehensive contract tests for engine validation, CLI routes, stats primitives, and catalog."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causallint import (
    AnalysisMode,
    InputValidationError,
    MetricKind,
    MetricSpec,
    check,
)
from causallint.catalog import CHECK_CATALOG
from causallint.cli import main
from causallint.stats import (
    bh_fdr,
    compute_mde,
    compute_smd,
    delta_method_ratio_test,
    evaluate_metric,
    two_proportion_z_test,
    welch_t_test,
)
from causallint.types import _serialize_value
from tests.fixtures import (
    make_clean_binary_ab,
    make_clean_continuous_ab,
    make_clean_ratio_ab,
    make_diff_missingness_trap,
    make_fdr_noise_trap,
    make_fragile_observational_trap,
    make_outlier_whale_trap,
    make_overlap_violation_trap,
    make_panel_parallel_trends_and_decay_trap,
    make_pre_metric_trap,
    make_preaggregated_ratio_trap,
    make_simpson_mean_trap,
    make_srm_trap,
    make_suspected_post_treatment_trap,
    make_unit_flickering_and_cluster_trap,
    make_uplift_traps,
    make_zero_inflated_clean,
    make_zero_support_trap,
)


def test_engine_group_validation_and_canonical_ordering() -> None:
    # All-missing group column
    with pytest.raises(InputValidationError, match="only missing"):
        check(pd.DataFrame({"g": [np.nan] * 10, "y": np.arange(10.0)}), group="g", metric="y")

    # Only 1 unique group value
    with pytest.raises(InputValidationError, match="only 1 unique"):
        check(pd.DataFrame({"g": ["only"] * 10, "y": np.arange(10.0)}), group="g", metric="y")

    # Explicit control/treatment missing value or identical
    df_multi = pd.DataFrame({"g": ["A", "B", "C"] * 10, "y": np.arange(30.0)})
    with pytest.raises(InputValidationError, match="not found"):
        check(df_multi, group="g", metric="y", control="A", treatment="Z")
    with pytest.raises(InputValidationError, match="cannot both be"):
        check(df_multi, group="g", metric="y", control="A", treatment="A")

    # Single-sided --control and single-sided --treatment overrides
    df_ab = pd.DataFrame({"g": ["alpha"] * 20 + ["beta"] * 20, "y": [1.0] * 20 + [2.0] * 20})
    r_ctrl = check(df_ab, group="g", metric="y", control="beta")
    assert r_ctrl.overall.control_label == "beta"
    assert r_ctrl.overall.treatment_label == "alpha"
    assert r_ctrl.overall.abs_diff == pytest.approx(-1.0)

    r_trt = check(df_ab, group="g", metric="y", treatment="alpha")
    assert r_trt.overall.control_label == "beta"
    assert r_trt.overall.treatment_label == "alpha"

    # Canonical control/treatment ordering across common label pairs
    pairs = [
        ("ctrl", "treat"),
        ("ctrl", "trt"),
        ("before", "after"),
        ("pre", "post"),
        ("0", "1"),
        ("false", "true"),
    ]
    for c_exp, t_exp in pairs:
        df_p = pd.DataFrame({"g": [t_exp] * 20 + [c_exp] * 20, "y": [10.0] * 20 + [5.0] * 20})
        rep = check(df_p, group="g", metric="y", n_permutations=0)
        assert rep.overall.control_label == c_exp
        assert rep.overall.treatment_label == t_exp
        assert rep.overall.abs_diff == pytest.approx(5.0)


def test_engine_flag_validation_and_mode_resolution() -> None:
    df = pd.DataFrame(
        {
            "variant": ["control"] * 20 + ["treatment"] * 20,
            "period": ["before"] * 20 + ["after"] * 20,
            "seg": ["east", "west"] * 20,
            "y": np.linspace(1.0, 40.0, 40),
            "n": np.ones(40),
            "d": np.full(40, 2.0),
            "r": [0, 1] * 20,
            "z": [0, 1] * 20,
            "score": np.linspace(0.0, 100.0, 40),
        }
    )

    # Invalid mode string
    with pytest.raises(InputValidationError, match="Invalid mode"):
        check(df, group="variant", metric="y", mode="invalid_mode")

    # Explicit AnalysisMode enum works
    rep_enum = check(df, group="seg", metric="y", mode=AnalysisMode.AB, n_permutations=0)
    assert rep_enum.mode == "ab"

    # Auto mode inference: AB vs Observational vs neutral fallback vs expected_ratio override
    assert check(df, group="variant", metric="y", n_permutations=0).mode == "ab"
    assert check(df, group="period", metric="y", n_permutations=0).mode == "observational"
    assert check(df, group="seg", metric="y", n_permutations=0).mode == "observational"
    assert check(df, group="seg", metric="y", expected_ratio=0.5, n_permutations=0).mode == "ab"

    # Mutually exclusive / missing metric flags
    with pytest.raises(InputValidationError, match="not both"):
        check(df, group="variant", metric="y", num="n", den="d")
    with pytest.raises(InputValidationError, match="Must specify"):
        check(df, group="variant")

    # Invalid reliability, received+instrument conflict, unpaired RDD flags
    with pytest.raises(InputValidationError, match="reliability"):
        check(df, group="variant", metric="y", reliability=0.0)
    with pytest.raises(InputValidationError, match="reliability"):
        check(df, group="variant", metric="y", reliability=1.2)
    with pytest.raises(InputValidationError, match="not both"):
        check(df, group="variant", metric="y", received_col="r", instrument_col="z")
    with pytest.raises(InputValidationError, match="together"):
        check(df, group="variant", metric="y", running_var="score")
    with pytest.raises(InputValidationError, match="together"):
        check(df, group="variant", metric="y", cutoff=50.0)

    # Close-match typo suggestion on missing column
    with pytest.raises(InputValidationError) as typo_exc:
        check(df, group="varant", metric="y")
    assert "Did you mean `--group variant`" in (typo_exc.value.hint or "")
    assert "variant" in typo_exc.value.available_columns

    # Explicit dims with blank entries and invalid dim name
    rep_dims = check(df, group="variant", metric="y", dims=["seg", "  ", ""], n_permutations=0)
    assert any(bd.dimension == "seg" for bd in rep_dims.mix_shifts)
    with pytest.raises(InputValidationError, match="--dims"):
        check(df, group="variant", metric="y", dims=["nonexistent_dim"])


def test_stats_edge_cases_and_exact_formulas() -> None:
    # Welch t with <2 observations
    small_t = welch_t_test(np.array([5.0]), np.array([6.0, 7.0]))
    assert small_t.p_value == 1.0
    assert np.isnan(small_t.se)

    # Welch t with zero-variance unequal arms -> p=0.0, exact CI=[diff, diff]
    const_diff = welch_t_test(np.full(10, 2.0), np.full(10, 5.0))
    assert const_diff.p_value == 0.0
    assert const_diff.ci_low == pytest.approx(3.0)
    assert const_diff.ci_high == pytest.approx(3.0)

    # Custom alpha=0.01 CI matches scipy
    rng = np.random.default_rng(101)
    xc, xt = rng.normal(10.0, 2.0, 80), rng.normal(11.5, 2.8, 90)
    res_99 = welch_t_test(xc, xt, alpha=0.01)
    ref_99 = stats.ttest_ind(xt, xc, equal_var=False).confidence_interval(confidence_level=0.99)
    assert res_99.ci_low == pytest.approx(float(ref_99.low), rel=1e-9)
    assert res_99.ci_high == pytest.approx(float(ref_99.high), rel=1e-9)

    # Two-proportion z with empty arm and all-0 vs all-1
    empty_z = two_proportion_z_test(np.array([]), np.array([1.0, 0.0]))
    assert empty_z.p_value == 1.0
    assert np.isnan(empty_z.se)
    sep_z = two_proportion_z_test(np.zeros(20), np.ones(20))
    assert sep_z.abs_diff == pytest.approx(1.0)
    assert sep_z.p_value == pytest.approx(0.0, abs=1e-9)

    # Delta method ratio edge cases: <2 units, zero denominator sum, zero variance unequal
    dm_small = delta_method_ratio_test(np.array([1.0]), np.array([2.0]), np.array([1.0, 2.0]), np.array([2.0, 2.0]))
    assert dm_small.p_value == 1.0
    assert np.isnan(dm_small.se)
    dm_const = delta_method_ratio_test(np.full(10, 1.0), np.full(10, 2.0), np.full(10, 2.0), np.full(10, 2.0))
    assert dm_const.p_value == 0.0
    assert dm_const.abs_diff == pytest.approx(0.5)

    # evaluate_metric: binary metric with unique units vs repeated units & ignore_unit=True
    df_c_uniq = pd.DataFrame({"u": [f"c{i}" for i in range(40)], "y": [0, 1] * 20})
    df_t_uniq = pd.DataFrame({"u": [f"t{i}" for i in range(40)], "y": [1, 1, 0, 1] * 10})
    spec_bu = MetricSpec(kind=MetricKind.BINARY, metric="y", unit="u")
    res_bu = evaluate_metric(df_c_uniq, df_t_uniq, spec_bu)
    assert res_bu.test_name == "two_proportion_z"
    assert res_bu.n_units_control == 40

    df_c_rep = pd.concat([df_c_uniq, df_c_uniq], ignore_index=True)
    df_t_rep = pd.concat([df_t_uniq, df_t_uniq], ignore_index=True)
    res_rep = evaluate_metric(df_c_rep, df_t_rep, spec_bu)
    assert res_rep.test_name == "cluster_welch_t"
    assert res_rep.n_control == 80
    assert res_rep.n_units_control == 40

    res_ign = evaluate_metric(df_c_rep, df_t_rep, spec_bu, ignore_unit=True)
    assert res_ign.test_name == "two_proportion_z"
    assert res_ign.n_units_control is None

    # compute_mde, compute_smd, and bh_fdr edge cases
    assert compute_mde(0.0, 10.0) == (None, None)
    assert compute_mde(float("nan"), 10.0) == (None, None)
    assert compute_smd(np.array([1.0]), np.array([2.0, 3.0])) is None
    assert compute_smd(np.ones(5), np.ones(5)) == 0.0
    assert compute_smd(np.ones(5), np.full(5, 2.0)) is None
    assert bh_fdr([]) == []
    assert bh_fdr([0.04]) == [pytest.approx(0.04)]
    qs = bh_fdr([0.0, 0.01, 0.01, 0.5, 1.0])
    assert all(0.0 <= q <= 1.0 for q in qs)
    assert all(q >= p - 1e-12 for p, q in zip([0.0, 0.01, 0.01, 0.5, 1.0], qs, strict=True))

    # _serialize_value handles np.integer, np.bool_, np.floating, NaN/Inf
    ser = _serialize_value({"i": np.int64(7), "b": np.bool_(True), "f": np.float32(1.5), "bad": np.float64(np.inf)})
    assert ser == {"i": 7, "b": True, "f": pytest.approx(1.5), "bad": None}
    assert type(ser["i"]) is int and type(ser["b"]) is bool


def test_cli_edge_routes_and_subprocess_stdin(tmp_path: Path, capsys) -> None:
    # Empty argv prints help and returns 0
    assert main([]) == 0
    assert "causallint" in capsys.readouterr().out

    # init-skill --target custom without --dir fails cleanly
    assert main(["init-skill", "--target", "custom"]) == 1
    assert "--dir" in capsys.readouterr().err

    # init-skill preset with --dir override
    override_dir = tmp_path / "override_skill"
    assert main(["init-skill", "--target", "claude", "--dir", str(override_dir)]) == 0
    assert (override_dir / "SKILL.md").exists()
    capsys.readouterr()

    # list-checks --format json & lowercase explain
    assert main(["list-checks", "--format", "json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {item["code"] for item in listed} == set(CHECK_CATALOG.keys())

    assert main(["explain", "simpson_reversal"]) == 0
    assert "Code: SIMPSON_REVERSAL" in capsys.readouterr().out

    # Shorthand ratio routing + --sep '\t' + --dims + --post-treatment + --strict exit 0 on clean data
    tsv_path = tmp_path / "clean_ratio.tsv"
    make_clean_ratio_ab(n_users_per_arm=200).to_csv(tsv_path, sep="\t", index=False)
    rc_clean = main(
        [
            str(tsv_path),
            "--num",
            "orders",
            "--den",
            "visits",
            "--group",
            "variant",
            "--unit",
            "user_id",
            "--sep",
            "\\t",
            "--dims",
            "segment",
            "--mode",
            "ab",
            "--strict",
            "--format",
            "json",
        ]
    )
    assert rc_clean == 0
    clean_payload = json.loads(capsys.readouterr().out)
    assert clean_payload["verdict"] == "LOOKS_SOUND"

    # Real subprocess execution: --version, stdin '-', and strict exit code 2
    proc_ver = subprocess.run(
        [sys.executable, "-m", "causallint.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ver.returncode == 0
    assert "causallint" in proc_ver.stdout

    simpson_csv = make_simpson_mean_trap().to_csv(index=False)
    proc_stdin = subprocess.run(
        [
            sys.executable,
            "-m",
            "causallint.cli",
            "check",
            "-",
            "--group",
            "variant",
            "--metric",
            "converted",
            "--mode",
            "ab",
            "--strict",
            "--format",
            "json",
        ],
        input=simpson_csv,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_stdin.returncode == 2
    stdin_payload = json.loads(proc_stdin.stdout)
    assert stdin_payload["verdict"] == "DO_NOT_TRUST_YET"


def test_catalog_completeness_and_zero_undocumented_codes() -> None:
    # Every CheckDoc entry must have well-formed non-empty fields
    assert len(CHECK_CATALOG) >= 50
    for key, doc in CHECK_CATALOG.items():
        assert doc.code == key
        assert doc.probe.strip()
        assert doc.activation.strip()
        assert doc.what_it_checks.strip()
        assert doc.false_positive_boundary.strip()
        assert doc.agent_guidance.strip()

    # Every code emitted across our standard traps must exist in CHECK_CATALOG
    df_up_good, df_up_noise = make_uplift_traps()
    reports = [
        check(make_clean_continuous_ab(), group="variant", metric="revenue", mode="ab", n_permutations=0),
        check(make_clean_binary_ab(), group="variant", metric="converted", mode="ab", n_permutations=0),
        check(make_clean_ratio_ab(), group="variant", num="orders", den="visits", unit="user_id", mode="ab", n_permutations=0),
        check(make_simpson_mean_trap(), group="variant", metric="converted", mode="ab", n_permutations=0),
        check(make_zero_support_trap(), group="group", metric="score_y", mode="observational", n_permutations=0),
        check(make_srm_trap(), group="variant", metric="metric", mode="ab", n_permutations=0),
        check(make_diff_missingness_trap(), group="variant", metric="metric", mode="ab", n_permutations=0),
        check(make_outlier_whale_trap(), group="variant", metric="spend", mode="ab", n_permutations=0),
        check(make_zero_inflated_clean(), group="variant", metric="spend", mode="ab", n_permutations=0),
        check(make_fdr_noise_trap(), group="variant", metric="outcome", mode="ab", n_permutations=0),
        check(make_overlap_violation_trap(), group="group", metric="revenue", mode="observational", n_permutations=0),
        check(make_fragile_observational_trap(), group="period", metric="revenue", mode="observational", n_permutations=0),
        check(make_unit_flickering_and_cluster_trap(), group="variant", metric="y", unit="user_id", mode="ab", n_permutations=0),
        check(make_pre_metric_trap(), group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0),
        check(make_panel_parallel_trends_and_decay_trap(), group="group", metric="kpi", time_col="week", event_time="7", mode="observational", n_permutations=0),
        check(df_up_good, group="variant", metric="outcome", score_col="pred_uplift", mode="ab", n_permutations=0),
        check(df_up_noise, group="variant", metric="outcome", score_col="pred_uplift", mode="ab", n_permutations=0),
        check(make_suspected_post_treatment_trap(), group="variant", metric="revenue", mode="ab", n_permutations=0),
        check(make_suspected_post_treatment_trap(), group="variant", metric="revenue", mode="ab", post_treatment=["post_clicks"], n_permutations=0),
        check(make_preaggregated_ratio_trap(), group="variant", num="conversions", den="visits", mode="ab", n_permutations=0),
    ]
    emitted_codes = {f.code for rep in reports for f in rep.findings}
    missing_from_catalog = emitted_codes - set(CHECK_CATALOG.keys())
    assert not missing_from_catalog, f"Undocumented finding code(s): {missing_from_catalog}"
