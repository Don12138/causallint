"""Mathematical invariants, closed-form cross-checks, property fuzzing, and multi-flag stress tests."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from causallint import MetricKind, MetricSpec, check
from causallint.checks._stratify import discretize_dimension
from causallint.checks.outliers import run_outlier_check
from causallint.checks.overlap import _build_design_matrix
from causallint.checks.rdd import run_rdd_checks
from causallint.checks.srm import run_srm_and_balance_checks
from causallint.checks.staggered import run_staggered_did_check
from causallint.checks.temporal import run_temporal_checks
from causallint.checks.unit import _estimate_icc
from causallint.checks.uplift import _compute_qini_and_autoc
from causallint.schema import get_report_schema
from causallint.stats import evaluate_metric
from causallint.types import OverallEffect


def _reject_nan_inf(token: str) -> None:
    raise AssertionError(f"Invalid non-RFC-8259 JSON token: {token}")


def test_arm_swap_antisymmetry_continuous_binary_ratio() -> None:
    rng = np.random.default_rng(2026)
    n = 240
    df = pd.DataFrame(
        {
            "arm": ["ctrl"] * (n // 2) + ["trt"] * (n // 2),
            "seg": rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2]),
            "y_cont": np.concatenate([rng.normal(10.0, 2.5, n // 2), rng.normal(11.3, 3.0, n // 2)]),
            "y_bin": np.concatenate([rng.binomial(1, 0.25, n // 2), rng.binomial(1, 0.38, n // 2)]),
            "num": rng.poisson(2.5, size=n).astype(float),
            "den": rng.integers(1, 8, size=n).astype(float),
        }
    )

    configs = [
        {"metric": "y_cont"},
        {"metric": "y_bin"},
        {"num": "num", "den": "den"},
    ]
    for cfg in configs:
        r_fwd = check(df, group="arm", control="ctrl", treatment="trt", mode="observational", n_permutations=0, **cfg)
        r_rev = check(df, group="arm", control="trt", treatment="ctrl", mode="observational", n_permutations=0, **cfg)

        assert r_rev.overall.abs_diff == pytest.approx(-r_fwd.overall.abs_diff, abs=1e-11)
        assert r_rev.overall.se == pytest.approx(r_fwd.overall.se, abs=1e-11)
        assert r_rev.overall.p_value == pytest.approx(r_fwd.overall.p_value, abs=1e-11)
        assert r_rev.overall.ci_low == pytest.approx(-r_fwd.overall.ci_high, abs=1e-11)
        assert r_rev.overall.ci_high == pytest.approx(-r_fwd.overall.ci_low, abs=1e-11)

        fwd_map = {b.dimension: b for b in r_fwd.mix_shifts}
        rev_map = {b.dimension: b for b in r_rev.mix_shifts}
        assert set(fwd_map) == set(rev_map)
        for dim, bf in fwd_map.items():
            br = rev_map[dim]
            assert br.total_delta == pytest.approx(-bf.total_delta, abs=1e-10)
            assert br.rate_effect == pytest.approx(-bf.rate_effect, abs=1e-10)
            assert br.mix_effect == pytest.approx(-bf.mix_effect, abs=1e-10)
            assert br.support_gap_effect == pytest.approx(-bf.support_gap_effect, abs=1e-10)


def test_row_permutation_invariance() -> None:
    rng = np.random.default_rng(314)
    n = 300
    df = pd.DataFrame(
        {
            "variant": ["control"] * 150 + ["treatment"] * 150,
            "tier": rng.choice(["free", "pro", "ent"], size=n),
            "age": rng.normal(35.0, 9.0, size=n),
            "y": np.concatenate([rng.normal(20.0, 4.0, 150), rng.normal(21.4, 4.2, 150)]),
            "orders": rng.poisson(2.0, size=n).astype(float),
            "visits": rng.integers(1, 10, size=n).astype(float),
        }
    )
    base_cont = check(df, group="variant", metric="y", mode="ab", n_permutations=0)
    base_rat = check(df, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)

    for seed in (1, 2, 3, 4, 5):
        shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        r_c = check(shuffled, group="variant", metric="y", mode="ab", n_permutations=0)
        r_r = check(shuffled, group="variant", num="orders", den="visits", mode="ab", n_permutations=0)

        assert r_c.overall.abs_diff == pytest.approx(base_cont.overall.abs_diff, abs=1e-12)
        assert r_c.overall.p_value == pytest.approx(base_cont.overall.p_value, abs=1e-12)
        assert r_r.overall.abs_diff == pytest.approx(base_rat.overall.abs_diff, abs=1e-12)
        assert r_r.overall.p_value == pytest.approx(base_rat.overall.p_value, abs=1e-12)
        assert {b.dimension: round(b.mix_effect, 10) for b in r_c.mix_shifts} == {
            b.dimension: round(b.mix_effect, 10) for b in base_cont.mix_shifts
        }


def test_shift_and_positive_scale_equivariance() -> None:
    rng = np.random.default_rng(77)
    df = pd.DataFrame(
        {
            "variant": ["control"] * 120 + ["treatment"] * 120,
            "seg": ["A"] * 80 + ["B"] * 40 + ["A"] * 40 + ["B"] * 80,
            "y": np.concatenate([rng.normal(12.0, 2.0, 120), rng.normal(13.5, 2.5, 120)]),
        }
    )
    base = check(df, group="variant", metric="y", mode="observational", n_permutations=0)

    # Location shift +1000 leaves diff, se, p, CI width, and rate_effect invariant
    df_shift = df.copy()
    df_shift["y"] = df_shift["y"] + 1000.0
    r_shift = check(df_shift, group="variant", metric="y", mode="observational", n_permutations=0)
    assert r_shift.overall.abs_diff == pytest.approx(base.overall.abs_diff, abs=1e-9)
    assert r_shift.overall.se == pytest.approx(base.overall.se, abs=1e-9)
    assert r_shift.overall.p_value == pytest.approx(base.overall.p_value, abs=1e-9)
    assert (r_shift.overall.ci_high - r_shift.overall.ci_low) == pytest.approx(
        base.overall.ci_high - base.overall.ci_low, abs=1e-9
    )
    assert r_shift.mix_shifts[0].rate_effect == pytest.approx(base.mix_shifts[0].rate_effect, abs=1e-9)

    # Positive scale *7.5 scales diff, se, CI, MDE, rate/mix effects linearly and keeps p & rel_diff invariant
    scale = 7.5
    df_scale = df.copy()
    df_scale["y"] = df_scale["y"] * scale
    r_scale = check(df_scale, group="variant", metric="y", mode="observational", n_permutations=0)
    assert r_scale.overall.abs_diff == pytest.approx(base.overall.abs_diff * scale, rel=1e-9)
    assert r_scale.overall.se == pytest.approx(base.overall.se * scale, rel=1e-9)
    assert r_scale.overall.p_value == pytest.approx(base.overall.p_value, abs=1e-11)
    assert r_scale.overall.rel_diff == pytest.approx(base.overall.rel_diff, rel=1e-9)
    assert r_scale.overall.mde_abs == pytest.approx(base.overall.mde_abs * scale, rel=1e-9)
    assert r_scale.mix_shifts[0].rate_effect == pytest.approx(base.mix_shifts[0].rate_effect * scale, rel=1e-9)
    assert r_scale.mix_shifts[0].mix_effect == pytest.approx(base.mix_shifts[0].mix_effect * scale, rel=1e-9)


def test_caller_dataframe_is_never_mutated() -> None:
    rng = np.random.default_rng(12)
    df = pd.DataFrame(
        {
            "uid": [f"u{i}" for i in range(80)],
            "variant": ["control"] * 40 + ["treatment"] * 40,
            "rate_str": ["10.5%"] * 40 + ["14.0%"] * 40,
            "pre_str": ["$100.0"] * 40 + ["$101.0"] * 40,
            "week": [1, 2, 3, 4] * 20,
            "score": rng.normal(0.0, 1.0, 80),
            "received": [0] * 40 + [1] * 40,
            "region": ["N", "S"] * 40,
        }
    )
    snapshot = df.copy(deep=True)
    _ = check(
        df,
        group="variant",
        metric="rate_str",
        unit="uid",
        pre_metric="pre_str",
        time_col="week",
        score_col="score",
        received_col="received",
        mode="ab",
        n_permutations=0,
    )
    pd.testing.assert_frame_equal(df, snapshot, check_exact=True)


def test_kitagawa_identity_randomized_property_fuzz() -> None:
    """Across 30 randomized messy tables (continuous/binary/ratio, NaNs, zero-support, tiny strata),
    Kitagawa identity total_delta == rate + mix + support_gap must hold to <1e-8 and JSON must be strict."""
    for seed in range(30):
        rng = np.random.default_rng(8000 + seed)
        nc = int(rng.integers(40, 140))
        nt = int(rng.integers(40, 140))
        n = nc + nt
        cats_pool = ["A", "B", "C", "tiny1", "tiny2", "tiny3", None]
        c_dim = list(rng.choice(cats_pool, size=nc, p=[0.35, 0.25, 0.15, 0.05, 0.05, 0.05, 0.10]))
        t_dim = list(rng.choice(["A", "B", "only_t", "tiny1", "tiny2", None], size=nt, p=[0.30, 0.25, 0.15, 0.10, 0.10, 0.10]))
        x_cont = rng.normal(0.0, 10.0, size=n)
        x_cont[rng.random(n) < 0.08] = np.nan

        kind_idx = seed % 3
        df = pd.DataFrame({"g": ["c"] * nc + ["t"] * nt, "cat_d": c_dim + t_dim, "num_d": x_cont})
        if kind_idx == 0:
            y = rng.normal(5.0, 12.0, size=n)
            y[rng.random(n) < 0.05] = np.nan
            df["y"] = y
            rep = check(df, group="g", metric="y", mode="observational", n_permutations=0)
        elif kind_idx == 1:
            df["y"] = rng.binomial(1, 0.35, size=n)
            rep = check(df, group="g", metric="y", mode="observational", n_permutations=0)
        else:
            df["num"] = rng.normal(3.0, 2.0, size=n)
            df["den"] = rng.uniform(0.5, 10.0, size=n)
            rep = check(df, group="g", num="num", den="den", mode="observational", n_permutations=0)

        # Strict RFC 8259 JSON verification
        parsed = json.loads(rep.to_json(), parse_constant=_reject_nan_inf)
        assert parsed["verdict"] in ("DO_NOT_TRUST_YET", "PROCEED_WITH_CAUTION", "LOOKS_SOUND")

        for bd in rep.mix_shifts:
            recon = bd.rate_effect + bd.mix_effect + bd.support_gap_effect
            assert abs(recon - bd.total_delta) < 1e-8
            sum_wc = sum(s.weight_control for s in bd.strata)
            sum_wt = sum(s.weight_treatment for s in bd.strata)
            assert sum_wc == pytest.approx(1.0, abs=1e-7)
            assert sum_wt == pytest.approx(1.0, abs=1e-7)


def test_exact_closed_form_evalue_rv_cuped_late_and_cochrans_q() -> None:
    # 1. Exact VanderWeele-Ding E-value (binary RR) & Cinelli-Hazlett RV_{q=1}
    df_bin = pd.DataFrame(
        {
            "period": ["before"] * 500 + ["after"] * 500,
            "conv": [1] * 100 + [0] * 400 + [1] * 150 + [0] * 350,  # 0.20 -> 0.30, RR = 1.5
        }
    )
    rep_bin = check(df_bin, group="period", metric="conv", mode="observational", n_permutations=0)
    f_sens = next(f for f in rep_bin.findings if f.code in ("UNMEASURED_CONFOUNDING_BOUND", "UNMEASURED_CONFOUNDING_FRAGILE"))
    expected_e = 1.5 + math.sqrt(1.5 * 0.5)
    t_abs = abs(rep_bin.overall.abs_diff) / rep_bin.overall.se
    f_stat = t_abs / math.sqrt(1000 - 2)
    expected_rv = 0.5 * (math.sqrt(f_stat**4 + 4.0 * f_stat**2) - f_stat**2)
    assert f_sens.details["e_value"] == pytest.approx(expected_e, rel=1e-9)
    assert f_sens.details["robustness_value_rv"] == pytest.approx(expected_rv, rel=1e-9)

    # 2. Exact CUPED theta = Cov(X, Y)/Var(X) and variance reduction = r^2 * 100
    rng = np.random.default_rng(12)
    n_arm = 180
    pre_c = rng.normal(50.0, 12.0, size=n_arm)
    pre_t = rng.normal(50.0, 12.0, size=n_arm)
    pre_c -= pre_c.mean() - 50.0
    pre_t -= pre_t.mean() - 50.0
    noise_c = rng.normal(0.0, 4.8, size=n_arm)
    noise_t = rng.normal(0.0, 4.8, size=n_arm)
    post_c = 0.90 * pre_c + 5.0 + noise_c - noise_c.mean()
    post_t = 0.90 * pre_t + 5.0 + 1.9 + noise_t - noise_t.mean()
    df_cuped = pd.DataFrame(
        {
            "variant": ["control"] * n_arm + ["treatment"] * n_arm,
            "pre": np.concatenate([pre_c, pre_t]),
            "post": np.concatenate([post_c, post_t]),
        }
    )
    rep_cup = check(df_cuped, group="variant", metric="post", pre_metric="pre", mode="ab", n_permutations=0)
    f_cup = next(f for f in rep_cup.findings if f.code == "CUPED_CONCLUSION_FLIP")
    x_all = df_cuped["pre"].to_numpy()
    y_all = df_cuped["post"].to_numpy()
    cov_xy = float(np.cov(x_all, y_all, ddof=1)[0, 1])
    var_x = float(np.var(x_all, ddof=1))
    var_y = float(np.var(y_all, ddof=1))
    assert f_cup.details["theta"] == pytest.approx(cov_xy / var_x, rel=1e-9)
    assert f_cup.details["variance_reduction_pct"] == pytest.approx(100.0 * (cov_xy**2) / (var_x * var_y), rel=1e-9)

    # 3. Exact 2SLS Wald LATE = ITT_Y / ITT_D on binary RCT noncompliance
    z = np.array([0] * 100 + [1] * 100, dtype=float)
    d = np.array([0] * 90 + [1] * 10 + [0] * 40 + [1] * 60, dtype=float)  # pi1 = 0.60 - 0.10 = 0.50
    y_iv = 10.0 + 4.0 * d + rng.normal(0.0, 1.0, size=200)
    df_iv = pd.DataFrame({"assigned": np.where(z == 1, "treatment", "control"), "received": d, "y": y_iv})
    rep_iv = check(df_iv, group="assigned", metric="y", received_col="received", mode="ab", n_permutations=0)
    f_iv = next(f for f in rep_iv.findings if f.code == "NONCOMPLIANCE_DILUTION")
    expected_itt_y = float(y_iv[z == 1].mean() - y_iv[z == 0].mean())
    expected_itt_d = float(d[z == 1].mean() - d[z == 0].mean())
    assert f_iv.details["first_stage_slope"] == pytest.approx(expected_itt_d, rel=1e-9)
    assert f_iv.details["itt_reduced_form"] == pytest.approx(expected_itt_y, rel=1e-9)
    assert f_iv.details["late_2sls"] == pytest.approx(expected_itt_y / expected_itt_d, rel=1e-9)

    # 4. Exact Cochran's Q and I^2 on 2 opposite-effect strata
    df_hte = pd.DataFrame(
        {
            "variant": ["control"] * 100 + ["treatment"] * 100 + ["control"] * 100 + ["treatment"] * 100,
            "seg": ["pos"] * 200 + ["neg"] * 200,
            "y": np.concatenate(
                [
                    rng.normal(10.0, 2.0, 100),
                    rng.normal(12.5, 2.0, 100),
                    rng.normal(10.0, 2.0, 100),
                    rng.normal(7.5, 2.0, 100),
                ]
            ),
        }
    )
    rep_hte = check(df_hte, group="variant", metric="y", mode="ab", n_permutations=0)
    f_hte = next(f for f in rep_hte.findings if f.code == "HTE_SIGNIFICANT_HETEROGENEITY")
    spec_y = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")
    s1 = evaluate_metric(
        df_hte[(df_hte["seg"] == "pos") & (df_hte["variant"] == "control")],
        df_hte[(df_hte["seg"] == "pos") & (df_hte["variant"] == "treatment")],
        spec_y,
    )
    s2 = evaluate_metric(
        df_hte[(df_hte["seg"] == "neg") & (df_hte["variant"] == "control")],
        df_hte[(df_hte["seg"] == "neg") & (df_hte["variant"] == "treatment")],
        spec_y,
    )
    w1, w2 = 1.0 / (s1.se**2), 1.0 / (s2.se**2)
    pooled = (w1 * s1.abs_diff + w2 * s2.abs_diff) / (w1 + w2)
    q_expected = w1 * (s1.abs_diff - pooled) ** 2 + w2 * (s2.abs_diff - pooled) ** 2
    i2_expected = max(0.0, (q_expected - 1.0) / q_expected) * 100.0
    assert f_hte.details["cochran_q"] == pytest.approx(q_expected, rel=1e-9)
    assert f_hte.details["i2_pct"] == pytest.approx(i2_expected, rel=1e-9)


def test_msprt_always_valid_type1_error_calibration_under_peeking() -> None:
    """Across 30 pure-null A/A streams monitored across 20 checkpoints, mSPRT false-confirmation rate <= 10%."""
    confirmed = 0
    for trial in range(30):
        rng = np.random.default_rng(9100 + trial)
        rows = []
        for day in range(1, 21):
            for arm in ("control", "treatment"):
                vals = rng.normal(0.0, 1.0, size=20)
                for v in vals:
                    rows.append({"day": day, "variant": arm, "y": float(v)})
        rep = check(pd.DataFrame(rows), group="variant", metric="y", time_col="day", mode="ab", n_permutations=0)
        if any(f.code == "SEQUENTIAL_CONFIRMED" for f in rep.findings):
            confirmed += 1
        for f in rep.findings:
            if "always_valid_p" in f.details:
                assert 0.0 <= float(f.details["always_valid_p"]) <= 1.0
    assert confirmed <= 2


def test_multi_flag_kitchen_sink_integration_and_schema_compliance() -> None:
    """Activate 10+ optional flags simultaneously and verify strict JSON, schema compliance, and formatters."""
    rng = np.random.default_rng(42)
    n_units = 120
    rows = []
    for u in range(n_units):
        arm = "treatment" if u >= n_units // 2 else "control"
        z_bin = 1 if arm == "treatment" else 0
        rec = z_bin if rng.random() < 0.85 else 1 - z_bin
        pre_val = float(rng.normal(50.0, 10.0))
        run_x = float(rng.uniform(70.0, 100.0) if z_bin == 1 else rng.uniform(40.0, 69.9))
        score_u = float(rng.normal(0.5 if z_bin else 0.2, 1.0))
        seg = "enterprise" if u % 3 == 0 else "starter"
        cohort = 2 if (z_bin == 1 and u % 2 == 0) else (3 if z_bin == 1 else np.nan)
        for wk in (1, 2, 3, 4):
            y_val = 0.7 * pre_val + (2.5 * rec if wk >= 2 else 0.0) + float(rng.normal(0.0, 3.0))
            rows.append(
                {
                    "user_id": f"u{u}",
                    "variant": arm,
                    "week": wk,
                    "cohort_wk": cohort,
                    "seg": seg,
                    "post_clicks": float(rng.poisson(3 + z_bin)),
                    "rev_pre": pre_val,
                    "rev_post": y_val,
                    "uplift_hat": score_u,
                    "received": rec,
                    "test_score": run_x,
                    "followup_days": float(30 + 2 * z_bin),
                    "exposure_days": float(5 * z_bin),
                }
            )
    df = pd.DataFrame(rows)
    rep = check(
        df,
        group="variant",
        metric="rev_post",
        unit="user_id",
        post_treatment=["post_clicks"],
        pre_metric="rev_pre",
        time_col="week",
        event_time="2",
        score_col="uplift_hat",
        received_col="received",
        running_var="test_score",
        cutoff=70.0,
        cohort_time_col="cohort_wk",
        followup_time_col="followup_days",
        exposure_time_col="exposure_days",
        reliability=0.80,
        mode="ab",
        n_permutations=50,
    )
    raw_json = rep.to_json()
    parsed = json.loads(raw_json, parse_constant=_reject_nan_inf)
    schema = get_report_schema()
    for req_key in schema["required"]:
        assert req_key in parsed
    assert rep.to_text(verbose=False)
    assert rep.to_text(verbose=True)
    assert rep.to_markdown()


def test_defensive_edge_branches_in_check_helpers() -> None:
    # _stratify: qcut fallback when >10 unique values collapse into 1 quantile bin
    skewed = pd.Series([0.0] * 100 + [float(i) for i in range(1, 15)])
    labels, _ = discretize_dimension(skewed)
    assert len(labels) == len(skewed)

    # outliers: binary metric direct call returns []; ratio with <30 rows returns []
    dummy_ov = OverallEffect("c", "t", 40, 40, 0.2, 0.3, 0.1, 0.5, 0.05, 0.04, 0.0, 0.2, "two_proportion_z")
    df_small = pd.DataFrame({"y": [0, 1] * 20, "n": [1.0] * 40, "d": [1.0] * 40})
    assert run_outlier_check(df_small, df_small, MetricSpec(MetricKind.BINARY, metric="y"), dummy_ov) == []
    df_tiny_ratio = pd.DataFrame({"n": [1.0] * 25, "d": [2.0] * 25})
    assert run_outlier_check(df_tiny_ratio, df_tiny_ratio, MetricSpec(MetricKind.RATIO, numerator="n", denominator="d"), dummy_ov) == []

    # overlap: <30 rows returns None; >=30 rows skips constant categorical dummy cleanly (intercept + 1 numeric feature)
    assert _build_design_matrix(pd.DataFrame({"x": np.arange(10.0)}), ["x"]) is None
    df_ov = pd.DataFrame({"const_cat": ["same"] * 40, "x": np.linspace(0.0, 1.0, 40)})
    X = _build_design_matrix(df_ov, ["const_cat", "x"])
    assert X is not None and X.shape == (40, 2)

    # rdd: running_var in dims, categorical dim, and sparse (<30 finite) numeric dim skipped safely
    rng = np.random.default_rng(5)
    r_vals = np.concatenate([rng.uniform(50.0, 69.9, 60), rng.uniform(70.0, 90.0, 60)])
    df_rdd_c = pd.DataFrame({"score": r_vals[:60], "cat": ["a"] * 60, "sparse": [1.0] * 5 + [np.nan] * 55, "y": rng.normal(0, 1, 60)})
    df_rdd_t = pd.DataFrame({"score": r_vals[60:], "cat": ["b"] * 60, "sparse": [2.0] * 5 + [np.nan] * 55, "y": rng.normal(1, 1, 60)})
    res_rdd = run_rdd_checks(
        df_rdd_c,
        df_rdd_t,
        "score",
        70.0,
        ["score", "cat", "sparse"],
        MetricSpec(MetricKind.CONTINUOUS, metric="y"),
        dummy_ov,
    )
    assert isinstance(res_rdd, list)

    # srm: degenerate single-category dim skipped cleanly
    df_deg = pd.DataFrame({"cat": ["only_one"] * 30, "y": np.arange(30.0)})
    res_srm = run_srm_and_balance_checks(df_deg, df_deg, ["cat"], MetricSpec(MetricKind.CONTINUOUS, metric="y"), resolved_mode="observational")
    assert isinstance(res_srm, list)

    # staggered: called with neither cohort_time nor (unit + time) returns []
    assert run_staggered_did_check(df_deg, df_deg, MetricSpec(MetricKind.CONTINUOUS, metric="y")) == []

    # temporal: invalid event-time on datetime column & one-arm-empty period
    df_tc = pd.DataFrame({"dt": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"] * 10), "y": rng.normal(0, 1, 30)})
    df_tt = pd.DataFrame({"dt": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04"] * 10), "y": rng.normal(0, 1, 30)})
    res_t = run_temporal_checks(df_tc, df_tt, "dt", MetricSpec(MetricKind.CONTINUOUS, metric="y"), event_time="not-a-date")
    assert isinstance(res_t, list)

    # unit: _estimate_icc on too-few rows, single-obs-per-unit, and perfect within-cluster correlation (ICC == 1.0)
    assert _estimate_icc(pd.DataFrame({"u": ["a", "b", "c"], "y": [1.0, 2.0, 3.0]}), "u", "y") == (None, None)
    assert _estimate_icc(pd.DataFrame({"u": [f"u{i}" for i in range(25)], "y": np.arange(25.0)}), "u", "y") == (None, None)
    df_perfect_icc = pd.DataFrame({"u": [f"u{i}" for i in range(10) for _ in range(4)], "y": [float(i) for i in range(10) for _ in range(4)]})
    icc_val, n_eff = _estimate_icc(df_perfect_icc, "u", "y")
    assert icc_val == pytest.approx(1.0, abs=1e-9)
    assert n_eff == pytest.approx(10.0, abs=1e-9)

    # uplift: _compute_qini_and_autoc with single arm only -> (0.0, 0.0)
    assert _compute_qini_and_autoc(np.array([1.0, 2.0, 3.0]), np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3])) == (0.0, 0.0)
