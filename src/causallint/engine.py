"""Core linting engine orchestrating validation, inference, and all causal probes."""

from __future__ import annotations

import difflib
from pathlib import Path

import pandas as pd

from causallint.checks import (
    run_hte_heterogeneity_check,
    run_iv_and_compliance_check,
    run_missingness_check,
    run_mixshift_checks,
    run_multiplicity_and_bad_control_checks,
    run_outlier_check,
    run_overlap_check,
    run_peeking_check,
    run_pre_metric_check,
    run_rdd_checks,
    run_rtm_check,
    run_sensitivity_checks,
    run_simpson_check,
    run_srm_and_balance_checks,
    run_staggered_did_check,
    run_structural_bias_checks,
    run_temporal_checks,
    run_unit_checks,
    run_uplift_score_check,
)
from causallint.loader import (
    clean_numeric_series,
    detect_candidate_dimensions,
    is_binary_numeric,
    load_table,
)
from causallint.stats import EPS, evaluate_metric
from causallint.types import (
    AnalysisMode,
    CheckConfig,
    Finding,
    InputValidationError,
    LintReport,
    MetricKind,
    MetricSpec,
    OverallEffect,
    Severity,
    SkippedCheck,
)

_AB_GROUP_NAMES = {"variant", "arm", "bucket", "experiment", "ab_group", "test_group", "exp_group"}
_OBS_GROUP_NAMES = {"period", "era", "phase", "year", "month", "week", "date", "time", "before_after"}
_AB_VALUE_PAIRS = {
    frozenset({"control", "treatment"}),
    frozenset({"ctrl", "treat"}),
    frozenset({"ctrl", "trt"}),
    frozenset({"a", "b"}),
    frozenset({"base", "test"}),
    frozenset({"baseline", "variant"}),
}
_OBS_VALUE_PAIRS = {
    frozenset({"before", "after"}),
    frozenset({"pre", "post"}),
    frozenset({"old", "new"}),
    frozenset({"past", "current"}),
}

_SEVERITY_ORDER = {
    Severity.CRITICAL: 0,
    Severity.WARNING: 1,
    Severity.INFO: 2,
    Severity.PASS: 3,
}


def _require_column(df: pd.DataFrame, col: str, flag_name: str) -> None:
    if col in df.columns:
        return
    cols = list(df.columns)
    close = difflib.get_close_matches(col, cols, n=3, cutoff=0.5)
    hint_parts = [f"Available columns: {', '.join(cols[:20])}"]
    if close:
        hint_parts.append(f"Did you mean `{flag_name} {close[0]}`?")
    raise InputValidationError(
        f"Column '{col}' specified via `{flag_name}` was not found.",
        hint=" ".join(hint_parts),
        available_columns=cols,
    )


def _resolve_two_groups(
    df: pd.DataFrame,
    group_col: str,
    control: str | None,
    treatment: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    non_null = df.loc[df[group_col].notna()].copy()
    if len(non_null) == 0:
        raise InputValidationError(
            f"Group column '{group_col}' contains only missing values.",
            hint="Select a non-empty binary group column.",
        )

    str_vals = non_null[group_col].astype(str).str.strip()
    counts = str_vals.value_counts()
    unique_vals = list(counts.index)

    if control is not None and treatment is not None:
        c_lbl, t_lbl = str(control).strip(), str(treatment).strip()
        missing = [v for v in (c_lbl, t_lbl) if v not in counts.index]
        if missing:
            raise InputValidationError(
                f"Group value(s) {missing} not found in '{group_col}'.",
                hint=f"Observed values in '{group_col}': {', '.join(f'{k} (n={v})' for k, v in counts.head(10).items())}",
            )
        if c_lbl == t_lbl:
            raise InputValidationError(
                f"`--control` and `--treatment` cannot both be '{c_lbl}'.",
                hint="Specify two distinct values.",
            )
    else:
        if len(unique_vals) < 2:
            raise InputValidationError(
                f"Group column '{group_col}' has only {len(unique_vals)} unique value(s): {unique_vals}.",
                hint="causallint requires at least 2 groups to compare.",
            )
        if len(unique_vals) > 2:
            top2 = unique_vals[:2]
            dist = ", ".join(f"{k} (n={v})" for k, v in counts.head(8).items())
            raise InputValidationError(
                f"Group column '{group_col}' has {len(unique_vals)} unique values (expected 2): {dist}.",
                hint=(
                    "Specify which two groups to compare, e.g.: "
                    f'`--control "{top2[1]}" --treatment "{top2[0]}"`'
                ),
            )
        # Canonical control/treatment ordering
        v0, v1 = sorted(unique_vals)
        low_map = {v.lower(): v for v in (v0, v1)}
        if "control" in low_map and "treatment" in low_map:
            c_lbl, t_lbl = low_map["control"], low_map["treatment"]
        elif "ctrl" in low_map and ("treat" in low_map or "trt" in low_map):
            c_lbl = low_map["ctrl"]
            t_lbl = low_map.get("treat") or low_map["trt"]
        elif "before" in low_map and "after" in low_map:
            c_lbl, t_lbl = low_map["before"], low_map["after"]
        elif "pre" in low_map and "post" in low_map:
            c_lbl, t_lbl = low_map["pre"], low_map["post"]
        elif "0" in low_map and "1" in low_map:
            c_lbl, t_lbl = low_map["0"], low_map["1"]
        elif "false" in low_map and "true" in low_map:
            c_lbl, t_lbl = low_map["false"], low_map["true"]
        else:
            c_lbl, t_lbl = v0, v1

        if control is not None:
            c_lbl = str(control).strip()
            t_lbl = v1 if c_lbl == v0 else v0
        elif treatment is not None:
            t_lbl = str(treatment).strip()
            c_lbl = v0 if t_lbl == v1 else v1

    df_c = non_null.loc[str_vals == c_lbl].copy()
    df_t = non_null.loc[str_vals == t_lbl].copy()
    if len(df_c) < 2 or len(df_t) < 2:
        raise InputValidationError(
            f"Too few rows in group comparison: '{c_lbl}' has {len(df_c)} rows, '{t_lbl}' has {len(df_t)} rows.",
            hint="Provide at least 2 rows in both control and treatment groups.",
        )
    return df_c, df_t, c_lbl, t_lbl


def _resolve_mode(
    mode: AnalysisMode,
    expected_ratio: float | None,
    group_col: str,
    c_lbl: str,
    t_lbl: str,
) -> tuple[str, str | None]:
    if mode is AnalysisMode.AB:
        return "ab", None
    if mode is AnalysisMode.OBSERVATIONAL:
        return "observational", None
    if expected_ratio is not None:
        return "ab", None

    pair = frozenset({c_lbl.lower(), t_lbl.lower()})
    g_low = group_col.lower()
    if pair in _AB_VALUE_PAIRS or g_low in _AB_GROUP_NAMES:
        return "ab", "Auto-inferred mode='ab' from group naming/labels (override with --mode observational)."
    if pair in _OBS_VALUE_PAIRS or g_low in _OBS_GROUP_NAMES:
        return "observational", "Auto-inferred mode='observational' from group naming/labels (override with --mode ab)."
    return (
        "observational",
        "Auto-inferred mode='observational' (SRM will not raise CRITICAL unless --mode ab or --expected-ratio is passed).",
    )


def check(
    data: pd.DataFrame | str | Path,
    *,
    group: str,
    metric: str | None = None,
    num: str | None = None,
    den: str | None = None,
    unit: str | None = None,
    dims: list[str] | None = None,
    control: str | None = None,
    treatment: str | None = None,
    mode: AnalysisMode | str = AnalysisMode.AUTO,
    expected_ratio: float | None = None,
    post_treatment: list[str] | None = None,
    pre_metric: str | None = None,
    time_col: str | None = None,
    event_time: str | None = None,
    score_col: str | None = None,
    received_col: str | None = None,
    instrument_col: str | None = None,
    running_var: str | None = None,
    cutoff: float | None = None,
    cohort_time_col: str | None = None,
    followup_time_col: str | None = None,
    exposure_time_col: str | None = None,
    reliability: float | None = None,
    proxy_col: str | None = None,
    min_stratum_n: int = 10,
    alpha: float = 0.05,
    seed: int = 42,
    n_permutations: int = 200,
    sep: str | None = None,
    encoding: str | None = None,
) -> LintReport:
    """Run deterministic causal and statistical linting on a DataFrame or tabular file."""
    warnings_meta: list[str] = []

    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df, load_notes = load_table(data, sep=sep, encoding=encoding)
        warnings_meta.extend(load_notes)

    if isinstance(mode, str):
        try:
            mode_enum = AnalysisMode(mode.lower())
        except ValueError as exc:
            raise InputValidationError(
                f"Invalid mode '{mode}'.",
                hint="Choose from: auto, ab, observational.",
            ) from exc
    else:
        mode_enum = mode

    if expected_ratio is not None and not (0.0 < expected_ratio < 1.0):
        raise InputValidationError(
            f"`--expected-ratio` must be strictly between 0 and 1, got {expected_ratio}.",
            hint="Example: `--expected-ratio 0.5` for a 50/50 split or `0.2` for 20% treatment.",
        )
    if reliability is not None and not (0.0 < reliability <= 1.0):
        raise InputValidationError(
            f"`--reliability` must be in (0, 1], got {reliability}.",
            hint="Example: `--reliability 0.75` for 75% measurement reliability.",
        )
    if received_col is not None and instrument_col is not None:
        raise InputValidationError(
            "Specify either `--received` (RCT noncompliance) OR `--instrument` (observational IV), not both.",
            hint="Use `--received <actual_treat_col>` when `--group` is random assignment, or `--instrument <z_col>` when `--group` is endogenous treatment.",
        )
    if (running_var is None) != (cutoff is None):
        raise InputValidationError(
            "`--running-var` and `--cutoff` must be provided together for RDD diagnostics.",
            hint="Example: `--running-var test_score --cutoff 70.0`.",
        )

    # Validate metric flags
    if metric is not None and (num is not None or den is not None):
        raise InputValidationError(
            "Specify either `--metric` OR `--num` + `--den`, not both.",
            hint="Use `--metric col` for continuous/binary metrics, or `--num col1 --den col2` for ratio metrics.",
        )
    if metric is None and not (num is not None and den is not None):
        raise InputValidationError(
            "Must specify either `--metric <col>` or both `--num <col>` and `--den <col>`.",
            hint="Run `causallint <file>` with no flags to see suggested commands.",
        )

    _require_column(df, group, "--group")
    if metric is not None:
        _require_column(df, metric, "--metric")
    if num is not None:
        _require_column(df, num, "--num")
    if den is not None:
        _require_column(df, den, "--den")
    if unit is not None:
        _require_column(df, unit, "--unit")
    if pre_metric is not None:
        _require_column(df, pre_metric, "--pre-metric")
    if time_col is not None:
        _require_column(df, time_col, "--time")
    if score_col is not None:
        _require_column(df, score_col, "--score")
    if received_col is not None:
        _require_column(df, received_col, "--received")
    if instrument_col is not None:
        _require_column(df, instrument_col, "--instrument")
    if running_var is not None:
        _require_column(df, running_var, "--running-var")
    if cohort_time_col is not None:
        _require_column(df, cohort_time_col, "--cohort-time")
    if followup_time_col is not None:
        _require_column(df, followup_time_col, "--followup-time")
    if exposure_time_col is not None:
        _require_column(df, exposure_time_col, "--exposure-time")
    if proxy_col is not None:
        _require_column(df, proxy_col, "--proxy-col")

    post_list = [c.strip() for c in (post_treatment or []) if c.strip()]
    for c in post_list:
        _require_column(df, c, "--post-treatment")

    # Clean target numeric columns safely
    if metric is not None:
        cleaned, clean_notes = clean_numeric_series(df[metric], metric)
        df[metric] = cleaned
        warnings_meta.extend(clean_notes)
        kind = MetricKind.BINARY if is_binary_numeric(df[metric]) else MetricKind.CONTINUOUS
        spec = MetricSpec(kind=kind, metric=metric, unit=unit)
    else:
        assert num is not None and den is not None
        cleaned_n, notes_n = clean_numeric_series(df[num], num)
        cleaned_d, notes_d = clean_numeric_series(df[den], den)
        df[num] = cleaned_n
        df[den] = cleaned_d
        warnings_meta.extend(notes_n)
        warnings_meta.extend(notes_d)
        spec = MetricSpec(kind=MetricKind.RATIO, numerator=num, denominator=den, unit=unit)

    if pre_metric is not None:
        cleaned_pre, notes_pre = clean_numeric_series(df[pre_metric], pre_metric)
        df[pre_metric] = cleaned_pre
        warnings_meta.extend(notes_pre)
    if score_col is not None:
        cleaned_sc, notes_sc = clean_numeric_series(df[score_col], score_col)
        df[score_col] = cleaned_sc
        warnings_meta.extend(notes_sc)
    for opt_num_col in (received_col, instrument_col, running_var, followup_time_col, exposure_time_col, proxy_col):
        if opt_num_col is not None:
            cleaned_opt, notes_opt = clean_numeric_series(df[opt_num_col], opt_num_col)
            df[opt_num_col] = cleaned_opt
            warnings_meta.extend(notes_opt)

    config = CheckConfig(
        group=group,
        control=control,
        treatment=treatment,
        dims=dims,
        mode=mode_enum,
        expected_ratio=expected_ratio,
        post_treatment=post_list,
        pre_metric=pre_metric,
        time_col=time_col,
        event_time=event_time,
        score_col=score_col,
        received_col=received_col,
        instrument_col=instrument_col,
        running_var=running_var,
        cutoff=cutoff,
        cohort_time_col=cohort_time_col,
        followup_time_col=followup_time_col,
        exposure_time_col=exposure_time_col,
        reliability=reliability,
        proxy_col=proxy_col,
        min_stratum_n=min_stratum_n,
        alpha=alpha,
        seed=seed,
        n_permutations=n_permutations,
    )

    df_c, df_t, c_lbl, t_lbl = _resolve_two_groups(df, group, control, treatment)
    resolved_mode, mode_note = _resolve_mode(mode_enum, expected_ratio, group, c_lbl, t_lbl)
    if mode_note:
        warnings_meta.append(mode_note)

    # Validate denominator positivity for ratio metrics
    engine_findings: list[Finding] = []
    if spec.kind is MetricKind.RATIO and spec.denominator is not None:
        den_c = df_c[spec.denominator].dropna()
        den_t = df_t[spec.denominator].dropna()
        if (den_c < 0).any() or (den_t < 0).any():
            engine_findings.append(
                Finding(
                    code="NEGATIVE_DENOMINATOR",
                    check="engine",
                    severity=Severity.WARNING,
                    dimension=spec.denominator,
                    summary=f"Denominator '{spec.denominator}' contains negative values; ratio weights may be distorted.",
                    next_question="Verify whether negative denominator rows represent refunds/adjustments or dirty data.",
                )
            )
        if abs(float(den_c.sum())) <= EPS or abs(float(den_t.sum())) <= EPS:
            raise InputValidationError(
                f"Sum of denominator '{spec.denominator}' is zero in at least one group.",
                hint="Check whether denominator values are missing or all zero.",
            )
        # Heuristic check for BI pre-aggregated summary tables
        if spec.unit is None and min(len(den_c), len(den_t)) < 30:
            med_den = float(pd.concat([den_c, den_t]).median())
            if med_den >= 50.0:
                engine_findings.append(
                    Finding(
                        code="SUSPECTED_PREAGGREGATED_TABLE",
                        check="engine",
                        severity=Severity.WARNING,
                        dimension=None,
                        summary=(
                            f"Very few rows ({len(den_c)} control / {len(den_t)} treatment) with large per-row "
                            f"denominators (median '{spec.denominator}'={med_den:.0f}): this looks like a pre-aggregated "
                            "summary table rather than row-level units. Delta Method treats row count as sample size N."
                        ),
                        next_question=(
                            "Is each row an independent randomization cluster (e.g. store/region), or a pre-aggregated "
                            "segment export from SQL/BI? If pre-aggregated, provide entity-level rows for valid SE/p-values."
                        ),
                        details={"n_rows_control": len(den_c), "n_rows_treatment": len(den_t), "median_den": med_den},
                    )
                )

    # Candidate dimensions
    exclude_cols = {
        c
        for c in (
            group,
            metric,
            num,
            den,
            unit,
            pre_metric,
            time_col,
            score_col,
            received_col,
            instrument_col,
            running_var,
            cohort_time_col,
            followup_time_col,
            exposure_time_col,
            proxy_col,
            *post_list,
        )
        if c is not None
    }
    if dims is not None:
        candidate_dims: list[str] = []
        for d in dims:
            d_clean = d.strip()
            if not d_clean:
                continue
            _require_column(df, d_clean, "--dims")
            if d_clean not in exclude_cols:
                candidate_dims.append(d_clean)
    else:
        candidate_dims, skip_dim_notes = detect_candidate_dimensions(df, exclude=exclude_cols)
        warnings_meta.extend(skip_dim_notes)

    # Overall effect inference
    ov_stats = evaluate_metric(df_c, df_t, spec, alpha=config.alpha)
    overall = OverallEffect(
        control_label=c_lbl,
        treatment_label=t_lbl,
        n_control=ov_stats.n_control,
        n_treatment=ov_stats.n_treatment,
        control_value=ov_stats.control_value,
        treatment_value=ov_stats.treatment_value,
        abs_diff=ov_stats.abs_diff,
        rel_diff=ov_stats.rel_diff,
        se=ov_stats.se,
        p_value=ov_stats.p_value,
        ci_low=ov_stats.ci_low,
        ci_high=ov_stats.ci_high,
        test_name=ov_stats.test_name,
        robust_p_value=ov_stats.robust_p_value,
        n_units_control=ov_stats.n_units_control,
        n_units_treatment=ov_stats.n_units_treatment,
        mde_abs=ov_stats.mde_abs,
        mde_rel=ov_stats.mde_rel,
    )

    findings: list[Finding] = list(engine_findings)
    passed_checks: list[str] = []
    skipped_checks: list[SkippedCheck] = []

    def _record_probe(name: str, probe_findings: list[Finding]) -> None:
        findings.extend(probe_findings)
        if not any(f.severity in (Severity.CRITICAL, Severity.WARNING) for f in probe_findings):
            passed_checks.append(name)

    # 1. Missingness
    _record_probe("missing", run_missingness_check(df_c, df_t, spec))

    # 2. SRM, covariate balance, suspected post-treatment, leakage, duplicates
    srm_findings = run_srm_and_balance_checks(
        df_c,
        df_t,
        candidate_dims,
        spec,
        resolved_mode=resolved_mode,
        expected_ratio=config.expected_ratio,
        post_treatment=config.post_treatment,
    )
    _record_probe("srm_balance", srm_findings)
    srm_or_imbalance_flagged = any(
        f.code in ("SRM_DETECTED", "COVARIATE_IMBALANCE") for f in srm_findings
    )
    leakage_dims = {f.dimension for f in srm_findings if f.code == "POTENTIAL_LEAKAGE" and f.dimension}
    strat_dims = [d for d in candidate_dims if d not in leakage_dims]

    # 3. Mix-shift decomposition & Simpson's paradox
    if strat_dims:
        mix_shifts, mix_findings = run_mixshift_checks(
            df_c,
            df_t,
            strat_dims,
            spec,
            overall,
            min_stratum_n=config.min_stratum_n,
            alpha=config.alpha,
        )
        _record_probe("mixshift", mix_findings)

        simpson_findings = run_simpson_check(mix_shifts, overall, min_stratum_n=config.min_stratum_n)
        _record_probe("simpson", simpson_findings)

        # 4. Positivity / Propensity Overlap
        _record_probe("overlap", run_overlap_check(df_c, df_t, strat_dims, post_treatment=config.post_treatment))

        # 5. Multiplicity (BH-FDR) & Bad Control reminder
        _record_probe(
            "multiplicity",
            run_multiplicity_and_bad_control_checks(
                mix_shifts,
                findings,
                overall,
                post_treatment=config.post_treatment,
                alpha=config.alpha,
            ),
        )

        # 5b. Cross-stratum HTE heterogeneity (Cochran's Q / I^2)
        _record_probe(
            "hte",
            run_hte_heterogeneity_check(
                df_c,
                df_t,
                strat_dims,
                spec,
                min_stratum_n=config.min_stratum_n,
                alpha=config.alpha,
            ),
        )
    else:
        mix_shifts = []
        skipped_checks.append(
            SkippedCheck(
                check="simpson_mixshift_overlap_multiplicity",
                reason="No eligible covariate dimensions found after excluding group, metric, and high-cardinality ID columns.",
                unlock_hint="Pass `--dims col1,col2` if you want specific columns checked.",
            )
        )
        if config.post_treatment:
            _record_probe(
                "multiplicity",
                run_multiplicity_and_bad_control_checks([], findings, overall, post_treatment=config.post_treatment),
            )

    # 6. Outliers / Zero-inflation
    if spec.kind is MetricKind.BINARY:
        skipped_checks.append(
            SkippedCheck(
                check="outliers",
                reason="Skipped for 0/1 binary metrics (values are bounded in {0, 1}).",
            )
        )
    else:
        _record_probe("outliers", run_outlier_check(df_c, df_t, spec, overall, alpha=config.alpha))

    # 7. Unmeasured confounding (E-value / RV), MDE/power, Placebo permutation & Subset stability
    _record_probe(
        "sensitivity",
        run_sensitivity_checks(
            df_c,
            df_t,
            spec,
            overall,
            resolved_mode=resolved_mode,
            srm_or_imbalance_flagged=srm_or_imbalance_flagged,
            alpha=config.alpha,
            seed=config.seed,
            n_permutations=config.n_permutations,
        ),
    )

    # 8. Optional Unit Integrity (--unit)
    if spec.unit:
        _record_probe("unit", run_unit_checks(df_c, df_t, spec, overall, alpha=config.alpha))
    else:
        skipped_checks.append(
            SkippedCheck(
                check="unit_integrity",
                reason="No entity ID column specified via `--unit`.",
                unlock_hint="Pass `--unit user_id` to detect cross-group flickering and repeated-row pseudo-replication.",
            )
        )

    # 9. Optional Pre-period Placebo, CUPED, Lord's Paradox & Regression to the Mean (--pre-metric)
    if config.pre_metric:
        _record_probe(
            "pre_metric",
            run_pre_metric_check(df_c, df_t, config.pre_metric, spec, overall, alpha=config.alpha),
        )
        _record_probe(
            "rtm",
            run_rtm_check(df_c, df_t, config.pre_metric, spec, alpha=config.alpha),
        )
    else:
        skipped_checks.append(
            SkippedCheck(
                check="pre_metric_placebo_lords_rtm",
                reason="No pre-treatment outcome column specified via `--pre-metric`.",
                unlock_hint="Pass `--pre-metric <col>` to check AA balance, CUPED, Lord's Paradox, and Regression to the Mean.",
            )
        )

    # 10. Optional Temporal / Panel Validity & Sequential Peeking (--time / --event-time)
    if config.time_col:
        _record_probe(
            "temporal",
            run_temporal_checks(
                df_c,
                df_t,
                config.time_col,
                spec,
                event_time=config.event_time,
                alpha=config.alpha,
            ),
        )
        _record_probe(
            "peeking",
            run_peeking_check(
                df_c,
                df_t,
                config.time_col,
                spec,
                overall,
                event_time=config.event_time,
                alpha=config.alpha,
            ),
        )
    else:
        skipped_checks.append(
            SkippedCheck(
                check="temporal_parallel_trends_peeking",
                reason="No time column specified via `--time`.",
                unlock_hint="Pass `--time <col>` (and optional `--event-time <val>`) to check parallel trends, novelty decay, and peeking/mSPRT.",
            )
        )

    # 11. Optional Uplift / CATE score validation (--score)
    if config.score_col:
        _record_probe(
            "uplift_score",
            run_uplift_score_check(
                df_c,
                df_t,
                config.score_col,
                spec,
                alpha=config.alpha,
                seed=config.seed,
            ),
        )
    else:
        skipped_checks.append(
            SkippedCheck(
                check="uplift_score",
                reason="No predicted uplift/CATE score column specified via `--score`.",
                unlock_hint="Pass `--score <col>` to validate Qini, RATE (AUTOC), monotonicity, and sleeping dogs.",
            )
        )

    # 12. Optional Weak Instrument & Imperfect Compliance (--received / --instrument)
    if config.received_col or config.instrument_col:
        _record_probe(
            "iv_compliance",
            run_iv_and_compliance_check(
                df_c,
                df_t,
                spec,
                received_col=config.received_col,
                instrument_col=config.instrument_col,
                alpha=config.alpha,
            ),
        )
    else:
        skipped_checks.append(
            SkippedCheck(
                check="iv_compliance",
                reason="No treatment receipt (`--received`) or instrument (`--instrument`) column specified.",
                unlock_hint="Pass `--received <col>` (RCT noncompliance) or `--instrument <col>` (IV) to check effective F and ITT vs LATE.",
            )
        )

    # 13. Optional RDD Manipulation & Cutoff Continuity (--running-var + --cutoff)
    if config.running_var is not None and config.cutoff is not None:
        _record_probe(
            "rdd",
            run_rdd_checks(
                df_c,
                df_t,
                config.running_var,
                config.cutoff,
                strat_dims,
                spec,
                overall,
                alpha=config.alpha,
            ),
        )
    else:
        skipped_checks.append(
            SkippedCheck(
                check="rdd",
                reason="No RDD running variable (`--running-var`) and `--cutoff` specified.",
                unlock_hint="Pass `--running-var <col> --cutoff <val>` to check cutoff bunching, covariate jumps, and local RDD.",
            )
        )

    # 14. Optional Staggered DiD Adoption & TWFE Negative-Weight Risk (--cohort-time or --unit + --time)
    if config.cohort_time_col or (spec.unit and config.time_col):
        _record_probe(
            "staggered_did",
            run_staggered_did_check(
                df_c,
                df_t,
                spec,
                time_col=config.time_col,
                cohort_time_col=config.cohort_time_col,
            ),
        )
    else:
        skipped_checks.append(
            SkippedCheck(
                check="staggered_did",
                reason="Neither `--cohort-time` nor panel pair (`--unit` + `--time`) specified.",
                unlock_hint="Pass `--cohort-time <col>` or `--unit <id> --time <t>` to detect staggered adoption TWFE negative-weight risk.",
            )
        )

    # 15. Structural Bias Probes: Immortal Time, Ecological Fallacy, Measurement Error
    _record_probe(
        "structural_bias",
        run_structural_bias_checks(
            df_c,
            df_t,
            spec,
            overall,
            followup_time_col=config.followup_time_col,
            exposure_time_col=config.exposure_time_col,
            reliability=config.reliability,
            proxy_col=config.proxy_col,
            alpha=config.alpha,
        ),
    )

    # Sort findings by severity
    findings.sort(key=lambda f: (_SEVERITY_ORDER[f.severity], f.code))

    if any(f.severity is Severity.CRITICAL for f in findings):
        verdict = "DO_NOT_TRUST_YET"
    elif any(f.severity is Severity.WARNING for f in findings):
        verdict = "PROCEED_WITH_CAUTION"
    else:
        verdict = "LOOKS_SOUND"

    guardrails = [
        "Statistical diagnostics cannot prove causality from observational data; always verify temporal ordering (confounder vs mediator/collider).",
        "Do not treat an unflagged or passed check as proof that omitted confounders do not exist; inspect E-value / RV and skipped_checks.",
    ]
    if any(f.code in ("SIMPSON_REVERSAL", "PARTIAL_SIMPSON", "MIX_SHIFT_DOMINANT") for f in findings):
        guardrails.append(
            "Before acting on a Simpson reversal or mix shift, ask the user whether the flagged dimension occurred BEFORE or AFTER the treatment/change."
        )

    return LintReport(
        verdict=verdict,
        mode=resolved_mode,
        metric_spec=spec,
        overall=overall,
        findings=findings,
        mix_shifts=mix_shifts,
        passed_checks=passed_checks,
        skipped_checks=skipped_checks,
        warnings_meta=warnings_meta,
        interpretation_guardrails=guardrails,
    )
