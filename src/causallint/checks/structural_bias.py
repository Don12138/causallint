"""Structural bias probes: immortal time bias, ecological fallacy, and measurement-error attenuation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causallint.stats import EPS, compute_smd, welch_t_test
from causallint.types import Finding, MetricKind, MetricSpec, OverallEffect, Severity

_COUNT_COL_NAMES = {"freq", "frequency", "count", "counts", "n", "sample_size", "population", "pop", "total", "weight", "weights"}


def run_structural_bias_checks(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    spec: MetricSpec,
    overall: OverallEffect,
    *,
    followup_time_col: str | None = None,
    exposure_time_col: str | None = None,
    reliability: float | None = None,
    proxy_col: str | None = None,
    alpha: float = 0.05,
) -> list[Finding]:
    """Check immortal time bias, ecological/pre-aggregated fallacy, and measurement-error attenuation."""
    findings: list[Finding] = []

    # 1. Immortal Time Bias probe (--exposure-time / --followup-time)
    if exposure_time_col is not None or followup_time_col is not None:
        exp_t_pos_share = 0.0
        med_exp_t = 0.0
        if exposure_time_col is not None:
            et_t = df_t[exposure_time_col].dropna().to_numpy(dtype=float)
            if len(et_t) >= 5:
                exp_t_pos_share = float(np.mean(et_t > EPS))
                pos_vals = et_t[et_t > EPS]
                med_exp_t = float(np.median(pos_vals)) if len(pos_vals) > 0 else 0.0

        f_smd: float | None = None
        f_p: float = 1.0
        ctrl_early_exit_share: float = 0.0
        min_f_t: float | None = None
        q25_f_c: float | None = None
        if followup_time_col is not None:
            fc = df_c[followup_time_col].dropna().to_numpy(dtype=float)
            ft = df_t[followup_time_col].dropna().to_numpy(dtype=float)
            if len(fc) >= 5 and len(ft) >= 5:
                f_smd = compute_smd(fc, ft)
                f_p = welch_t_test(fc, ft, alpha=alpha).p_value
                min_f_t = float(np.min(ft))
                q25_f_c = float(np.quantile(fc, 0.25))
                if med_exp_t > EPS:
                    ctrl_early_exit_share = float(np.mean(fc < med_exp_t))

        if exposure_time_col is not None and exp_t_pos_share >= 0.20:
            severe = (
                (followup_time_col is not None and ctrl_early_exit_share >= 0.10)
                or (f_smd is not None and f_smd > 0.30 and f_p < 0.01)
                or exp_t_pos_share >= 0.50
            )
            findings.append(
                Finding(
                    code="IMMORTAL_TIME_BIAS_RISK",
                    check="structural_bias",
                    severity=Severity.CRITICAL if severe else Severity.WARNING,
                    dimension=exposure_time_col,
                    summary=(
                        f"Immortal time bias risk on '{exposure_time_col}': {exp_t_pos_share * 100:.1f}% of treated "
                        f"units initiated treatment after baseline (median delay={med_exp_t:.4g})"
                        + (
                            f", while {ctrl_early_exit_share * 100:.1f}% of control units exited before that delay"
                            if followup_time_col is not None
                            else ""
                        )
                        + "."
                    ),
                    next_question=(
                        "Units must survive/remain active until treatment initiation to enter the treated group. "
                        "Use time-varying exposure Cox/landmark analysis or target-trial cloning rather than static group comparison."
                    ),
                    details={
                        "exposure_time_col": exposure_time_col,
                        "followup_time_col": followup_time_col,
                        "treated_delayed_share": exp_t_pos_share,
                        "median_treatment_delay": med_exp_t,
                        "control_exit_before_median_delay_share": ctrl_early_exit_share,
                        "followup_smd": f_smd,
                        "followup_p": f_p,
                    },
                )
            )
        elif followup_time_col is not None and f_smd is not None and f_smd >= 0.25 and f_p < 0.001:
            guaranteed_window = min_f_t is not None and q25_f_c is not None and min_f_t > q25_f_c
            sev = Severity.CRITICAL if (f_smd >= 0.50 and guaranteed_window) else Severity.WARNING
            findings.append(
                Finding(
                    code="IMMORTAL_TIME_BIAS_RISK",
                    check="structural_bias",
                    severity=sev,
                    dimension=followup_time_col,
                    summary=(
                        f"Asymmetric follow-up window on '{followup_time_col}': treated units have much longer "
                        f"observation time than controls (SMD={f_smd:+.2f}, p={f_p:.3g})."
                    ),
                    next_question=(
                        "Check whether treatment assignment requires surviving or staying active longer "
                        "(immortal time / survivorship bias) or whether outcomes are unadjusted for exposure duration."
                    ),
                    details={
                        "followup_time_col": followup_time_col,
                        "followup_smd": f_smd,
                        "followup_p": f_p,
                        "min_followup_treatment": min_f_t,
                        "q25_followup_control": q25_f_c,
                    },
                )
            )

    # 2. Ecological Fallacy / Pre-Aggregated Cell Table Risk (for non-ratio tables with Freq/count columns)
    df_all = pd.concat([df_c, df_t], ignore_index=True)
    if spec.kind is not MetricKind.RATIO and spec.unit is None and len(df_all) <= 100:
        for col in df_all.columns:
            if col == spec.metric:
                continue
            if col.lower() in _COUNT_COL_NAMES and pd.api.types.is_numeric_dtype(df_all[col]):
                vals = df_all[col].dropna().to_numpy(dtype=float)
                if len(vals) >= 4 and float(np.median(vals)) >= 20.0 and float(np.min(vals)) >= 0.0:
                    findings.append(
                        Finding(
                            code="ECOLOGICAL_FALLACY_RISK",
                            check="structural_bias",
                            severity=Severity.WARNING,
                            dimension=col,
                            summary=(
                                f"Small table ({len(df_all)} rows) contains aggregate count/weight column '{col}' "
                                f"(median={float(np.median(vals)):.0f}): running unweighted row-level tests risks "
                                "the Ecological Fallacy and invalid standard errors."
                            ),
                            next_question=(
                                f"Is each row an aggregated cell/region summary weighted by '{col}' rather than an "
                                "individual unit? Expand to unit-level rows or use weighted/ratio analysis."
                            ),
                            details={"count_col": col, "n_rows": len(df_all), "median_count": float(np.median(vals))},
                        )
                    )
                    break

    # 3. Measurement Error / Classical Attenuation Probe (--reliability or --proxy-col)
    est_rel: float | None = None
    rel_source = ""
    if reliability is not None:
        est_rel = float(reliability)
        rel_source = "user_specified"
    elif proxy_col is not None and spec.metric is not None:
        valid_pair = df_all[[spec.metric, proxy_col]].dropna()
        if len(valid_pair) >= 20:
            x1 = valid_pair[spec.metric].to_numpy(dtype=float)
            x2 = valid_pair[proxy_col].to_numpy(dtype=float)
            if float(np.std(x1)) > EPS and float(np.std(x2)) > EPS:
                corr = float(np.corrcoef(x1, x2)[0, 1])
                est_rel = float(np.clip(corr, 0.01, 1.0))
                rel_source = f"proxy_corr({proxy_col})"

    if est_rel is not None and est_rel < 0.85:
        attenuation_loss_pct = (1.0 - est_rel) * 100.0
        disattenuated = overall.abs_diff / max(est_rel, EPS)
        sev = Severity.CRITICAL if est_rel < 0.60 else Severity.WARNING
        findings.append(
            Finding(
                code="MEASUREMENT_ERROR_ATTENUATION",
                check="structural_bias",
                severity=sev,
                dimension=proxy_col or spec.metric,
                summary=(
                    f"Measurement reliability is low (lambda={est_rel:.2f}, source={rel_source}): "
                    f"classical noise attenuates estimates by ~{attenuation_loss_pct:.0f}% "
                    f"(observed diff={overall.abs_diff:+.4g} vs disattenuated ~{disattenuated:+.4g})."
                ),
                next_question=(
                    "Are treatment labels, LLM annotations, or proxy measurements noisy? "
                    "Consider replicate-measurement correction, IV, or validation-set debiasing."
                ),
                details={
                    "reliability": est_rel,
                    "source": rel_source,
                    "attenuation_pct": attenuation_loss_pct,
                    "observed_diff": overall.abs_diff,
                    "disattenuated_diff": disattenuated,
                },
            )
        )

    return findings
