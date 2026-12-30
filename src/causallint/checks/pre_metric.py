"""Pre-period placebo balance test and CUPED variance-adjusted reference check."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causallint.checks.rtm import _fit_ancova_hc1
from causallint.stats import EPS, compute_smd, welch_t_test
from causallint.types import Finding, MetricKind, MetricSpec, OverallEffect, Severity


def run_pre_metric_check(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    pre_metric: str,
    spec: MetricSpec,
    overall: OverallEffect,
    alpha: float = 0.05,
) -> list[Finding]:
    """Check pre-treatment outcome balance (placebo/AA) and compare against CUPED-adjusted effect."""
    findings: list[Finding] = []

    if spec.unit:
        pre_c = df_c.dropna(subset=[spec.unit, pre_metric]).groupby(spec.unit, observed=True)[pre_metric].mean().to_numpy(dtype=float)
        pre_t = df_t.dropna(subset=[spec.unit, pre_metric]).groupby(spec.unit, observed=True)[pre_metric].mean().to_numpy(dtype=float)
    else:
        pre_c = df_c[pre_metric].dropna().to_numpy(dtype=float)
        pre_t = df_t[pre_metric].dropna().to_numpy(dtype=float)

    if len(pre_c) < 10 or len(pre_t) < 10:
        return []

    pre_res = welch_t_test(pre_c, pre_t, alpha=alpha)
    if pre_res.p_value < 0.05:
        sev = Severity.CRITICAL if pre_res.p_value < 0.01 else Severity.WARNING
        findings.append(
            Finding(
                code="PRE_PERIOD_IMBALANCE",
                check="pre_metric",
                severity=sev,
                dimension=pre_metric,
                summary=(
                    f"Pre-period placebo failed on '{pre_metric}': control={pre_res.control_value:.4g} vs "
                    f"treatment={pre_res.treatment_value:.4g} (diff={pre_res.abs_diff:+.4g}, p={pre_res.p_value:.3g}). "
                    "Groups already differed before the intervention."
                ),
                next_question=(
                    "Why were treatment and control already unequal before treatment started? "
                    "Investigate selection bias, carryover from prior experiments, or use DiD / CUPED adjustment."
                ),
                details={
                    "pre_metric": pre_metric,
                    "control_mean": pre_res.control_value,
                    "treatment_mean": pre_res.treatment_value,
                    "abs_diff": pre_res.abs_diff,
                    "p_value": pre_res.p_value,
                },
            )
        )

    # CUPED reference check (for non-ratio metrics)
    if spec.kind is not MetricKind.RATIO and spec.metric is not None:
        if spec.unit:
            vc = df_c.dropna(subset=[spec.unit, spec.metric, pre_metric]).groupby(spec.unit, observed=True)[
                [spec.metric, pre_metric]
            ].mean()
            vt = df_t.dropna(subset=[spec.unit, spec.metric, pre_metric]).groupby(spec.unit, observed=True)[
                [spec.metric, pre_metric]
            ].mean()
        else:
            vc = df_c[[spec.metric, pre_metric]].dropna()
            vt = df_t[[spec.metric, pre_metric]].dropna()

        if len(vc) >= 15 and len(vt) >= 15:
            y_all = np.concatenate([vc[spec.metric].to_numpy(dtype=float), vt[spec.metric].to_numpy(dtype=float)])
            x_all = np.concatenate([vc[pre_metric].to_numpy(dtype=float), vt[pre_metric].to_numpy(dtype=float)])
            var_x = float(np.var(x_all, ddof=1))
            var_y = float(np.var(y_all, ddof=1))
            if var_x > EPS and var_y > EPS:
                cov_xy = float(np.cov(x_all, y_all, ddof=1)[0, 1])
                theta = cov_xy / var_x
                x_mean = float(np.mean(x_all))
                y_cuped = y_all - theta * (x_all - x_mean)
                cuped_c = y_cuped[: len(vc)]
                cuped_t = y_cuped[len(vc) :]
                cuped_res = welch_t_test(cuped_c, cuped_t, alpha=alpha)
                corr = cov_xy / np.sqrt(var_x * var_y)
                var_red_pct = float(100.0 * (corr**2))

                sig_flipped = (overall.p_value < alpha) != (cuped_res.p_value < alpha)
                sign_flipped = (
                    abs(overall.abs_diff) > EPS
                    and abs(cuped_res.abs_diff) > EPS
                    and np.sign(overall.abs_diff) != np.sign(cuped_res.abs_diff)
                    and (overall.p_value < alpha or cuped_res.p_value < alpha)
                )
                if sig_flipped or sign_flipped:
                    findings.append(
                        Finding(
                            code="CUPED_CONCLUSION_FLIP",
                            check="pre_metric",
                            severity=Severity.WARNING,
                            dimension=pre_metric,
                            summary=(
                                f"CUPED adjustment using '{pre_metric}' (r={corr:.2f}, {var_red_pct:.0f}% variance reduction) "
                                f"changes the conclusion: raw={overall.abs_diff:+.4g} (p={overall.p_value:.3g}) vs "
                                f"CUPED={cuped_res.abs_diff:+.4g} (p={cuped_res.p_value:.3g})."
                            ),
                            next_question=(
                                "Because baseline differences shift the estimate after CUPED, verify pre-period balance "
                                "and prefer covariate-adjusted / DiD estimation."
                            ),
                            details={
                                "pre_metric": pre_metric,
                                "correlation": float(corr),
                                "variance_reduction_pct": var_red_pct,
                                "theta": float(theta),
                                "raw_diff": overall.abs_diff,
                                "raw_p_value": overall.p_value,
                                "cuped_diff": cuped_res.abs_diff,
                                "cuped_p_value": cuped_res.p_value,
                                "cuped_ci_low": cuped_res.ci_low,
                                "cuped_ci_high": cuped_res.ci_high,
                            },
                        )
                    )

                # Lord's Paradox check: Change-Score (gain = post - pre) vs ANCOVA (post ~ T + pre)
                pre_c_arr = vc[pre_metric].to_numpy(dtype=float)
                pre_t_arr = vt[pre_metric].to_numpy(dtype=float)
                smd_pre = compute_smd(pre_c_arr, pre_t_arr)
                if smd_pre is not None and abs(smd_pre) >= 0.15:
                    gain_c = vc[spec.metric].to_numpy(dtype=float) - pre_c_arr
                    gain_t = vt[spec.metric].to_numpy(dtype=float) - pre_t_arr
                    chg_res = welch_t_test(gain_c, gain_t, alpha=alpha)
                    t_bin = np.concatenate([np.zeros(len(vc), dtype=float), np.ones(len(vt), dtype=float)])
                    anc_b, anc_se, anc_p = _fit_ancova_hc1(y_all, t_bin, x_all)
                    opposite_sign = (
                        abs(chg_res.abs_diff) > EPS
                        and abs(anc_b) > EPS
                        and np.sign(chg_res.abs_diff) != np.sign(anc_b)
                        and (chg_res.p_value < alpha or anc_p < alpha)
                    )
                    sig_diverge = (
                        ((chg_res.p_value < alpha) != (anc_p < alpha))
                        and min(chg_res.p_value, anc_p) < alpha
                        and max(chg_res.p_value, anc_p) >= 0.10
                        and abs(chg_res.abs_diff - anc_b) > 1.5 * max(chg_res.se, anc_se, EPS)
                    )
                    if opposite_sign or sig_diverge:
                        findings.append(
                            Finding(
                                code="LORDS_PARADOX_DIVERGENCE",
                                check="pre_metric",
                                severity=Severity.WARNING,
                                dimension=pre_metric,
                                summary=(
                                    f"Lord's Paradox divergence on '{pre_metric}' -> '{spec.metric}' "
                                    f"(baseline SMD={smd_pre:+.2f}): change-score DiD gives "
                                    f"{chg_res.abs_diff:+.4g} (p={chg_res.p_value:.3g}) while ANCOVA gives "
                                    f"{anc_b:+.4g} (p={anc_p:.3g})."
                                ),
                                next_question=(
                                    "In non-randomized pre-post data, change-score assumes parallel growth while ANCOVA "
                                    "assumes conditional independence given baseline; choose the estimator matching the true DGP."
                                ),
                                details={
                                    "pre_metric": pre_metric,
                                    "smd_pre": smd_pre,
                                    "change_score_diff": chg_res.abs_diff,
                                    "change_score_p": chg_res.p_value,
                                    "ancova_diff": anc_b,
                                    "ancova_se": anc_se,
                                    "ancova_p": anc_p,
                                },
                            )
                        )

    return findings
