"""Peeking / optional stopping probe via always-valid mSPRT sequential boundaries."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from causallint.checks.temporal import _parse_event_threshold, _to_numeric_time
from causallint.stats import EPS, evaluate_metric
from causallint.types import Finding, MetricSpec, OverallEffect, Severity


def _msprt_always_valid_p(diffs: list[float], ses: list[float], tau_sq: float) -> tuple[float, float]:
    """Compute Johari et al. normal mSPRT max Bayes factor and always-valid p-value."""
    max_bf = 1.0
    for d, se in zip(diffs, ses, strict=True):
        v = se * se
        if not np.isfinite(v) or v <= EPS or not np.isfinite(d):
            continue
        denom = v + tau_sq
        exponent = (tau_sq * d * d) / (2.0 * v * denom)
        # Cap exponent to prevent overflow while accurately capturing extreme evidence
        exponent = min(exponent, 500.0)
        bf = math.sqrt(v / denom) * math.exp(exponent)
        if bf > max_bf:
            max_bf = bf
    p_av = min(1.0, 1.0 / max(max_bf, 1.0))
    return float(p_av), float(max_bf)


def run_peeking_check(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    time_col: str,
    spec: MetricSpec,
    overall: OverallEffect,
    event_time: str | None = None,
    alpha: float = 0.05,
) -> list[Finding]:
    """Evaluate chronological cumulative p-value stability and always-valid mSPRT confirmation."""
    combined_t = pd.concat([df_c[time_col], df_t[time_col]], ignore_index=True)
    t_num_all, is_dt = _to_numeric_time(combined_t)
    t_c = t_num_all.iloc[: len(df_c)].set_axis(df_c.index)
    t_t = t_num_all.iloc[len(df_c) :].set_axis(df_t.index)

    vc = df_c.loc[t_c.notna()].copy()
    vt = df_t.loc[t_t.notna()].copy()
    if len(vc) < 20 or len(vt) < 20:
        return []
    vc["_cl_time"] = t_c.loc[vc.index]
    vt["_cl_time"] = t_t.loc[vt.index]

    if event_time is not None:
        ev = _parse_event_threshold(event_time, is_dt)
        if ev is not None:
            post_c = vc.loc[vc["_cl_time"] >= ev]
            post_t = vt.loc[vt["_cl_time"] >= ev]
            if len(post_c) >= 20 and len(post_t) >= 20:
                vc, vt = post_c, post_t

    uniq_times = sorted(set(vc["_cl_time"].unique()) | set(vt["_cl_time"].unique()))
    if len(uniq_times) < 4:
        return []

    # Sample up to 20 chronological checkpoints evenly across unique time points
    if len(uniq_times) > 20:
        idx = np.unique(np.linspace(0, len(uniq_times) - 1, 20).round().astype(int))
        checkpoints = [uniq_times[i] for i in idx]
    else:
        checkpoints = uniq_times

    cum_diffs: list[float] = []
    cum_ses: list[float] = []
    cum_pvals: list[float] = []
    cp_times: list[float] = []

    for tp in checkpoints:
        sub_c = vc.loc[vc["_cl_time"] <= tp]
        sub_t = vt.loc[vt["_cl_time"] <= tp]
        if len(sub_c) < 10 or len(sub_t) < 10:
            continue
        res = evaluate_metric(sub_c, sub_t, spec, alpha=alpha)
        if np.isfinite(res.abs_diff) and np.isfinite(res.se) and res.se > EPS:
            cp_times.append(float(tp))
            cum_diffs.append(float(res.abs_diff))
            cum_ses.append(float(res.se))
            cum_pvals.append(float(res.p_value))

    if len(cum_pvals) < 3:
        return []

    # Unit-calibrated mixing variance tau^2 ~ 10 * V_final (optimal for effects around ~3 SE)
    v_final = cum_ses[-1] ** 2
    tau_sq = max(10.0 * v_final, EPS)
    p_av, max_bf = _msprt_always_valid_p(cum_diffs, cum_ses, tau_sq=tau_sq)

    # Count threshold crossings of fixed-horizon p across alpha
    sig_states = [p < alpha for p in cum_pvals]
    crossings = sum(1 for i in range(1, len(sig_states)) if sig_states[i] != sig_states[i - 1])
    ever_sig = any(sig_states)
    final_fixed_p = cum_pvals[-1]

    details = {
        "time_col": time_col,
        "n_checkpoints": len(cum_pvals),
        "final_fixed_p": final_fixed_p,
        "always_valid_p": p_av,
        "max_bayes_factor": max_bf,
        "alpha_crossings": crossings,
        "ever_fixed_significant": ever_sig,
        "min_fixed_p": float(min(cum_pvals)),
    }

    findings: list[Finding] = []
    if final_fixed_p < alpha and p_av >= alpha:
        findings.append(
            Finding(
                code="PEEKING_RISK",
                check="peeking",
                severity=Severity.WARNING,
                dimension=time_col,
                summary=(
                    f"Optional-stopping / peeking risk along '{time_col}': fixed-horizon p={final_fixed_p:.4g} < {alpha}, "
                    f"but always-valid sequential mSPRT p={p_av:.4g} >= {alpha} across {len(cum_pvals)} checkpoints "
                    f"({crossings} alpha crossing(s))."
                ),
                next_question=(
                    "Was the sample size / end date pre-committed before looking at results? "
                    "If the test was monitored continuously and stopped on p<0.05, this lift is not sequentially confirmed."
                ),
                details=details,
            )
        )
    elif final_fixed_p >= alpha and ever_sig:
        findings.append(
            Finding(
                code="PEEKING_RISK",
                check="peeking",
                severity=Severity.INFO,
                dimension=time_col,
                summary=(
                    f"Cumulative p-value crossed below {alpha} earlier along '{time_col}' "
                    f"(min p={min(cum_pvals):.4g}) before returning to non-significant (final p={final_fixed_p:.4g}; "
                    f"always-valid p={p_av:.4g})."
                ),
                next_question="Good reminder not to stop experiments early on transient p-value dips.",
                details=details,
            )
        )
    elif final_fixed_p < alpha and p_av < alpha and crossings >= 3:
        findings.append(
            Finding(
                code="PEEKING_RISK",
                check="peeking",
                severity=Severity.INFO,
                dimension=time_col,
                summary=(
                    f"Cumulative p-value oscillated across {alpha} {crossings} times along '{time_col}', "
                    f"though final evidence passes always-valid mSPRT (p_av={p_av:.4g})."
                ),
                next_question="Check whether traffic mix or calendar shocks drove the intermediate oscillations.",
                details=details,
            )
        )
    elif overall.p_value < alpha and final_fixed_p < alpha and p_av < alpha:
        findings.append(
            Finding(
                code="SEQUENTIAL_CONFIRMED",
                check="peeking",
                severity=Severity.INFO,
                dimension=time_col,
                summary=(
                    f"Effect survives anytime-valid sequential monitoring along '{time_col}': "
                    f"always-valid mSPRT p={p_av:.4g} across {len(cum_pvals)} checkpoints."
                ),
                details=details,
            )
        )

    return findings
