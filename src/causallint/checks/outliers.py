"""Outlier / whale sensitivity check with explicit zero-inflation and ratio-metric protection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causallint.stats import EPS, delta_method_ratio_test, welch_t_test
from causallint.types import Finding, MetricKind, MetricSpec, OverallEffect, Severity


def _run_ratio_outlier_check(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    spec: MetricSpec,
    overall: OverallEffect,
    alpha: float,
) -> list[Finding]:
    """Apples-to-apples Delta Method sensitivity after trimming/winsorizing top-1% numerator units."""
    assert spec.numerator and spec.denominator
    if spec.unit:
        ac = df_c.dropna(subset=[spec.unit, spec.numerator, spec.denominator]).groupby(spec.unit, observed=True)[
            [spec.numerator, spec.denominator]
        ].sum()
        at = df_t.dropna(subset=[spec.unit, spec.numerator, spec.denominator]).groupby(spec.unit, observed=True)[
            [spec.numerator, spec.denominator]
        ].sum()
        nc_arr, dc_arr = ac[spec.numerator].to_numpy(dtype=float), ac[spec.denominator].to_numpy(dtype=float)
        nt_arr, dt_arr = at[spec.numerator].to_numpy(dtype=float), at[spec.denominator].to_numpy(dtype=float)
    else:
        vc = df_c.dropna(subset=[spec.numerator, spec.denominator])
        vt = df_t.dropna(subset=[spec.numerator, spec.denominator])
        nc_arr, dc_arr = vc[spec.numerator].to_numpy(dtype=float), vc[spec.denominator].to_numpy(dtype=float)
        nt_arr, dt_arr = vt[spec.numerator].to_numpy(dtype=float), vt[spec.denominator].to_numpy(dtype=float)

    if len(nc_arr) < 30 or len(nt_arr) < 30:
        return []

    # Trim top-1% high-leverage units by numerator magnitude (strictly > q99 so discrete ties don't drop >10%)
    q99_nc = float(np.quantile(nc_arr, 0.99))
    q99_nt = float(np.quantile(nt_arr, 0.99))
    mask_c = nc_arr <= q99_nc
    mask_t = nt_arr <= q99_nt
    if int(mask_c.sum()) < 20 or int(mask_t.sum()) < 20:
        return []

    res_trim = delta_method_ratio_test(nc_arr[mask_c], dc_arr[mask_c], nt_arr[mask_t], dt_arr[mask_t], alpha=alpha)
    res_win = delta_method_ratio_test(
        np.minimum(nc_arr, q99_nc),
        dc_arr,
        np.minimum(nt_arr, q99_nt),
        dt_arr,
        alpha=alpha,
    )

    full_sign = float(np.sign(overall.abs_diff))
    trim_flips_sign = (
        abs(overall.abs_diff) > EPS
        and abs(res_trim.abs_diff) > EPS
        and full_sign != 0.0
        and np.sign(res_trim.abs_diff) == -full_sign
    )
    trim_loses_sig = overall.p_value < alpha and res_trim.p_value >= 0.10
    win_loses_sig = overall.p_value < alpha and res_win.p_value >= 0.10

    if trim_flips_sign or (trim_loses_sig and win_loses_sig):
        reason = (
            f"reverses sign to {res_trim.abs_diff:+.4g} (p={res_trim.p_value:.3g})"
            if trim_flips_sign
            else f"loses significance (trimmed diff={res_trim.abs_diff:+.4g}, p={res_trim.p_value:.3g}; "
            f"winsorized p={res_win.p_value:.3g})"
        )
        return [
            Finding(
                code="OUTLIER_FLIP",
                check="outliers",
                severity=Severity.WARNING,
                dimension=spec.label,
                summary=(
                    f"Ratio result on '{spec.label}' is driven by top-1% high-numerator units: "
                    f"full diff={overall.abs_diff:+.4g} (p={overall.p_value:.3g}), but trimming 1% {reason}."
                ),
                next_question=(
                    "Are the top-1% high-volume entities genuine whales or bots/data glitches? "
                    "Inspect top units before generalizing the lift."
                ),
                details={
                    "full_diff": overall.abs_diff,
                    "full_p_value": overall.p_value,
                    "trimmed_diff": res_trim.abs_diff,
                    "trimmed_p_value": res_trim.p_value,
                    "winsorized_diff": res_win.abs_diff,
                    "winsorized_p_value": res_win.p_value,
                },
            )
        ]

    return []


def run_outlier_check(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    spec: MetricSpec,
    overall: OverallEffect,
    alpha: float = 0.05,
) -> list[Finding]:
    """Compare full result vs Top-1% trimmed, 99%-Winsorized, and median differences."""
    if spec.kind is MetricKind.BINARY:
        return []
    if spec.kind is MetricKind.RATIO:
        return _run_ratio_outlier_check(df_c, df_t, spec, overall, alpha=alpha)

    assert spec.metric is not None
    if spec.unit:
        xc = df_c.dropna(subset=[spec.unit, spec.metric]).groupby(spec.unit, observed=True)[spec.metric].mean().to_numpy(dtype=float)
        xt = df_t.dropna(subset=[spec.unit, spec.metric]).groupby(spec.unit, observed=True)[spec.metric].mean().to_numpy(dtype=float)
    else:
        xc = df_c[spec.metric].dropna().to_numpy(dtype=float)
        xt = df_t[spec.metric].dropna().to_numpy(dtype=float)

    xc = xc[np.isfinite(xc)]
    xt = xt[np.isfinite(xt)]
    if len(xc) < 30 or len(xt) < 30:
        return []

    all_vals = np.concatenate([xc, xt])
    zero_share = float(np.mean(all_vals == 0.0))

    q99_c = float(np.quantile(xc, 0.99))
    q99_t = float(np.quantile(xt, 0.99))
    q01_c = float(np.quantile(xc, 0.01))
    q01_t = float(np.quantile(xt, 0.01))

    trim_c = xc[(xc <= q99_c) & (xc >= q01_c)]
    trim_t = xt[(xt <= q99_t) & (xt >= q01_t)]
    if len(trim_c) == len(xc):
        n_drop_c = max(1, int(0.01 * len(xc)))
        trim_c = np.sort(xc)[:-n_drop_c]
    if len(trim_t) == len(xt):
        n_drop_t = max(1, int(0.01 * len(xt)))
        trim_t = np.sort(xt)[:-n_drop_t]

    # Guard against zero-inflated metrics collapsing to all zeros after trimming Top 1%
    if zero_share > 0.50 and (float(np.std(trim_c)) <= EPS and float(np.std(trim_t)) <= EPS):
        return [
            Finding(
                code="ZERO_INFLATED_METRIC",
                check="outliers",
                severity=Severity.INFO,
                dimension=spec.label,
                summary=(
                    f"'{spec.label}' is heavily zero-inflated ({zero_share * 100:.1f}% zeros); "
                    "top-1% trimming collapses variance to zero. Evaluate conversion rate and conditional value separately."
                ),
                next_question="Does the effect come from more non-zero users or higher values among non-zero users?",
                details={"zero_share": zero_share},
            )
        ]

    win_c = np.clip(xc, q01_c, q99_c)
    win_t = np.clip(xt, q01_t, q99_t)

    res_trim = welch_t_test(trim_c, trim_t, alpha=alpha)
    res_win = welch_t_test(win_c, win_t, alpha=alpha)
    median_diff = float(np.median(xt) - np.median(xc))

    full_sign = float(np.sign(overall.abs_diff))
    trim_flips_sign = (
        abs(overall.abs_diff) > EPS
        and abs(res_trim.abs_diff) > EPS
        and full_sign != 0.0
        and np.sign(res_trim.abs_diff) == -full_sign
    )
    trim_loses_sig = overall.p_value < alpha and res_trim.p_value >= 0.10
    win_loses_sig = overall.p_value < alpha and res_win.p_value >= 0.10
    mw_loses_sig = (
        overall.p_value < alpha
        and overall.robust_p_value is not None
        and overall.robust_p_value >= 0.10
        and zero_share <= 0.50
    )

    if trim_flips_sign or (trim_loses_sig and (win_loses_sig or mw_loses_sig)):
        reason = (
            f"reverses sign to {res_trim.abs_diff:+.4g} (p={res_trim.p_value:.3g})"
            if trim_flips_sign
            else f"loses significance (trimmed diff={res_trim.abs_diff:+.4g}, p={res_trim.p_value:.3g}; "
            f"winsorized p={res_win.p_value:.3g})"
        )
        return [
            Finding(
                code="OUTLIER_FLIP",
                check="outliers",
                severity=Severity.WARNING,
                dimension=spec.label,
                summary=(
                    f"Result on '{spec.label}' is driven by extreme top/bottom 1% values: "
                    f"full diff={overall.abs_diff:+.4g} (p={overall.p_value:.3g}), but trimming 1% {reason}."
                ),
                next_question=(
                    "Are the extreme values genuine whale/power users or data errors/bots? "
                    "Inspect top records before calling a broad treatment effect."
                ),
                details={
                    "full_diff": overall.abs_diff,
                    "full_p_value": overall.p_value,
                    "trimmed_diff": res_trim.abs_diff,
                    "trimmed_p_value": res_trim.p_value,
                    "winsorized_diff": res_win.abs_diff,
                    "winsorized_p_value": res_win.p_value,
                    "median_diff": None if zero_share > 0.50 else median_diff,
                    "zero_share": zero_share,
                    "mann_whitney_p": overall.robust_p_value,
                },
            )
        ]

    return []
