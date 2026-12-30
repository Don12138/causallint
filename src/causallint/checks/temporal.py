"""Temporal and panel validity: DiD parallel pre-trends and early-vs-late stability/novelty decay."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from causallint.stats import EPS, evaluate_metric
from causallint.types import Finding, MetricSpec, Severity


def _to_numeric_time(series: pd.Series) -> tuple[pd.Series, bool]:
    """Convert numeric or datetime-like time series into ordered float values."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float), False
    dt = pd.to_datetime(series, errors="coerce", format="mixed")
    if float(dt.notna().mean()) >= 0.8:
        # Unit-independent conversion to days since epoch (safe across pandas 2.x ns and pandas 3.x us/s)
        epoch = pd.Timestamp("1970-01-01")
        out = pd.Series(np.nan, index=series.index, dtype=float)
        valid = dt.notna()
        out.loc[valid] = (dt.loc[valid] - epoch).dt.total_seconds().to_numpy(dtype=float) / 86400.0
        return out, True
    return pd.Series(np.nan, index=series.index, dtype=float), False


def _parse_event_threshold(event_time: str, is_datetime: bool) -> float | None:
    if is_datetime:
        ts = pd.to_datetime(event_time, errors="coerce")
        if pd.isna(ts):
            return None
        return float((ts - pd.Timestamp("1970-01-01")).total_seconds() / 86400.0)
    try:
        return float(event_time)
    except ValueError:
        return None


def run_temporal_checks(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    time_col: str,
    spec: MetricSpec,
    event_time: str | None = None,
    alpha: float = 0.05,
) -> list[Finding]:
    """Check pre-treatment parallel trends (when --event-time given) and early-vs-late stability."""
    findings: list[Finding] = []
    combined_t = pd.concat([df_c[time_col], df_t[time_col]], ignore_index=True)
    t_num_all, is_dt = _to_numeric_time(combined_t)
    t_c = t_num_all.iloc[: len(df_c)].set_axis(df_c.index)
    t_t = t_num_all.iloc[len(df_c) :].set_axis(df_t.index)

    valid_c = df_c.loc[t_c.notna()].copy()
    valid_t = df_t.loc[t_t.notna()].copy()
    if len(valid_c) < 6 or len(valid_t) < 6:
        return []
    valid_c["_cl_time"] = t_c.loc[valid_c.index]
    valid_t["_cl_time"] = t_t.loc[valid_t.index]

    active_c = valid_c
    active_t = valid_t

    # 1. Parallel trends test when --event-time is provided
    if event_time is not None:
        ev_val = _parse_event_threshold(event_time, is_dt)
        if ev_val is not None:
            pre_c = valid_c.loc[valid_c["_cl_time"] < ev_val]
            pre_t = valid_t.loc[valid_t["_cl_time"] < ev_val]
            post_c = valid_c.loc[valid_c["_cl_time"] >= ev_val]
            post_t = valid_t.loc[valid_t["_cl_time"] >= ev_val]
            if len(post_c) >= 6 and len(post_t) >= 6:
                active_c, active_t = post_c, post_t

            pre_periods = sorted(set(pre_c["_cl_time"].unique()) & set(pre_t["_cl_time"].unique()))
            if len(pre_periods) >= 3:
                xs: list[float] = []
                diffs: list[float] = []
                weights: list[float] = []
                raw_xs: list[float] = []
                raw_diffs: list[float] = []
                for p in pre_periods:
                    sc = pre_c.loc[pre_c["_cl_time"] == p]
                    st = pre_t.loc[pre_t["_cl_time"] == p]
                    if len(sc) < 1 or len(st) < 1:
                        continue
                    res = evaluate_metric(sc, st, spec, alpha=alpha)
                    if np.isfinite(res.abs_diff):
                        raw_xs.append(float(p))
                        raw_diffs.append(float(res.abs_diff))
                        if len(sc) >= 5 and len(st) >= 5 and np.isfinite(res.se) and res.se > EPS:
                            xs.append(float(p))
                            diffs.append(float(res.abs_diff))
                            weights.append(1.0 / (res.se**2))

                slope: float | None = None
                se_slope: float | None = None
                p_slope: float | None = None
                k_used = 0
                method_used = "wls"

                if len(xs) >= 3:
                    x_arr = np.asarray(xs, dtype=float)
                    x_span = float(np.max(x_arr) - np.min(x_arr))
                    if x_span > EPS:
                        x_scaled = (x_arr - float(np.min(x_arr))) / x_span
                        y_arr = np.asarray(diffs, dtype=float)
                        w_arr = np.asarray(weights, dtype=float)
                        w_sum = float(np.sum(w_arr))
                        x_bar = float(np.sum(w_arr * x_scaled) / w_sum)
                        y_bar = float(np.sum(w_arr * y_arr) / w_sum)
                        s_xx = float(np.sum(w_arr * (x_scaled - x_bar) ** 2))
                        if s_xx > EPS:
                            slope = float(np.sum(w_arr * (x_scaled - x_bar) * (y_arr - y_bar)) / s_xx)
                            y_hat = y_bar + slope * (x_scaled - x_bar)
                            chi2_resid = float(np.sum(w_arr * (y_arr - y_hat) ** 2))
                            k_used = len(xs)
                            disp = max(1.0, chi2_resid / max(k_used - 2, 1))
                            se_slope = math.sqrt(disp / s_xx)
                            if se_slope > EPS:
                                p_slope = float(2.0 * stats.norm.sf(abs(slope / se_slope)))
                elif len(raw_xs) >= 4:
                    # Single-treated-unit / state-level panel fallback (e.g. California Prop 99)
                    x_arr = np.asarray(raw_xs, dtype=float)
                    x_span = float(np.max(x_arr) - np.min(x_arr))
                    if x_span > EPS:
                        x_scaled = (x_arr - float(np.min(x_arr))) / x_span
                        y_arr = np.asarray(raw_diffs, dtype=float)
                        if float(np.std(y_arr)) > EPS:
                            lr = stats.linregress(x_scaled, y_arr)
                            slope = float(lr.slope)
                            se_slope = float(lr.stderr)
                            p_slope = float(lr.pvalue)
                            k_used = len(raw_xs)
                            method_used = "panel_ols"

                if slope is not None and se_slope is not None and p_slope is not None and p_slope < alpha:
                    sev = Severity.CRITICAL if p_slope < 0.01 else Severity.WARNING
                    findings.append(
                        Finding(
                            code="PARALLEL_TRENDS_VIOLATION",
                            check="temporal",
                            severity=sev,
                            dimension=time_col,
                            summary=(
                                f"Pre-treatment parallel trends violated across {k_used} pre-periods "
                                f"(before {event_time}): group gap drifted by {slope:+.4g} across "
                                f"the pre-window (p={p_slope:.3g}, method={method_used})."
                            ),
                            next_question=(
                                "Treatment and control were already diverging before the intervention. "
                                "Standard DiD or post-period comparisons are biased without addressing pre-trends."
                            ),
                            details={
                                "time_col": time_col,
                                "event_time": event_time,
                                "n_pre_periods": k_used,
                                "pre_window_drift": slope,
                                "se_drift": se_slope,
                                "p_value": p_slope,
                                "method": method_used,
                            },
                        )
                    )

    # 2. Early vs Late half stability (Novelty / Primacy / Time Decay)
    all_active_times = pd.concat([active_c["_cl_time"], active_t["_cl_time"]], ignore_index=True)
    if int(all_active_times.nunique()) >= 2:
        med_t = float(all_active_times.median())
        early_c = active_c.loc[active_c["_cl_time"] <= med_t]
        late_c = active_c.loc[active_c["_cl_time"] > med_t]
        early_t = active_t.loc[active_t["_cl_time"] <= med_t]
        late_t = active_t.loc[active_t["_cl_time"] > med_t]

        # If median puts too many rows on <= side (e.g. discrete 2-period data), split strictly < med vs >= med
        if min(len(early_c), len(late_c), len(early_t), len(late_t)) < 5:
            early_c = active_c.loc[active_c["_cl_time"] < med_t]
            late_c = active_c.loc[active_c["_cl_time"] >= med_t]
            early_t = active_t.loc[active_t["_cl_time"] < med_t]
            late_t = active_t.loc[active_t["_cl_time"] >= med_t]

        if min(len(early_c), len(late_c), len(early_t), len(late_t)) >= 5:
            r_early = evaluate_metric(early_c, early_t, spec, alpha=alpha)
            r_late = evaluate_metric(late_c, late_t, spec, alpha=alpha)
            if np.isfinite(r_early.se) and np.isfinite(r_late.se):
                se_diff = math.sqrt(max(r_early.se**2 + r_late.se**2, 0.0))
                if se_diff > EPS:
                    diff_hl = r_late.abs_diff - r_early.abs_diff
                    p_hl = float(2.0 * stats.norm.sf(abs(diff_hl) / se_diff))
                    sign_flip = (
                        abs(r_early.abs_diff) > EPS
                        and abs(r_late.abs_diff) > EPS
                        and np.sign(r_early.abs_diff) != np.sign(r_late.abs_diff)
                    )
                    strong_decay = abs(r_early.abs_diff) > EPS and (
                        abs(r_late.abs_diff) <= 0.5 * abs(r_early.abs_diff)
                        or abs(r_late.abs_diff) >= 2.0 * abs(r_early.abs_diff)
                    )
                    if p_hl < alpha and (sign_flip or strong_decay):
                        findings.append(
                            Finding(
                                code="TIME_INSTABILITY",
                                check="temporal",
                                severity=Severity.WARNING,
                                dimension=time_col,
                                summary=(
                                    f"Effect is unstable over '{time_col}': early half={r_early.abs_diff:+.4g} "
                                    f"(p={r_early.p_value:.3g}) vs late half={r_late.abs_diff:+.4g} "
                                    f"(p={r_late.p_value:.3g}; difference p={p_hl:.3g})."
                                ),
                                next_question=(
                                    "Could this be a novelty/primacy effect, learning ramp-up, or an external calendar shock? "
                                    "Avoid extrapolating early-window lifts to steady state."
                                ),
                                details={
                                    "time_col": time_col,
                                    "early_diff": r_early.abs_diff,
                                    "early_p": r_early.p_value,
                                    "late_diff": r_late.abs_diff,
                                    "late_p": r_late.p_value,
                                    "diff_p_value": p_hl,
                                    "sign_flip": bool(sign_flip),
                                },
                            )
                        )

    return findings
