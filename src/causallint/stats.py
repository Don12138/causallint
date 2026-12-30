"""Deterministic statistical primitives with explicit edge-case protection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causallint.types import MetricKind, MetricSpec

Z_95 = 1.959963984540054
Z_80 = 0.8416212335729143
EPS = 1e-12


@dataclass(frozen=True)
class TwoGroupStats:
    n_control: int
    n_treatment: int
    n_units_control: int | None
    n_units_treatment: int | None
    control_value: float
    treatment_value: float
    abs_diff: float
    rel_diff: float | None
    se: float
    p_value: float
    ci_low: float
    ci_high: float
    test_name: str
    robust_p_value: float | None = None
    mde_abs: float | None = None
    mde_rel: float | None = None


def safe_rel_diff(abs_diff: float, control_value: float) -> float | None:
    if abs(control_value) <= EPS:
        return None
    return float(abs_diff / control_value)


def compute_mde(se: float, control_value: float, alpha: float = 0.05, power: float = 0.80) -> tuple[float | None, float | None]:
    """Two-sided asymptotic Minimum Detectable Effect at given alpha and power."""
    if not np.isfinite(se) or se <= EPS:
        return None, None
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    mde_abs = (z_alpha + z_beta) * se
    mde_rel = safe_rel_diff(mde_abs, control_value)
    return float(mde_abs), mde_rel


def welch_t_test(x_c: np.ndarray, x_t: np.ndarray, alpha: float = 0.05) -> TwoGroupStats:
    """Welch two-sample t-test with Mann-Whitney U nonparametric reference."""
    xc = x_c[np.isfinite(x_c)]
    xt = x_t[np.isfinite(x_t)]
    nc, nt = len(xc), len(xt)
    mc = float(np.mean(xc)) if nc > 0 else float("nan")
    mt = float(np.mean(xt)) if nt > 0 else float("nan")
    diff = mt - mc

    if nc < 2 or nt < 2:
        return TwoGroupStats(
            n_control=nc,
            n_treatment=nt,
            n_units_control=None,
            n_units_treatment=None,
            control_value=mc,
            treatment_value=mt,
            abs_diff=diff,
            rel_diff=safe_rel_diff(diff, mc),
            se=float("nan"),
            p_value=1.0,
            ci_low=float("nan"),
            ci_high=float("nan"),
            test_name="welch_t",
            robust_p_value=None,
        )

    vc = float(np.var(xc, ddof=1))
    vt = float(np.var(xt, ddof=1))
    se2 = vc / nc + vt / nt
    se = math.sqrt(max(se2, 0.0))

    if se <= EPS:
        p_val = 1.0 if abs(diff) <= EPS else 0.0
        ci_low, ci_high = diff, diff
    else:
        t_stat = diff / se
        denom = (vc / nc) ** 2 / max(nc - 1, 1) + (vt / nt) ** 2 / max(nt - 1, 1)
        df_welch = (se2**2 / denom) if denom > EPS else float(nc + nt - 2)
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df_welch))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df_welch))
        ci_low = diff - t_crit * se
        ci_high = diff + t_crit * se

    # Mann-Whitney U nonparametric reference
    robust_p: float | None = None
    if nc >= 2 and nt >= 2:
        if np.all(xc == xc[0]) and np.all(xt == xt[0]) and xc[0] == xt[0]:
            robust_p = 1.0
        else:
            mw = stats.mannwhitneyu(xt, xc, alternative="two-sided")
            robust_p = float(mw.pvalue)

    mde_abs, mde_rel = compute_mde(se, mc, alpha=alpha)
    return TwoGroupStats(
        n_control=nc,
        n_treatment=nt,
        n_units_control=None,
        n_units_treatment=None,
        control_value=mc,
        treatment_value=mt,
        abs_diff=float(diff),
        rel_diff=safe_rel_diff(diff, mc),
        se=float(se),
        p_value=float(np.clip(p_val, 0.0, 1.0)),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        test_name="welch_t",
        robust_p_value=robust_p,
        mde_abs=mde_abs,
        mde_rel=mde_rel,
    )


def two_proportion_z_test(x_c: np.ndarray, x_t: np.ndarray, alpha: float = 0.05) -> TwoGroupStats:
    """Two-proportion z-test with unpooled Wald CI and zero-variance protection."""
    xc = x_c[np.isfinite(x_c)]
    xt = x_t[np.isfinite(x_t)]
    nc, nt = len(xc), len(xt)
    pc = float(np.mean(xc)) if nc > 0 else float("nan")
    pt = float(np.mean(xt)) if nt > 0 else float("nan")
    diff = pt - pc

    if nc < 1 or nt < 1:
        return TwoGroupStats(
            n_control=nc,
            n_treatment=nt,
            n_units_control=None,
            n_units_treatment=None,
            control_value=pc,
            treatment_value=pt,
            abs_diff=diff,
            rel_diff=safe_rel_diff(diff, pc),
            se=float("nan"),
            p_value=1.0,
            ci_low=float("nan"),
            ci_high=float("nan"),
            test_name="two_proportion_z",
        )

    k_c = float(np.sum(xc))
    k_t = float(np.sum(xt))
    p_pool = (k_c + k_t) / (nc + nt)
    se_pool = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / nc + 1.0 / nt), 0.0))
    se_unpooled = math.sqrt(max(pc * (1.0 - pc) / nc + pt * (1.0 - pt) / nt, 0.0))

    if se_pool <= EPS:
        p_val = 1.0 if abs(diff) <= EPS else 0.0
    else:
        z_stat = diff / se_pool
        p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_low = diff - z_crit * se_unpooled
    ci_high = diff + z_crit * se_unpooled
    mde_abs, mde_rel = compute_mde(se_unpooled, pc, alpha=alpha)

    return TwoGroupStats(
        n_control=nc,
        n_treatment=nt,
        n_units_control=None,
        n_units_treatment=None,
        control_value=pc,
        treatment_value=pt,
        abs_diff=float(diff),
        rel_diff=safe_rel_diff(diff, pc),
        se=float(se_unpooled),
        p_value=float(np.clip(p_val, 0.0, 1.0)),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        test_name="two_proportion_z",
        robust_p_value=None,
        mde_abs=mde_abs,
        mde_rel=mde_rel,
    )


def delta_method_ratio_test(
    num_c: np.ndarray,
    den_c: np.ndarray,
    num_t: np.ndarray,
    den_t: np.ndarray,
    alpha: float = 0.05,
    n_rows_c: int | None = None,
    n_rows_t: int | None = None,
    is_unit_aggregated: bool = False,
) -> TwoGroupStats:
    """Delta Method inference for difference of ratio metrics R1 - R0."""
    mask_c = np.isfinite(num_c) & np.isfinite(den_c)
    mask_t = np.isfinite(num_t) & np.isfinite(den_t)
    nc_arr, dc_arr = num_c[mask_c], den_c[mask_c]
    nt_arr, dt_arr = num_t[mask_t], den_t[mask_t]

    uc, ut = len(nc_arr), len(nt_arr)
    out_nc = n_rows_c if n_rows_c is not None else uc
    out_nt = n_rows_t if n_rows_t is not None else ut
    units_c = uc if is_unit_aggregated else None
    units_t = ut if is_unit_aggregated else None

    sum_dc = float(np.sum(dc_arr))
    sum_dt = float(np.sum(dt_arr))
    rc = float(np.sum(nc_arr) / sum_dc) if abs(sum_dc) > EPS else float("nan")
    rt = float(np.sum(nt_arr) / sum_dt) if abs(sum_dt) > EPS else float("nan")
    diff = rt - rc

    if uc < 2 or ut < 2 or abs(sum_dc) <= EPS or abs(sum_dt) <= EPS:
        return TwoGroupStats(
            n_control=out_nc,
            n_treatment=out_nt,
            n_units_control=units_c,
            n_units_treatment=units_t,
            control_value=rc,
            treatment_value=rt,
            abs_diff=diff,
            rel_diff=safe_rel_diff(diff, rc) if np.isfinite(rc) else None,
            se=float("nan"),
            p_value=1.0,
            ci_low=float("nan"),
            ci_high=float("nan"),
            test_name="delta_method_ratio",
        )

    def _ratio_var(n_arr: np.ndarray, d_arr: np.ndarray, r_hat: float) -> float:
        m = len(n_arr)
        d_bar = float(np.mean(d_arr))
        if m < 2 or abs(d_bar) <= EPS:
            return 0.0
        n_centered = n_arr - float(np.mean(n_arr))
        d_centered = d_arr - d_bar
        s_n2 = float(np.dot(n_centered, n_centered) / (m - 1))
        s_d2 = float(np.dot(d_centered, d_centered) / (m - 1))
        s_nd = float(np.dot(n_centered, d_centered) / (m - 1))
        var_inner = s_n2 - 2.0 * r_hat * s_nd + (r_hat**2) * s_d2
        return max(var_inner, 0.0) / (m * (d_bar**2))

    var_c = _ratio_var(nc_arr, dc_arr, rc)
    var_t = _ratio_var(nt_arr, dt_arr, rt)
    se = math.sqrt(max(var_c + var_t, 0.0))

    if se <= EPS:
        p_val = 1.0 if abs(diff) <= EPS else 0.0
        ci_low, ci_high = diff, diff
    else:
        z_stat = diff / se
        p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        ci_low = diff - z_crit * se
        ci_high = diff + z_crit * se

    mde_abs, mde_rel = compute_mde(se, rc, alpha=alpha)
    return TwoGroupStats(
        n_control=out_nc,
        n_treatment=out_nt,
        n_units_control=units_c,
        n_units_treatment=units_t,
        control_value=rc,
        treatment_value=rt,
        abs_diff=float(diff),
        rel_diff=safe_rel_diff(diff, rc),
        se=float(se),
        p_value=float(np.clip(p_val, 0.0, 1.0)),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        test_name="delta_method_ratio",
        robust_p_value=None,
        mde_abs=mde_abs,
        mde_rel=mde_rel,
    )


def evaluate_metric(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    spec: MetricSpec,
    alpha: float = 0.05,
    ignore_unit: bool = False,
) -> TwoGroupStats:
    """Dispatch the appropriate statistical test based on MetricSpec and optional unit clustering."""
    use_unit = bool(spec.unit) and not ignore_unit

    if spec.kind is MetricKind.RATIO:
        assert spec.numerator and spec.denominator
        if use_unit and spec.unit:
            agg_c = df_c.dropna(subset=[spec.unit, spec.numerator, spec.denominator]).groupby(spec.unit, observed=True)[
                [spec.numerator, spec.denominator]
            ].sum()
            agg_t = df_t.dropna(subset=[spec.unit, spec.numerator, spec.denominator]).groupby(spec.unit, observed=True)[
                [spec.numerator, spec.denominator]
            ].sum()
            return delta_method_ratio_test(
                agg_c[spec.numerator].to_numpy(dtype=float),
                agg_c[spec.denominator].to_numpy(dtype=float),
                agg_t[spec.numerator].to_numpy(dtype=float),
                agg_t[spec.denominator].to_numpy(dtype=float),
                alpha=alpha,
                n_rows_c=int(df_c[[spec.numerator, spec.denominator]].dropna().shape[0]),
                n_rows_t=int(df_t[[spec.numerator, spec.denominator]].dropna().shape[0]),
                is_unit_aggregated=True,
            )
        return delta_method_ratio_test(
            df_c[spec.numerator].to_numpy(dtype=float),
            df_c[spec.denominator].to_numpy(dtype=float),
            df_t[spec.numerator].to_numpy(dtype=float),
            df_t[spec.denominator].to_numpy(dtype=float),
            alpha=alpha,
        )

    assert spec.metric is not None
    if use_unit and spec.unit:
        # Unit-level cluster mean aggregation (for repeated observations per unit)
        valid_c = df_c.dropna(subset=[spec.unit, spec.metric])
        valid_t = df_t.dropna(subset=[spec.unit, spec.metric])
        unit_c = valid_c.groupby(spec.unit, observed=True)[spec.metric].mean()
        unit_t = valid_t.groupby(spec.unit, observed=True)[spec.metric].mean()
        # If there are repeated rows per unit, unit means are continuous -> Welch t on unit means
        has_repeats = len(unit_c) < len(valid_c) or len(unit_t) < len(valid_t)
        if has_repeats or spec.kind is MetricKind.CONTINUOUS:
            res = welch_t_test(unit_c.to_numpy(dtype=float), unit_t.to_numpy(dtype=float), alpha=alpha)
            return TwoGroupStats(
                n_control=len(valid_c),
                n_treatment=len(valid_t),
                n_units_control=len(unit_c),
                n_units_treatment=len(unit_t),
                control_value=res.control_value,
                treatment_value=res.treatment_value,
                abs_diff=res.abs_diff,
                rel_diff=res.rel_diff,
                se=res.se,
                p_value=res.p_value,
                ci_low=res.ci_low,
                ci_high=res.ci_high,
                test_name="cluster_welch_t" if has_repeats else res.test_name,
                robust_p_value=res.robust_p_value,
                mde_abs=res.mde_abs,
                mde_rel=res.mde_rel,
            )
        res = two_proportion_z_test(unit_c.to_numpy(dtype=float), unit_t.to_numpy(dtype=float), alpha=alpha)
        return TwoGroupStats(
            n_control=len(valid_c),
            n_treatment=len(valid_t),
            n_units_control=len(unit_c),
            n_units_treatment=len(unit_t),
            control_value=res.control_value,
            treatment_value=res.treatment_value,
            abs_diff=res.abs_diff,
            rel_diff=res.rel_diff,
            se=res.se,
            p_value=res.p_value,
            ci_low=res.ci_low,
            ci_high=res.ci_high,
            test_name=res.test_name,
            robust_p_value=None,
            mde_abs=res.mde_abs,
            mde_rel=res.mde_rel,
        )

    xc = df_c[spec.metric].to_numpy(dtype=float)
    xt = df_t[spec.metric].to_numpy(dtype=float)
    if spec.kind is MetricKind.BINARY:
        return two_proportion_z_test(xc, xt, alpha=alpha)
    return welch_t_test(xc, xt, alpha=alpha)


def bh_fdr(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray(p_values, dtype=float)
    order = np.argsort(arr)
    sorted_p = arr[order]
    ranks = np.arange(1, m + 1, dtype=float)
    raw_q = sorted_p * m / ranks
    # Enforce monotonicity from right to left
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = monotone_q
    return [float(q) for q in out]


def compute_smd(x_c: np.ndarray, x_t: np.ndarray) -> float | None:
    """Standardized Mean Difference (treatment - control) / pooled SD."""
    xc = x_c[np.isfinite(x_c)]
    xt = x_t[np.isfinite(x_t)]
    if len(xc) < 2 or len(xt) < 2:
        return None
    vc = float(np.var(xc, ddof=1))
    vt = float(np.var(xt, ddof=1))
    pooled_sd = math.sqrt(max(0.5 * (vc + vt), 0.0))
    if pooled_sd <= EPS:
        return 0.0 if abs(float(np.mean(xt) - np.mean(xc))) <= EPS else None
    return float((np.mean(xt) - np.mean(xc)) / pooled_sd)
