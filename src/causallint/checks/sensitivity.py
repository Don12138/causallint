"""Unmeasured confounding sensitivity (E-value, Cinelli-Hazlett RV), MDE/power, placebo, and subset stability."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from causallint.stats import EPS
from causallint.types import Finding, MetricKind, MetricSpec, OverallEffect, Severity


def _e_value_from_rr(rr: float) -> float:
    if not np.isfinite(rr) or rr <= 1.0:
        return 1.0
    return float(rr + math.sqrt(rr * (rr - 1.0)))


def _compute_unmeasured_bounds(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    spec: MetricSpec,
    overall: OverallEffect,
) -> dict[str, float | None]:
    """Compute VanderWeele & Ding E-value and Cinelli-Hazlett Robustness Value RV_{q=1}."""
    e_val: float | None = None
    e_val_ci: float | None = None
    rv_q: float | None = None

    # Cinelli & Hazlett (2020) RV_{q=1} from t-statistic and df (eq. 12, JRSS-B)
    n_eff_c = overall.n_units_control or overall.n_control
    n_eff_t = overall.n_units_treatment or overall.n_treatment
    df_dof = max(n_eff_c + n_eff_t - 2, 1)
    if np.isfinite(overall.se) and overall.se > EPS:
        t_abs = abs(overall.abs_diff) / overall.se
        f_stat = t_abs / math.sqrt(df_dof)
        rv_q = float(0.5 * (math.sqrt(f_stat**4 + 4.0 * f_stat**2) - f_stat**2))

    # E-value
    if spec.kind in (MetricKind.BINARY, MetricKind.RATIO):
        r0 = overall.control_value
        r1 = overall.treatment_value
        if np.isfinite(r0) and np.isfinite(r1) and r0 > EPS and r1 > EPS:
            rr = max(r1 / r0, r0 / r1)
            e_val = _e_value_from_rr(rr)
            if np.isfinite(overall.ci_low) and np.isfinite(overall.ci_high):
                if overall.ci_low > 0:
                    r1_b = r0 + overall.ci_low
                    e_val_ci = _e_value_from_rr(max(r1_b / r0, r0 / r1_b)) if r1_b > EPS else 1.0
                elif overall.ci_high < 0:
                    r1_b = r0 + overall.ci_high
                    e_val_ci = _e_value_from_rr(max(r1_b / r0, r0 / r1_b)) if r1_b > EPS else 1.0
                else:
                    e_val_ci = 1.0
    elif spec.metric is not None:
        xc = df_c[spec.metric].dropna().to_numpy(dtype=float)
        xt = df_t[spec.metric].dropna().to_numpy(dtype=float)
        if len(xc) >= 2 and len(xt) >= 2:
            vc = float(np.var(xc, ddof=1))
            vt = float(np.var(xt, ddof=1))
            sp = math.sqrt(max(((len(xc) - 1) * vc + (len(xt) - 1) * vt) / max(len(xc) + len(xt) - 2, 1), 0.0))
            if sp > EPS:
                cohen_d = abs(overall.abs_diff) / sp
                rr_approx = math.exp(min(0.91 * cohen_d, 20.0))
                e_val = _e_value_from_rr(rr_approx)
                if np.isfinite(overall.ci_low) and np.isfinite(overall.ci_high):
                    if overall.ci_low > 0:
                        d_ci = overall.ci_low / sp
                        e_val_ci = _e_value_from_rr(math.exp(min(0.91 * d_ci, 20.0)))
                    elif overall.ci_high < 0:
                        d_ci = abs(overall.ci_high) / sp
                        e_val_ci = _e_value_from_rr(math.exp(min(0.91 * d_ci, 20.0)))
                    else:
                        e_val_ci = 1.0

    return {"e_value": e_val, "e_value_ci": e_val_ci, "robustness_value_rv": rv_q}


def _extract_analysis_arrays(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    spec: MetricSpec,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Return pooled analysis-unit arrays (y_or_num, den_or_None, n_treatment)."""
    if spec.kind is MetricKind.RATIO:
        assert spec.numerator and spec.denominator
        if spec.unit:
            ac = df_c.dropna(subset=[spec.unit, spec.numerator, spec.denominator]).groupby(spec.unit, observed=True)[
                [spec.numerator, spec.denominator]
            ].sum()
            at = df_t.dropna(subset=[spec.unit, spec.numerator, spec.denominator]).groupby(spec.unit, observed=True)[
                [spec.numerator, spec.denominator]
            ].sum()
            num = np.concatenate([ac[spec.numerator].to_numpy(dtype=float), at[spec.numerator].to_numpy(dtype=float)])
            den = np.concatenate([ac[spec.denominator].to_numpy(dtype=float), at[spec.denominator].to_numpy(dtype=float)])
            return num, den, len(at)
        vc = df_c.dropna(subset=[spec.numerator, spec.denominator])
        vt = df_t.dropna(subset=[spec.numerator, spec.denominator])
        num = np.concatenate([vc[spec.numerator].to_numpy(dtype=float), vt[spec.numerator].to_numpy(dtype=float)])
        den = np.concatenate([vc[spec.denominator].to_numpy(dtype=float), vt[spec.denominator].to_numpy(dtype=float)])
        return num, den, len(vt)

    assert spec.metric is not None
    if spec.unit:
        vc = df_c.dropna(subset=[spec.unit, spec.metric]).groupby(spec.unit, observed=True)[spec.metric].mean()
        vt = df_t.dropna(subset=[spec.unit, spec.metric]).groupby(spec.unit, observed=True)[spec.metric].mean()
        y = np.concatenate([vc.to_numpy(dtype=float), vt.to_numpy(dtype=float)])
        return y, None, len(vt)
    xc = df_c[spec.metric].dropna().to_numpy(dtype=float)
    xt = df_t[spec.metric].dropna().to_numpy(dtype=float)
    return np.concatenate([xc, xt]), None, len(xt)


def run_sensitivity_checks(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    spec: MetricSpec,
    overall: OverallEffect,
    resolved_mode: str,
    srm_or_imbalance_flagged: bool = False,
    alpha: float = 0.05,
    seed: int = 42,
    n_permutations: int = 200,
) -> list[Finding]:
    """Run E-value / RV bounds, MDE/power context, placebo permutation, and random subset stability."""
    findings: list[Finding] = []
    n_eff_c = overall.n_units_control or overall.n_control
    n_eff_t = overall.n_units_treatment or overall.n_treatment

    # 1. Unmeasured Confounding Sensitivity (E-value & Cinelli-Hazlett RV)
    bounds = _compute_unmeasured_bounds(df_c, df_t, spec, overall)
    e_val = bounds["e_value"]
    rv_q = bounds["robustness_value_rv"]

    if overall.p_value < alpha and (resolved_mode == "observational" or srm_or_imbalance_flagged):
        fragile = (e_val is not None and e_val < 1.50) or (rv_q is not None and rv_q < 0.05)
        e_str = f"E-value={e_val:.2f}" if e_val is not None else "E-value=N/A"
        rv_str = f"RV={rv_q * 100:.1f}%" if rv_q is not None else "RV=N/A"
        if fragile:
            findings.append(
                Finding(
                    code="UNMEASURED_CONFOUNDING_FRAGILE",
                    check="sensitivity",
                    severity=Severity.WARNING,
                    dimension=None,
                    summary=(
                        f"Effect is fragile to unmeasured confounding ({e_str}, Cinelli-Hazlett {rv_str}): "
                        "a relatively weak unobserved confounder associated with both treatment and outcome "
                        "could fully explain away this result."
                    ),
                    next_question=(
                        "What unobserved factors (e.g., user intent, seasonality, marketing targeting, prior history) "
                        "are missing from this table?"
                    ),
                    details=bounds,
                )
            )
        else:
            findings.append(
                Finding(
                    code="UNMEASURED_CONFOUNDING_BOUND",
                    check="sensitivity",
                    severity=Severity.INFO,
                    dimension=None,
                    summary=(
                        f"Unmeasured confounding sensitivity ({e_str}, Cinelli-Hazlett {rv_str}): "
                        "quantifies how strong an omitted confounder would need to be to reduce the estimate to zero."
                    ),
                    next_question=(
                        "Compare this bound against the strongest plausible omitted domain confounder."
                    ),
                    details=bounds,
                )
            )

    # 2. Power / MDE / Underpowered Null & Winner's Curse context
    if overall.p_value >= alpha:
        large_rel_mde = overall.mde_rel is not None and abs(overall.mde_rel) >= 0.15
        small_n = min(n_eff_c, n_eff_t) < 200
        if large_rel_mde or small_n:
            mde_txt = (
                f"MDE(80% power)={overall.mde_abs:.4g} ({abs(overall.mde_rel) * 100:.1f}% relative)"
                if (overall.mde_abs is not None and overall.mde_rel is not None)
                else f"MDE(80% power)={overall.mde_abs:.4g}"
                if overall.mde_abs is not None
                else "MDE unavailable"
            )
            findings.append(
                Finding(
                    code="UNDERPOWERED_NULL",
                    check="sensitivity",
                    severity=Severity.INFO,
                    dimension=None,
                    summary=(
                        f"Non-significant result (p={overall.p_value:.3g}) with limited statistical power: "
                        f"{mde_txt} (n={n_eff_c} vs {n_eff_t}). Absence of evidence is not evidence of no effect."
                    ),
                    next_question=(
                        "Is the smallest practically meaningful effect smaller than the MDE above? "
                        "If so, the dataset is too small to rule it out."
                    ),
                    details={
                        "p_value": overall.p_value,
                        "mde_abs": overall.mde_abs,
                        "mde_rel": overall.mde_rel,
                        "n_control": n_eff_c,
                        "n_treatment": n_eff_t,
                    },
                )
            )
    elif np.isfinite(overall.se) and overall.se > EPS:
        z_obs = abs(overall.abs_diff) / overall.se
        if z_obs < 2.3 and min(n_eff_c, n_eff_t) < 200:
            findings.append(
                Finding(
                    code="WINNERS_CURSE_RISK",
                    check="sensitivity",
                    severity=Severity.INFO,
                    dimension=None,
                    summary=(
                        f"Borderline significance on a small sample (n={n_eff_c} vs {n_eff_t}, p={overall.p_value:.3g}): "
                        "effects crossing p<0.05 in low-power samples tend to exaggerate true magnitude (Type M error)."
                    ),
                    next_question="Treat the point estimate conservatively and confirm with a larger sample before scaling.",
                    details={"z_stat": z_obs, "p_value": overall.p_value, "n_control": n_eff_c, "n_treatment": n_eff_t},
                )
            )

    # 3. Placebo Treatment (Permutation Test) & Random Subset Stability (fixed seed)
    if n_permutations > 0 and min(n_eff_c, n_eff_t) >= 15 and overall.p_value < alpha:
        y_arr, den_arr, nt = _extract_analysis_arrays(df_c, df_t, spec)
        n_total = len(y_arr)
        nc = n_total - nt
        if nc >= 10 and nt >= 10:
            rng = np.random.default_rng(seed)
            obs_abs = abs(overall.abs_diff)
            exceed_count = 0

            if den_arr is None:
                sum_y = float(np.sum(y_arr))
                for _ in range(n_permutations):
                    idx_t = rng.choice(n_total, size=nt, replace=False)
                    sum_t = float(np.sum(y_arr[idx_t]))
                    mean_t = sum_t / nt
                    mean_c = (sum_y - sum_t) / nc
                    if abs(mean_t - mean_c) >= obs_abs - EPS:
                        exceed_count += 1
            else:
                sum_num = float(np.sum(y_arr))
                sum_den = float(np.sum(den_arr))
                for _ in range(n_permutations):
                    idx_t = rng.choice(n_total, size=nt, replace=False)
                    nt_num = float(np.sum(y_arr[idx_t]))
                    nt_den = float(np.sum(den_arr[idx_t]))
                    nc_num = sum_num - nt_num
                    nc_den = sum_den - nt_den
                    if abs(nt_den) > EPS and abs(nc_den) > EPS:
                        diff_p = (nt_num / nt_den) - (nc_num / nc_den)
                        if abs(diff_p) >= obs_abs - EPS:
                            exceed_count += 1

            perm_p = (exceed_count + 1.0) / (n_permutations + 1.0)
            if perm_p >= 0.10:
                findings.append(
                    Finding(
                        code="PLACEBO_PERMUTATION_MISMATCH",
                        check="sensitivity",
                        severity=Severity.WARNING,
                        dimension=None,
                        summary=(
                            f"Parametric test gave p={overall.p_value:.3g}, but {n_permutations} random treatment "
                            f"label permutations (placebo test) yielded p={perm_p:.3g}."
                        ),
                        next_question=(
                            "Severe non-normality, extreme leverage points, or small-sample asymmetry may invalidate "
                            "the parametric p-value. Check outliers and cluster structure."
                        ),
                        details={
                            "parametric_p": overall.p_value,
                            "permutation_p": perm_p,
                            "n_permutations": n_permutations,
                        },
                    )
                )

            # Random 80% subset stability (25 fixed-seed draws)
            n_sub = 25
            sub_nc = max(5, int(0.8 * nc))
            sub_nt = max(5, int(0.8 * nt))
            obs_sign = float(np.sign(overall.abs_diff))
            flips = 0
            c_y = y_arr[:nc]
            t_y = y_arr[nc:]
            c_d = den_arr[:nc] if den_arr is not None else None
            t_d = den_arr[nc:] if den_arr is not None else None

            for _ in range(n_sub):
                ic = rng.choice(nc, size=sub_nc, replace=False)
                it = rng.choice(nt, size=sub_nt, replace=False)
                if c_d is None or t_d is None:
                    d_sub = float(np.mean(t_y[it]) - np.mean(c_y[ic]))
                else:
                    dc_s = float(np.sum(c_d[ic]))
                    dt_s = float(np.sum(t_d[it]))
                    if abs(dc_s) <= EPS or abs(dt_s) <= EPS:
                        continue
                    d_sub = float(np.sum(t_y[it]) / dt_s - np.sum(c_y[ic]) / dc_s)
                if obs_sign != 0.0 and np.sign(d_sub) == -obs_sign:
                    flips += 1

            flip_rate = flips / n_sub
            if flip_rate >= 0.12:
                findings.append(
                    Finding(
                        code="SUBSET_INSTABILITY",
                        check="sensitivity",
                        severity=Severity.WARNING,
                        dimension=None,
                        summary=(
                            f"Effect direction flipped in {flips}/{n_sub} ({flip_rate * 100:.0f}%) random 80% "
                            "subsamples despite full-sample significance."
                        ),
                        next_question=(
                            "Is the headline lift carried by a handful of extreme rows or a narrow cluster?"
                        ),
                        details={"n_subsamples": n_sub, "sign_flips": flips, "flip_rate": flip_rate},
                    )
                )

    return findings
