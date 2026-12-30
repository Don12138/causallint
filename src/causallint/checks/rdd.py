"""Regression Discontinuity Design (RDD) probes: cutoff manipulation, covariate jumps, local vs global."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from causallint.stats import EPS, bh_fdr
from causallint.types import Finding, MetricKind, MetricSpec, OverallEffect, Severity


def _local_linear_rdd(r: np.ndarray, y: np.ndarray, cutoff: float, bandwidth: float) -> tuple[float, float, float] | None:
    """Triangular-kernel local linear RDD at cutoff with HC1 robust SE."""
    dist = r - cutoff
    in_bw = np.abs(dist) <= bandwidth
    dist_w = dist[in_bw]
    y_w = y[in_bw]
    d_w = (dist_w >= 0.0).astype(float)
    n_l = int(np.sum(d_w == 0.0))
    n_r = int(np.sum(d_w == 1.0))
    if n_l < 8 or n_r < 8:
        return None

    # Triangular kernel weights (with small positive floor at boundary)
    w = np.maximum(1.0 - np.abs(dist_w) / max(bandwidth, EPS), 1e-3)
    X = np.column_stack([np.ones(len(y_w)), d_w, dist_w, d_w * dist_w])
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y_w * sw
    beta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = y_w - X @ beta
    xtwx_inv = np.linalg.pinv(Xw.T @ Xw)
    # Weighted HC1 sandwich: (n / (n - 4)) * (X'WX)^-1 (X' W^2 e^2 X) (X'WX)^-1
    n = len(y_w)
    meat = (X * ((w * resid) ** 2)[:, None]).T @ X
    cov = (n / max(n - 4, 1)) * (xtwx_inv @ meat @ xtwx_inv)
    tau = float(beta[1])
    se = math.sqrt(max(float(cov[1, 1]), 0.0))
    p = float(2.0 * stats.norm.sf(abs(tau) / se)) if se > EPS else (1.0 if abs(tau) <= EPS else 0.0)
    return tau, se, p


def run_rdd_checks(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    running_var: str,
    cutoff: float,
    dims: list[str],
    spec: MetricSpec,
    overall: OverallEffect,
    alpha: float = 0.05,
) -> list[Finding]:
    """Check running-variable density manipulation, baseline covariate jumps, and local RDD effect."""
    df_all = pd.concat([df_c, df_t], ignore_index=True)
    r_raw = pd.to_numeric(df_all[running_var], errors="coerce").to_numpy(dtype=float)
    valid_r = np.isfinite(r_raw)
    if int(valid_r.sum()) < 40:
        return []

    df_v = df_all.loc[valid_r].reset_index(drop=True)
    r = r_raw[valid_r]
    dist = r - cutoff
    std_r = float(np.std(r))
    if std_r <= EPS:
        return []

    # Adaptive symmetric local bandwidth h: rule-of-thumb capped so >=40 observations sit inside [c-h, c+h]
    h_rot = 0.75 * std_r * (len(r) ** (-0.2))
    abs_d = np.sort(np.abs(dist))
    min_h = float(abs_d[min(len(abs_d) - 1, max(40, int(0.15 * len(r))))])
    h = max(h_rot, min_h)
    # Cap at full span if needed
    in_window = np.abs(dist) <= h
    d_win = dist[in_window]
    n_left = int(np.sum(d_win < 0.0))
    n_right = int(np.sum(d_win >= 0.0))

    findings: list[Finding] = []

    # 1. Local Density Discontinuity (McCrary / Binomial bunching test around cutoff)
    if n_left + n_right >= 20:
        # Use a tighter inner window (0.5 * h) if enough points exist to maximize manipulation sensitivity
        h_dens = 0.5 * h
        d_inner = dist[np.abs(dist) <= h_dens]
        nl_in = int(np.sum(d_inner < 0.0))
        nr_in = int(np.sum(d_inner >= 0.0))
        if nl_in + nr_in >= 30:
            nl_use, nr_use, h_use = nl_in, nr_in, h_dens
        else:
            nl_use, nr_use, h_use = n_left, n_right, h

        btest = stats.binomtest(nr_use, nl_use + nr_use, p=0.5, alternative="two-sided")
        p_dens = float(btest.pvalue)
        right_share = nr_use / max(nl_use + nr_use, 1)
        if p_dens < 0.01 and abs(right_share - 0.5) >= 0.06:
            sev = Severity.CRITICAL if p_dens < 0.001 else Severity.WARNING
            findings.append(
                Finding(
                    code="RDD_MANIPULATION_DETECTED",
                    check="rdd",
                    severity=sev,
                    dimension=running_var,
                    summary=(
                        f"Running-variable bunching/manipulation around cutoff {cutoff} on '{running_var}' "
                        f"(within +/-{h_use:.4g}): {nl_use} left vs {nr_use} right "
                        f"({right_share * 100:.1f}% right, binomial p={p_dens:.3g})."
                    ),
                    next_question=(
                        f"Can agents precisely manipulate '{running_var}' to cross cutoff {cutoff}? "
                        "Sorting around the threshold invalidates standard RDD continuity assumptions."
                    ),
                    details={
                        "running_var": running_var,
                        "cutoff": cutoff,
                        "bandwidth": h_use,
                        "n_left": nl_use,
                        "n_right": nr_use,
                        "right_share": right_share,
                        "p_value": p_dens,
                    },
                )
            )

    # 2. Baseline covariate continuity at the cutoff
    cov_tests: list[dict[str, object]] = []
    for dim in dims:
        if dim == running_var:
            continue
        s = df_v[dim]
        if not (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)):
            continue
        vals = s.to_numpy(dtype=float)
        fin = np.isfinite(vals)
        if int(fin.sum()) < 30:
            continue
        sd_val = float(np.std(vals[fin]))
        if sd_val <= EPS:
            continue
        res_cov = _local_linear_rdd(r[fin], vals[fin], cutoff=cutoff, bandwidth=h)
        if res_cov is not None:
            jump, se_j, p_j = res_cov
            cov_tests.append(
                {
                    "dimension": dim,
                    "jump": jump,
                    "jump_sd": abs(jump) / sd_val,
                    "se": se_j,
                    "p_value": p_j,
                }
            )

    if cov_tests:
        q_covs = bh_fdr([float(c["p_value"]) for c in cov_tests])
        jumped = [
            {**c, "q_value": q}
            for c, q in zip(cov_tests, q_covs, strict=True)
            if float(c["p_value"]) < 0.01 and q < 0.05 and float(c["jump_sd"]) >= 0.25
        ]
        if jumped:
            jumped.sort(key=lambda c: float(c["jump_sd"]), reverse=True)
            top = jumped[0]
            sev = Severity.CRITICAL if (float(top["p_value"]) < 0.001 and float(top["jump_sd"]) >= 0.40) else Severity.WARNING
            findings.append(
                Finding(
                    code="RDD_COVARIATE_JUMP",
                    check="rdd",
                    severity=sev,
                    dimension=str(top["dimension"]),
                    summary=(
                        f"Baseline covariate discontinuity at cutoff {cutoff}: {len(jumped)} covariate(s) jump "
                        f"sharply, led by '{top['dimension']}' (jump={float(top['jump']):+.4g}, "
                        f"{float(top['jump_sd']):.2f} SD, p={float(top['p_value']):.3g}, BH q={float(top['q_value']):.3g})."
                    ),
                    next_question=(
                        "Why do pre-determined covariates jump at the cutoff? Check for compound treatments, "
                        "eligibility sorting, or post-treatment columns."
                    ),
                    details={"cutoff": cutoff, "bandwidth": h, "jumped_covariates": jumped},
                )
            )

    # 3. Local linear RDD estimate vs global naive difference
    if spec.kind is MetricKind.RATIO:
        assert spec.numerator and spec.denominator
        num_v = df_v[spec.numerator].to_numpy(dtype=float)
        den_v = df_v[spec.denominator].to_numpy(dtype=float)
        y_v = np.where(den_v > EPS, num_v / np.where(den_v > EPS, den_v, 1.0), np.nan)
    else:
        assert spec.metric is not None
        y_v = df_v[spec.metric].to_numpy(dtype=float)

    fin_y = np.isfinite(y_v)
    res_y = _local_linear_rdd(r[fin_y], y_v[fin_y], cutoff=cutoff, bandwidth=h) if int(fin_y.sum()) >= 30 else None
    if res_y is not None:
        tau_rdd, se_rdd, p_rdd = res_y
        sign_flip = (
            abs(overall.abs_diff) > EPS
            and abs(tau_rdd) > EPS
            and np.sign(overall.abs_diff) != np.sign(tau_rdd)
            and (overall.p_value < alpha or p_rdd < alpha)
        )
        if sign_flip:
            findings.append(
                Finding(
                    code="RDD_GLOBAL_VS_LOCAL_FLIP",
                    check="rdd",
                    severity=Severity.WARNING,
                    dimension=running_var,
                    summary=(
                        f"Global naive group diff ({overall.abs_diff:+.4g}, p={overall.p_value:.3g}) reverses sign "
                        f"relative to local linear RDD at cutoff {cutoff} ({tau_rdd:+.4g}, SE={se_rdd:.4g}, p={p_rdd:.3g})."
                    ),
                    next_question=(
                        "Do not compare units far from the cutoff; use local RDD bandwidth sensitivity checks."
                    ),
                    details={
                        "cutoff": cutoff,
                        "bandwidth": h,
                        "local_rdd_effect": tau_rdd,
                        "local_rdd_se": se_rdd,
                        "local_rdd_p": p_rdd,
                        "global_diff": overall.abs_diff,
                    },
                )
            )
        elif not findings:
            findings.append(
                Finding(
                    code="RDD_LOCAL_SUMMARY",
                    check="rdd",
                    severity=Severity.INFO,
                    dimension=running_var,
                    summary=(
                        f"RDD cutoff diagnostics passed around {cutoff} (+/-{h:.4g}): "
                        f"local linear effect={tau_rdd:+.4g} (SE={se_rdd:.4g}, p={p_rdd:.3g})."
                    ),
                    details={
                        "cutoff": cutoff,
                        "bandwidth": h,
                        "local_rdd_effect": tau_rdd,
                        "local_rdd_se": se_rdd,
                        "local_rdd_p": p_rdd,
                    },
                )
            )

    return findings
