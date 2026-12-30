"""Weak instrument (effective first-stage F) and imperfect compliance (ITT vs LATE / 2SLS) probe."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from causallint.stats import EPS
from causallint.types import Finding, MetricKind, MetricSpec, Severity


def _hc1_simple_ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Simple OLS y = a + b*x with HC1 robust SE; returns (slope, se_hc1, F_eff)."""
    n = len(x)
    xc = x - float(np.mean(x))
    sxx = float(np.dot(xc, xc))
    if n < 4 or sxx <= EPS:
        return 0.0, float("nan"), 0.0
    yc = y - float(np.mean(y))
    slope = float(np.dot(xc, yc) / sxx)
    intercept = float(np.mean(y) - slope * np.mean(x))
    resid = y - (intercept + slope * x)
    var_hc1 = (n / max(n - 2, 1)) * float(np.sum((xc**2) * (resid**2))) / (sxx**2)
    se_hc1 = math.sqrt(max(var_hc1, 0.0))
    f_eff = (slope / se_hc1) ** 2 if se_hc1 > EPS else (1e12 if abs(slope) > EPS else 0.0)
    return slope, se_hc1, float(f_eff)


def run_iv_and_compliance_check(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    spec: MetricSpec,
    *,
    received_col: str | None = None,
    instrument_col: str | None = None,
    alpha: float = 0.05,
) -> list[Finding]:
    """Check first-stage instrument strength (effective F), compliance dilution, and 2SLS LATE."""
    if not received_col and not instrument_col:
        return []

    df_all = pd.concat([df_c, df_t], ignore_index=True)
    g_arr = np.concatenate([np.zeros(len(df_c), dtype=float), np.ones(len(df_t), dtype=float)])

    if spec.kind is MetricKind.RATIO:
        assert spec.numerator and spec.denominator
        num_s = df_all[spec.numerator].to_numpy(dtype=float)
        den_s = df_all[spec.denominator].to_numpy(dtype=float)
        y_arr = np.where(den_s > EPS, num_s / np.where(den_s > EPS, den_s, 1.0), np.nan)
    else:
        assert spec.metric is not None
        y_arr = df_all[spec.metric].to_numpy(dtype=float)

    if received_col is not None:
        # RCT non-compliance mode: --group is randomized assignment Z, --received is actual receipt D
        z_arr = g_arr
        d_arr = df_all[received_col].to_numpy(dtype=float)
        role_col = received_col
        mode_tag = "compliance"
    else:
        # Observational IV mode: --instrument is Z, --group is endogenous treatment D
        assert instrument_col is not None
        z_arr = df_all[instrument_col].to_numpy(dtype=float)
        d_arr = g_arr
        role_col = instrument_col
        mode_tag = "iv"

    valid = np.isfinite(z_arr) & np.isfinite(d_arr) & np.isfinite(y_arr)
    z = z_arr[valid]
    d = d_arr[valid]
    y = y_arr[valid]
    n = len(y)
    if n < 20 or float(np.std(z)) <= EPS or float(np.std(d)) <= EPS:
        return [
            Finding(
                code="WEAK_INSTRUMENT",
                check="iv_compliance",
                severity=Severity.CRITICAL,
                dimension=role_col,
                summary=(
                    f"Instrument/receipt column '{role_col}' has zero variance or fewer than 20 valid rows "
                    f"(n={n}); IV / LATE identification is impossible."
                ),
                next_question=f"Verify coding and variation of '{role_col}'.",
                details={"column": role_col, "n": n, "effective_f": 0.0},
            )
        ]

    # First stage: D ~ Z
    pi1, se_pi1, f_eff = _hc1_simple_ols(z, d)
    # Reduced form (ITT): Y ~ Z
    gamma1, se_gamma1, _ = _hc1_simple_ols(z, y)

    # 2SLS / Wald LATE + HC1 SE
    late: float | None = None
    se_late: float | None = None
    p_late: float | None = None
    if abs(pi1) > EPS:
        late = float(gamma1 / pi1)
        alpha_iv = float(np.mean(y) - late * np.mean(d))
        e_iv = y - (alpha_iv + late * d)
        zc = z - float(np.mean(z))
        dc = d - float(np.mean(d))
        denom = float(np.dot(zc, dc))
        if abs(denom) > EPS:
            var_late = (n / max(n - 2, 1)) * float(np.sum((zc**2) * (e_iv**2))) / (denom**2)
            se_late = math.sqrt(max(var_late, 0.0))
            p_late = float(2.0 * stats.norm.sf(abs(late) / se_late)) if se_late > EPS else (1.0 if abs(late) <= EPS else 0.0)

    # Compliance decomposition when both Z and D are binary {0, 1}
    z_bin = set(np.unique(z)).issubset({0.0, 1.0})
    d_bin = set(np.unique(d)).issubset({0.0, 1.0})
    never_takers: float | None = None
    always_takers: float | None = None
    if z_bin and d_bin:
        d_z0 = d[z == 0.0]
        d_z1 = d[z == 1.0]
        if len(d_z0) > 0 and len(d_z1) > 0:
            always_takers = float(np.mean(d_z0))
            never_takers = float(1.0 - np.mean(d_z1))

    details = {
        "mode": mode_tag,
        "column": role_col,
        "n": n,
        "first_stage_slope": pi1,
        "first_stage_se": se_pi1,
        "effective_f": f_eff,
        "itt_reduced_form": gamma1,
        "itt_se": se_gamma1,
        "late_2sls": late,
        "late_se": se_late,
        "late_p_value": p_late,
        "always_taker_share": always_takers,
        "never_taker_share": never_takers,
        "lee_tf_104_passed": f_eff >= 104.7,
    }

    findings: list[Finding] = []
    if f_eff < 10.0:
        findings.append(
            Finding(
                code="WEAK_INSTRUMENT",
                check="iv_compliance",
                severity=Severity.CRITICAL,
                dimension=role_col,
                summary=(
                    f"Severe weak instrument on '{role_col}': robust first-stage F={f_eff:.2f} (< 10 Stock-Yogo cutoff; "
                    f"first-stage slope={pi1:+.4g}). 2SLS/LATE estimates are heavily biased toward OLS with invalid CIs."
                ),
                next_question=(
                    "Do not report standard 2SLS confidence intervals with F < 10. Use Anderson-Rubin weak-IV-robust "
                    "inference or find a stronger instrument."
                ),
                details=details,
            )
        )
    elif f_eff < 23.1:
        findings.append(
            Finding(
                code="WEAK_INSTRUMENT",
                check="iv_compliance",
                severity=Severity.WARNING,
                dimension=role_col,
                summary=(
                    f"Borderline weak instrument on '{role_col}': robust effective F={f_eff:.2f} "
                    "(< 23.1 Montiel Olea-Pflueger threshold; < 104.7 Lee et al. tF cutoff). "
                    "Standard 2SLS standard errors may understate true uncertainty."
                ),
                next_question="Apply tF-adjusted critical values or Anderson-Rubin confidence sets.",
                details=details,
            )
        )

    if z_bin and d_bin and abs(pi1) < 0.70:
        late_txt = f"{late:+.4g} (SE={se_late:.4g})" if (late is not None and se_late is not None) else "N/A"
        findings.append(
            Finding(
                code="NONCOMPLIANCE_DILUTION",
                check="iv_compliance",
                severity=Severity.WARNING,
                dimension=role_col,
                summary=(
                    f"Substantial treatment noncompliance on '{role_col}': complier share={pi1 * 100:.1f}% "
                    f"(never-takers={never_takers * 100:.1f}%, always-takers={always_takers * 100:.1f}%). "
                    f"ITT={gamma1:+.4g} is diluted relative to 2SLS LATE={late_txt}."
                ),
                next_question=(
                    "Confirm whether you need the policy-level Intent-to-Treat (ITT) effect or the Complier LATE, "
                    "and verify the exclusion restriction holds."
                ),
                details=details,
            )
        )

    if not findings and late is not None and se_late is not None and p_late is not None:
        findings.append(
            Finding(
                code="IV_ESTIMATE_SUMMARY",
                check="iv_compliance",
                severity=Severity.INFO,
                dimension=role_col,
                summary=(
                    f"Strong first stage on '{role_col}' (effective F={f_eff:.1f}, compliance/slope={pi1:+.3g}): "
                    f"ITT={gamma1:+.4g}, 2SLS LATE={late:+.4g} (SE={se_late:.4g}, p={p_late:.3g})."
                ),
                next_question=(
                    "First-stage strength alone does not test the exclusion restriction; verify the instrument affects "
                    "the outcome ONLY through treatment receipt."
                ),
                details=details,
            )
        )

    return findings
