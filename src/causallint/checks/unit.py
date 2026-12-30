"""Unit-level integrity: cross-group flickering/contamination and pseudo-replication check."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causallint.stats import EPS, evaluate_metric
from causallint.types import Finding, MetricKind, MetricSpec, OverallEffect, Severity


def _estimate_icc(df: pd.DataFrame, unit_col: str, metric_col: str) -> tuple[float | None, float | None]:
    """One-way random-effects ANOVA estimate of Intra-Cluster Correlation (ICC) and effective N."""
    valid = df[[unit_col, metric_col]].dropna()
    if len(valid) < 20:
        return None, None
    grp = valid.groupby(unit_col, observed=True)[metric_col]
    counts = grp.size().to_numpy(dtype=float)
    k = len(counts)
    n_tot = float(np.sum(counts))
    if k < 4 or n_tot <= k:
        return None, None
    means = grp.mean().to_numpy(dtype=float)
    grand_mean = float(valid[metric_col].mean())
    ss_between = float(np.sum(counts * (means - grand_mean) ** 2))
    # Within-group sum of squares
    unit_mean_series = valid[unit_col].map(dict(zip(grp.groups.keys(), means, strict=True)))
    ss_within = float(np.sum((valid[metric_col].to_numpy(dtype=float) - unit_mean_series.to_numpy(dtype=float)) ** 2))
    ms_between = ss_between / max(k - 1, 1)
    ms_within = ss_within / max(n_tot - k, 1)
    # Effective cluster size n0 (Kish / Snedecor-Cochran)
    n0 = (n_tot - float(np.sum(counts**2)) / n_tot) / max(k - 1, 1)
    if n0 <= EPS:
        return None, None
    var_between = max((ms_between - ms_within) / n0, 0.0)
    denom = var_between + ms_within
    if denom <= EPS:
        return 0.0, n_tot
    icc = float(np.clip(var_between / denom, 0.0, 1.0))
    m_bar = n_tot / k
    deff = 1.0 + max(m_bar - 1.0, 0.0) * icc
    n_eff = float(n_tot / max(deff, 1.0))
    return icc, n_eff


def run_unit_checks(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    spec: MetricSpec,
    overall: OverallEffect,
    alpha: float = 0.05,
) -> list[Finding]:
    """Check cross-group unit contamination (flickering) and clustered vs naive SE inflation."""
    if not spec.unit:
        return []

    findings: list[Finding] = []
    u_col = spec.unit
    units_c = set(df_c[u_col].dropna().unique())
    units_t = set(df_t[u_col].dropna().unique())
    overlap = units_c & units_t
    total_unique = len(units_c | units_t)

    # 1. Cross-group unit contamination (flickering)
    if overlap and total_unique > 0:
        overlap_share = len(overlap) / total_unique
        sev = (
            Severity.CRITICAL
            if (overlap_share >= 0.01 or (len(overlap) >= 5 and overlap_share >= 0.005))
            else Severity.WARNING
        )
        findings.append(
            Finding(
                code="UNIT_FLICKERING",
                check="unit",
                severity=sev,
                dimension=u_col,
                summary=(
                    f"Cross-group unit contamination on '{u_col}': {len(overlap)} unique entities "
                    f"({overlap_share * 100:.2f}% of {total_unique}) appear in BOTH control and treatment."
                ),
                next_question=(
                    "Why did the same entity receive both control and treatment? Check bucketing stability, "
                    "logged-out/logged-in ID merges, or spillover (SUTVA violation)."
                ),
                details={
                    "unit_column": u_col,
                    "overlapping_units": len(overlap),
                    "total_unique_units": total_unique,
                    "overlap_share": overlap_share,
                },
            )
        )

    # 2. Pseudo-replication (repeated rows per unit inflating naive significance) + ICC
    n_rows_total = overall.n_control + overall.n_treatment
    n_units_total = (overall.n_units_control or len(units_c)) + (overall.n_units_treatment or len(units_t))
    if n_units_total > 0 and n_rows_total > int(1.1 * n_units_total):
        naive = evaluate_metric(df_c, df_t, spec, alpha=alpha, ignore_unit=True)
        se_ratio = (
            overall.se / naive.se
            if (np.isfinite(overall.se) and np.isfinite(naive.se) and naive.se > EPS)
            else 1.0
        )
        icc: float | None = None
        n_eff: float | None = None
        if spec.kind is not MetricKind.RATIO and spec.metric is not None:
            combined = pd.concat([df_c[[u_col, spec.metric]], df_t[[u_col, spec.metric]]], ignore_index=True)
            icc, n_eff = _estimate_icc(combined, u_col, spec.metric)
        flipped_sig = naive.p_value < alpha and overall.p_value >= alpha
        if flipped_sig or se_ratio >= 1.50:
            icc_txt = f", ICC={icc:.2f}, N_eff~{n_eff:.0f}" if (icc is not None and n_eff is not None) else ""
            findings.append(
                Finding(
                    code="PSEUDO_REPLICATION",
                    check="unit",
                    severity=Severity.WARNING,
                    dimension=u_col,
                    summary=(
                        f"Repeated observations per '{u_col}' ({n_rows_total} rows across {n_units_total} units{icc_txt}): "
                        f"naive row-level test gives p={naive.p_value:.3g} (SE={naive.se:.4g}), whereas "
                        f"unit-clustered test gives p={overall.p_value:.3g} (SE={overall.se:.4g}, {se_ratio:.2f}x SE)."
                    ),
                    next_question=(
                        "Always report unit-clustered / Delta Method p-values (already used in Overall above) "
                        "rather than naive row-level tests."
                    ),
                    details={
                        "n_rows": n_rows_total,
                        "n_units": n_units_total,
                        "naive_p_value": naive.p_value,
                        "clustered_p_value": overall.p_value,
                        "naive_se": naive.se,
                        "clustered_se": overall.se,
                        "se_inflation_ratio": se_ratio,
                        "icc": icc,
                        "effective_sample_size": n_eff,
                    },
                )
            )

    return findings
