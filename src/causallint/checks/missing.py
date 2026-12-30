"""Differential missingness / attrition detector."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causallint.stats import two_proportion_z_test
from causallint.types import Finding, MetricKind, MetricSpec, Severity


def run_missingness_check(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    spec: MetricSpec,
) -> list[Finding]:
    """Detect asymmetric missingness (differential attrition) in target metric columns."""
    cols = [spec.numerator, spec.denominator] if spec.kind is MetricKind.RATIO else [spec.metric]
    cols_clean = [c for c in cols if c is not None]
    findings: list[Finding] = []

    for col in cols_clean:
        miss_c = df_c[col].isna().to_numpy(dtype=float)
        miss_t = df_t[col].isna().to_numpy(dtype=float)
        rate_c = float(np.mean(miss_c)) if len(miss_c) > 0 else 0.0
        rate_t = float(np.mean(miss_t)) if len(miss_t) > 0 else 0.0
        diff = abs(rate_t - rate_c)
        overall_miss = float((np.sum(miss_c) + np.sum(miss_t)) / max(len(miss_c) + len(miss_t), 1))

        if len(miss_c) >= 10 and len(miss_t) >= 10:
            res = two_proportion_z_test(miss_c, miss_t)
            if res.p_value < 0.01 and diff >= 0.05:
                findings.append(
                    Finding(
                        code="DIFF_MISSINGNESS",
                        check="missing",
                        severity=Severity.CRITICAL,
                        dimension=col,
                        summary=(
                            f"Severe differential missingness in '{col}': {rate_c * 100:.1f}% missing in control "
                            f"vs {rate_t * 100:.1f}% in treatment (diff={diff * 100:.1f} pp, p={res.p_value:.2e})."
                        ),
                        next_question=(
                            f"Why is '{col}' missing at very different rates between arms? "
                            "Check selective attrition, instrumentation bugs, or survivorship bias."
                        ),
                        details={
                            "column": col,
                            "missing_rate_control": rate_c,
                            "missing_rate_treatment": rate_t,
                            "abs_diff": diff,
                            "p_value": res.p_value,
                        },
                    )
                )
                continue
            if res.p_value < 0.01 and diff >= 0.01:
                findings.append(
                    Finding(
                        code="DIFF_MISSINGNESS",
                        check="missing",
                        severity=Severity.WARNING,
                        dimension=col,
                        summary=(
                            f"Differential missingness in '{col}': {rate_c * 100:.1f}% missing in control "
                            f"vs {rate_t * 100:.1f}% in treatment (diff={diff * 100:.1f} pp, p={res.p_value:.4g})."
                        ),
                        next_question=f"Verify whether missing '{col}' values are Missing At Random or tied to treatment.",
                        details={
                            "column": col,
                            "missing_rate_control": rate_c,
                            "missing_rate_treatment": rate_t,
                            "abs_diff": diff,
                            "p_value": res.p_value,
                        },
                    )
                )
                continue

        if overall_miss >= 0.20:
            findings.append(
                Finding(
                    code="HIGH_MISSINGNESS",
                    check="missing",
                    severity=Severity.WARNING,
                    dimension=col,
                    summary=f"High overall missingness in '{col}': {overall_miss * 100:.1f}% of rows are NaN.",
                    next_question=f"Confirm whether dropping {overall_miss * 100:.1f}% missing rows introduces selection bias.",
                    details={"column": col, "overall_missing_rate": overall_miss},
                )
            )

    return findings
