"""Full-dimension Simpson's Paradox detector (mean, binary, and ratio metrics)."""

from __future__ import annotations

import numpy as np

from causallint.stats import EPS
from causallint.types import Finding, MixShiftBreakdown, OverallEffect, Severity


def run_simpson_check(
    breakdowns: list[MixShiftBreakdown],
    overall: OverallEffect,
    min_stratum_n: int = 10,
) -> list[Finding]:
    """Detect exact and partial Simpson's reversals across all stratified dimensions."""
    findings: list[Finding] = []
    se_ref = overall.se if np.isfinite(overall.se) and overall.se > EPS else 0.0

    for bd in breakdowns:
        valid_strata = [
            s
            for s in bd.strata
            if not s.is_merged_other
            and not s.is_zero_support
            and s.abs_diff is not None
            and s.n_control >= min_stratum_n
            and s.n_treatment >= min_stratum_n
        ]
        if len(valid_strata) < 2:
            continue

        total_sign = float(np.sign(bd.total_delta))
        if total_sign == 0.0:
            continue

        # Guard against flagging tiny noise fluctuations around zero
        overall_meaningful = (
            overall.p_value < 0.10
            or (se_ref > 0 and abs(bd.total_delta) > 0.5 * se_ref and abs(bd.rate_effect) > se_ref)
            or (se_ref == 0 and abs(bd.total_delta) > EPS)
        )
        if not overall_meaningful:
            continue

        strata_weights = [0.5 * (s.weight_control + s.weight_treatment) for s in valid_strata]
        total_valid_weight = sum(strata_weights)
        if total_valid_weight <= EPS:
            continue

        opposing = [
            (s, w)
            for s, w in zip(valid_strata, strata_weights, strict=True)
            if s.abs_diff is not None and abs(s.abs_diff) > EPS and np.sign(s.abs_diff) == -total_sign
        ]
        opposing_weight_share = sum(w for _, w in opposing) / total_valid_weight
        all_oppose = len(opposing) == len(valid_strata)
        rate_flips = abs(bd.rate_effect) > EPS and np.sign(bd.rate_effect) == -total_sign

        if all_oppose and rate_flips:
            strata_summary = ", ".join(
                f"{s.stratum}: {s.abs_diff:+.4g}" for s in valid_strata[:5] if s.abs_diff is not None
            )
            findings.append(
                Finding(
                    code="SIMPSON_REVERSAL",
                    check="simpson",
                    severity=Severity.CRITICAL,
                    dimension=bd.dimension,
                    summary=(
                        f"Simpson's reversal along '{bd.dimension}': overall moves {bd.total_delta:+.4g}, "
                        f"but ALL {len(valid_strata)} valid strata move in the opposite direction "
                        f"({strata_summary}; within-stratum rate effect = {bd.rate_effect:+.4g})."
                    ),
                    next_question=(
                        f"Was '{bd.dimension}' determined BEFORE the treatment/change (confounder -> trust strata) "
                        f"or affected BY it (mediator/collider -> do not stratify blindly)?"
                    ),
                    remediation=(
                        f"Inspect stratum weights and rates for '{bd.dimension}' with --verbose and verify "
                        "temporal ordering before reporting the overall number."
                    ),
                    details={
                        "total_delta": bd.total_delta,
                        "rate_effect": bd.rate_effect,
                        "mix_effect": bd.mix_effect,
                        "n_valid_strata": len(valid_strata),
                        "opposing_weight_share": opposing_weight_share,
                        "strata": [
                            {
                                "stratum": s.stratum,
                                "n_control": s.n_control,
                                "n_treatment": s.n_treatment,
                                "control_value": s.control_value,
                                "treatment_value": s.treatment_value,
                                "abs_diff": s.abs_diff,
                                "weight_control": s.weight_control,
                                "weight_treatment": s.weight_treatment,
                            }
                            for s in valid_strata
                        ],
                    },
                )
            )
        elif (opposing_weight_share >= 0.70 and rate_flips) or (
            rate_flips and se_ref > 0 and abs(bd.rate_effect) > 1.5 * se_ref
        ):
            findings.append(
                Finding(
                    code="PARTIAL_SIMPSON",
                    check="simpson",
                    severity=Severity.WARNING,
                    dimension=bd.dimension,
                    summary=(
                        f"Partial Simpson's reversal along '{bd.dimension}': overall is {bd.total_delta:+.4g}, "
                        f"but {opposing_weight_share * 100:.0f}% of stratum weight reverses sign "
                        f"(weighted within-stratum effect = {bd.rate_effect:+.4g})."
                    ),
                    next_question=(
                        f"Check whether '{bd.dimension}' is a pre-treatment confounder driving an imbalanced mix "
                        "between control and treatment."
                    ),
                    details={
                        "total_delta": bd.total_delta,
                        "rate_effect": bd.rate_effect,
                        "mix_effect": bd.mix_effect,
                        "opposing_weight_share": opposing_weight_share,
                        "n_opposing_strata": len(opposing),
                        "n_valid_strata": len(valid_strata),
                    },
                )
            )

    return findings
