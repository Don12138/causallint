"""Multiple hypothesis testing (BH-FDR) across subgroup breakdowns and Bad Control reminder."""

from __future__ import annotations

from causallint.stats import bh_fdr
from causallint.types import (
    Finding,
    MixShiftBreakdown,
    OverallEffect,
    Severity,
    StratumRow,
)


def run_multiplicity_and_bad_control_checks(
    breakdowns: list[MixShiftBreakdown],
    existing_findings: list[Finding],
    overall: OverallEffect,
    post_treatment: list[str] | None = None,
    alpha: float = 0.05,
) -> list[Finding]:
    """Apply global BH-FDR to all subgroup p-values and warn on flagged post-treatment columns."""
    findings: list[Finding] = []
    post_list = list(post_treatment or [])

    # 1. Collect all valid stratum p-values across all dimensions
    entries: list[tuple[str, StratumRow]] = []
    for bd in breakdowns:
        for row in bd.strata:
            if not row.is_merged_other and not row.is_zero_support and row.p_value is not None:
                entries.append((bd.dimension, row))

    if entries:
        q_vals = bh_fdr([row.p_value for _, row in entries if row.p_value is not None])
        for (_, row), q in zip(entries, q_vals, strict=True):
            row.q_value = q

        raw_sig = [(dim, r) for dim, r in entries if r.p_value is not None and r.p_value < alpha]
        noise_subgroups = [
            (dim, r)
            for dim, r in raw_sig
            if r.q_value is not None and r.q_value >= alpha
        ]

        if noise_subgroups:
            examples = [
                {
                    "dimension": dim,
                    "stratum": r.stratum,
                    "abs_diff": r.abs_diff,
                    "p_value": r.p_value,
                    "q_value": r.q_value,
                }
                for dim, r in sorted(noise_subgroups, key=lambda x: x[1].p_value or 1.0)[:5]
            ]
            example_str = ", ".join(
                f"{e['dimension']}={e['stratum']} (p={e['p_value']:.3g}, q={e['q_value']:.2f})"
                for e in examples[:3]
            )
            if overall.p_value >= alpha:
                # 1-2 raw hits out of auto-sliced subgroups are expected under null; emit INFO so clean
                # experiments stay LOOKS_SOUND while still guarding against cherry-picking. Escalate to
                # WARNING when >=3 spurious subgroup hits appear across wider slicing.
                sev = Severity.WARNING if len(noise_subgroups) >= 3 else Severity.INFO
                findings.append(
                    Finding(
                        code="FDR_NOISE_SUBGROUPS",
                        check="multiplicity",
                        severity=sev,
                        dimension=None,
                        summary=(
                            f"Subgroup fishing risk: overall effect is not significant (p={overall.p_value:.3g}), "
                            f"and {len(noise_subgroups)} of {len(entries)} subgroup tests look raw-significant "
                            f"(p<{alpha}) but fail BH-FDR correction (q>={alpha}), e.g. {example_str}."
                        ),
                        next_question=(
                            "Were these subgroups pre-registered before looking at the data, or discovered via "
                            "post-hoc slicing? Treat unadjusted subgroup hits as hypotheses to replicate, not findings."
                        ),
                        details={
                            "total_subgroups_tested": len(entries),
                            "raw_significant_count": len(raw_sig),
                            "fdr_failed_count": len(noise_subgroups),
                            "examples": examples,
                        },
                    )
                )
            elif len(noise_subgroups) >= 2:
                findings.append(
                    Finding(
                        code="FDR_SUBGROUP_CAUTION",
                        check="multiplicity",
                        severity=Severity.INFO,
                        dimension=None,
                        summary=(
                            f"{len(noise_subgroups)} of {len(entries)} subgroup tests have raw p<{alpha} "
                            f"but BH-FDR q>={alpha} (overall effect itself is significant at p={overall.p_value:.3g}). "
                            "Do not over-interpret subgroup differences without interaction testing."
                        ),
                        next_question=(
                            "Are you claiming heterogeneous treatment effects across subgroups? "
                            "Small strata failing FDR may reflect low power rather than a distinct subgroup effect."
                        ),
                        details={
                            "total_subgroups_tested": len(entries),
                            "raw_significant_count": len(raw_sig),
                            "fdr_failed_count": len(noise_subgroups),
                            "examples": examples,
                        },
                    )
                )

    # 2. Explicit Bad Control / Post-treatment reminder
    if post_list:
        finding_dims = {f.dimension for f in existing_findings if f.dimension}
        triggered_post = [c for c in post_list if c in finding_dims]
        findings.append(
            Finding(
                code="BAD_CONTROL_RISK",
                check="multiplicity",
                severity=Severity.WARNING if triggered_post else Severity.INFO,
                dimension=", ".join(post_list),
                summary=(
                    f"Post-treatment column(s) marked by user ({', '.join(post_list)}): "
                    "excluded from baseline confounder/overlap stratification to prevent Bad Control / Collider bias."
                ),
                next_question=(
                    "Do not filter, match, or stratify the main causal estimate on post-treatment variables; "
                    "treat them as secondary outcomes or run formal mediation analysis."
                ),
                details={"post_treatment_columns": post_list, "triggered_in_other_checks": triggered_post},
            )
        )

    return findings
