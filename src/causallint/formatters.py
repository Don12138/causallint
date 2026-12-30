"""Terminal text, Markdown, and zero-arg suggestion formatters."""

from __future__ import annotations

import numpy as np

from causallint.types import ColumnSuggestion, LintReport, Severity


def _fmt_num(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    av = abs(val)
    if av == 0:
        return "0"
    if av >= 1000:
        return f"{val:,.2f}"
    if av >= 1:
        return f"{val:.4g}"
    return f"{val:.4f}"


def _fmt_p(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "N/A"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def format_text(report: LintReport, verbose: bool = False) -> str:
    """Render concise 5-10 line verdict by default, or full stratified details with --verbose."""
    ov = report.overall
    rel_part = f" ({ov.rel_diff * 100:+.1f}%)" if ov.rel_diff is not None and np.isfinite(ov.rel_diff) else ""
    unit_part = (
        f", units={ov.n_units_control}/{ov.n_units_treatment}"
        if ov.n_units_control is not None and ov.n_units_treatment is not None
        else ""
    )

    lines: list[str] = [
        f"VERDICT: {report.verdict}  [mode={report.mode}, metric={report.metric_spec.label}]",
        (
            f"Overall ({ov.control_label} -> {ov.treatment_label}): "
            f"{_fmt_num(ov.control_value)} -> {_fmt_num(ov.treatment_value)} "
            f"(diff={ov.abs_diff:+.4g}{rel_part}, p={_fmt_p(ov.p_value)}, "
            f"95% CI=[{_fmt_num(ov.ci_low)}, {_fmt_num(ov.ci_high)}], "
            f"test={ov.test_name}, n={ov.n_control}/{ov.n_treatment}{unit_part})"
        ),
    ]

    actionable = [f for f in report.findings if f.severity in (Severity.CRITICAL, Severity.WARNING)]
    infos = [f for f in report.findings if f.severity is Severity.INFO]

    if not actionable:
        lines.append("Findings: No CRITICAL or WARNING issues detected.")
        if infos:
            for f in infos[:2]:
                lines.append(f"  [INFO] {f.code}: {f.summary}")
    else:
        shown = actionable if verbose else actionable[:4]
        for f in shown:
            lines.append(f"  [{f.severity.value}] {f.code}: {f.summary}")
        if not verbose and len(actionable) > len(shown):
            lines.append(f"  ... +{len(actionable) - len(shown)} more finding(s) (re-run with --verbose or --format json)")

    # Print the single most important next question on default screen
    top_q = next((f.next_question for f in actionable if f.next_question), None)
    if top_q is None and infos:
        top_q = next((f.next_question for f in infos if f.next_question), None)
    if top_q:
        lines.append(f"Next question: {top_q}")

    if not verbose:
        lines.append(
            f"Summary: {len(actionable)} alert(s), {len(report.passed_checks)} check group(s) passed, "
            f"{len(report.skipped_checks)} optional check(s) skipped. Run with --verbose for tables."
        )
        return "\n".join(lines)

    # Verbose details
    if infos:
        lines.append("\nInfo notes:")
        for f in infos:
            lines.append(f"  [INFO] {f.code}: {f.summary}")

    if report.mix_shifts:
        lines.append("\nMix-Shift & Stratified Breakdowns (top dimensions by |mix_effect|):")
        for bd in report.mix_shifts[:5]:
            share_s = f"{bd.mix_share_pct:.1f}%" if bd.mix_share_pct is not None else "N/A"
            lines.append(
                f"  Dimension '{bd.dimension}': total={bd.total_delta:+.4g} = "
                f"rate({bd.rate_effect:+.4g}) + mix({bd.mix_effect:+.4g}, {share_s}) + "
                f"support_gap({bd.support_gap_effect:+.4g})"
            )
            lines.append(
                f"    {'Stratum':<20} {'n_c/n_t':<12} {'w_c->w_t':<15} {'ctrl->trt':<22} {'diff':<10} {'p / q'}"
            )
            for s in bd.strata:
                lbl = s.stratum[:19]
                n_str = f"{s.n_control}/{s.n_treatment}"
                w_str = f"{s.weight_control * 100:.1f}%->{s.weight_treatment * 100:.1f}%"
                v_str = f"{_fmt_num(s.control_value)}->{_fmt_num(s.treatment_value)}"
                d_str = f"{s.abs_diff:+.4g}" if s.abs_diff is not None else "N/A"
                pq_str = f"{_fmt_p(s.p_value)} / {_fmt_p(s.q_value)}"
                lines.append(f"    {lbl:<20} {n_str:<12} {w_str:<15} {v_str:<22} {d_str:<10} {pq_str}")

    if report.passed_checks:
        lines.append(f"\nPassed check groups: {', '.join(report.passed_checks)}")
    if report.skipped_checks:
        lines.append("\nSkipped optional checks:")
        for sk in report.skipped_checks:
            hint = f" ({sk.unlock_hint})" if sk.unlock_hint else ""
            lines.append(f"  - {sk.check}: {sk.reason}{hint}")
    if report.warnings_meta:
        lines.append("\nLoader / metadata notes:")
        for w in report.warnings_meta:
            lines.append(f"  - {w}")

    return "\n".join(lines)


def format_markdown(report: LintReport) -> str:
    """Render a concise Markdown summary suitable for PRs, reports, and AI agent responses."""
    ov = report.overall
    rel_part = f" ({ov.rel_diff * 100:+.1f}%)" if ov.rel_diff is not None and np.isfinite(ov.rel_diff) else ""
    lines = [
        f"### causallint Verdict: `{report.verdict}`",
        "",
        f"- **Mode**: `{report.mode}` | **Metric**: `{report.metric_spec.label}` | **Test**: `{ov.test_name}`",
        (
            f"- **Overall ({ov.control_label} -> {ov.treatment_label})**: "
            f"`{_fmt_num(ov.control_value)}` -> `{_fmt_num(ov.treatment_value)}` "
            f"(diff `{ov.abs_diff:+.4g}`{rel_part}, p=`{_fmt_p(ov.p_value)}`, "
            f"95% CI `[ {_fmt_num(ov.ci_low)}, {_fmt_num(ov.ci_high)} ]`, n=`{ov.n_control}/{ov.n_treatment}`)"
        ),
    ]
    if ov.mde_abs is not None:
        mde_rel_s = f" ({abs(ov.mde_rel) * 100:.1f}%)" if ov.mde_rel is not None else ""
        lines.append(f"- **Power Reference**: 80%-power MDE = `{_fmt_num(ov.mde_abs)}`{mde_rel_s}")

    if report.findings:
        lines.extend(["", "#### Findings", ""])
        for f in report.findings:
            dim_s = f" (`{f.dimension}`)" if f.dimension else ""
            lines.append(f"- **{f.severity.value} `{f.code}`**{dim_s}: {f.summary}")
            if f.next_question:
                lines.append(f"  - *Next question*: {f.next_question}")
    else:
        lines.extend(["", "#### Findings", "", "- No statistical or causal red flags detected across active checks."])

    # Include top mix-shift table if relevant
    flagged_dims = {f.dimension for f in report.findings if f.code in ("SIMPSON_REVERSAL", "PARTIAL_SIMPSON", "MIX_SHIFT_DOMINANT")}
    tables = [bd for bd in report.mix_shifts if bd.dimension in flagged_dims][:2]
    for bd in tables:
        lines.extend(
            [
                "",
                f"#### Stratification Breakdown: `{bd.dimension}`",
                "",
                f"Kitagawa decomposition: total `{bd.total_delta:+.4g}` = rate `{bd.rate_effect:+.4g}` + mix `{bd.mix_effect:+.4g}` + support_gap `{bd.support_gap_effect:+.4g}`.",
                "",
                "| Stratum | n (ctrl/trt) | Weight (ctrl -> trt) | Value (ctrl -> trt) | Diff | p-value | BH q-value |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s in bd.strata:
            d_s = f"{s.abs_diff:+.4g}" if s.abs_diff is not None else "N/A"
            lines.append(
                f"| `{s.stratum}` | {s.n_control}/{s.n_treatment} | "
                f"{s.weight_control * 100:.1f}% -> {s.weight_treatment * 100:.1f}% | "
                f"{_fmt_num(s.control_value)} -> {_fmt_num(s.treatment_value)} | "
                f"{d_s} | {_fmt_p(s.p_value)} | {_fmt_p(s.q_value)} |"
            )

    if report.skipped_checks:
        lines.extend(["", "#### Optional Checks Not Run", ""])
        for sk in report.skipped_checks:
            hint = f" — {sk.unlock_hint}" if sk.unlock_hint else ""
            lines.append(f"- `{sk.check}`: {sk.reason}{hint}")

    return "\n".join(lines)


def format_suggestion(s: ColumnSuggestion, meta_warnings: list[str] | None = None) -> str:
    """Format zero-argument column inference and runnable command suggestions."""
    lines = [
        f"Inspected '{s.source}' ({s.n_rows} rows x {s.n_cols} columns).",
        f"Detected: group={s.group or 'None'}, metric={s.metric or 'None'}"
        + (f", ratio={s.numerator}/{s.denominator}" if s.numerator and s.denominator else "")
        + (f", unit={s.unit}" if s.unit else "")
        + (f", time={s.time_col}" if s.time_col else "")
        + (f", score={s.score_col}" if s.score_col else ""),
    ]
    if s.candidate_dims:
        lines.append(f"Candidate dimensions: {', '.join(s.candidate_dims)}")
    if meta_warnings:
        for w in meta_warnings:
            lines.append(f"Note: {w}")
    for n in s.notes:
        lines.append(f"Note: {n}")
    lines.append("\nSuggested command(s):")
    for cmd in s.commands:
        lines.append(f"  {cmd}")
    return "\n".join(lines)
