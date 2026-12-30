"""Shared assertions and lightweight utilities for the 20-problem test suite."""

from __future__ import annotations

import json
from pathlib import Path

from causallint.types import Finding, LintReport, Severity


def _reject_json_constant(token: str) -> None:
    raise AssertionError(f"Non-standard JSON constant emitted: {token}")


def finding_codes(report: LintReport) -> set[str]:
    return {f.code for f in report.findings}


def findings_by_code(report: LintReport, code: str) -> list[Finding]:
    return [f for f in report.findings if f.code == code]


def assert_strict_report_invariants(report: LintReport) -> dict:
    """Verify strict RFC 8259 JSON serialization, formatters, and exact Kitagawa identity."""
    raw_json = report.to_json()
    parsed = json.loads(raw_json, parse_constant=_reject_json_constant)
    assert parsed["verdict"] == report.verdict
    assert parsed["mode"] in ("ab", "observational")
    assert isinstance(parsed["findings"], list)
    assert isinstance(parsed["passed_checks"], list)
    assert isinstance(parsed["skipped_checks"], list)
    assert isinstance(parsed["interpretation_guardrails"], list)
    assert len(parsed["interpretation_guardrails"]) >= 2

    # Formatters must never crash
    txt_compact = report.to_text(verbose=False)
    txt_verbose = report.to_text(verbose=True)
    md = report.to_markdown()
    assert report.verdict in txt_compact
    assert report.verdict in txt_verbose
    assert report.verdict in md

    # Exact Kitagawa additivity across all breakdowns
    for bd in report.mix_shifts:
        err = abs((bd.rate_effect + bd.mix_effect + bd.support_gap_effect) - bd.total_delta)
        assert err < 1e-8, f"Kitagawa identity error {err} on dimension '{bd.dimension}'"

    # Severity / verdict consistency
    has_crit = any(f.severity is Severity.CRITICAL for f in report.findings)
    has_warn = any(f.severity is Severity.WARNING for f in report.findings)
    if has_crit:
        assert report.verdict == "DO_NOT_TRUST_YET"
        assert report.has_critical
    elif has_warn:
        assert report.verdict == "PROCEED_WITH_CAUTION"
        assert not report.has_critical
    else:
        assert report.verdict == "LOOKS_SOUND"
        assert not report.has_critical

    return parsed


def write_csv_tmp(df, tmp_path: Path, name: str = "data.csv", sep: str = ",", encoding: str = "utf-8", bom: bool = False) -> Path:
    path = tmp_path / name
    text = df.to_csv(index=False, sep=sep)
    if bom:
        path.write_bytes(("\ufeff" + text).encode("utf-8"))
    else:
        path.write_bytes(text.encode(encoding))
    return path
