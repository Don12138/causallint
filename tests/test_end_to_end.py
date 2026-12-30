"""End-to-end determinism, JSON schema, and dirty-file integration tests."""

from __future__ import annotations

import json
from pathlib import Path

from causallint import check
from tests.fixtures import make_simpson_mean_trap


def test_end_to_end_determinism_and_json_contract() -> None:
    df = make_simpson_mean_trap()
    r1 = check(df, group="variant", metric="converted", mode="ab", seed=42)
    r2 = check(df, group="variant", metric="converted", mode="ab", seed=42)
    j1 = r1.to_json()
    j2 = r2.to_json()
    assert j1 == j2

    parsed = json.loads(j1)
    for key in (
        "verdict",
        "mode",
        "metric_spec",
        "overall",
        "findings",
        "mix_shifts",
        "passed_checks",
        "skipped_checks",
        "warnings_meta",
        "interpretation_guardrails",
    ):
        assert key in parsed


def test_dirty_csv_with_percent_and_commas_end_to_end(tmp_path: Path) -> None:
    p = tmp_path / "dirty.csv"
    lines = ["variant;region;rate_str"]
    for _ in range(40):
        lines.append("control;north;10.0%")
        lines.append("treatment;north;15.0%")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = check(p, group="variant", metric="rate_str", mode="ab")
    assert abs(report.overall.control_value - 0.10) < 1e-9
    assert abs(report.overall.treatment_value - 0.15) < 1e-9
    assert any("percentage" in w.lower() for w in report.warnings_meta)
    assert any(";" in w for w in report.warnings_meta)
