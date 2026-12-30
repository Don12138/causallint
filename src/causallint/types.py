"""Strong data contracts and exception types for causallint."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    PASS = "PASS"
    INFO = "INFO"


class MetricKind(str, Enum):
    CONTINUOUS = "continuous"
    BINARY = "binary"
    RATIO = "ratio"


class AnalysisMode(str, Enum):
    AUTO = "auto"
    AB = "ab"
    OBSERVATIONAL = "observational"


class CausalLintError(Exception):
    """Base controlled error carrying an actionable remediation hint."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class ParseHintError(CausalLintError):
    """Raised when an input file cannot be parsed into a usable multi-column table."""

    def __init__(
        self,
        message: str,
        preview_lines: list[str] | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message, hint=hint)
        self.preview_lines = preview_lines or []


class InputValidationError(CausalLintError):
    """Raised when requested columns, groups, or flags cannot be resolved cleanly."""

    def __init__(
        self,
        message: str,
        hint: str | None = None,
        available_columns: list[str] | None = None,
    ) -> None:
        super().__init__(message, hint=hint)
        self.available_columns = available_columns or []


@dataclass(frozen=True)
class MetricSpec:
    kind: MetricKind
    metric: str | None = None
    numerator: str | None = None
    denominator: str | None = None
    unit: str | None = None

    @property
    def label(self) -> str:
        if self.kind is MetricKind.RATIO and self.numerator and self.denominator:
            base = f"{self.numerator}/{self.denominator}"
        else:
            base = self.metric or "metric"
        if self.unit:
            return f"{base} (unit={self.unit})"
        return base


@dataclass(frozen=True)
class CheckConfig:
    group: str
    control: str | None = None
    treatment: str | None = None
    dims: list[str] | None = None
    mode: AnalysisMode = AnalysisMode.AUTO
    expected_ratio: float | None = None
    post_treatment: list[str] = field(default_factory=list)
    pre_metric: str | None = None
    time_col: str | None = None
    event_time: str | None = None
    score_col: str | None = None
    received_col: str | None = None
    instrument_col: str | None = None
    running_var: str | None = None
    cutoff: float | None = None
    cohort_time_col: str | None = None
    followup_time_col: str | None = None
    exposure_time_col: str | None = None
    reliability: float | None = None
    proxy_col: str | None = None
    min_stratum_n: int = 10
    alpha: float = 0.05
    seed: int = 42
    n_permutations: int = 200


@dataclass
class OverallEffect:
    control_label: str
    treatment_label: str
    n_control: int
    n_treatment: int
    control_value: float
    treatment_value: float
    abs_diff: float
    rel_diff: float | None
    se: float
    p_value: float
    ci_low: float
    ci_high: float
    test_name: str
    robust_p_value: float | None = None
    n_units_control: int | None = None
    n_units_treatment: int | None = None
    mde_abs: float | None = None
    mde_rel: float | None = None


@dataclass
class StratumRow:
    stratum: str
    n_control: int
    n_treatment: int
    weight_control: float
    weight_treatment: float
    control_value: float | None
    treatment_value: float | None
    abs_diff: float | None
    p_value: float | None = None
    q_value: float | None = None
    is_merged_other: bool = False
    is_zero_support: bool = False


@dataclass
class MixShiftBreakdown:
    dimension: str
    total_delta: float
    rate_effect: float
    mix_effect: float
    support_gap_effect: float
    mix_share_pct: float | None
    standardized_diff: float | None
    attenuation_pct: float | None
    strata: list[StratumRow] = field(default_factory=list)


@dataclass
class Finding:
    code: str
    check: str
    severity: Severity
    dimension: str | None
    summary: str
    next_question: str | None = None
    remediation: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class SkippedCheck:
    check: str
    reason: str
    unlock_hint: str | None = None


@dataclass
class ColumnSuggestion:
    source: str
    n_rows: int
    n_cols: int
    group: str | None
    metric: str | None
    numerator: str | None
    denominator: str | None
    unit: str | None
    time_col: str | None
    score_col: str | None
    candidate_dims: list[str]
    commands: list[str]
    notes: list[str]


def _serialize_value(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): _serialize_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize_value(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if val != val or val in (float("inf"), float("-inf")):
            return None
        return val
    return obj


@dataclass
class LintReport:
    verdict: str
    mode: str
    metric_spec: MetricSpec
    overall: OverallEffect
    findings: list[Finding] = field(default_factory=list)
    mix_shifts: list[MixShiftBreakdown] = field(default_factory=list)
    passed_checks: list[str] = field(default_factory=list)
    skipped_checks: list[SkippedCheck] = field(default_factory=list)
    warnings_meta: list[str] = field(default_factory=list)
    interpretation_guardrails: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _serialize_value(asdict(self))

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, allow_nan=False)

    def to_text(self, verbose: bool = False) -> str:
        from causallint.formatters import format_text

        return format_text(self, verbose=verbose)

    def to_markdown(self) -> str:
        from causallint.formatters import format_markdown

        return format_markdown(self)

    @property
    def has_critical(self) -> bool:
        return any(f.severity is Severity.CRITICAL for f in self.findings)
