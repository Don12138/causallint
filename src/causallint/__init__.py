"""causallint: Idiot-proof causal & statistical linting for CSVs and AI agents."""

from causallint.engine import check
from causallint.types import (
    AnalysisMode,
    CausalLintError,
    CheckConfig,
    ColumnSuggestion,
    Finding,
    InputValidationError,
    LintReport,
    MetricKind,
    MetricSpec,
    MixShiftBreakdown,
    OverallEffect,
    ParseHintError,
    Severity,
    SkippedCheck,
    StratumRow,
)

__version__ = "0.2.0"

__all__ = [
    "AnalysisMode",
    "CausalLintError",
    "CheckConfig",
    "ColumnSuggestion",
    "Finding",
    "InputValidationError",
    "LintReport",
    "MetricKind",
    "MetricSpec",
    "MixShiftBreakdown",
    "OverallEffect",
    "ParseHintError",
    "Severity",
    "SkippedCheck",
    "StratumRow",
    "__version__",
    "check",
]
