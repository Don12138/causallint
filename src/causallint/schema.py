"""JSON Schema (Draft 2020-12) and CLI flag descriptors for machine self-discovery."""

from __future__ import annotations

from typing import Any

from causallint import __version__

SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"


def get_report_schema() -> dict[str, Any]:
    """JSON Schema for `causallint check ... --format json` output."""
    return {
        "$schema": SCHEMA_DRAFT,
        "$id": "https://github.com/Don12138/causallint/schema/report.json",
        "title": "CausalLintReport",
        "type": "object",
        "required": [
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
        ],
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["DO_NOT_TRUST_YET", "PROCEED_WITH_CAUTION", "LOOKS_SOUND"],
            },
            "mode": {
                "type": "string",
                "enum": ["ab", "observational"],
            },
            "metric_spec": {
                "type": "object",
                "required": ["kind"],
                "properties": {
                    "kind": {"type": "string", "enum": ["continuous", "binary", "ratio"]},
                    "metric": {"type": ["string", "null"]},
                    "numerator": {"type": ["string", "null"]},
                    "denominator": {"type": ["string", "null"]},
                    "unit": {"type": ["string", "null"]},
                },
            },
            "overall": {
                "type": "object",
                "required": [
                    "control_label",
                    "treatment_label",
                    "n_control",
                    "n_treatment",
                    "control_value",
                    "treatment_value",
                    "abs_diff",
                    "se",
                    "p_value",
                    "ci_low",
                    "ci_high",
                    "test_name",
                ],
                "properties": {
                    "control_label": {"type": "string"},
                    "treatment_label": {"type": "string"},
                    "n_control": {"type": "integer"},
                    "n_treatment": {"type": "integer"},
                    "control_value": {"type": ["number", "null"]},
                    "treatment_value": {"type": ["number", "null"]},
                    "abs_diff": {"type": ["number", "null"]},
                    "rel_diff": {"type": ["number", "null"]},
                    "se": {"type": ["number", "null"]},
                    "p_value": {"type": ["number", "null"]},
                    "ci_low": {"type": ["number", "null"]},
                    "ci_high": {"type": ["number", "null"]},
                    "test_name": {"type": "string"},
                    "robust_p_value": {"type": ["number", "null"]},
                    "n_units_control": {"type": ["integer", "null"]},
                    "n_units_treatment": {"type": ["integer", "null"]},
                    "mde_abs": {"type": ["number", "null"]},
                    "mde_rel": {"type": ["number", "null"]},
                },
            },
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["code", "check", "severity", "dimension", "summary"],
                    "properties": {
                        "code": {"type": "string"},
                        "check": {"type": "string"},
                        "severity": {
                            "type": "string",
                            "enum": ["CRITICAL", "WARNING", "PASS", "INFO"],
                        },
                        "dimension": {"type": ["string", "null"]},
                        "summary": {"type": "string"},
                        "next_question": {"type": ["string", "null"]},
                        "remediation": {"type": ["string", "null"]},
                        "details": {"type": "object"},
                    },
                },
            },
            "mix_shifts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": [
                        "dimension",
                        "total_delta",
                        "rate_effect",
                        "mix_effect",
                        "support_gap_effect",
                    ],
                    "properties": {
                        "dimension": {"type": "string"},
                        "total_delta": {"type": ["number", "null"]},
                        "rate_effect": {"type": ["number", "null"]},
                        "mix_effect": {"type": ["number", "null"]},
                        "support_gap_effect": {"type": ["number", "null"]},
                        "mix_share_pct": {"type": ["number", "null"]},
                        "standardized_diff": {"type": ["number", "null"]},
                        "attenuation_pct": {"type": ["number", "null"]},
                        "strata": {"type": "array", "items": {"type": "object"}},
                    },
                },
            },
            "passed_checks": {"type": "array", "items": {"type": "string"}},
            "skipped_checks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["check", "reason"],
                    "properties": {
                        "check": {"type": "string"},
                        "reason": {"type": "string"},
                        "unlock_hint": {"type": ["string", "null"]},
                    },
                },
            },
            "warnings_meta": {"type": "array", "items": {"type": "string"}},
            "interpretation_guardrails": {"type": "array", "items": {"type": "string"}},
        },
    }


def get_guide_schema() -> dict[str, Any]:
    """JSON Schema for `causallint <file> --format json` column-suggestion output."""
    return {
        "$schema": SCHEMA_DRAFT,
        "$id": "https://github.com/Don12138/causallint/schema/guide.json",
        "title": "CausalLintColumnGuide",
        "type": "object",
        "required": [
            "source",
            "n_rows",
            "n_cols",
            "group",
            "metric",
            "numerator",
            "denominator",
            "unit",
            "time_col",
            "score_col",
            "candidate_dims",
            "commands",
            "notes",
        ],
        "properties": {
            "source": {"type": "string"},
            "n_rows": {"type": "integer"},
            "n_cols": {"type": "integer"},
            "group": {"type": ["string", "null"]},
            "metric": {"type": ["string", "null"]},
            "numerator": {"type": ["string", "null"]},
            "denominator": {"type": ["string", "null"]},
            "unit": {"type": ["string", "null"]},
            "time_col": {"type": ["string", "null"]},
            "score_col": {"type": ["string", "null"]},
            "candidate_dims": {"type": "array", "items": {"type": "string"}},
            "commands": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "array", "items": {"type": "string"}},
        },
    }


def get_error_schema() -> dict[str, Any]:
    """JSON Schema for controlled CLI error output when `--format json` is passed."""
    return {
        "$schema": SCHEMA_DRAFT,
        "$id": "https://github.com/Don12138/causallint/schema/error.json",
        "title": "CausalLintErrorResponse",
        "type": "object",
        "required": ["ok", "error", "error_type", "hint"],
        "properties": {
            "ok": {"type": "boolean", "const": False},
            "error": {"type": "string"},
            "error_type": {"type": "string"},
            "hint": {"type": ["string", "null"]},
            "preview_lines": {"type": "array", "items": {"type": "string"}},
            "available_columns": {"type": "array", "items": {"type": "string"}},
        },
    }


def get_cli_flags_descriptor() -> list[dict[str, Any]]:
    """Structured descriptor of `causallint check` flags for agent tool-use planning."""
    return [
        {"flag": "--group", "type": "string", "required": True, "purpose": "Binary group column (control vs treatment)."},
        {"flag": "--metric", "type": "string", "required": False, "purpose": "Continuous or 0/1 binary target metric (mutually exclusive with --num/--den)."},
        {"flag": "--num", "type": "string", "required": False, "purpose": "Ratio metric numerator column (pair with --den)."},
        {"flag": "--den", "type": "string", "required": False, "purpose": "Ratio metric denominator column (pair with --num)."},
        {"flag": "--control", "type": "string", "required": False, "purpose": "Explicit control value when --group has >2 unique values or custom labels."},
        {"flag": "--treatment", "type": "string", "required": False, "purpose": "Explicit treatment value when --group has >2 unique values or custom labels."},
        {"flag": "--mode", "type": "enum[auto,ab,observational]", "required": False, "default": "auto", "purpose": "'ab' activates strict SRM; 'observational' avoids false SRM alarms."},
        {"flag": "--expected-ratio", "type": "float", "required": False, "purpose": "Expected treatment share in (0, 1) for SRM chi-square test."},
        {"flag": "--unit", "type": "string", "required": False, "purpose": "Entity ID column; unlocks UNIT_FLICKERING, PSEUDO_REPLICATION (ICC/N_eff), unit-level Delta Method, and panel staggered DiD."},
        {"flag": "--dims", "type": "csv-string", "required": False, "purpose": "Explicit comma-separated covariate columns to scan (default: auto-detect)."},
        {"flag": "--post-treatment", "type": "csv-string", "required": False, "purpose": "Columns measured after treatment (excluded from confounder/overlap checks; triggers BAD_CONTROL_RISK note)."},
        {"flag": "--pre-metric", "type": "string", "required": False, "purpose": "Pre-treatment baseline outcome; unlocks PRE_PERIOD_IMBALANCE, CUPED_CONCLUSION_FLIP, LORDS_PARADOX_DIVERGENCE, REGRESSION_TO_THE_MEAN."},
        {"flag": "--time", "type": "string", "required": False, "purpose": "Time/period column; unlocks PEEKING_RISK / SEQUENTIAL_CONFIRMED (mSPRT), TIME_INSTABILITY, PARALLEL_TRENDS_VIOLATION, and staggered DiD."},
        {"flag": "--event-time", "type": "string", "required": False, "purpose": "Intervention start timestamp/period in --time separating pre and post periods."},
        {"flag": "--score", "type": "string", "required": False, "purpose": "Predicted uplift/CATE score column; unlocks Qini, RATE (AUTOC), monotonicity, and SLEEPING_DOGS_DETECTED."},
        {"flag": "--received", "type": "string", "required": False, "purpose": "Actual treatment receipt column (0/1) in RCT noncompliance check (effective F, ITT vs 2SLS LATE)."},
        {"flag": "--instrument", "type": "string", "required": False, "purpose": "Instrumental variable column (Z) for HC1 effective first-stage F and 2SLS LATE."},
        {"flag": "--running-var", "type": "string", "required": False, "purpose": "RDD running variable column (pair with --cutoff)."},
        {"flag": "--cutoff", "type": "float", "required": False, "purpose": "RDD threshold value (pair with --running-var)."},
        {"flag": "--cohort-time", "type": "string", "required": False, "purpose": "Adoption cohort timing column for STAGGERED_ADOPTION_TWFE_RISK."},
        {"flag": "--followup-time", "type": "string", "required": False, "purpose": "Follow-up duration column for IMMORTAL_TIME_BIAS_RISK."},
        {"flag": "--exposure-time", "type": "string", "required": False, "purpose": "Time-to-treatment initiation column for IMMORTAL_TIME_BIAS_RISK."},
        {"flag": "--reliability", "type": "float", "required": False, "purpose": "Known measurement reliability lambda in (0, 1] for MEASUREMENT_ERROR_ATTENUATION."},
        {"flag": "--proxy-col", "type": "string", "required": False, "purpose": "Replicate/proxy column to estimate measurement reliability."},
        {"flag": "--sep", "type": "string", "required": False, "purpose": "Explicit delimiter override (e.g. ',', ';', '|', '@', '\\t')."},
        {"flag": "--encoding", "type": "string", "required": False, "purpose": "Explicit encoding override (e.g. utf-8-sig, gbk, latin1)."},
        {"flag": "--format", "type": "enum[text,json,md]", "required": False, "default": "text", "purpose": "Output format; 'json' emits strict RFC 8259 JSON for both reports and controlled errors."},
        {"flag": "--verbose", "type": "boolean", "required": False, "default": False, "purpose": "Include full stratified breakdown tables and skipped checks in text output."},
        {"flag": "--strict", "type": "boolean", "required": False, "default": False, "purpose": "Exit with code 2 when any CRITICAL finding is detected."},
    ]


def get_schema_bundle(target: str = "all") -> dict[str, Any]:
    """Return a single JSON Schema or the full machine-discovery bundle."""
    if target == "report":
        return get_report_schema()
    if target == "guide":
        return get_guide_schema()
    if target == "error":
        return get_error_schema()
    if target == "cli-flags":
        return {
            "tool": "causallint",
            "version": __version__,
            "command": "check",
            "flags": get_cli_flags_descriptor(),
        }
    return {
        "tool": "causallint",
        "version": __version__,
        "schema_draft": SCHEMA_DRAFT,
        "report": get_report_schema(),
        "guide": get_guide_schema(),
        "error": get_error_schema(),
        "cli_flags": get_cli_flags_descriptor(),
    }
