"""Optional local stdio MCP server for causallint (`pip install "causallint[mcp]"`).

Exposes four deterministic, offline, read-only tools over MCP stdio without adding
any dependency to the core 3-package (`numpy`, `scipy`, `pandas`) runtime:
- `inspect_table`: infer delimiter, encoding, columns, and runnable commands
- `check_table`: run all applicable causal and statistical validity probes
- `list_checks`: list every diagnostic finding code and activation rule
- `explain_check`: return formula, false-positive boundary, and agent guidance for one code
"""

from __future__ import annotations

import json
import sys
from typing import Any

from causallint import __version__
from causallint.catalog import CHECK_CATALOG
from causallint.engine import check
from causallint.loader import load_table, suggest_columns
from causallint.types import CausalLintError, InputValidationError, ParseHintError


def _error_json(err: CausalLintError) -> str:
    payload: dict[str, Any] = {
        "ok": False,
        "error": err.message,
        "error_type": type(err).__name__,
        "hint": err.hint,
    }
    if isinstance(err, ParseHintError) and err.preview_lines:
        payload["preview_lines"] = [line[:160] for line in err.preview_lines]
    if isinstance(err, InputValidationError) and err.available_columns:
        payload["available_columns"] = list(err.available_columns)
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)


def inspect_table(
    file_path: str,
    sep: str | None = None,
    encoding: str | None = None,
) -> str:
    """Inspect a local CSV, TSV, or Parquet file and return inferred columns and suggested commands as JSON."""
    try:
        resolved_sep = "\t" if sep == "\\t" else sep
        df, meta = load_table(file_path, sep=resolved_sep, encoding=encoding)
        sug = suggest_columns(df, file_path)
        payload = {
            "source": sug.source,
            "n_rows": sug.n_rows,
            "n_cols": sug.n_cols,
            "group": sug.group,
            "metric": sug.metric,
            "numerator": sug.numerator,
            "denominator": sug.denominator,
            "unit": sug.unit,
            "time_col": sug.time_col,
            "score_col": sug.score_col,
            "candidate_dims": sug.candidate_dims,
            "commands": sug.commands,
            "notes": sug.notes + meta,
        }
        return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    except CausalLintError as err:
        return _error_json(err)


def check_table(
    file_path: str,
    group: str,
    metric: str | None = None,
    num: str | None = None,
    den: str | None = None,
    unit: str | None = None,
    dims: list[str] | None = None,
    control: str | None = None,
    treatment: str | None = None,
    mode: str = "auto",
    expected_ratio: float | None = None,
    post_treatment: list[str] | None = None,
    pre_metric: str | None = None,
    time_col: str | None = None,
    event_time: str | None = None,
    score_col: str | None = None,
    received_col: str | None = None,
    instrument_col: str | None = None,
    running_var: str | None = None,
    cutoff: float | None = None,
    cohort_time_col: str | None = None,
    followup_time_col: str | None = None,
    exposure_time_col: str | None = None,
    reliability: float | None = None,
    proxy_col: str | None = None,
    alpha: float = 0.05,
    seed: int = 42,
    n_permutations: int = 200,
    sep: str | None = None,
    encoding: str | None = None,
) -> str:
    """Run deterministic causal and statistical validity checks on a local tabular file and return strict JSON."""
    try:
        resolved_sep = "\t" if sep == "\\t" else sep
        report = check(
            file_path,
            group=group,
            metric=metric,
            num=num,
            den=den,
            unit=unit,
            dims=dims,
            control=control,
            treatment=treatment,
            mode=mode,
            expected_ratio=expected_ratio,
            post_treatment=post_treatment,
            pre_metric=pre_metric,
            time_col=time_col,
            event_time=event_time,
            score_col=score_col,
            received_col=received_col,
            instrument_col=instrument_col,
            running_var=running_var,
            cutoff=cutoff,
            cohort_time_col=cohort_time_col,
            followup_time_col=followup_time_col,
            exposure_time_col=exposure_time_col,
            reliability=reliability,
            proxy_col=proxy_col,
            alpha=alpha,
            seed=seed,
            n_permutations=n_permutations,
            sep=resolved_sep,
            encoding=encoding,
        )
        return report.to_json()
    except CausalLintError as err:
        return _error_json(err)


def list_checks() -> str:
    """List every causallint finding code, probe category, and activation condition as JSON."""
    payload = [
        {
            "code": doc.code,
            "probe": doc.probe,
            "activation": doc.activation,
            "what_it_checks": doc.what_it_checks,
        }
        for doc in CHECK_CATALOG.values()
    ]
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)


def explain_check(code: str) -> str:
    """Return exact boundary, formula overview, and interpretation guidance for a finding code as JSON."""
    key = code.strip().upper()
    doc = CHECK_CATALOG.get(key)
    if doc is None:
        return json.dumps(
            {
                "ok": False,
                "error": f"Unknown finding code: '{code}'.",
                "error_type": "UnknownFindingCode",
                "hint": "Call `list_checks` to see all supported finding codes.",
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    return json.dumps(
        {
            "code": doc.code,
            "probe": doc.probe,
            "activation": doc.activation,
            "what_it_checks": doc.what_it_checks,
            "false_positive_boundary": doc.false_positive_boundary,
            "agent_guidance": doc.agent_guidance,
        },
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )


def create_mcp_server() -> Any:
    """Instantiate an MCP stdio server registering causallint's 4 read-only tools (supports mcp 1.x and 2.x)."""
    server_cls: Any = None
    try:
        from mcp.server.mcpserver import MCPServer as _ServerCls  # mcp >= 2.0

        server_cls = _ServerCls
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as _ServerCls  # mcp 1.x

            server_cls = _ServerCls
        except ImportError as exc:
            raise ImportError(
                "Running the causallint MCP server requires the optional `mcp` package. "
                'Install it with: pip install "causallint[mcp]" (or uvx --from "causallint[mcp]" causallint-mcp).'
            ) from exc

    server = server_cls(
        name="causallint",
        instructions=(
            f"causallint {__version__}: offline deterministic causal & statistical linter for tabular files. "
            "Always call `inspect_table` first when schema is unknown, then `check_table`, "
            "and report exact numbers from `overall`, CRITICAL/WARNING findings, and `skipped_checks`."
        ),
    )
    server.tool()(inspect_table)
    server.tool()(check_table)
    server.tool()(list_checks)
    server.tool()(explain_check)
    return server


def main() -> int:
    """CLI entrypoint for `causallint-mcp` (runs over MCP stdio transport)."""
    try:
        server = create_mcp_server()
    except ImportError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
