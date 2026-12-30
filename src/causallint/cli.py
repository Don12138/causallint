"""Command-line interface for causallint (zero-arg guide, check, explain, list-checks, init-skill)."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources
from pathlib import Path

from causallint import __version__
from causallint.catalog import CHECK_CATALOG
from causallint.engine import check
from causallint.formatters import format_suggestion
from causallint.loader import load_table, suggest_columns
from causallint.schema import get_schema_bundle
from causallint.types import CausalLintError, InputValidationError, ParseHintError

_SUBCOMMANDS = {"check", "init-skill", "list-checks", "explain", "schema", "prime"}

_SKILL_TARGETS: dict[str, Path] = {
    "claude": Path(".claude/skills/causallint/SKILL.md"),
    "codex": Path(".agents/skills/causallint/SKILL.md"),
    "cursor": Path(".cursor/skills/causallint/SKILL.md"),
    "antigravity": Path(".agents/skills/causallint/SKILL.md"),
}


def _add_check_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("file", help="Path to CSV, TSV, Parquet file, or '-' for stdin.")
    parser.add_argument("--group", required=True, help="Column defining control vs treatment groups.")
    parser.add_argument("--metric", help="Continuous or 0/1 binary target metric column.")
    parser.add_argument("--num", help="Numerator column for ratio metric (use with --den).")
    parser.add_argument("--den", help="Denominator column for ratio metric (use with --num).")
    parser.add_argument("--unit", help="Entity ID column (e.g. user_id) for clustering, Delta Method, and flickering checks.")
    parser.add_argument("--dims", help="Comma-separated covariate dimensions to scan (default: auto-detect).")
    parser.add_argument("--control", help="Explicit value in --group treated as control.")
    parser.add_argument("--treatment", help="Explicit value in --group treated as treatment.")
    parser.add_argument(
        "--mode",
        choices=["auto", "ab", "observational"],
        default="auto",
        help="Analysis context: 'ab' enables strict SRM, 'observational' avoids false SRM alarms (default: auto).",
    )
    parser.add_argument(
        "--expected-ratio",
        type=float,
        default=None,
        help="Expected treatment fraction in (0, 1) for SRM test (e.g. 0.5 or 0.2). Implies AB SRM check.",
    )
    parser.add_argument(
        "--post-treatment",
        help="Comma-separated columns known to occur AFTER treatment (excluded from confounder/overlap checks).",
    )
    parser.add_argument("--pre-metric", help="Pre-treatment outcome column for placebo AA test and CUPED reference.")
    parser.add_argument("--time", dest="time_col", help="Time/date/period column for stability and parallel-trends checks.")
    parser.add_argument("--event-time", help="Intervention start timestamp/period in --time for DiD parallel-trends test.")
    parser.add_argument("--score", dest="score_col", help="Predicted uplift/CATE score column for Qini, RATE (AUTOC), and sleeping-dogs checks.")
    parser.add_argument("--received", dest="received_col", help="Actual treatment receipt column (0/1) for RCT noncompliance & 2SLS LATE check.")
    parser.add_argument("--instrument", dest="instrument_col", help="Instrumental variable column (Z) for effective first-stage F & 2SLS LATE check.")
    parser.add_argument("--running-var", dest="running_var", help="RDD running variable column (use with --cutoff).")
    parser.add_argument("--cutoff", type=float, default=None, help="RDD threshold cutoff value (use with --running-var).")
    parser.add_argument("--cohort-time", dest="cohort_time_col", help="Adoption cohort timing column for staggered DiD TWFE negative-weight check.")
    parser.add_argument("--followup-time", dest="followup_time_col", help="Follow-up/observation duration column for immortal time / survivorship check.")
    parser.add_argument("--exposure-time", dest="exposure_time_col", help="Time-to-treatment initiation column for immortal time bias check.")
    parser.add_argument("--reliability", type=float, default=None, help="Known measurement reliability lambda in (0, 1] for attenuation check.")
    parser.add_argument("--proxy-col", dest="proxy_col", help="Replicate/proxy measurement column to estimate measurement reliability.")
    parser.add_argument("--min-stratum-n", type=int, default=10, help="Minimum rows per arm for a valid stratum (default: 10).")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance threshold (default: 0.05).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for permutation/bootstrap checks (default: 42).")
    parser.add_argument(
        "--permutations",
        type=int,
        default=200,
        help="Number of placebo permutations (0 disables permutation test; default: 200).",
    )
    parser.add_argument("--sep", help="Explicit field delimiter override (e.g. ',', ';', '@', '\\t').")
    parser.add_argument("--encoding", help="Explicit file encoding override (e.g. utf-8-sig, gbk, latin1).")
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=["text", "json", "md"],
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument("--verbose", action="store_true", help="Include full stratified breakdown tables and skipped checks.")
    parser.add_argument("--strict", action="store_true", help="Exit with code 2 when any CRITICAL finding is detected.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="causallint",
        description="Idiot-proof causal & statistical linting for CSVs and AI agents.",
    )
    parser.add_argument("--version", action="version", version=f"causallint {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_check = sub.add_parser("check", help="Run causal and statistical diagnostics on a tabular file.")
    _add_check_arguments(p_check)

    p_skill = sub.add_parser("init-skill", help="Install bundled SKILL.md for an AI coding agent.")
    p_skill.add_argument(
        "--target",
        choices=["claude", "codex", "cursor", "antigravity", "custom"],
        default="antigravity",
        help="Agent skill layout preset (default: antigravity -> .agents/skills/causallint/SKILL.md).",
    )
    p_skill.add_argument("--dir", dest="target_dir", help="Custom destination directory (writes SKILL.md inside it).")
    p_skill.add_argument("--force", action="store_true", help="Overwrite an existing SKILL.md file.")

    p_list = sub.add_parser("list-checks", help="List all diagnostic finding codes and activation conditions.")
    p_list.add_argument("--format", dest="output_format", choices=["text", "json"], default="text")

    p_exp = sub.add_parser("explain", help="Explain a specific finding code, its boundary, and agent guidance.")
    p_exp.add_argument("code", help="Finding code (e.g. SIMPSON_REVERSAL, OVERLAP_VIOLATION, EVALUE_FRAGILE).")
    p_exp.add_argument("--format", dest="output_format", choices=["text", "json"], default="text")

    p_schema = sub.add_parser("schema", help="Print JSON Schema (Draft 2020-12) for CLI JSON outputs and flags.")
    p_schema.add_argument(
        "--target",
        choices=["all", "report", "guide", "error", "cli-flags"],
        default="all",
        help="Which schema artifact to emit (default: all).",
    )

    p_prime = sub.add_parser("prime", help="Print compact, self-contained agent instructions for immediate tool use.")
    p_prime.add_argument("--format", dest="output_format", choices=["text", "json"], default="text")

    return parser


def _run_zero_arg_guide(argv: list[str]) -> int:
    guide_parser = argparse.ArgumentParser(prog="causallint <file>")
    guide_parser.add_argument("file")
    guide_parser.add_argument("--sep", default=None)
    guide_parser.add_argument("--encoding", default=None)
    guide_parser.add_argument("--format", dest="output_format", choices=["text", "json"], default="text")
    args = guide_parser.parse_args(argv)

    df, meta = load_table(args.file, sep=args.sep, encoding=args.encoding)
    suggestion = suggest_columns(df, args.file)
    if args.output_format == "json":
        payload = {
            "source": suggestion.source,
            "n_rows": suggestion.n_rows,
            "n_cols": suggestion.n_cols,
            "group": suggestion.group,
            "metric": suggestion.metric,
            "numerator": suggestion.numerator,
            "denominator": suggestion.denominator,
            "unit": suggestion.unit,
            "time_col": suggestion.time_col,
            "score_col": suggestion.score_col,
            "candidate_dims": suggestion.candidate_dims,
            "commands": suggestion.commands,
            "notes": suggestion.notes + meta,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_suggestion(suggestion, meta_warnings=meta))
    return 0


def _handle_init_skill(args: argparse.Namespace) -> int:
    if args.target == "custom":
        if not args.target_dir:
            print("Error: `--target custom` requires `--dir <path>`.", file=sys.stderr)
            return 1
        dest = Path(args.target_dir) / "SKILL.md"
    elif args.target_dir:
        dest = Path(args.target_dir) / "SKILL.md"
    else:
        dest = _SKILL_TARGETS[args.target]

    if dest.exists() and not args.force:
        print(f"Skill file already exists at '{dest}'. Re-run with --force to overwrite.", file=sys.stderr)
        return 1

    skill_text = resources.files("causallint.skill").joinpath("SKILL.md").read_text(encoding="utf-8")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(skill_text, encoding="utf-8")
    print(f"Installed causallint Agent Skill to: {dest}")
    return 0


def _handle_list_checks(args: argparse.Namespace) -> int:
    if args.output_format == "json":
        payload = [
            {
                "code": d.code,
                "probe": d.probe,
                "activation": d.activation,
                "what_it_checks": d.what_it_checks,
            }
            for d in CHECK_CATALOG.values()
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(f"{'CODE':<32} {'PROBE':<14} ACTIVATION")
    print("-" * 88)
    for d in CHECK_CATALOG.values():
        print(f"{d.code:<32} {d.probe:<14} {d.activation}")
    print("\nRun `causallint explain <CODE>` for exact boundary and interpretation guidance.")
    return 0


def _strip_frontmatter(markdown: str) -> str:
    if markdown.startswith("---\n"):
        end = markdown.find("\n---\n", 4)
        if end != -1:
            return markdown[end + 5 :].lstrip()
    return markdown


def _handle_schema(args: argparse.Namespace) -> int:
    print(json.dumps(get_schema_bundle(args.target), indent=2, ensure_ascii=False))
    return 0


def _handle_prime(args: argparse.Namespace) -> int:
    raw_skill = resources.files("causallint.skill").joinpath("SKILL.md").read_text(encoding="utf-8")
    body = _strip_frontmatter(raw_skill).strip()
    footer = (
        "\n\n## Runtime Self-Discovery Commands\n"
        "- `causallint <file> --format json`: infer schema, delimiters, and suggested commands\n"
        "- `causallint list-checks --format json`: list all finding codes and activation conditions\n"
        "- `causallint explain <CODE> --format json`: formula, boundary, and agent guidance for one code\n"
        "- `causallint schema --target all`: JSON Schema (Draft 2020-12) for report, guide, error, and flags\n"
    )
    if args.output_format == "json":
        payload = {
            "tool": "causallint",
            "version": __version__,
            "commands": {
                "inspect": "causallint <file> --format json",
                "check": "causallint check <file> --group <col> (--metric <col> | --num <col> --den <col>) --format json",
                "list_checks": "causallint list-checks --format json",
                "explain": "causallint explain <CODE> --format json",
                "schema": "causallint schema --target all",
            },
            "instructions": body + footer,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"# causallint {__version__} — Agent Prime Guide\n")
    print(body + footer)
    return 0


def _handle_explain(args: argparse.Namespace) -> int:
    key = args.code.strip().upper()
    doc = CHECK_CATALOG.get(key)
    if doc is None:
        if args.output_format == "json":
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"Unknown finding code: '{args.code}'.",
                        "error_type": "UnknownFindingCode",
                        "hint": "Run `causallint list-checks --format json` to see all supported codes.",
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 1
        print(f"Unknown finding code: '{args.code}'.", file=sys.stderr)
        print("Run `causallint list-checks` to see all supported codes.", file=sys.stderr)
        return 1
    if args.output_format == "json":
        print(
            json.dumps(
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
            )
        )
        return 0
    print(f"Code: {doc.code} (probe: {doc.probe})")
    print(f"Activation: {doc.activation}")
    print(f"What it checks: {doc.what_it_checks}")
    print(f"Known boundary / false positives: {doc.false_positive_boundary}")
    print(f"Agent guidance: {doc.agent_guidance}")
    return 0


def _handle_check(args: argparse.Namespace) -> int:
    sep = "\t" if args.sep == "\\t" else args.sep
    dims = [c.strip() for c in args.dims.split(",") if c.strip()] if args.dims else None
    post_t = [c.strip() for c in args.post_treatment.split(",") if c.strip()] if args.post_treatment else None

    report = check(
        args.file,
        group=args.group,
        metric=args.metric,
        num=args.num,
        den=args.den,
        unit=args.unit,
        dims=dims,
        control=args.control,
        treatment=args.treatment,
        mode=args.mode,
        expected_ratio=args.expected_ratio,
        post_treatment=post_t,
        pre_metric=args.pre_metric,
        time_col=args.time_col,
        event_time=args.event_time,
        score_col=args.score_col,
        received_col=args.received_col,
        instrument_col=args.instrument_col,
        running_var=args.running_var,
        cutoff=args.cutoff,
        cohort_time_col=args.cohort_time_col,
        followup_time_col=args.followup_time_col,
        exposure_time_col=args.exposure_time_col,
        reliability=args.reliability,
        proxy_col=args.proxy_col,
        min_stratum_n=args.min_stratum_n,
        alpha=args.alpha,
        seed=args.seed,
        n_permutations=args.permutations,
        sep=sep,
        encoding=args.encoding,
    )

    if args.output_format == "json":
        print(report.to_json())
    elif args.output_format == "md":
        print(report.to_markdown())
    else:
        print(report.to_text(verbose=args.verbose))

    if args.strict and report.has_critical:
        return 2
    return 0


def _requested_json_output(raw_argv: list[str]) -> bool:
    for idx, token in enumerate(raw_argv):
        if token == "--format=json":
            return True
        if token == "--format" and idx + 1 < len(raw_argv) and raw_argv[idx + 1] == "json":
            return True
    return False


def _print_controlled_error(err: CausalLintError, *, as_json: bool = False) -> None:
    if as_json:
        payload: dict[str, object] = {
            "ok": False,
            "error": err.message,
            "error_type": type(err).__name__,
            "hint": err.hint,
        }
        if isinstance(err, ParseHintError) and err.preview_lines:
            payload["preview_lines"] = [line[:160] for line in err.preview_lines]
        if isinstance(err, InputValidationError) and err.available_columns:
            payload["available_columns"] = list(err.available_columns)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    print(f"Error: {err.message}", file=sys.stderr)
    if isinstance(err, ParseHintError) and err.preview_lines:
        print("Preview:", file=sys.stderr)
        for idx, line in enumerate(err.preview_lines, start=1):
            print(f"  L{idx}: {line[:160]}", file=sys.stderr)
    if err.hint:
        print(f"Hint: {err.hint}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_json = _requested_json_output(raw_argv)
    parser = _build_parser()

    if not raw_argv:
        parser.print_help()
        return 0

    try:
        first = raw_argv[0]
        # Shorthand routing:
        # 1) `causallint data.csv` -> zero-arg guide
        # 2) `causallint data.csv --group ... --metric ...` -> forwarded to `check`
        if first not in _SUBCOMMANDS and not first.startswith("-"):
            if "--group" in raw_argv or "--metric" in raw_argv or "--num" in raw_argv:
                raw_argv = ["check", *raw_argv]
            else:
                return _run_zero_arg_guide(raw_argv)

        args = parser.parse_args(raw_argv)
        if args.command == "check":
            return _handle_check(args)
        if args.command == "init-skill":
            return _handle_init_skill(args)
        if args.command == "list-checks":
            return _handle_list_checks(args)
        if args.command == "explain":
            return _handle_explain(args)
        if args.command == "schema":
            return _handle_schema(args)
        if args.command == "prime":
            return _handle_prime(args)

        parser.print_help()
        return 0
    except CausalLintError as err:
        _print_controlled_error(err, as_json=wants_json)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
