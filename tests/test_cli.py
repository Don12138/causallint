"""CLI behavior tests: zero-arg guide, check, explain, list-checks, init-skill, error handling."""

from __future__ import annotations

import json
from pathlib import Path

from causallint.cli import main
from tests.fixtures import make_simpson_mean_trap


def test_cli_zero_arg_guide_and_check_formats(tmp_path: Path, capsys) -> None:
    csv_path = tmp_path / "simpson.csv"
    make_simpson_mean_trap().to_csv(csv_path, index=False)

    # Zero-arg guide
    rc_guide = main([str(csv_path)])
    assert rc_guide == 0
    out_guide = capsys.readouterr().out
    assert "Suggested command(s):" in out_guide
    assert "--group variant" in out_guide

    # Check text (default compact)
    rc_text = main(["check", str(csv_path), "--group", "variant", "--metric", "converted", "--mode", "ab"])
    assert rc_text == 0
    out_text = capsys.readouterr().out
    assert "VERDICT: DO_NOT_TRUST_YET" in out_text
    assert "SIMPSON_REVERSAL" in out_text

    # Strict mode returns exit code 2 on CRITICAL
    rc_strict = main(
        ["check", str(csv_path), "--group", "variant", "--metric", "converted", "--mode", "ab", "--strict"]
    )
    assert rc_strict == 2
    capsys.readouterr()

    # Shorthand without `check` subcommand works too
    rc_short = main([str(csv_path), "--group", "variant", "--metric", "converted", "--format", "json"])
    assert rc_short == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "DO_NOT_TRUST_YET"
    assert "skipped_checks" in payload
    assert "interpretation_guardrails" in payload

    # Markdown output
    rc_md = main(["check", str(csv_path), "--group", "variant", "--metric", "converted", "--format", "md"])
    assert rc_md == 0
    out_md = capsys.readouterr().out
    assert "### causallint Verdict: `DO_NOT_TRUST_YET`" in out_md
    assert "| Stratum |" in out_md


def test_cli_list_checks_and_explain(capsys) -> None:
    assert main(["list-checks"]) == 0
    out_list = capsys.readouterr().out
    assert "SIMPSON_REVERSAL" in out_list
    assert "UPLIFT_NO_SIGNAL" in out_list

    assert main(["explain", "SIMPSON_REVERSAL", "--format", "json"]) == 0
    exp = json.loads(capsys.readouterr().out)
    assert exp["code"] == "SIMPSON_REVERSAL"
    assert "agent_guidance" in exp

    assert main(["explain", "NONEXISTENT_CODE"]) == 1
    assert "Unknown finding code" in capsys.readouterr().err


def test_cli_controlled_errors_without_traceback(tmp_path: Path, capsys) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("variant#metric\ncontrol#1\ntreatment#2\n", encoding="utf-8")
    assert main(["check", str(bad_csv), "--group", "variant", "--metric", "metric"]) == 1
    err = capsys.readouterr().err
    assert "Error:" in err
    assert "Hint:" in err
    assert "Traceback" not in err

    # Multi-group column guidance
    multi_csv = tmp_path / "multi.csv"
    multi_csv.write_text("arm,y\nA,1\nB,2\nC,3\nA,2\nB,3\nC,4\n", encoding="utf-8")
    assert main(["check", str(multi_csv), "--group", "arm", "--metric", "y"]) == 1
    err_m = capsys.readouterr().err
    assert "--control" in err_m and "--treatment" in err_m


def test_cli_init_skill_respects_no_overwrite(tmp_path: Path, capsys) -> None:
    skill_dir = tmp_path / "my_skill"
    assert main(["init-skill", "--target", "custom", "--dir", str(skill_dir)]) == 0
    skill_file = skill_dir / "SKILL.md"
    assert skill_file.exists()
    assert "causallint" in skill_file.read_text(encoding="utf-8")
    capsys.readouterr()

    # Second run without --force must fail cleanly without overwriting
    assert main(["init-skill", "--target", "custom", "--dir", str(skill_dir)]) == 1
    assert "--force" in capsys.readouterr().err

    # With --force succeeds
    assert main(["init-skill", "--target", "custom", "--dir", str(skill_dir), "--force"]) == 0


def test_cli_json_errors_for_parse_validation_and_explain(tmp_path: Path, capsys) -> None:
    bad_csv = tmp_path / "bad_sep.csv"
    bad_csv.write_text("variant#metric\ncontrol#1\ntreatment#2\n", encoding="utf-8")
    rc = main(["check", str(bad_csv), "--group", "variant", "--metric", "metric", "--format", "json"])
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    err_obj = json.loads(captured.out)
    assert err_obj["ok"] is False
    assert err_obj["error_type"] == "ParseHintError"
    assert err_obj["hint"]
    assert err_obj["preview_lines"]

    good_csv = tmp_path / "good.csv"
    make_simpson_mean_trap().to_csv(good_csv, index=False)
    rc_col = main(["check", str(good_csv), "--group", "missing_arm", "--metric", "converted", "--format=json"])
    assert rc_col == 1
    captured_col = capsys.readouterr()
    assert captured_col.err == ""
    col_err = json.loads(captured_col.out)
    assert col_err["ok"] is False
    assert col_err["error_type"] == "InputValidationError"
    assert "variant" in col_err["available_columns"]

    rc_exp = main(["explain", "NOT_A_CODE", "--format", "json"])
    assert rc_exp == 1
    exp_err = json.loads(capsys.readouterr().out)
    assert exp_err["ok"] is False
    assert exp_err["error_type"] == "UnknownFindingCode"
    assert "list-checks" in exp_err["hint"]


def test_cli_schema_matches_real_outputs(tmp_path: Path, capsys) -> None:
    assert main(["schema"]) == 0
    bundle = json.loads(capsys.readouterr().out)
    assert bundle["tool"] == "causallint"
    assert bundle["schema_draft"].startswith("https://json-schema.org/draft/2020-12")
    assert set(bundle) >= {"report", "guide", "error", "cli_flags"}

    for target in ("report", "guide", "error", "cli-flags"):
        assert main(["schema", "--target", target]) == 0
        sub = json.loads(capsys.readouterr().out)
        assert isinstance(sub, dict)

    csv_path = tmp_path / "sample.csv"
    make_simpson_mean_trap().to_csv(csv_path, index=False)
    assert main([str(csv_path), "--format", "json"]) == 0
    guide_out = json.loads(capsys.readouterr().out)
    for req_key in bundle["guide"]["required"]:
        assert req_key in guide_out

    assert main(["check", str(csv_path), "--group", "variant", "--metric", "converted", "--format", "json"]) == 0
    report_out = json.loads(capsys.readouterr().out)
    for req_key in bundle["report"]["required"]:
        assert req_key in report_out


def test_cli_prime_text_and_json(capsys) -> None:
    assert main(["prime"]) == 0
    text_out = capsys.readouterr().out
    assert "Agent Prime Guide" in text_out
    assert not text_out.lstrip().startswith("---")
    assert "causallint schema" in text_out

    assert main(["prime", "--format", "json"]) == 0
    json_out = json.loads(capsys.readouterr().out)
    assert json_out["tool"] == "causallint"
    assert "schema" in json_out["commands"]
    assert "SIMPSON_REVERSAL" in json_out["instructions"]


def test_agent_discovery_files_in_sync() -> None:
    from causallint.catalog import CHECK_CATALOG

    repo_root = Path(__file__).resolve().parent.parent
    standard_skill = repo_root / "skills" / "causallint" / "SKILL.md"
    bundled_skill = repo_root / "src" / "causallint" / "skill" / "SKILL.md"
    assert standard_skill.exists()
    assert standard_skill.read_text(encoding="utf-8") == bundled_skill.read_text(encoding="utf-8")

    agents_md = repo_root / "AGENTS.md"
    assert agents_md.exists()
    agents_text = agents_md.read_text(encoding="utf-8")
    assert "llms-full.txt" in agents_text
    assert "causallint schema" in agents_text
    assert "causallint prime" in agents_text

    llms_full = repo_root / "llms-full.txt"
    assert llms_full.exists()
    full_text = llms_full.read_text(encoding="utf-8")
    for code in CHECK_CATALOG:
        assert code in full_text

