"""Tests for optional MCP server tools, pre-commit CLI compatibility, and repo integration manifests."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest

from causallint.catalog import CHECK_CATALOG
from causallint.cli import main
from causallint.mcp_server import (
    check_table,
    create_mcp_server,
    explain_check,
    inspect_table,
    list_checks,
)
from tests.fixtures import make_clean_ratio_ab, make_simpson_mean_trap


def test_mcp_tool_functions_end_to_end_and_error_handling(tmp_path: Path) -> None:
    csv_path = tmp_path / "simpson.csv"
    make_simpson_mean_trap().to_csv(csv_path, index=False)

    # 1. inspect_table
    sug = json.loads(inspect_table(str(csv_path)))
    assert sug["group"] == "variant"
    assert sug["metric"] == "converted"
    assert sug["commands"]

    # 2. check_table (continuous/binary)
    rep = json.loads(check_table(str(csv_path), group="variant", metric="converted", mode="ab", n_permutations=0))
    assert rep["verdict"] == "DO_NOT_TRUST_YET"
    assert any(f["code"] == "SIMPSON_REVERSAL" for f in rep["findings"])

    # 3. check_table (ratio + unit + tab separator)
    tsv_path = tmp_path / "ratio.tsv"
    make_clean_ratio_ab(n_users_per_arm=120).to_csv(tsv_path, sep="\t", index=False)
    rep_r = json.loads(
        check_table(
            str(tsv_path),
            group="variant",
            num="orders",
            den="visits",
            unit="user_id",
            mode="ab",
            sep="\\t",
            n_permutations=0,
        )
    )
    assert rep_r["verdict"] == "LOOKS_SOUND"
    assert rep_r["overall"]["test_name"] == "delta_method_ratio"

    # 4. Controlled errors return strict JSON objects (never raw exceptions)
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("variant#metric\ncontrol#1\ntreatment#2\n", encoding="utf-8")
    parse_err = json.loads(inspect_table(str(bad_csv)))
    assert parse_err["ok"] is False
    assert parse_err["error_type"] == "ParseHintError"
    assert parse_err["preview_lines"]

    col_err = json.loads(check_table(str(csv_path), group="nonexistent", metric="converted"))
    assert col_err["ok"] is False
    assert col_err["error_type"] == "InputValidationError"
    assert "variant" in col_err["available_columns"]

    # 5. list_checks & explain_check
    listed = json.loads(list_checks())
    assert {item["code"] for item in listed} == set(CHECK_CATALOG.keys())

    exp = json.loads(explain_check("simpson_reversal"))
    assert exp["code"] == "SIMPSON_REVERSAL"
    assert exp["agent_guidance"]

    exp_err = json.loads(explain_check("NO_SUCH_CODE"))
    assert exp_err["ok"] is False
    assert exp_err["error_type"] == "UnknownFindingCode"


def test_mcp_missing_dependency_raises_helpful_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _block_mcp(name: str, *args, **kwargs):
        if name == "mcp" or name.startswith("mcp."):
            raise ImportError("No module named 'mcp'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_mcp)
    with pytest.raises(ImportError, match=r'causallint\[mcp\]'):
        create_mcp_server()


def test_real_fastmcp_server_registration() -> None:
    pytest.importorskip("mcp")
    server = create_mcp_server()
    assert server.name == "causallint"


def test_pre_commit_flag_order_with_trailing_file_path(tmp_path: Path, capsys) -> None:
    """pre-commit invokes `causallint check <args...> <filename>` with the file at the end."""
    csv_path = tmp_path / "trap.csv"
    make_simpson_mean_trap().to_csv(csv_path, index=False)
    rc = main(["check", "--group", "variant", "--metric", "converted", "--mode", "ab", "--strict", str(csv_path)])
    assert rc == 2
    assert "SIMPSON_REVERSAL" in capsys.readouterr().out


def test_integration_manifests_and_notebook_structure() -> None:
    repo = Path(__file__).resolve().parent.parent

    # context7.json schema and exclusions
    c7 = json.loads((repo / "context7.json").read_text(encoding="utf-8"))
    assert c7["$schema"] == "https://context7.com/schema/context7.json"
    assert "docs" in c7["folders"]
    assert "tests" in c7["excludeFolders"]
    assert len(c7["rules"]) >= 3

    # .pre-commit-hooks.yaml
    pc_text = (repo / ".pre-commit-hooks.yaml").read_text(encoding="utf-8")
    assert "id: causallint" in pc_text
    assert "entry: causallint check" in pc_text

    # action.yml
    act_text = (repo / "action.yml").read_text(encoding="utf-8")
    assert 'using: "composite"' in act_text
    assert "GITHUB_STEP_SUMMARY" in act_text
    assert "GITHUB_OUTPUT" in act_text

    # Colab notebook JSON structure
    nb = json.loads((repo / "examples" / "causallint_demo.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5

    # pyproject.toml runtime deps remain strictly numpy, scipy, pandas (Python 3.10-safe check)
    pp_text = (repo / "pyproject.toml").read_text(encoding="utf-8")
    assert 'mcp = ["mcp>=1.2"]' in pp_text
    assert 'causallint-mcp = "causallint.mcp_server:main"' in pp_text
    assert "Topic :: Software Development :: Quality Assurance" in pp_text
    try:
        import tomllib  # Python 3.11+
    except ImportError:
        tomllib = None
    if tomllib is not None:
        pp = tomllib.loads(pp_text)
        dep_names = {d.split(">=")[0].split("==")[0].strip() for d in pp["project"]["dependencies"]}
        assert dep_names == {"numpy", "scipy", "pandas"}
        assert "mcp" in pp["project"]["optional-dependencies"]
        assert "causallint-mcp" in pp["project"]["scripts"]
