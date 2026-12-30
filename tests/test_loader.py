"""Tests for tolerant file loading, dirty numeric parsing, dimension detection, and zero-arg guidance."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causallint.formatters import format_suggestion
from causallint.loader import (
    clean_numeric_series,
    detect_candidate_dimensions,
    is_binary_numeric,
    load_table,
    suggest_columns,
)
from causallint.types import ParseHintError


def test_auto_detect_at_delimiter(tmp_path: Path) -> None:
    p = tmp_path / "at_sep.csv"
    p.write_text("variant@metric@region\ncontrol@10@north\ntreatment@12@south\n", encoding="utf-8")
    df, notes = load_table(p)
    assert list(df.columns) == ["variant", "metric", "region"]
    assert len(df) == 2
    assert any("@" in n for n in notes)


def test_auto_detect_semicolon_and_gbk(tmp_path: Path) -> None:
    p = tmp_path / "gbk_semi.csv"
    content = "variant;segment;metric\ncontrol;华东;100\ntreatment;华南;120\n"
    p.write_bytes(content.encode("gbk"))
    df, notes = load_table(p)
    assert list(df.columns) == ["variant", "segment", "metric"]
    assert df.loc[0, "segment"] == "华东"
    assert any("gbk" in n.lower() for n in notes)
    assert any(";" in n for n in notes)


def test_auto_detect_pipe_and_tab_delimiters(tmp_path: Path) -> None:
    p_pipe = tmp_path / "pipe.csv"
    p_pipe.write_text("variant|y|seg\ncontrol|1.5|a\ntreatment|2.5|b\n", encoding="utf-8")
    df_p, notes_p = load_table(p_pipe)
    assert list(df_p.columns) == ["variant", "y", "seg"]
    assert any("|" in n for n in notes_p)

    p_tab = tmp_path / "tab.tsv"
    p_tab.write_text("variant\ty\tseg\ncontrol\t1.5\ta\ntreatment\t2.5\tb\n", encoding="utf-8")
    df_t, notes_t = load_table(p_tab)
    assert list(df_t.columns) == ["variant", "y", "seg"]
    assert any("\\t" in n for n in notes_t)


def test_latin1_fallback_and_explicit_bad_encoding(tmp_path: Path) -> None:
    # Byte 0x80 + 0xE9 fails both utf-8 and gbk -> falls back cleanly to latin1
    p = tmp_path / "latin.csv"
    raw = b"variant,city,y\ncontrol,Caf\xe9\x80,10\ntreatment,Z\xfcrich\x80,12\n"
    p.write_bytes(raw)
    df, notes = load_table(p)
    assert len(df) == 2
    assert any("latin1" in n.lower() for n in notes)

    # Explicit wrong encoding raises ParseHintError with encoding hint
    with pytest.raises(ParseHintError) as exc_info:
        load_table(p, encoding="utf-8")
    assert "--encoding" in (exc_info.value.hint or "")


def test_load_from_stdin_and_strip_column_whitespace(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bytes = b" variant , metric , region \ncontrol,10,north\ntreatment,15,south\n"
    monkeypatch.setattr("sys.stdin", type("FakeStdin", (), {"buffer": io.BytesIO(fake_bytes)})())
    df, notes = load_table("-")
    assert list(df.columns) == ["variant", "metric", "region"]
    assert len(df) == 2
    assert notes == []


def test_file_not_found_empty_and_header_only_errors(tmp_path: Path) -> None:
    with pytest.raises(ParseHintError) as missing_exc:
        load_table(tmp_path / "does_not_exist.csv")
    assert "not found" in missing_exc.value.message.lower()

    empty = tmp_path / "empty.csv"
    empty.write_text("   \n  \n", encoding="utf-8")
    with pytest.raises(ParseHintError) as empty_exc:
        load_table(empty)
    assert "empty" in empty_exc.value.message.lower()

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("variant,metric\n", encoding="utf-8")
    with pytest.raises(ParseHintError) as h_exc:
        load_table(header_only)
    assert "0 data rows" in h_exc.value.message


def test_single_column_unparseable_raises_parse_hint_error(tmp_path: Path) -> None:
    p = tmp_path / "weird.csv"
    p.write_text("variant#metric#region\ncontrol#10#north\ntreatment#12#south\n", encoding="utf-8")
    with pytest.raises(ParseHintError) as exc_info:
        load_table(p)
    assert exc_info.value.preview_lines
    assert exc_info.value.hint is not None
    assert "--sep" in exc_info.value.hint

    # Colon separator is not in auto-detect candidates, so header-hint suggests --sep ":"
    p_colon = tmp_path / "colon.csv"
    p_colon.write_text("variant:metric:region\ncontrol:10:north\ntreatment:12:south\n", encoding="utf-8")
    with pytest.raises(ParseHintError) as c_exc:
        load_table(p_colon)
    assert '--sep ":"' in (c_exc.value.hint or "")


def test_parquet_missing_engine_or_corrupt_file_raises_parse_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pq_path = tmp_path / "bad.parquet"
    pq_path.write_bytes(b"not a valid parquet file")

    # Simulate missing optional pyarrow/fastparquet
    def _raise_import(*args, **kwargs):
        raise ImportError("No module named 'pyarrow'")

    monkeypatch.setattr(pd, "read_parquet", _raise_import)
    with pytest.raises(ParseHintError) as imp_exc:
        load_table(pq_path)
    assert "causallint[parquet]" in (imp_exc.value.hint or "")

    # Simulate corrupt parquet runtime error
    def _raise_corrupt(*args, **kwargs):
        raise ValueError("corrupt footer")

    monkeypatch.setattr(pd, "read_parquet", _raise_corrupt)
    with pytest.raises(ParseHintError) as cor_exc:
        load_table(pq_path)
    assert "failed to read parquet" in cor_exc.value.message.lower()


def test_real_parquet_roundtrip_and_check(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    from causallint import check
    from tests.fixtures import make_simpson_mean_trap

    pq_path = tmp_path / "simpson.parquet"
    df_orig = make_simpson_mean_trap()
    df_orig.to_parquet(pq_path, index=False)

    df_loaded, notes = load_table(pq_path)
    assert list(df_loaded.columns) == list(df_orig.columns)
    assert len(df_loaded) == len(df_orig)
    assert notes == []

    rep = check(pq_path, group="variant", metric="converted", mode="ab", n_permutations=0)
    assert rep.verdict == "DO_NOT_TRUST_YET"
    assert "SIMPSON_REVERSAL" in {f.code for f in rep.findings}


def test_clean_numeric_series_percent_commas_missing() -> None:
    s = pd.Series(["12.5%", "1,234.5", " NA ", "-", "null", "0%", " 42 "])
    cleaned, notes = clean_numeric_series(s, "rate")
    assert pytest.approx(cleaned.iloc[0], abs=1e-9) == 0.125
    assert pytest.approx(cleaned.iloc[1], abs=1e-9) == 1234.5
    assert pd.isna(cleaned.iloc[2])
    assert pd.isna(cleaned.iloc[3])
    assert pd.isna(cleaned.iloc[4])
    assert pytest.approx(cleaned.iloc[5], abs=1e-9) == 0.0
    assert pytest.approx(cleaned.iloc[6], abs=1e-9) == 42.0
    assert any("percentage" in n.lower() for n in notes)
    assert any("comma" in n.lower() for n in notes)


def test_clean_numeric_series_bool_currency_inf_and_garbage() -> None:
    # Native bool series
    b_clean, b_notes = clean_numeric_series(pd.Series([True, False, True]), "flag")
    assert list(b_clean) == [1.0, 0.0, 1.0]
    assert b_notes == []

    # Boolean text strings
    bt_clean, bt_notes = clean_numeric_series(pd.Series(["True", "false", "NA", "TRUE"]), "is_ok")
    assert bt_clean.iloc[0] == 1.0
    assert bt_clean.iloc[1] == 0.0
    assert pd.isna(bt_clean.iloc[2])
    assert bt_clean.iloc[3] == 1.0
    assert any("boolean text" in n.lower() for n in bt_notes)

    # All-missing string column
    all_na, na_notes = clean_numeric_series(pd.Series(["NA", "-", "null", None]), "empty_col")
    assert all_na.isna().all()
    assert na_notes == []

    # Multi-currency + negative percent + string inf + unparseable text
    dirty = pd.Series(["$1,200.50", "-€50.25", "RMB 300", "-10%", "inf", "-inf", "oops", "1.5e2"])
    d_clean, d_notes = clean_numeric_series(dirty, "amt")
    assert pytest.approx(d_clean.iloc[0], abs=1e-9) == 1200.50
    assert pytest.approx(d_clean.iloc[1], abs=1e-9) == -50.25
    assert pytest.approx(d_clean.iloc[2], abs=1e-9) == 300.0
    assert pytest.approx(d_clean.iloc[3], abs=1e-9) == -0.10
    assert pd.isna(d_clean.iloc[4])
    assert pd.isna(d_clean.iloc[5])
    assert pd.isna(d_clean.iloc[6])
    assert pytest.approx(d_clean.iloc[7], abs=1e-9) == 150.0
    assert any("currency" in n.lower() for n in d_notes)
    assert any("infinite" in n.lower() for n in d_notes)
    assert any("coerced 1" in n.lower() for n in d_notes)


def test_is_binary_numeric_variants() -> None:
    assert is_binary_numeric(pd.Series([0, 1, 0, np.nan]))
    assert is_binary_numeric(pd.Series([0.0, 0.0]))
    assert is_binary_numeric(pd.Series([1.0, 1.0]))
    assert not is_binary_numeric(pd.Series([np.nan, np.nan]))
    assert not is_binary_numeric(pd.Series([0, 1, 2]))
    assert not is_binary_numeric(pd.Series([0.0, 0.5, 1.0]))


def test_detect_candidate_dimensions_filtering() -> None:
    n = 60
    df = pd.DataFrame(
        {
            "group": ["c"] * 30 + ["t"] * 30,
            "y": np.linspace(1.0, 60.0, n),
            "row_seq": np.arange(1, n + 1),  # monotonic 1..N -> skipped
            "all_null": [np.nan] * n,  # empty -> skipped
            "const_col": ["same"] * n,  # constant -> skipped
            "sparse_ind": ["yes"] * 20 + [np.nan] * 40,  # 1 value + NaN -> KEPT
            "str_id": [f"id_{i}" for i in range(n)],  # high-card string ID -> skipped
            "order_id": np.arange(1000, 1000 + n),  # high-card numeric *_id -> skipped
            "many_cats": [f"cat_{i % 25}" for i in range(n)],  # >20 unique non-ID cat -> skipped
            "age": np.linspace(20.0, 75.0, n),  # continuous covariate -> KEPT
            "region": ["N", "S", "E"] * 20,  # low-card cat -> KEPT
        }
    )
    dims, notes = detect_candidate_dimensions(df, exclude={"group", "y"})
    assert set(dims) == {"sparse_ind", "age", "region"}
    assert any("row_seq" in note for note in notes)
    assert any("str_id" in note for note in notes)
    assert any("order_id" in note for note in notes)
    assert any("many_cats" in note for note in notes)


def test_zero_arg_suggest_columns() -> None:
    df = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(50)],
            "variant": ["control"] * 25 + ["treatment"] * 25,
            "orders": [1] * 50,
            "visits": [5] * 50,
            "pred_uplift": [0.1] * 50,
            "region": ["north", "south"] * 25,
        }
    )
    sug = suggest_columns(df, "sample.csv")
    assert sug.group == "variant"
    assert sug.unit == "user_id"
    assert sug.score_col == "pred_uplift"
    assert sug.numerator == "orders"
    assert sug.denominator == "visits"
    assert any("--num orders --den visits" in cmd for cmd in sug.commands)


def test_suggest_columns_multi_arm_time_only_and_formatter() -> None:
    # Multi-arm experiment + datetime column + spaced filename
    df_multi = pd.DataFrame(
        {
            "dt": pd.date_range("2026-01-01", periods=30, freq="D"),
            "variant": ["A", "B", "C"] * 10,
            "revenue": np.linspace(10.0, 40.0, 30),
        }
    )
    sug_m = suggest_columns(df_multi, "my export.csv")
    assert sug_m.time_col == "dt"
    assert sug_m.group is None
    assert any("Multi-arm column 'variant'" in n for n in sug_m.notes)
    assert any('"my export.csv"' in cmd for cmd in sug_m.commands)

    rendered = format_suggestion(sug_m, meta_warnings=["Auto-detected delimiter ';'."])
    assert "Note: Auto-detected delimiter ';'." in rendered
    assert "Multi-arm column 'variant'" in rendered
    assert "Suggested command(s):" in rendered

    # String ISO date + formatted numeric outcome + index column ignored
    df_str_dt = pd.DataFrame(
        {
            "Unnamed: 0": np.arange(20),
            "event_date": [f"2026-02-{d:02d}" for d in range(1, 21)],
            "arm": ["control"] * 10 + ["treatment"] * 10,
            "rate_pct": ["10.5%"] * 10 + ["12.0%"] * 10,
        }
    )
    sug_s = suggest_columns(df_str_dt, "dates.csv")
    assert sug_s.time_col == "event_date"
    assert sug_s.group == "arm"
    assert sug_s.metric == "rate_pct"
    assert any("--time event_date" in cmd for cmd in sug_s.commands)
