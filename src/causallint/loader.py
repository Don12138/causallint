"""Tolerant table loading, dirty numeric cleaning, and zero-argument column inference."""

from __future__ import annotations

import csv
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from causallint.types import ColumnSuggestion, ParseHintError

CANDIDATE_ENCODINGS = ("utf-8-sig", "utf-8", "gbk", "latin1")
CANDIDATE_SEPARATORS = (",", "\t", ";", "|", "@")
MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "-"}

_GROUP_NAME_HINTS = (
    "variant",
    "group",
    "treatment",
    "treated",
    "treat",
    "intervention",
    "medication",
    "policy",
    "campaign",
    "exposed",
    "arm",
    "bucket",
    "experiment",
    "cohort",
    "period",
    "is_treated",
)
_UNIT_NAME_HINTS = ("user_id", "userid", "uid", "customer_id", "account_id", "entity_id", "session_id", "schoolid", "store_id", "storeid", "id")
_INDEX_LIKE_NAMES = {"rownames", "unnamed: 0", "index", "row_id", "rowid"}
_TIME_NAME_HINTS = ("date", "day", "week", "month", "year", "time", "timestamp", "ds", "dt", "period")
_SCORE_NAME_HINTS = ("uplift", "cate", "ite", "tau_hat", "pred_uplift", "uplift_score", "cate_score", "treatment_effect")
_OUTCOME_NAME_HINTS = (
    "revenue",
    "spend",
    "sales",
    "cigsale",
    "conversion",
    "converted",
    "visit",
    "recovery",
    "outcome",
    "achievement",
    "retention",
    "admitted",
    "kpi",
    "re78",
    "y",
)
_DENOM_NAME_HINTS = ("visits", "sessions", "impressions", "views", "exposures", "trials", "den", "denom", "clicks")
_NUM_NAME_HINTS = ("conversions", "orders", "clicks", "purchases", "successes", "revenue", "num", "events")

_CURRENCY_RE = re.compile(r"^\s*([+-]?)\s*(?:US\$|USD|RMB|CNY|EUR|GBP|[$€£¥])\s*(.*)$")
_ID_SUFFIX_RE = re.compile(r"(?:^id$|_id$|^id_|[a-z]+id\d*$)")


def _read_raw_bytes(source: str | Path) -> tuple[bytes, str]:
    if str(source) == "-":
        raw = sys.stdin.buffer.read()
        return raw, "-"
    path = Path(source)
    if not path.exists():
        raise ParseHintError(
            f"File not found: {source}",
            hint="Check the file path and run `causallint <file>` to inspect columns.",
        )
    return path.read_bytes(), str(source)


def _decode_bytes(raw: bytes, encoding: str | None) -> tuple[str, str]:
    if encoding:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError as exc:
            raise ParseHintError(
                f"Failed to decode input with encoding '{encoding}': {exc}",
                hint="Try `--encoding utf-8-sig`, `--encoding gbk`, or `--encoding latin1`.",
            ) from exc

    for enc in CANDIDATE_ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("latin1", errors="replace"), "latin1"


def _detect_separator(text: str) -> tuple[str, int]:
    non_empty = [line for line in text.splitlines() if line.strip()][:30]
    if not non_empty:
        return ",", 0

    best_sep = ","
    best_score = -1.0
    best_cols = 1

    for sep in CANDIDATE_SEPARATORS:
        counts: list[int] = []
        for line in non_empty:
            try:
                parsed = next(csv.reader([line], delimiter=sep))
                counts.append(len(parsed))
            except csv.Error:
                counts.append(1)
        if not counts:
            continue
        header_cols = counts[0]
        if header_cols < 2:
            continue
        consistent = sum(1 for c in counts if c == header_cols) / len(counts)
        if consistent < 0.7:
            continue
        # Prefer high consistency first, then reasonable column count (prefer ','/'\t' on tie)
        tie_bonus = 0.01 if sep in (",", "\t") else 0.0
        score = consistent * 100.0 + min(header_cols, 50) * 0.5 + tie_bonus
        if score > best_score:
            best_score = score
            best_sep = sep
            best_cols = header_cols

    return best_sep, best_cols


def _suggest_sep_from_header(header_line: str) -> str | None:
    for ch in ("@", "|", ";", "\t", ",", ":"):
        if header_line.count(ch) >= 1:
            return ch
    return None


def load_table(
    source: str | Path,
    sep: str | None = None,
    encoding: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Load CSV, TSV, Parquet, or stdin ('-') with encoding and delimiter auto-detection."""
    warnings_meta: list[str] = []
    source_str = str(source)

    if source_str != "-" and Path(source_str).suffix.lower() == ".parquet":
        try:
            df = pd.read_parquet(source_str)
        except ImportError as exc:
            raise ParseHintError(
                "Reading .parquet files requires an optional parquet engine (`pyarrow` or `fastparquet`).",
                hint='Install with: pip install "causallint[parquet]" (or pip install pyarrow).',
            ) from exc
        except Exception as exc:
            raise ParseHintError(
                f"Failed to read parquet file '{source_str}': {exc}",
                hint="Verify the parquet file is valid or export to CSV.",
            ) from exc
        return df, warnings_meta

    raw, label = _read_raw_bytes(source)
    if not raw.strip():
        raise ParseHintError(
            f"Input '{label}' is empty.",
            hint="Provide a non-empty CSV/TSV/Parquet file with a header row and at least 2 columns.",
        )

    text, detected_enc = _decode_bytes(raw, encoding)
    if encoding is None and detected_enc not in ("utf-8", "utf-8-sig"):
        warnings_meta.append(f"Auto-detected file encoding '{detected_enc}'.")

    non_empty_lines = [line for line in text.splitlines() if line.strip()]
    preview = non_empty_lines[:3]

    chosen_sep = sep
    if chosen_sep is None:
        detected_sep, n_cols = _detect_separator(text)
        chosen_sep = detected_sep
        if n_cols >= 2 and detected_sep != ",":
            sep_display = "\\t" if detected_sep == "\t" else detected_sep
            warnings_meta.append(f"Auto-detected delimiter '{sep_display}'.")

    try:
        df = pd.read_csv(
            io.StringIO(text),
            sep=chosen_sep,
            keep_default_na=True,
            na_values=["NA", "N/A", "null", "None", "NULL", "NaN", "-", ""],
        )
    except Exception as exc:
        guessed = _suggest_sep_from_header(preview[0]) if preview else None
        fix_cmd = f'causallint check "{label}" --sep "{guessed}"' if guessed else f'causallint check "{label}" --sep "<char>"'
        raise ParseHintError(
            f"Could not parse '{label}' with delimiter '{chosen_sep}': {exc}",
            preview_lines=preview,
            hint=f"Try: {fix_cmd}",
        ) from exc

    # Strip whitespace around column names
    cleaned_cols = [str(c).strip() for c in df.columns]
    if cleaned_cols != list(df.columns):
        df.columns = cleaned_cols

    if df.shape[1] < 2:
        guessed = _suggest_sep_from_header(preview[0]) if preview else None
        if guessed and guessed != chosen_sep:
            hint = f'Try: causallint check "{label}" --sep "{guessed}"'
        else:
            hint = f'Parsed only 1 column. Specify the delimiter explicitly, e.g.: causallint check "{label}" --sep "@"'
        raise ParseHintError(
            f"Parsed only {df.shape[1]} column(s) from '{label}' using delimiter '{chosen_sep}'.",
            preview_lines=preview,
            hint=hint,
        )

    if df.shape[0] == 0:
        raise ParseHintError(
            f"Input '{label}' has a header but 0 data rows.",
            preview_lines=preview,
            hint="Provide a dataset with at least 2 rows across control and treatment groups.",
        )

    return df, warnings_meta


def _is_monotonic_row_index(series: pd.Series) -> bool:
    """Detect sequential integer index columns like 0..N-1 or 1..N."""
    if not pd.api.types.is_integer_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    if series.isna().any() or len(series) < 10:
        return False
    arr = series.to_numpy(dtype=np.int64)
    start = int(arr[0])
    if start not in (0, 1):
        return False
    return bool(np.array_equal(arr, np.arange(start, start + len(arr), dtype=np.int64)))


def clean_numeric_series(series: pd.Series, col_name: str) -> tuple[pd.Series, list[str]]:
    """Safely parse numeric strings with %, currency symbols, commas, whitespace, inf, and missing tokens."""
    notes: list[str] = []
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float), notes
    if pd.api.types.is_numeric_dtype(series):
        out = pd.to_numeric(series, errors="coerce").astype(float)
        inf_mask = np.isinf(out.to_numpy(dtype=float))
        if bool(inf_mask.any()):
            out = out.mask(inf_mask, np.nan)
            notes.append(f"Replaced {int(inf_mask.sum())} infinite value(s) in '{col_name}' with NaN.")
        return out, notes

    as_str = series.astype("string").str.strip()
    lower = as_str.str.lower()
    is_missing = series.isna() | lower.isin(MISSING_TOKENS)

    non_missing = as_str[~is_missing]
    if len(non_missing) == 0:
        return pd.Series(np.nan, index=series.index, dtype=float), notes

    # Boolean text values ("true"/"false")
    unique_lower = set(non_missing.str.lower().unique())
    if unique_lower.issubset({"true", "false"}):
        mapped = pd.Series(np.nan, index=series.index, dtype=float)
        mapped[~is_missing] = (non_missing.str.lower() == "true").astype(float)
        notes.append(f"Converted boolean text column '{col_name}' to 0/1.")
        return mapped, notes

    # Strip leading currency symbols (e.g. "$1,234.50", "-$50", "€99.9")
    has_currency = False
    stripped_vals: list[str] = []
    for raw_v in non_missing.tolist():
        m = _CURRENCY_RE.match(str(raw_v))
        if m:
            has_currency = True
            stripped_vals.append(f"{m.group(1)}{m.group(2).strip()}")
        else:
            stripped_vals.append(str(raw_v))
    working = pd.Series(stripped_vals, index=non_missing.index, dtype="string")

    pct_mask = working.str.endswith("%")
    has_pct = bool(pct_mask.any())
    has_commas = bool(working.str.contains(",", regex=False).any())

    cleaned = working.str.replace(",", "", regex=False)
    cleaned_no_pct = cleaned.str.rstrip("%").str.strip()
    numeric_vals = pd.to_numeric(cleaned_no_pct, errors="coerce")

    if has_currency:
        notes.append(f"Stripped currency symbols in '{col_name}'.")
    if has_pct:
        numeric_vals = numeric_vals.where(~pct_mask, numeric_vals / 100.0)
        notes.append(f"Cleaned percentage strings in '{col_name}' (e.g. '12.5%' -> 0.125).")
    if has_commas:
        notes.append(f"Stripped thousands-separator commas in '{col_name}'.")

    arr_vals = numeric_vals.to_numpy(dtype=float)
    inf_mask = np.isinf(arr_vals)
    if bool(inf_mask.any()):
        arr_vals = np.where(inf_mask, np.nan, arr_vals)
        notes.append(f"Replaced {int(inf_mask.sum())} infinite value(s) in '{col_name}' with NaN.")

    coerced_bad = int(np.isnan(arr_vals).sum()) - int(inf_mask.sum())
    if coerced_bad > 0:
        notes.append(f"Coerced {coerced_bad} unparseable value(s) in '{col_name}' to NaN.")

    out = pd.Series(np.nan, index=series.index, dtype=float)
    out.loc[~is_missing] = arr_vals
    return out, notes


def is_binary_numeric(series: pd.Series) -> bool:
    """Return True if non-null values are strictly a subset of {0, 1}."""
    valid = series.dropna()
    if len(valid) == 0:
        return False
    uniq = set(np.unique(valid.to_numpy(dtype=float)))
    return uniq.issubset({0.0, 1.0}) and len(uniq) >= 1


def detect_candidate_dimensions(
    df: pd.DataFrame,
    exclude: set[str],
    max_cardinality: int = 20,
) -> tuple[list[str], list[str]]:
    """Select discrete and continuous candidate dimensions while skipping high-cardinality ID columns."""
    dims: list[str] = []
    skipped_notes: list[str] = []
    n_rows = len(df)

    for col in df.columns:
        if col in exclude:
            continue
        col_low = col.lower()
        series = df[col]
        if col_low in _INDEX_LIKE_NAMES or _is_monotonic_row_index(series):
            skipped_notes.append(f"Skipped row-index column '{col}'.")
            continue
        non_null = series.dropna()
        n_valid = len(non_null)
        if n_valid == 0:
            continue
        nunique = int(non_null.nunique())
        has_missing = bool(series.isna().any())
        # Keep 1-non-null + NaN sparse indicator columns (2 real strata: value vs '(missing)')
        if nunique < 2 and not (nunique == 1 and has_missing):
            continue

        unique_ratio = nunique / max(n_valid, 1)
        is_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

        # Skip high-cardinality identifier columns
        if not is_num and unique_ratio > 0.90 and nunique > max_cardinality:
            skipped_notes.append(f"Skipped likely ID column '{col}' ({nunique}/{n_rows} unique).")
            continue
        if is_num and unique_ratio > 0.90 and _ID_SUFFIX_RE.search(col_low):
            skipped_notes.append(f"Skipped likely numeric ID column '{col}' ({nunique}/{n_rows} unique).")
            continue

        if nunique <= max_cardinality:
            dims.append(col)
        elif is_num:
            # Continuous covariate: will be quantile-binned in stratification checks
            dims.append(col)
        else:
            skipped_notes.append(
                f"Skipped high-cardinality categorical column '{col}' ({nunique} unique > {max_cardinality})."
            )

    return dims, skipped_notes


_NUM_CLEAN_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")


def _looks_like_numeric_column(series: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return True
    sample = series.dropna().astype("string").str.strip().head(50)
    if len(sample) == 0:
        return False
    cleaned = sample.str.replace(",", "", regex=False).str.rstrip("%").str.strip()
    matches = cleaned.str.match(_NUM_CLEAN_RE).mean()
    return float(matches) >= 0.8


def _looks_like_time_column(col_name: str, series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    lower = col_name.lower()
    if any(hint == lower or lower.endswith(f"_{hint}") or lower.startswith(f"{hint}_") for hint in _TIME_NAME_HINTS):
        if pd.api.types.is_numeric_dtype(series):
            return int(series.dropna().nunique()) >= 4
        sample = series.dropna().astype("string").head(30)
        if len(sample) == 0:
            return False
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return float(parsed.notna().mean()) >= 0.8
    return False


def suggest_columns(df: pd.DataFrame, source: str) -> ColumnSuggestion:
    """Inspect a dataframe with zero flags and recommend runnable causallint commands."""
    n_rows, n_cols = df.shape
    notes: list[str] = []

    group_col: str | None = None
    unit_col: str | None = None
    time_col: str | None = None
    score_col: str | None = None
    numeric_cols: list[str] = []

    # 1. Identify unit, time, score, and binary group candidates
    binary_candidates: list[tuple[int, str]] = []
    multi_arm_notes: list[str] = []
    for col in df.columns:
        lower = col.lower()
        if lower in _INDEX_LIKE_NAMES:
            continue
        series = df[col]
        non_null = series.dropna()
        nunique = int(non_null.nunique())

        is_id_name = lower in _UNIT_NAME_HINTS or bool(_ID_SUFFIX_RE.search(lower))
        if unit_col is None and is_id_name and nunique >= 2:
            unit_col = col

        if time_col is None and _looks_like_time_column(col, series):
            time_col = col

        if score_col is None and _looks_like_numeric_column(series) and any(h in lower for h in _SCORE_NAME_HINTS):
            score_col = col

        if nunique == 2:
            priority = 0
            if any(h == lower or h in lower for h in _GROUP_NAME_HINTS):
                priority = 2
            elif not pd.api.types.is_numeric_dtype(series):
                priority = 1
            binary_candidates.append((priority, col))
        elif 3 <= nunique <= 5 and (any(h in lower for h in _GROUP_NAME_HINTS) or lower == "segment"):
            vals = ", ".join(str(v) for v in non_null.value_counts().head(4).index)
            multi_arm_notes.append(
                f"Multi-arm column '{col}' has {nunique} values ({vals}); use `--group {col} --control <v1> --treatment <v2>` to compare two arms."
            )

        if _looks_like_numeric_column(series):
            numeric_cols.append(col)

    notes.extend(multi_arm_notes[:2])
    if binary_candidates:
        binary_candidates.sort(key=lambda x: (-x[0], df.columns.get_loc(x[1])))
        group_col = binary_candidates[0][1]
    elif time_col is not None:
        notes.append(
            f"No 2-level group column found; '{time_col}' looks like a time column (you can create a pre/post group column or specify --control/--treatment)."
        )

    # 2. Identify metric or numerator/denominator candidates (prefer outcome-named or rightmost numeric column)
    excluded_metric = {c for c in (group_col, unit_col, time_col, score_col) if c}
    metric_candidates = [
        c
        for c in numeric_cols
        if c not in excluded_metric
        and c.lower() not in _INDEX_LIKE_NAMES
        and not _ID_SUFFIX_RE.search(c.lower())
        and c.lower() not in {"state", "zip", "zipcode"}
    ]
    if not metric_candidates:
        metric_candidates = [c for c in numeric_cols if c not in excluded_metric and c.lower() not in _INDEX_LIKE_NAMES]

    num_col: str | None = None
    den_col: str | None = None
    for c in metric_candidates:
        low = c.lower()
        if den_col is None and any(h in low for h in _DENOM_NAME_HINTS):
            den_col = c
        elif num_col is None and any(h in low for h in _NUM_NAME_HINTS):
            num_col = c
    if num_col == den_col:
        num_col = None

    outcome_hits = [
        c
        for c in metric_candidates
        if c.lower() == "y" or any(h != "y" and h in c.lower() for h in _OUTCOME_NAME_HINTS)
    ]
    if outcome_hits:
        metric_col = outcome_hits[-1]
    elif metric_candidates:
        metric_col = metric_candidates[-1]
    else:
        metric_col = None
    if num_col and metric_col is None:
        metric_col = num_col

    exclude_dims = {c for c in (group_col, metric_col, unit_col, time_col, score_col) if c}
    dims, _ = detect_candidate_dimensions(df, exclude=exclude_dims)

    # 3. Build copy-pasteable commands
    commands: list[str] = []
    q_src = f'"{source}"' if " " in source else source
    extra_flags = ""
    if unit_col:
        extra_flags += f" --unit {unit_col}"
    if time_col and time_col != group_col:
        extra_flags += f" --time {time_col}"
    if score_col:
        extra_flags += f" --score {score_col}"

    if group_col and metric_col:
        commands.append(f"causallint check {q_src} --group {group_col} --metric {metric_col}{extra_flags}")
    if group_col and num_col and den_col:
        commands.append(
            f"causallint check {q_src} --group {group_col} --num {num_col} --den {den_col}{extra_flags}"
        )
    if not commands:
        notes.append("Could not confidently infer both --group and --metric; specify them explicitly.")
        commands.append(f"causallint check {q_src} --group <group_col> --metric <metric_col>")

    return ColumnSuggestion(
        source=source,
        n_rows=n_rows,
        n_cols=n_cols,
        group=group_col,
        metric=metric_col,
        numerator=num_col,
        denominator=den_col,
        unit=unit_col,
        time_col=time_col,
        score_col=score_col,
        candidate_dims=dims[:8],
        commands=commands,
        notes=notes,
    )
