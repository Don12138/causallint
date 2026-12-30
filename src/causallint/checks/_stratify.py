"""Shared stratification helper preserving full-row coverage for exact decompositions."""

from __future__ import annotations

import numpy as np
import pandas as pd

MISSING_STRATUM = "(missing)"
OTHER_STRATUM = "__OTHER__"


def discretize_dimension(series: pd.Series, max_bins: int = 4) -> tuple[pd.Series, bool]:
    """Convert a discrete or continuous series into string stratum labels including '(missing)'."""
    is_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    if is_num:
        # Treat ±inf as missing so qcut / interval math never emits RuntimeWarning
        arr = series.to_numpy(dtype=float)
        clean_s = pd.Series(np.where(np.isfinite(arr), arr, np.nan), index=series.index)
    else:
        clean_s = series
    non_null = clean_s.dropna()
    nunique = int(non_null.nunique())

    if is_num and nunique > 10:
        # Quantile-bin continuous covariates into clean labeled intervals
        try:
            binned = pd.qcut(non_null, q=min(max_bins, nunique), duplicates="drop", precision=2)
            out = pd.Series(MISSING_STRATUM, index=series.index, dtype="object")
            out.loc[non_null.index] = binned.astype(str)
            return out, True
        except ValueError:
            pass

    out = pd.Series(MISSING_STRATUM, index=series.index, dtype="object")
    if len(non_null) > 0:
        out.loc[non_null.index] = non_null.astype(str)
    return out, False
