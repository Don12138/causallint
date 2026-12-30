"""Staggered DiD adoption and negative-weight Two-Way Fixed Effects (TWFE) risk probe."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from causallint.checks.temporal import _to_numeric_time
from causallint.stats import EPS
from causallint.types import Finding, MetricKind, MetricSpec, Severity


def run_staggered_did_check(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    spec: MetricSpec,
    *,
    time_col: str | None = None,
    cohort_time_col: str | None = None,
) -> list[Finding]:
    """Detect staggered adoption cohorts (negative-weight TWFE trap) and treatment switching off (1->0)."""
    findings: list[Finding] = []
    df_all = pd.concat([df_c, df_t], ignore_index=True)
    t_flag = np.concatenate([np.zeros(len(df_c), dtype=int), np.ones(len(df_t), dtype=int)])
    df_all["_cl_treat"] = t_flag

    # Mode A: Explicit --cohort-time column provided (e.g. adoption_year or cohort_week, NaN/0/inf for never-treated)
    if cohort_time_col is not None:
        c_num, _ = _to_numeric_time(df_all[cohort_time_col])
        c_num = c_num.where(np.isfinite(c_num), np.nan)
        valid_cohorts = c_num.dropna()
        # Exclude sentinel 0 or negative if clearly used as never-treated alongside positive periods
        pos_vals = valid_cohorts[valid_cohorts > 0]
        if len(pos_vals) > 0 and (valid_cohorts <= 0).any():
            cohort_series = pos_vals
            n_never = int((c_num.isna() | (c_num <= 0)).sum())
        else:
            cohort_series = valid_cohorts
            n_never = int(c_num.isna().sum())

        unique_cohorts = sorted(cohort_series.unique())
        if len(unique_cohorts) >= 2:
            # Check whether treatment effect varies across adoption cohorts (dynamic / cohort HTE)
            cohort_means: list[float] = []
            if spec.kind is not MetricKind.RATIO and spec.metric is not None:
                treated_rows = df_all.loc[df_all["_cl_treat"] == 1]
                for g_val in unique_cohorts:
                    sub = treated_rows.loc[c_num.loc[treated_rows.index] == g_val, spec.metric].dropna()
                    if len(sub) >= 5:
                        cohort_means.append(float(sub.mean()))
            sev = Severity.CRITICAL if (len(unique_cohorts) >= 3 and n_never == 0) else Severity.WARNING
            never_note = (
                "No never-treated control group present (all cohorts eventually adopt -> highest negative-weight risk)."
                if n_never == 0
                else f"Never-treated rows={n_never}."
            )
            findings.append(
                Finding(
                    code="STAGGERED_ADOPTION_TWFE_RISK",
                    check="staggered",
                    severity=sev,
                    dimension=cohort_time_col,
                    summary=(
                        f"Staggered treatment adoption across {len(unique_cohorts)} distinct cohorts in "
                        f"'{cohort_time_col}'. {never_note} Naive Two-Way Fixed Effects (TWFE) can assign "
                        "negative weights and even reverse sign when treatment effects evolve over time."
                    ),
                    next_question=(
                        "Use a heterogeneity-robust staggered DiD estimator (e.g. Callaway & Sant'Anna, "
                        "Sun & Abraham, or Borusyak-Jaravel-Spiess) instead of standard TWFE."
                    ),
                    details={
                        "cohort_time_col": cohort_time_col,
                        "n_adoption_cohorts": len(unique_cohorts),
                        "cohorts": [float(c) for c in unique_cohorts[:15]],
                        "never_treated_rows": n_never,
                        "treated_cohort_outcome_means": cohort_means[:10],
                    },
                )
            )
        return findings

    # Mode B: Auto-detect staggered panel adoption from --unit + --time
    if not (spec.unit and time_col):
        return []

    t_num, _ = _to_numeric_time(df_all[time_col])
    t_num = t_num.where(np.isfinite(t_num), np.nan)
    panel = df_all.loc[df_all[spec.unit].notna() & t_num.notna()].copy()
    if len(panel) < 20:
        return []
    panel["_cl_time"] = t_num.loc[panel.index]
    panel = panel.sort_values([spec.unit, "_cl_time"])

    first_adopt: list[float] = []
    never_treated_units = 0
    always_treated_units = 0
    switched_off_units = 0
    dynamic_slopes_p: list[float] = []

    for _, grp in panel.groupby(spec.unit, observed=True):
        tr = grp["_cl_treat"].to_numpy(dtype=int)
        ts = grp["_cl_time"].to_numpy(dtype=float)
        if np.all(tr == 0):
            never_treated_units += 1
            continue
        if np.all(tr == 1):
            always_treated_units += 1
            continue
        first_idx = int(np.argmax(tr == 1))
        first_adopt.append(float(ts[first_idx]))
        # Check whether treatment ever switches back 1 -> 0 after adoption
        if np.any(tr[first_idx:] == 0):
            switched_off_units += 1

    unique_cohorts = sorted(set(first_adopt))
    if switched_off_units > 0:
        findings.append(
            Finding(
                code="TREATMENT_SWITCHING_OFF",
                check="staggered",
                severity=Severity.WARNING,
                dimension=spec.unit,
                summary=(
                    f"{switched_off_units} unit(s) on '{spec.unit}' switch treatment OFF (1 -> 0) over '{time_col}', "
                    "violating staggered irreversibility and risking carryover contamination."
                ),
                next_question=(
                    "Does treatment have persistent carryover after being turned off? "
                    "If yes, previously treated units cannot serve as clean controls."
                ),
                details={"switched_off_units": switched_off_units, "unit_col": spec.unit, "time_col": time_col},
            )
        )

    if len(unique_cohorts) >= 2:
        # Check if post-adoption outcome shifts dynamically with exposure duration (event time >= 0)
        if spec.kind is not MetricKind.RATIO and spec.metric is not None:
            adopt_map = {}
            for uid, grp in panel.groupby(spec.unit, observed=True):
                tr = grp["_cl_treat"].to_numpy(dtype=int)
                ts = grp["_cl_time"].to_numpy(dtype=float)
                if np.any(tr == 1) and not np.all(tr == 1):
                    adopt_map[uid] = float(ts[int(np.argmax(tr == 1))])
            if adopt_map:
                post_mask = panel[spec.unit].isin(adopt_map) & (panel["_cl_treat"] == 1)
                sub_p = panel.loc[post_mask].copy()
                sub_p["_rel_t"] = sub_p["_cl_time"] - sub_p[spec.unit].map(adopt_map)
                valid_p = sub_p[["_rel_t", spec.metric]].dropna()
                if len(valid_p) >= 20 and float(valid_p["_rel_t"].std()) > EPS and float(valid_p[spec.metric].std()) > EPS:
                    lr = stats.linregress(valid_p["_rel_t"].to_numpy(dtype=float), valid_p[spec.metric].to_numpy(dtype=float))
                    dynamic_slopes_p.append(float(lr.pvalue))

        has_dynamic = bool(dynamic_slopes_p and dynamic_slopes_p[0] < 0.05)
        sev = Severity.CRITICAL if (len(unique_cohorts) >= 3 and (never_treated_units == 0 or has_dynamic)) else Severity.WARNING
        findings.append(
            Finding(
                code="STAGGERED_ADOPTION_TWFE_RISK",
                check="staggered",
                severity=sev,
                dimension=time_col,
                summary=(
                    f"Staggered panel adoption detected across {len(unique_cohorts)} distinct adoption times "
                    f"on '{time_col}' (never-treated units={never_treated_units}, always-treated={always_treated_units}). "
                    "Standard Two-Way Fixed Effects (TWFE) can yield negative weights and biased/flipped estimates."
                ),
                next_question=(
                    "Use cohort-specific DiD (Callaway-Sant'Anna / Sun-Abraham) rather than pooled TWFE."
                ),
                details={
                    "n_adoption_cohorts": len(unique_cohorts),
                    "cohorts": unique_cohorts[:15],
                    "never_treated_units": never_treated_units,
                    "always_treated_units": always_treated_units,
                    "dynamic_post_trend_p": dynamic_slopes_p[0] if dynamic_slopes_p else None,
                },
            )
        )

    return findings
