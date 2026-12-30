"""Cross-stratum Heterogeneous Treatment Effect (HTE) detector via Cochran's Q and Higgins' I^2."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from causallint.checks._stratify import OTHER_STRATUM, discretize_dimension
from causallint.stats import EPS, bh_fdr, evaluate_metric
from causallint.types import Finding, MetricSpec, Severity


def run_hte_heterogeneity_check(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    dims: list[str],
    spec: MetricSpec,
    min_stratum_n: int = 10,
    alpha: float = 0.05,
) -> list[Finding]:
    """Detect statistically significant cross-stratum effect heterogeneity using Cochran's Q."""
    candidates: list[dict[str, object]] = []

    for dim in dims:
        combined = pd.concat([df_c[dim], df_t[dim]], ignore_index=True)
        labels_all, _ = discretize_dimension(combined)
        lab_c = labels_all.iloc[: len(df_c)].set_axis(df_c.index)
        lab_t = labels_all.iloc[len(df_c) :].set_axis(df_t.index)
        common_keys = sorted(set(lab_c.unique()) & set(lab_t.unique()))

        diffs: list[float] = []
        weights: list[float] = []
        strata_info: list[dict[str, float | str]] = []

        for key in common_keys:
            if key == OTHER_STRATUM:
                continue
            sc = df_c.loc[lab_c == key]
            st = df_t.loc[lab_t == key]
            if len(sc) < min_stratum_n or len(st) < min_stratum_n:
                continue
            res = evaluate_metric(sc, st, spec, alpha=alpha)
            if np.isfinite(res.abs_diff) and np.isfinite(res.se) and res.se > EPS:
                diffs.append(float(res.abs_diff))
                weights.append(1.0 / (res.se**2))
                strata_info.append(
                    {
                        "stratum": str(key),
                        "abs_diff": float(res.abs_diff),
                        "se": float(res.se),
                        "p_value": float(res.p_value),
                    }
                )

        k = len(diffs)
        if k < 2:
            continue
        w_arr = np.asarray(weights, dtype=float)
        d_arr = np.asarray(diffs, dtype=float)
        w_sum = float(np.sum(w_arr))
        if w_sum <= EPS:
            continue
        pooled = float(np.sum(w_arr * d_arr) / w_sum)
        q_stat = float(np.sum(w_arr * (d_arr - pooled) ** 2))
        df_q = k - 1
        p_q = float(stats.chi2.sf(q_stat, df_q))
        i2_pct = float(max(0.0, (q_stat - df_q) / max(q_stat, EPS)) * 100.0)

        sig_pos = any(float(s["p_value"]) < alpha and float(s["abs_diff"]) > 0 for s in strata_info)
        sig_neg = any(float(s["p_value"]) < alpha and float(s["abs_diff"]) < 0 for s in strata_info)
        candidates.append(
            {
                "dimension": dim,
                "k": k,
                "q_stat": q_stat,
                "p_value": p_q,
                "i2_pct": i2_pct,
                "pooled_diff": pooled,
                "opposite_sig_signs": sig_pos and sig_neg,
                "strata": strata_info,
            }
        )

    if not candidates:
        return []

    q_vals = bh_fdr([float(c["p_value"]) for c in candidates])
    findings: list[Finding] = []
    for cand, q_val in zip(candidates, q_vals, strict=True):
        i2 = float(cand["i2_pct"])
        opp = bool(cand["opposite_sig_signs"])
        dim = str(cand["dimension"])
        p_val = float(cand["p_value"])
        if q_val < alpha and i2 >= 50.0:
            sev = Severity.WARNING if (opp and q_val < 0.01) else Severity.INFO
            strata_list = cand["strata"]
            assert isinstance(strata_list, list)
            best = max(strata_list, key=lambda s: float(s["abs_diff"]))
            worst = min(strata_list, key=lambda s: float(s["abs_diff"]))
            opp_note = " with opposing significant directions" if opp else ""
            findings.append(
                Finding(
                    code="HTE_SIGNIFICANT_HETEROGENEITY",
                    check="hte",
                    severity=sev,
                    dimension=dim,
                    summary=(
                        f"Substantial treatment effect heterogeneity along '{dim}'{opp_note}: "
                        f"Cochran's Q={float(cand['q_stat']):.2f} (p={p_val:.3g}, BH q={q_val:.3g}, I^2={i2:.0f}%), "
                        f"ranging from {worst['stratum']} ({float(worst['abs_diff']):+.4g}) to "
                        f"{best['stratum']} ({float(best['abs_diff']):+.4g})."
                    ),
                    next_question=(
                        f"A single global ATE hides different responses across '{dim}'. "
                        "Verify whether this heterogeneity reflects pre-treatment segments suitable for targeted rollout."
                    ),
                    details={
                        "dimension": dim,
                        "k_strata": int(cand["k"]),
                        "cochran_q": float(cand["q_stat"]),
                        "p_value": p_val,
                        "q_value": q_val,
                        "i2_pct": i2,
                        "opposite_sig_signs": opp,
                        "strata": strata_list,
                    },
                )
            )

    findings.sort(key=lambda f: float(f.details.get("cochran_q", 0.0)), reverse=True)
    return findings
