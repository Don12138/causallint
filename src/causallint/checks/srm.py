"""Mode-aware SRM, covariate balance, suspected post-treatment, leakage, and duplicate checks."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from causallint.stats import EPS, bh_fdr, compute_smd, welch_t_test
from causallint.types import Finding, MetricKind, MetricSpec, Severity


def _cramers_v(contingency: np.ndarray, chi2_stat: float) -> float:
    n = float(contingency.sum())
    r, k = contingency.shape
    denom = n * max(min(r - 1, k - 1), 1)
    if denom <= EPS:
        return 0.0
    return math.sqrt(max(chi2_stat / denom, 0.0))


def run_srm_and_balance_checks(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    dims: list[str],
    spec: MetricSpec,
    resolved_mode: str,
    expected_ratio: float | None = None,
    post_treatment: list[str] | None = None,
) -> list[Finding]:
    """Check Sample Ratio Mismatch, covariate imbalance, suspected mediators, leakage, and duplicates."""
    findings: list[Finding] = []
    post_set = set(post_treatment or [])

    # 1. Sample Ratio Mismatch (at unit level if --unit is set, else row level)
    if spec.unit:
        n_c = int(df_c[spec.unit].dropna().nunique())
        n_t = int(df_t[spec.unit].dropna().nunique())
        entity_label = f"unique '{spec.unit}'"
    else:
        n_c = len(df_c)
        n_t = len(df_t)
        entity_label = "rows"

    n_total = n_c + n_t
    srm_failed = False

    if n_total >= 20:
        obs_ratio = n_t / n_total
        if resolved_mode == "ab" or expected_ratio is not None:
            exp_t = expected_ratio if expected_ratio is not None else 0.5
            exp_counts = np.array([n_total * (1.0 - exp_t), n_total * exp_t], dtype=float)
            obs_counts = np.array([n_c, n_t], dtype=float)
            chi2_stat, p_srm = stats.chisquare(obs_counts, f_exp=exp_counts)
            p_srm = float(p_srm)
            if p_srm < 0.001:
                srm_failed = True
                findings.append(
                    Finding(
                        code="SRM_DETECTED",
                        check="srm",
                        severity=Severity.CRITICAL,
                        dimension=None,
                        summary=(
                            f"Sample Ratio Mismatch (SRM): observed {n_c} vs {n_t} {entity_label} "
                            f"({(1 - obs_ratio) * 100:.1f}% / {obs_ratio * 100:.1f}%) against expected "
                            f"{(1 - exp_t) * 100:.1f}% / {exp_t * 100:.1f}% (chi2 p={p_srm:.2e})."
                        ),
                        next_question=(
                            "Is traffic randomization broken, filtered asymmetrically, or was the planned "
                            "allocation ratio different (pass --expected-ratio)?"
                        ),
                        details={
                            "n_control": n_c,
                            "n_treatment": n_t,
                            "observed_treatment_share": obs_ratio,
                            "expected_treatment_share": exp_t,
                            "chi2": float(chi2_stat),
                            "p_value": p_srm,
                        },
                    )
                )
            elif p_srm < 0.01:
                srm_failed = True
                findings.append(
                    Finding(
                        code="SRM_DETECTED",
                        check="srm",
                        severity=Severity.WARNING,
                        dimension=None,
                        summary=(
                            f"Possible Sample Ratio Mismatch: observed {n_c} vs {n_t} {entity_label} "
                            f"({(1 - obs_ratio) * 100:.1f}% / {obs_ratio * 100:.1f}%) vs expected "
                            f"{(1 - exp_t) * 100:.1f}% / {exp_t * 100:.1f}% (chi2 p={p_srm:.4g})."
                        ),
                        next_question="Verify experiment assignment hashing and logging before trusting lifts.",
                        details={
                            "n_control": n_c,
                            "n_treatment": n_t,
                            "observed_treatment_share": obs_ratio,
                            "expected_treatment_share": exp_t,
                            "chi2": float(chi2_stat),
                            "p_value": p_srm,
                        },
                    )
                )
        else:
            # Observational / before-after mode: never falsely alarm CRITICAL on unequal group sizes
            if obs_ratio < 0.35 or obs_ratio > 0.65:
                findings.append(
                    Finding(
                        code="SAMPLE_RATIO_UNEVEN",
                        check="srm",
                        severity=Severity.INFO,
                        dimension=None,
                        summary=(
                            f"Group sizes are uneven ({n_c} vs {n_t} {entity_label}, "
                            f"{(1 - obs_ratio) * 100:.1f}% / {obs_ratio * 100:.1f}%). "
                            "Not flagged as SRM in observational mode."
                        ),
                        next_question=(
                            "If this dataset is actually a 50/50 randomized A/B test, re-run with "
                            "`--mode ab --expected-ratio 0.5`."
                        ),
                        details={
                            "n_control": n_c,
                            "n_treatment": n_t,
                            "observed_treatment_share": obs_ratio,
                        },
                    )
                )

    # 2. Covariate balance + suspected post-treatment + potential leakage
    #    Aggregate to unit level when --unit is set to prevent repeated-row pseudo-replication!
    if spec.unit:
        bal_c = df_c.dropna(subset=[spec.unit]).groupby(spec.unit, observed=True).first()
        bal_t = df_t.dropna(subset=[spec.unit]).groupby(spec.unit, observed=True).first()
    else:
        bal_c, bal_t = df_c, df_t

    balance_candidates: list[dict[str, object]] = []
    balanced_count = 0
    extreme_candidates: list[dict[str, object]] = []

    target_series = None
    if spec.kind is not MetricKind.RATIO and spec.metric is not None:
        target_series = pd.concat([bal_c[spec.metric], bal_t[spec.metric]], ignore_index=True)

    group_bin = np.concatenate([np.zeros(len(bal_c), dtype=float), np.ones(len(bal_t), dtype=float)])

    for dim in dims:
        sc = bal_c[dim]
        st = bal_t[dim]
        is_num = pd.api.types.is_numeric_dtype(sc) and not pd.api.types.is_bool_dtype(sc)

        if is_num:
            xc = sc.to_numpy(dtype=float)
            xt = st.to_numpy(dtype=float)
            smd = compute_smd(xc, xt)
            # Check correlation with group and target for leakage
            full_x = np.concatenate([xc, xt])
            valid_g = np.isfinite(full_x)
            corr_g = 0.0
            if int(valid_g.sum()) >= 10 and np.std(full_x[valid_g]) > EPS and np.std(group_bin[valid_g]) > EPS:
                corr_g = float(abs(np.corrcoef(full_x[valid_g], group_bin[valid_g])[0, 1]))
            corr_y = 0.0
            if target_series is not None:
                y_arr = target_series.to_numpy(dtype=float)
                valid_y = np.isfinite(full_x) & np.isfinite(y_arr)
                if int(valid_y.sum()) >= 10 and np.std(full_x[valid_y]) > EPS and np.std(y_arr[valid_y]) > EPS:
                    corr_y = float(abs(np.corrcoef(full_x[valid_y], y_arr[valid_y])[0, 1]))

            if corr_g >= 0.95 or corr_y >= 0.98:
                findings.append(
                    Finding(
                        code="POTENTIAL_LEAKAGE",
                        check="srm",
                        severity=Severity.WARNING,
                        dimension=dim,
                        summary=(
                            f"Column '{dim}' is nearly collinear with "
                            f"{'group assignment' if corr_g >= 0.95 else 'the target metric'} "
                            f"(|r_group|={corr_g:.3f}, |r_metric|={corr_y:.3f})."
                        ),
                        next_question=f"Is '{dim}' a proxy for treatment assignment or target leakage?",
                        details={"corr_group": corr_g, "corr_metric": corr_y},
                    )
                )
                continue

            if smd is None:
                continue
            p_num = welch_t_test(xc, xt).p_value
            abs_smd = abs(smd)
            balance_candidates.append(
                {
                    "dimension": dim,
                    "metric": "smd",
                    "value": smd,
                    "effect_size": abs_smd,
                    "threshold": 0.10,
                    "p_value": p_num,
                    "extreme_threshold": 0.10,
                }
            )
        else:
            vc = sc.fillna("(missing)").astype(str).value_counts()
            vt = st.fillna("(missing)").astype(str).value_counts()
            cats = sorted(set(vc.index) | set(vt.index))
            if len(cats) < 2:
                continue
            table = np.array([[int(vc.get(k, 0)), int(vt.get(k, 0))] for k in cats], dtype=float)
            row_sums = table.sum(axis=1)
            table = table[row_sums > 0]
            if table.shape[0] < 2:
                continue
            chi2_stat, p_val, _, _ = stats.chi2_contingency(table)
            cramers_v = _cramers_v(table, float(chi2_stat))
            p_val = float(p_val)

            if cramers_v >= 0.95:
                findings.append(
                    Finding(
                        code="POTENTIAL_LEAKAGE",
                        check="srm",
                        severity=Severity.WARNING,
                        dimension=dim,
                        summary=f"Column '{dim}' maps nearly 1-to-1 with group assignment (Cramer's V={cramers_v:.3f}).",
                        next_question=f"Is '{dim}' an alias/proxy of the treatment column rather than a baseline covariate?",
                        details={"cramers_v": cramers_v, "p_value": p_val},
                    )
                )
                continue

            balance_candidates.append(
                {
                    "dimension": dim,
                    "metric": "cramers_v",
                    "value": cramers_v,
                    "effect_size": cramers_v,
                    "threshold": 0.05,
                    "p_value": p_val,
                    "extreme_threshold": 0.08,
                }
            )

    imbalanced_dims: list[dict[str, object]] = []
    if balance_candidates:
        q_vals = bh_fdr([float(c["p_value"]) for c in balance_candidates])
        for cand, q_val in zip(balance_candidates, q_vals, strict=True):
            eff = float(cand["effect_size"])
            thr = float(cand["threshold"])
            p_val = float(cand["p_value"])
            # Require both practical effect size AND statistically reliable shift (BH q < 0.05 & raw p < 0.01)
            if eff > thr and p_val < 0.01 and q_val < 0.05:
                rec = {
                    "dimension": cand["dimension"],
                    "metric": cand["metric"],
                    "value": cand["value"],
                    "p_value": p_val,
                    "q_value": q_val,
                }
                imbalanced_dims.append(rec)
                if eff >= float(cand["extreme_threshold"]) and p_val < 1e-6 and str(cand["dimension"]) not in post_set:
                    extreme_candidates.append(rec)
            else:
                balanced_count += 1

    if imbalanced_dims:
        imbalanced_dims.sort(key=lambda d: abs(float(d["value"])), reverse=True)
        top_desc = ", ".join(
            f"{d['dimension']} ({d['metric']}={float(d['value']):.2f})" for d in imbalanced_dims[:4]
        )
        has_severe_ab = resolved_mode == "ab" and any(
            abs(float(d["value"])) >= 0.25 and float(d["p_value"]) < 0.001 and float(d["q_value"]) < 0.01
            for d in imbalanced_dims
        )
        sev = Severity.CRITICAL if has_severe_ab else Severity.WARNING
        findings.append(
            Finding(
                code="COVARIATE_IMBALANCE",
                check="srm",
                severity=sev,
                dimension=str(imbalanced_dims[0]["dimension"]),
                summary=(
                    f"Covariate distribution differs between groups on {len(imbalanced_dims)} column(s): {top_desc}."
                ),
                next_question=(
                    "Are these imbalanced columns pre-treatment confounders (implying selection bias / dirty split) "
                    "or post-treatment variables caused by the change?"
                ),
                details={"imbalanced_dimensions": imbalanced_dims},
            )
        )

    # Suspected post-treatment mediator heuristic (clean randomized split on >= 2 dims, but 1-2 dims shift massively)
    if resolved_mode == "ab" and not srm_failed and balanced_count >= 2 and 1 <= len(extreme_candidates) <= 2:
        for cand in extreme_candidates:
            dim_name = str(cand["dimension"])
            findings.append(
                Finding(
                    code="SUSPECTED_POST_TREATMENT",
                    check="srm",
                    severity=Severity.WARNING,
                    dimension=dim_name,
                    summary=(
                        f"'{dim_name}' shifted sharply ({cand['metric']}={float(cand['value']):.2f}) even though "
                        f"SRM passed and {balanced_count} other covariate(s) are balanced — statistical signature "
                        "of a post-treatment variable (mediator/downstream outcome)."
                    ),
                    next_question=(
                        f"Confirm whether '{dim_name}' is recorded AFTER treatment assignment. If yes, pass "
                        f"`--post-treatment {dim_name}` and do not condition on it as a confounder."
                    ),
                    details=cand,
                )
            )

    # 3. Exact duplicate row pollution check:
    #    Guard against both low-cardinality discrete tables AND point-mass floor ties
    #    (e.g. customers with no ID column sharing identical minimum purchase value like $29.99).
    combined = pd.concat([df_c, df_t], ignore_index=True)
    if len(combined) >= 20:
        high_entropy_cols: list[str] = []
        for col in combined.columns:
            if spec.unit and col == spec.unit:
                continue
            s = combined[col].dropna()
            if len(s) < 20:
                continue
            n_uniq = int(s.nunique())
            if pd.api.types.is_float_dtype(s):
                arr = s.to_numpy(dtype=float)
                arr = arr[np.isfinite(arr)]
                has_frac = len(arr) > 0 and bool(np.any(np.abs(arr - np.round(arr)) > EPS))
                if has_frac and n_uniq >= min(50, int(0.3 * len(s))):
                    high_entropy_cols.append(col)
            elif n_uniq >= max(50, int(0.5 * len(s))):
                high_entropy_cols.append(col)

        if high_entropy_cols:
            dup_mask = combined.duplicated()
            n_dups = int(dup_mask.sum())
            dup_share = n_dups / len(combined)
            if dup_share >= 0.05 and n_dups >= 5:
                dup_rows = combined.loc[dup_mask]
                # Require duplicated rows themselves to span diverse values in a high-entropy column
                # (rules out a single floor/default point-mass tie like history == 29.99)
                max_dup_diversity = max(int(dup_rows[c].nunique(dropna=True)) for c in high_entropy_cols)
                if max_dup_diversity >= max(10, int(0.25 * n_dups)):
                    findings.append(
                        Finding(
                            code="DUPLICATE_ROWS",
                            check="srm",
                            severity=Severity.WARNING,
                            dimension=None,
                            summary=(
                                f"{n_dups} exact duplicate rows detected ({dup_share * 100:.1f}% of dataset), "
                                "which can artificially inflate sample size and shrink p-values."
                            ),
                            next_question="Are these genuine identical records or an accidental join/export duplication?",
                            details={
                                "duplicate_rows": n_dups,
                                "duplicate_share": dup_share,
                                "distinct_duplicated_values": max_dup_diversity,
                            },
                        )
                    )

    return findings
