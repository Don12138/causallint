"""Exact Kitagawa Mix-Shift decomposition and confounding attenuation check."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causallint.checks._stratify import OTHER_STRATUM, discretize_dimension
from causallint.stats import EPS, evaluate_metric
from causallint.types import (
    Finding,
    MetricKind,
    MetricSpec,
    MixShiftBreakdown,
    OverallEffect,
    Severity,
    StratumRow,
)


def _valid_metric_frame(df: pd.DataFrame, spec: MetricSpec) -> pd.DataFrame:
    if spec.kind is MetricKind.RATIO:
        assert spec.numerator and spec.denominator
        cols = [spec.numerator, spec.denominator]
        if spec.unit:
            cols.append(spec.unit)
        return df.dropna(subset=cols)
    assert spec.metric is not None
    cols = [spec.metric]
    if spec.unit:
        cols.append(spec.unit)
    return df.dropna(subset=cols)


def compute_mixshift_for_dim(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    dim: str,
    spec: MetricSpec,
    min_stratum_n: int = 10,
    alpha: float = 0.05,
) -> MixShiftBreakdown | None:
    """Compute exact symmetric Kitagawa decomposition with explicit zero-support handling."""
    vc = _valid_metric_frame(df_c, spec)
    vt = _valid_metric_frame(df_t, spec)
    if len(vc) == 0 or len(vt) == 0:
        return None

    combined_dim = pd.concat([vc[dim], vt[dim]], ignore_index=True)
    labels_all, _ = discretize_dimension(combined_dim)
    labels_c = labels_all.iloc[: len(vc)].set_axis(vc.index)
    labels_t = labels_all.iloc[len(vc) :].set_axis(vt.index)

    # Identify small strata (present in both arms, but at least one arm below min_stratum_n)
    # Zero-support strata stay explicit so overlap/support gaps are never hidden inside __OTHER__.
    all_keys = sorted(set(labels_c.unique()) | set(labels_t.unique()))
    counts_c = labels_c.value_counts().to_dict()
    counts_t = labels_t.value_counts().to_dict()

    small_keys: set[str] = set()
    for k in all_keys:
        nc = int(counts_c.get(k, 0))
        nt = int(counts_t.get(k, 0))
        if nc > 0 and nt > 0 and (nc < min_stratum_n or nt < min_stratum_n):
            small_keys.add(k)

    # Merge small strata into __OTHER__ only if there are >= 2 small strata (or keep intact if 1)
    if len(small_keys) >= 2:
        labels_c = labels_c.where(~labels_c.isin(small_keys), OTHER_STRATUM)
        labels_t = labels_t.where(~labels_t.isin(small_keys), OTHER_STRATUM)
        final_keys = sorted(set(labels_c.unique()) | set(labels_t.unique()))
    else:
        final_keys = all_keys

    # Compute overall totals and arm weights
    is_ratio = spec.kind is MetricKind.RATIO
    if is_ratio:
        assert spec.numerator and spec.denominator
        total_w_c = float(vc[spec.denominator].sum())
        total_w_t = float(vt[spec.denominator].sum())
        if abs(total_w_c) <= EPS or abs(total_w_t) <= EPS:
            return None
        overall_c = float(vc[spec.numerator].sum() / total_w_c)
        overall_t = float(vt[spec.numerator].sum() / total_w_t)
    else:
        assert spec.metric is not None
        total_w_c = float(len(vc))
        total_w_t = float(len(vt))
        overall_c = float(vc[spec.metric].mean())
        overall_t = float(vt[spec.metric].mean())

    total_delta = overall_t - overall_c
    rate_effect = 0.0
    mix_effect = 0.0
    support_gap_effect = 0.0
    common_mid_weight = 0.0
    strata_rows: list[StratumRow] = []

    for key in final_keys:
        sub_c = vc.loc[labels_c == key]
        sub_t = vt.loc[labels_t == key]
        nc = len(sub_c)
        nt = len(sub_t)

        if is_ratio:
            assert spec.numerator and spec.denominator
            denom_c = float(sub_c[spec.denominator].sum()) if nc > 0 else 0.0
            denom_t = float(sub_t[spec.denominator].sum()) if nt > 0 else 0.0
            wc = denom_c / total_w_c
            wt = denom_t / total_w_t
            rc = float(sub_c[spec.numerator].sum() / denom_c) if abs(denom_c) > EPS else None
            rt = float(sub_t[spec.numerator].sum() / denom_t) if abs(denom_t) > EPS else None
        else:
            assert spec.metric is not None
            wc = nc / total_w_c
            wt = nt / total_w_t
            rc = float(sub_c[spec.metric].mean()) if nc > 0 else None
            rt = float(sub_t[spec.metric].mean()) if nt > 0 else None

        is_zero_support = rc is None or rt is None
        is_other = key == OTHER_STRATUM

        if is_zero_support:
            if rt is not None:
                support_gap_effect += wt * rt
            if rc is not None:
                support_gap_effect -= wc * rc
            stratum_diff = None
            stratum_p = None
        else:
            assert rc is not None and rt is not None
            stratum_diff = rt - rc
            w_mid = 0.5 * (wc + wt)
            rate_effect += w_mid * stratum_diff
            mix_effect += 0.5 * (rc + rt) * (wt - wc)
            common_mid_weight += w_mid
            if nc >= 2 and nt >= 2 and not is_other:
                st = evaluate_metric(sub_c, sub_t, spec, alpha=alpha)
                stratum_p = st.p_value if np.isfinite(st.p_value) else None
            else:
                stratum_p = None

        strata_rows.append(
            StratumRow(
                stratum=str(key),
                n_control=nc,
                n_treatment=nt,
                weight_control=float(wc),
                weight_treatment=float(wt),
                control_value=rc,
                treatment_value=rt,
                abs_diff=stratum_diff,
                p_value=stratum_p,
                q_value=None,
                is_merged_other=is_other,
                is_zero_support=is_zero_support,
            )
        )

    mix_share_pct: float | None = None
    if abs(total_delta) > EPS:
        mix_share_pct = float(100.0 * mix_effect / total_delta)

    standardized_diff: float | None = None
    attenuation_pct: float | None = None
    if common_mid_weight > EPS:
        standardized_diff = float(rate_effect / common_mid_weight)
        if abs(total_delta) > EPS and np.sign(standardized_diff) == np.sign(total_delta):
            attenuation_pct = float(100.0 * (1.0 - standardized_diff / total_delta))

    return MixShiftBreakdown(
        dimension=dim,
        total_delta=float(total_delta),
        rate_effect=float(rate_effect),
        mix_effect=float(mix_effect),
        support_gap_effect=float(support_gap_effect),
        mix_share_pct=mix_share_pct,
        standardized_diff=standardized_diff,
        attenuation_pct=attenuation_pct,
        strata=strata_rows,
    )


def run_mixshift_checks(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    dims: list[str],
    spec: MetricSpec,
    overall: OverallEffect,
    min_stratum_n: int = 10,
    alpha: float = 0.05,
) -> tuple[list[MixShiftBreakdown], list[Finding]]:
    """Run Kitagawa decomposition across all candidate dimensions and flag dominant mix shifts."""
    breakdowns: list[MixShiftBreakdown] = []
    findings: list[Finding] = []

    for dim in dims:
        bd = compute_mixshift_for_dim(df_c, df_t, dim, spec, min_stratum_n=min_stratum_n, alpha=alpha)
        if bd is None:
            continue
        breakdowns.append(bd)

        # Evaluate dominant mix-shift only when there is a meaningful shift to explain
        se_ref = overall.se if np.isfinite(overall.se) and overall.se > EPS else 0.0
        nontrivial_delta = (
            overall.p_value < 0.10
            or (se_ref > 0 and abs(bd.mix_effect) > 1.5 * se_ref)
            or (abs(bd.total_delta) > EPS and abs(bd.mix_effect) > 0.5 * abs(bd.total_delta) and overall.p_value < 0.20)
        )

        # Support gap check
        zero_support_strata = [s for s in bd.strata if s.is_zero_support]
        unsupported_weight = sum(s.weight_control + s.weight_treatment for s in zero_support_strata) / 2.0
        if zero_support_strata and (
            unsupported_weight >= 0.02
            or (abs(bd.total_delta) > EPS and abs(bd.support_gap_effect) >= 0.10 * abs(bd.total_delta))
        ):
            findings.append(
                Finding(
                    code="SUPPORT_GAP",
                    check="mixshift",
                    severity=Severity.WARNING if unsupported_weight < 0.15 else Severity.CRITICAL,
                    dimension=dim,
                    summary=(
                        f"Dimension '{dim}' has {len(zero_support_strata)} stratum(s) present in only one group "
                        f"({unsupported_weight * 100:.1f}% average weight, support gap = {bd.support_gap_effect:+.4g})."
                    ),
                    next_question=(
                        f"Why do strata {[s.stratum for s in zero_support_strata[:4]]} appear in only one arm of '{dim}'? "
                        "Check targeting rules, eligibility filters, or broken logging."
                    ),
                    details={
                        "unsupported_strata": [s.stratum for s in zero_support_strata],
                        "unsupported_weight": unsupported_weight,
                        "support_gap_effect": bd.support_gap_effect,
                    },
                )
            )

        if not nontrivial_delta:
            continue

        # Mix-shift dominant check
        mix_opposes_rate = (
            abs(bd.rate_effect) > EPS
            and abs(bd.mix_effect) > EPS
            and np.sign(bd.mix_effect) != np.sign(bd.rate_effect)
            and abs(bd.mix_effect) >= 0.5 * abs(bd.rate_effect)
        )
        mix_majority = abs(bd.total_delta) > EPS and (bd.mix_effect / bd.total_delta) >= 0.50

        if mix_majority or mix_opposes_rate:
            share_text = f"{bd.mix_share_pct:.0f}%" if bd.mix_share_pct is not None else "most"
            findings.append(
                Finding(
                    code="MIX_SHIFT_DOMINANT",
                    check="mixshift",
                    severity=Severity.WARNING,
                    dimension=dim,
                    summary=(
                        f"Mix shift along '{dim}' accounts for {bd.mix_effect:+.4g} ({share_text}) of the "
                        f"{bd.total_delta:+.4g} total change; within-stratum rate effect is {bd.rate_effect:+.4g}."
                    ),
                    next_question=(
                        f"Is '{dim}' measured BEFORE treatment/change (confounder/traffic mix shift) "
                        f"or affected BY it (post-treatment mediator / bad control)?"
                    ),
                    details={
                        "total_delta": bd.total_delta,
                        "rate_effect": bd.rate_effect,
                        "mix_effect": bd.mix_effect,
                        "support_gap_effect": bd.support_gap_effect,
                        "mix_share_pct": bd.mix_share_pct,
                    },
                )
            )
        elif (
            overall.p_value < alpha
            and bd.attenuation_pct is not None
            and bd.attenuation_pct >= 40.0
            and bd.standardized_diff is not None
        ):
            findings.append(
                Finding(
                    code="CONFOUNDING_ATTENUATION",
                    check="mixshift",
                    severity=Severity.WARNING,
                    dimension=dim,
                    summary=(
                        f"Adjusting for '{dim}' shrinks the crude difference from {bd.total_delta:+.4g} "
                        f"to {bd.standardized_diff:+.4g} ({bd.attenuation_pct:.0f}% attenuation) without flipping sign."
                    ),
                    next_question=(
                        f"Verify whether '{dim}' is a pre-treatment confounder. If so, report the adjusted "
                        f"estimate rather than the raw overall difference."
                    ),
                    details={
                        "crude_diff": bd.total_delta,
                        "standardized_diff": bd.standardized_diff,
                        "attenuation_pct": bd.attenuation_pct,
                    },
                )
            )

    # Sort breakdowns by absolute mix_effect descending so worst confounders appear first
    breakdowns.sort(key=lambda b: abs(b.mix_effect), reverse=True)
    return breakdowns, findings
