"""Uplift / CATE score validation: Qini, RATE (AUTOC), monotonicity, and sleeping-dogs detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from causallint.stats import EPS, bh_fdr, welch_t_test
from causallint.types import Finding, MetricKind, MetricSpec, Severity


def _compute_qini_and_autoc(
    y: np.ndarray,
    w: np.ndarray,
    score: np.ndarray,
) -> tuple[float, float]:
    """Compute normalized Qini coefficient and RATE AUTOC on a score-sorted sample."""
    order = np.argsort(-score, kind="mergesort")
    ys = y[order]
    ws = w[order]
    n = len(ys)

    cum_nt = np.cumsum(ws)
    cum_nc = np.cumsum(1.0 - ws)
    cum_yt = np.cumsum(ys * ws)
    cum_yc = np.cumsum(ys * (1.0 - ws))

    total_nt = float(cum_nt[-1])
    total_nc = float(cum_nc[-1])
    if total_nt < 5 or total_nc < 5:
        return 0.0, 0.0

    ate_all = float(cum_yt[-1] / total_nt - cum_yc[-1] / total_nc)

    # Incremental gain curve G(k) = Y_t(k) - Y_c(k) * (N_t(k) / N_c(k))
    valid = (cum_nt >= 1) & (cum_nc >= 1)
    if not np.any(valid):
        return 0.0, 0.0
    g_curve = np.zeros(n, dtype=float)
    g_curve[valid] = cum_yt[valid] - cum_yc[valid] * (cum_nt[valid] / cum_nc[valid])
    frac = np.arange(1, n + 1, dtype=float) / n
    g_rand = frac * g_curve[-1]
    qini_raw = float(np.mean(g_curve - g_rand))
    qini_norm = qini_raw / max(total_nt, 1.0)

    # RATE / AUTOC across 20 quantile grid points (Yadlowsky et al., 2021)
    grid = np.linspace(0.05, 1.0, 20)
    toc_vals: list[float] = []
    for q in grid:
        k = max(1, min(n, int(round(q * n)))) - 1
        nt_k = float(cum_nt[k])
        nc_k = float(cum_nc[k])
        if nt_k >= 5 and nc_k >= 5:
            ate_k = float(cum_yt[k] / nt_k - cum_yc[k] / nc_k)
            toc_vals.append(ate_k - ate_all)
    autoc = float(np.mean(toc_vals)) if toc_vals else 0.0
    return float(qini_norm), autoc


def run_uplift_score_check(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    score_col: str,
    spec: MetricSpec,
    alpha: float = 0.05,
    seed: int = 42,
    n_bootstrap: int = 120,
) -> list[Finding]:
    """Lint predicted CATE / uplift scores (e.g. exported from CausalML / EconML) against realized data."""
    if spec.kind is MetricKind.RATIO:
        assert spec.numerator and spec.denominator
        vc = df_c[[spec.numerator, spec.denominator, score_col]].dropna()
        vt = df_t[[spec.numerator, spec.denominator, score_col]].dropna()
        vc = vc.loc[vc[spec.denominator] > EPS]
        vt = vt.loc[vt[spec.denominator] > EPS]
        yc = (vc[spec.numerator] / vc[spec.denominator]).to_numpy(dtype=float)
        yt = (vt[spec.numerator] / vt[spec.denominator]).to_numpy(dtype=float)
        sc = vc[score_col].to_numpy(dtype=float)
        st = vt[score_col].to_numpy(dtype=float)
    else:
        assert spec.metric is not None
        vc = df_c[[spec.metric, score_col]].dropna()
        vt = df_t[[spec.metric, score_col]].dropna()
        yc = vc[spec.metric].to_numpy(dtype=float)
        yt = vt[spec.metric].to_numpy(dtype=float)
        sc = vc[score_col].to_numpy(dtype=float)
        st = vt[score_col].to_numpy(dtype=float)

    nc, nt = len(yc), len(yt)
    if nc < 30 or nt < 30:
        return [
            Finding(
                code="UPLIFT_NO_SIGNAL",
                check="uplift",
                severity=Severity.WARNING,
                dimension=score_col,
                summary=(
                    f"Too few valid non-null rows with uplift score '{score_col}' "
                    f"(control={nc}, treatment={nt}; need >=30 per arm) to validate uplift ranking."
                ),
                next_question=f"Check missingness or filtering in '{score_col}' before relying on uplift scores.",
                details={"score_col": score_col, "n_control": nc, "n_treatment": nt},
            )
        ]

    y = np.concatenate([yc, yt])
    w = np.concatenate([np.zeros(nc, dtype=float), np.ones(nt, dtype=float)])
    score = np.concatenate([sc, st])
    if float(np.std(score)) <= EPS:
        return [
            Finding(
                code="UPLIFT_NO_SIGNAL",
                check="uplift",
                severity=Severity.WARNING,
                dimension=score_col,
                summary=f"Uplift score column '{score_col}' is constant; it cannot prioritize treatment.",
                next_question="Check model training or feature pipeline before targeting with this score.",
                details={"score_col": score_col},
            )
        ]

    qini_norm, autoc = _compute_qini_and_autoc(y, w, score)

    # Stratified arm bootstrap for AUTOC SE and p-value
    rng = np.random.default_rng(seed)
    boot_autocs: list[float] = []
    for _ in range(n_bootstrap):
        ic = rng.integers(0, nc, size=nc)
        it = rng.integers(0, nt, size=nt)
        yb = np.concatenate([yc[ic], yt[it]])
        wb = w
        sb = np.concatenate([sc[ic], st[it]])
        _, a_b = _compute_qini_and_autoc(yb, wb, sb)
        boot_autocs.append(a_b)

    se_autoc = float(np.std(boot_autocs, ddof=1)) if len(boot_autocs) >= 2 else 0.0
    if se_autoc > EPS:
        p_autoc = float(2.0 * stats.norm.sf(abs(autoc) / se_autoc))
    else:
        p_autoc = 1.0 if abs(autoc) <= EPS else 0.0

    # Bucket monotonicity & sleeping-dogs detection
    n_buckets = 10 if (nc + nt) >= 800 else 5
    ranks = stats.rankdata(score, method="average")
    bucket_ids = np.floor((ranks - 1.0) / max(len(ranks), 1) * n_buckets).astype(int)
    bucket_ids = np.clip(bucket_ids, 0, n_buckets - 1)

    bucket_rows: list[dict[str, float | int | None]] = []
    bucket_pvals: list[float] = []
    bucket_valid_idx: list[int] = []

    for b in range(n_buckets):
        mb = bucket_ids == b
        bc_y = y[mb & (w == 0)]
        bt_y = y[mb & (w == 1)]
        if len(bc_y) >= 5 and len(bt_y) >= 5:
            res_b = welch_t_test(bc_y, bt_y, alpha=alpha)
            bucket_valid_idx.append(len(bucket_rows))
            bucket_pvals.append(res_b.p_value)
            bucket_rows.append(
                {
                    "bucket": b + 1,
                    "n_control": len(bc_y),
                    "n_treatment": len(bt_y),
                    "mean_score": float(np.mean(score[mb])),
                    "ate": res_b.abs_diff,
                    "p_value": res_b.p_value,
                    "q_value": None,
                }
            )

    if bucket_pvals:
        q_buckets = bh_fdr(bucket_pvals)
        for idx, q in zip(bucket_valid_idx, q_buckets, strict=True):
            bucket_rows[idx]["q_value"] = q

    ates = [float(r["ate"]) for r in bucket_rows if r["ate"] is not None]
    spearman_rho: float | None = None
    if len(ates) >= 3 and np.std(ates) > EPS:
        rho_val, _ = stats.spearmanr(np.arange(len(ates)), ates)
        spearman_rho = float(rho_val) if np.isfinite(rho_val) else None

    overall_ate = float(np.mean(yt) - np.mean(yc))
    findings: list[Finding] = []
    details_base = {
        "score_col": score_col,
        "qini_norm": qini_norm,
        "autoc": autoc,
        "autoc_se": se_autoc,
        "autoc_p_value": p_autoc,
        "spearman_rho": spearman_rho,
        "buckets": bucket_rows,
    }

    if autoc <= 0 or p_autoc >= alpha:
        findings.append(
            Finding(
                code="UPLIFT_NO_SIGNAL",
                check="uplift",
                severity=Severity.WARNING,
                dimension=score_col,
                summary=(
                    f"Uplift/CATE score '{score_col}' does not reliably beat random targeting: "
                    f"AUTOC={autoc:+.4g} (SE={se_autoc:.4g}, p={p_autoc:.3g}), Qini={qini_norm:+.4g}."
                ),
                next_question=(
                    "Was this score evaluated on an out-of-sample randomized holdout? "
                    "Avoid deploying targeting rules without statistically significant AUTOC > 0."
                ),
                details=details_base,
            )
        )
    elif (len(ates) >= 3 and ates[-1] < ates[0]) or (spearman_rho is not None and spearman_rho < 0.30):
        findings.append(
            Finding(
                code="UPLIFT_NON_MONOTONIC",
                check="uplift",
                severity=Severity.WARNING,
                dimension=score_col,
                summary=(
                    f"Uplift score '{score_col}' is non-monotonic across score buckets "
                    f"(Spearman rho={spearman_rho:.2f}, top bucket ATE={ates[-1]:+.4g} vs bottom={ates[0]:+.4g})."
                ),
                next_question=(
                    "Check score calibration and overfitting before choosing a targeting cutoff."
                ),
                details=details_base,
            )
        )

    # Sleeping dogs: significant negative bucket ATE (q < alpha) when overall ATE >= 0
    neg_buckets = [
        r
        for r in bucket_rows
        if r["ate"] is not None
        and float(r["ate"]) < 0
        and r["q_value"] is not None
        and float(r["q_value"]) < alpha
    ]
    if neg_buckets and overall_ate >= 0:
        b_ids = [int(r["bucket"]) for r in neg_buckets]
        worst = min(neg_buckets, key=lambda r: float(r["ate"] or 0.0))
        findings.append(
            Finding(
                code="SLEEPING_DOGS_DETECTED",
                check="uplift",
                severity=Severity.WARNING,
                dimension=score_col,
                summary=(
                    f"Negative-uplift segment ('sleeping dogs') detected along '{score_col}': "
                    f"bucket(s) {b_ids} have significantly negative realized effect "
                    f"(worst bucket #{worst['bucket']} ATE={float(worst['ate'] or 0.0):+.4g}, "
                    f"q={float(worst['q_value'] or 1.0):.3g}) despite non-negative overall lift."
                ),
                next_question=(
                    "Should treatment be suppressed for the lowest-score segment to avoid harming those users?"
                ),
                details={"negative_buckets": neg_buckets, **details_base},
            )
        )

    if not findings:
        rho_txt = f", Spearman rho={spearman_rho:.2f}" if spearman_rho is not None else ""
        findings.append(
            Finding(
                code="UPLIFT_SCORE_SUMMARY",
                check="uplift",
                severity=Severity.INFO,
                dimension=score_col,
                summary=(
                    f"Uplift score '{score_col}' beats random targeting: "
                    f"AUTOC={autoc:+.4g} (SE={se_autoc:.4g}, p={p_autoc:.3g}), "
                    f"Qini={qini_norm:+.4g}{rho_txt}."
                ),
                next_question="Confirm the score was evaluated strictly out-of-sample on randomized holdout data.",
                details=details_base,
            )
        )

    return findings
