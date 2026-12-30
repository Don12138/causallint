"""Regression to the Mean (RTM) & extreme-baseline selection probe."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from causallint.stats import EPS, compute_smd, welch_t_test
from causallint.types import Finding, MetricKind, MetricSpec, Severity


def _fit_ancova_hc1(y: np.ndarray, t: np.ndarray, x_pre: np.ndarray) -> tuple[float, float, float]:
    """Fit Y = b0 + b1*T + b2*X_pre via OLS with HC1 robust SE; return (b1, se1, p1)."""
    n = len(y)
    X = np.column_stack([np.ones(n, dtype=float), t, x_pre])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    xtx_inv = np.linalg.pinv(X.T @ X)
    # HC1 sandwich: (n / (n - p)) * (X'X)^-1 (X' diag(e^2) X) (X'X)^-1
    p = X.shape[1]
    scale = n / max(n - p, 1)
    meat = (X * (resid[:, None] ** 2)).T @ X
    cov = scale * (xtx_inv @ meat @ xtx_inv)
    se1 = float(np.sqrt(max(cov[1, 1], 0.0)))
    b1 = float(beta[1])
    if se1 <= EPS:
        p1 = 1.0 if abs(b1) <= EPS else 0.0
    else:
        p1 = float(2.0 * stats.norm.sf(abs(b1) / se1))
    return b1, se1, p1


def run_rtm_check(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    pre_metric: str,
    spec: MetricSpec,
    alpha: float = 0.05,
) -> list[Finding]:
    """Detect Regression to the Mean when treatment is selected from an extreme baseline tail."""
    if spec.kind is MetricKind.RATIO or spec.metric is None:
        return []

    if spec.unit:
        vc = df_c.dropna(subset=[spec.unit, spec.metric, pre_metric]).groupby(spec.unit, observed=True)[
            [spec.metric, pre_metric]
        ].mean()
        vt = df_t.dropna(subset=[spec.unit, spec.metric, pre_metric]).groupby(spec.unit, observed=True)[
            [spec.metric, pre_metric]
        ].mean()
    else:
        vc = df_c[[spec.metric, pre_metric]].dropna()
        vt = df_t[[spec.metric, pre_metric]].dropna()

    if len(vc) < 15 or len(vt) < 15:
        return []

    pre_c = vc[pre_metric].to_numpy(dtype=float)
    pre_t = vt[pre_metric].to_numpy(dtype=float)
    post_c = vc[spec.metric].to_numpy(dtype=float)
    post_t = vt[spec.metric].to_numpy(dtype=float)

    smd_pre = compute_smd(pre_c, pre_t)
    if smd_pre is None or abs(smd_pre) < 0.50:
        return []

    var_c = float(np.var(pre_c, ddof=1))
    var_t = float(np.var(pre_t, ddof=1))
    var_ratio = (var_t / var_c) if var_c > EPS else 1.0

    # Galton shrinkage: baseline vs gain (post - pre)
    gain_c = post_c - pre_c
    gain_t = post_t - pre_t
    change_res = welch_t_test(gain_c, gain_t, alpha=alpha)

    all_pre = np.concatenate([pre_c, pre_t])
    all_gain = np.concatenate([gain_c, gain_t])
    all_post = np.concatenate([post_c, post_t])
    t_ind = np.concatenate([np.zeros(len(vc), dtype=float), np.ones(len(vt), dtype=float)])

    if float(np.std(all_pre)) <= EPS or float(np.std(all_gain)) <= EPS:
        return []
    r_galton, p_galton = stats.pearsonr(all_pre, all_gain)
    r_galton, p_galton = float(r_galton), float(p_galton)

    b_ancova, se_ancova, p_ancova = _fit_ancova_hc1(all_post, t_ind, all_pre)

    # Classic RTM signature:
    # 1) Treatment starts at an extreme baseline tail (|SMD_pre| >= 0.5)
    # 2) Strong negative correlation between baseline and gain (r_galton < -0.25, p < 0.01)
    # 3) Change score moves OPPOSITE to the baseline gap (reverts toward mean)
    # 4) ANCOVA shrinks/flips the apparent change-score effect
    reverts_toward_mean = (
        abs(change_res.abs_diff) > EPS
        and np.sign(change_res.abs_diff) == -np.sign(smd_pre)
    )
    ancova_collapses = (
        abs(b_ancova) <= 0.55 * abs(change_res.abs_diff)
        or np.sign(b_ancova) != np.sign(change_res.abs_diff)
        or (change_res.p_value < alpha and p_ancova >= alpha)
    )

    if r_galton < -0.25 and p_galton < 0.01 and reverts_toward_mean and ancova_collapses:
        severe = (
            abs(smd_pre) >= 1.0
            and change_res.p_value < 0.01
            and (p_ancova >= alpha or abs(b_ancova) <= 0.30 * abs(change_res.abs_diff))
        )
        sev = Severity.CRITICAL if severe else Severity.WARNING
        return [
            Finding(
                code="REGRESSION_TO_THE_MEAN",
                check="rtm",
                severity=sev,
                dimension=pre_metric,
                summary=(
                    f"Regression-to-the-mean risk on '{pre_metric}' -> '{spec.metric}': "
                    f"treatment starts at an extreme baseline (SMD={smd_pre:+.2f}, var_ratio={var_ratio:.2f}), "
                    f"baseline-gain correlation is r={r_galton:.2f}, and apparent change-score lift "
                    f"({change_res.abs_diff:+.4g}, p={change_res.p_value:.3g}) collapses under ANCOVA "
                    f"({b_ancova:+.4g}, p={p_ancova:.3g})."
                ),
                next_question=(
                    f"Were treated units selected because of extreme '{pre_metric}' values (e.g. worst-performing "
                    "branches or high-spend spikes)? Natural reversion to the mean mimics a causal effect."
                ),
                details={
                    "pre_metric": pre_metric,
                    "smd_pre": smd_pre,
                    "var_ratio_t_over_c": var_ratio,
                    "galton_corr": r_galton,
                    "galton_p": p_galton,
                    "change_score_diff": change_res.abs_diff,
                    "change_score_p": change_res.p_value,
                    "ancova_diff": b_ancova,
                    "ancova_se": se_ancova,
                    "ancova_p": p_ancova,
                },
            )
        ]

    return []
