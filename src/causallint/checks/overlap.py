"""Positivity / Common Support / Propensity Score Overlap probe (pure numpy + scipy)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats

from causallint.stats import EPS
from causallint.types import Finding, Severity


def _build_design_matrix(df: pd.DataFrame, dims: list[str], max_features: int = 25) -> np.ndarray | None:
    """Build a compact standardized numeric design matrix for L2-regularized logistic propensity."""
    cols_out: list[np.ndarray] = []
    n = len(df)
    if n < 30 or not dims:
        return None

    for dim in dims:
        if len(cols_out) >= max_features:
            break
        s = df[dim]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            arr = s.to_numpy(dtype=float)
            finite = np.isfinite(arr)
            if int(finite.sum()) < 10:
                continue
            med = float(np.median(arr[finite]))
            filled = np.where(finite, arr, med)
            std = float(np.std(filled))
            if std <= EPS:
                continue
            cols_out.append((filled - float(np.mean(filled))) / std)
        else:
            cats = s.fillna("(missing)").astype(str)
            top_cats = cats.value_counts().head(6).index.tolist()
            if len(top_cats) < 2:
                continue
            # Drop first category for identifiability
            for cat in top_cats[1:]:
                if len(cols_out) >= max_features:
                    break
                ind = (cats == cat).to_numpy(dtype=float)
                std = float(np.std(ind))
                if std <= EPS:
                    continue
                cols_out.append((ind - float(np.mean(ind))) / std)

    if not cols_out:
        return None
    X = np.column_stack(cols_out)
    # Prepend intercept column
    return np.column_stack([np.ones(n, dtype=float), X])


def _fit_l2_logistic(X: np.ndarray, y: np.ndarray, reg: float = 1.0) -> np.ndarray:
    """Fit L2-regularized logistic regression via L-BFGS-B and return predicted probabilities."""
    n, p = X.shape

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(X @ w, -30.0, 30.0)
        # Stable log-loss: log(1 + exp(z)) - y * z
        loss_vec = np.logaddexp(0.0, z) - y * z
        probs = 1.0 / (1.0 + np.exp(-z))
        # Do not penalize intercept w[0]
        w_pen = w.copy()
        w_pen[0] = 0.0
        loss = float(np.mean(loss_vec) + 0.5 * (reg / n) * float(np.dot(w_pen, w_pen)))
        grad = (X.T @ (probs - y)) / n + (reg / n) * w_pen
        return loss, grad

    w0 = np.zeros(p, dtype=float)
    base_rate = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    w0[0] = float(np.log(base_rate / (1.0 - base_rate)))
    res = optimize.minimize(_loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 100})
    z_hat = np.clip(X @ res.x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_hat))


def run_overlap_check(
    df_c: pd.DataFrame,
    df_t: pd.DataFrame,
    dims: list[str],
    post_treatment: list[str] | None = None,
) -> list[Finding]:
    """Check positivity / common support using L2-logistic propensity scores on pre-treatment covariates."""
    post_set = set(post_treatment or [])
    pre_dims = [d for d in dims if d not in post_set]
    if not pre_dims:
        return []

    df_all = pd.concat([df_c, df_t], ignore_index=True)
    y = np.concatenate([np.zeros(len(df_c), dtype=float), np.ones(len(df_t), dtype=float)])
    if len(df_c) < 20 or len(df_t) < 20:
        return []

    X = _build_design_matrix(df_all, pre_dims)
    if X is None:
        return []

    ps = _fit_l2_logistic(X, y, reg=2.0)
    ps_c = ps[: len(df_c)]
    ps_t = ps[len(df_c) :]

    # Exact ROC-AUC via Mann-Whitney U
    u_stat, _ = stats.mannwhitneyu(ps_t, ps_c, alternative="two-sided")
    auc = float(u_stat / (len(ps_c) * len(ps_t)))

    # Normalize extreme threshold relative to base treatment share so legitimate 20/80 splits don't false-alarm
    base_share = len(df_t) / len(df_all)
    low_thr = min(0.05, 0.25 * base_share)
    high_thr = max(0.95, 1.0 - 0.25 * (1.0 - base_share))
    extreme_mask = (ps < low_thr) | (ps > high_thr)
    extreme_share = float(np.mean(extreme_mask))

    # Tail non-overlap check: treatment rows above max control propensity or control below min treatment
    c_hi = float(np.quantile(ps_c, 0.995))
    t_lo = float(np.quantile(ps_t, 0.005))
    outside_support_share = float(
        (np.sum(ps_t > c_hi) + np.sum(ps_c < t_lo)) / len(df_all)
    )

    findings: list[Finding] = []
    if extreme_share >= 0.20 or auc >= 0.85:
        findings.append(
            Finding(
                code="OVERLAP_VIOLATION",
                check="overlap",
                severity=Severity.CRITICAL,
                dimension=None,
                summary=(
                    f"Severe positivity/overlap violation: propensity AUC={auc:.2f} and "
                    f"{extreme_share * 100:.1f}% of rows sit at extreme propensities "
                    f"(<{low_thr:.2f} or >{high_thr:.2f}); crude group comparison extrapolates across non-comparable populations."
                ),
                next_question=(
                    "Are control and treatment drawn from fundamentally different populations or eligibility criteria? "
                    "Restrict to the common-support region or verify whether a post-treatment column leaked into covariates."
                ),
                details={
                    "propensity_auc": auc,
                    "extreme_propensity_share": extreme_share,
                    "outside_support_share": outside_support_share,
                    "low_threshold": low_thr,
                    "high_threshold": high_thr,
                    "covariates_used": pre_dims[:25],
                },
            )
        )
    elif extreme_share >= 0.05 or auc >= 0.72:
        findings.append(
            Finding(
                code="OVERLAP_THIN",
                check="overlap",
                severity=Severity.WARNING,
                dimension=None,
                summary=(
                    f"Thin covariate overlap: propensity AUC={auc:.2f} with {extreme_share * 100:.1f}% of rows "
                    f"in extreme propensity tails (<{low_thr:.2f} or >{high_thr:.2f})."
                ),
                next_question=(
                    "Check covariate balance and consider trimming or stratifying to the common-support region."
                ),
                details={
                    "propensity_auc": auc,
                    "extreme_propensity_share": extreme_share,
                    "outside_support_share": outside_support_share,
                    "covariates_used": pre_dims[:25],
                },
            )
        )

    return findings
