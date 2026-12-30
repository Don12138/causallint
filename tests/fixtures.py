"""Deterministic synthetic data generators for causal and statistical trap tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_clean_continuous_ab(n_per_arm: int = 800, effect: float = 2.0, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 2 * n_per_arm
    variant = np.array(["control"] * n_per_arm + ["treatment"] * n_per_arm)
    region = rng.choice(["north", "south", "west"], size=n)
    plan = rng.choice(["starter", "pro"], size=n)
    tenure = rng.normal(12.0, 4.0, size=n)
    is_t = (variant == "treatment").astype(float)
    y = 50.0 + 0.5 * tenure + effect * is_t + rng.normal(0.0, 8.0, size=n)
    return pd.DataFrame({"variant": variant, "region": region, "plan": plan, "tenure": tenure, "revenue": y})


def make_clean_binary_ab(n_per_arm: int = 1000, p_c: float = 0.20, p_t: float = 0.25, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 2 * n_per_arm
    variant = np.array(["control"] * n_per_arm + ["treatment"] * n_per_arm)
    device = rng.choice(["desktop", "mobile"], size=n)
    y_c = rng.binomial(1, p_c, size=n_per_arm)
    y_t = rng.binomial(1, p_t, size=n_per_arm)
    return pd.DataFrame({"variant": variant, "device": device, "converted": np.concatenate([y_c, y_t])})


def make_clean_ratio_ab(n_users_per_arm: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for arm_idx, arm in enumerate(["control", "treatment"]):
        rate = 0.15 if arm_idx == 0 else 0.19
        for u in range(n_users_per_arm):
            uid = f"{arm[0]}_{u}"
            seg = "tier_a" if u % 2 == 0 else "tier_b"
            n_sessions = int(rng.integers(1, 5))
            for _ in range(n_sessions):
                visits = int(rng.integers(1, 6))
                orders = int(rng.binomial(visits, rate))
                rows.append({"user_id": uid, "variant": arm, "segment": seg, "orders": orders, "visits": visits})
    return pd.DataFrame(rows)


def make_simpson_mean_trap(seed: int = 42) -> pd.DataFrame:
    """Overall conversion rises (+0.038), while BOTH plan_tier strata drop (-0.04)."""
    # Control: 1600 starter (conv=0.15 -> 240), 400 enterprise (conv=0.55 -> 220) => 460/2000 = 0.230
    # Treatment: 800 starter (conv=0.11 -> 88), 1200 enterprise (conv=0.51 -> 612) => 700/2000 = 0.350? Wait:
    # Let's make exact deterministic counts:
    # Control: 1600 starter (15% = 240), 400 enterprise (55% = 220) -> overall 0.230
    # Treatment: 1200 starter (11% = 132), 800 enterprise (51% = 408) -> overall 540/2000 = 0.270 (+0.040 overall, -0.04 in BOTH strata!)
    rng = np.random.default_rng(seed)

    def _block(arm: str, tier: str, n: int, k: int) -> pd.DataFrame:
        arr = np.array([1] * k + [0] * (n - k))
        rng.shuffle(arr)
        return pd.DataFrame({"variant": arm, "plan_tier": tier, "converted": arr})

    df = pd.concat(
        [
            _block("control", "starter", 1600, 240),
            _block("control", "enterprise", 400, 220),
            _block("treatment", "starter", 1200, 132),
            _block("treatment", "enterprise", 800, 408),
        ],
        ignore_index=True,
    )
    return df


def make_simpson_ratio_trap(seed: int = 42) -> pd.DataFrame:
    """Ratio metric orders/visits increases overall, while EVERY region drops."""
    rng = np.random.default_rng(seed)

    def _block(arm: str, region: str, n_rows: int, visits_each: int, rate: float) -> pd.DataFrame:
        visits = np.full(n_rows, visits_each, dtype=int)
        # Exact deterministic numerator to guarantee clean rate
        total_v = int(visits.sum())
        target_orders = int(round(total_v * rate))
        base = target_orders // n_rows
        rem = target_orders - base * n_rows
        orders = np.full(n_rows, base, dtype=int)
        orders[:rem] += 1
        rng.shuffle(orders)
        return pd.DataFrame({"variant": arm, "region": region, "orders": orders, "visits": visits})

    # Control: 400 low-rate rows (10 visits, 10%), 100 high-rate rows (10 visits, 50%) -> 900/5000 = 0.180
    # Treatment: 250 low-rate rows (10 visits, 8%), 250 high-rate rows (10 visits, 46%) -> 1350/5000 = 0.270
    return pd.concat(
        [
            _block("control", "region_low", 400, 10, 0.10),
            _block("control", "region_high", 100, 10, 0.50),
            _block("treatment", "region_low", 250, 10, 0.08),
            _block("treatment", "region_high", 250, 10, 0.46),
        ],
        ignore_index=True,
    )


def make_zero_support_trap(seed: int = 42) -> pd.DataFrame:
    """Includes a stratum present ONLY in treatment plus missing dimension values."""
    rng = np.random.default_rng(seed)
    c = pd.DataFrame(
        {
            "group": "before",
            "channel": rng.choice(["organic", "referral", None], size=300, p=[0.5, 0.4, 0.1]),
            "score_y": rng.normal(10.0, 2.0, size=300),
        }
    )
    t = pd.DataFrame(
        {
            "group": "after",
            "channel": rng.choice(["organic", "referral", "paid_only_after"], size=300, p=[0.4, 0.3, 0.3]),
            "score_y": rng.normal(10.0, 2.0, size=300),
        }
    )
    t.loc[t["channel"] == "paid_only_after", "score_y"] += 15.0
    return pd.concat([c, t], ignore_index=True)


def make_srm_trap(seed: int = 42) -> pd.DataFrame:
    """45/55 split on 2000 rows triggers SRM in AB mode (p < 1e-5)."""
    rng = np.random.default_rng(seed)
    nc, nt = 900, 1100
    return pd.DataFrame(
        {
            "variant": ["control"] * nc + ["treatment"] * nt,
            "region": rng.choice(["east", "west"], size=nc + nt),
            "metric": rng.normal(100.0, 10.0, size=nc + nt),
        }
    )


def make_diff_missingness_trap(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    nc, nt = 600, 600
    yc = rng.normal(20.0, 5.0, size=nc)
    yt = rng.normal(20.0, 5.0, size=nt)
    yc[rng.random(nc) < 0.02] = np.nan
    yt[rng.random(nt) < 0.14] = np.nan
    return pd.DataFrame(
        {
            "variant": ["control"] * nc + ["treatment"] * nt,
            "metric": np.concatenate([yc, yt]),
        }
    )


def make_outlier_whale_trap(seed: int = 42) -> pd.DataFrame:
    """Top 1% whales in treatment drive significant positive lift; remaining 99% are slightly negative."""
    rng = np.random.default_rng(seed)
    nc, nt = 1000, 1000
    yc = rng.normal(50.0, 5.0, size=nc)
    yt = rng.normal(49.5, 5.0, size=nt)
    # 5 extreme whales (0.5% of treatment)
    yt[:5] = 1500.0
    return pd.DataFrame(
        {
            "variant": ["control"] * nc + ["treatment"] * nt,
            "spend": np.concatenate([yc, yt]),
        }
    )


def make_zero_inflated_clean(seed: int = 42) -> pd.DataFrame:
    """99.4% zeros where trimming top 1% collapses both arms to all zeros."""
    rng = np.random.default_rng(seed)
    nc, nt = 1000, 1000
    yc = np.zeros(nc)
    yt = np.zeros(nt)
    yc[:5] = rng.uniform(10.0, 50.0, size=5)
    yt[:6] = rng.uniform(10.0, 50.0, size=6)
    return pd.DataFrame({"variant": ["control"] * nc + ["treatment"] * nt, "spend": np.concatenate([yc, yt])})


def make_fdr_noise_trap(seed: int = 42) -> pd.DataFrame:
    """Null overall effect + 30 independent random 3-level dimensions (produces raw p<0.05 false hits)."""
    rng = np.random.default_rng(seed)
    n = 1200
    data: dict[str, object] = {
        "variant": ["control"] * (n // 2) + ["treatment"] * (n // 2),
        "outcome": rng.normal(0.0, 1.0, size=n),
    }
    for i in range(30):
        data[f"noise_dim_{i:02d}"] = rng.choice(["A", "B", "C"], size=n)
    return pd.DataFrame(data)


def make_overlap_violation_trap(seed: int = 42) -> pd.DataFrame:
    """Severe separation on baseline covariates age and tenure."""
    rng = np.random.default_rng(seed)
    nc, nt = 400, 400
    return pd.DataFrame(
        {
            "group": ["before"] * nc + ["after"] * nt,
            "age": np.concatenate([rng.normal(25.0, 3.0, size=nc), rng.normal(45.0, 3.0, size=nt)]),
            "tenure": np.concatenate([rng.normal(2.0, 1.0, size=nc), rng.normal(10.0, 1.5, size=nt)]),
            "revenue": np.concatenate([rng.normal(30.0, 5.0, size=nc), rng.normal(40.0, 5.0, size=nt)]),
        }
    )


def make_fragile_observational_trap(seed: int = 42) -> pd.DataFrame:
    """Small observational difference with large N: p < 0.05 but tiny E-value (<1.3) and tiny RV (<3%)."""
    rng = np.random.default_rng(seed)
    nc, nt = 4000, 4000
    yc = rng.normal(100.0, 20.0, size=nc)
    yt = rng.normal(101.2, 20.0, size=nt)
    return pd.DataFrame({"period": ["before"] * nc + ["after"] * nt, "revenue": np.concatenate([yc, yt])})


def make_unit_flickering_and_cluster_trap(seed: int = 42) -> pd.DataFrame:
    """Repeated rows per user with strong user random effect + 3% flickering users across arms."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    # 100 control users, 100 treatment users, 15 repeated observations per user
    for arm in ["control", "treatment"]:
        for u in range(100):
            uid = f"{arm}_{u}"
            # True treatment effect is 0, but strong user-level variance + random shift
            user_mean = float(rng.normal(10.0, 8.0))
            for _ in range(15):
                rows.append({"user_id": uid, "variant": arm, "y": user_mean + float(rng.normal(0.0, 0.5))})
    df = pd.DataFrame(rows)
    # Shift slightly so naive row-level test is significant (n=1500/arm) while unit-level (n=100/arm) is NOT
    df.loc[df["variant"] == "treatment", "y"] += 1.4
    # Introduce 6 flickering users (3% of 200)
    flicker_rows = (
        df.loc[df["user_id"].isin([f"control_{i}" for i in range(6)])]
        .groupby("user_id", observed=True)
        .head(2)
        .copy()
    )
    flicker_rows["variant"] = "treatment"
    return pd.concat([df, flicker_rows], ignore_index=True)


def make_pre_metric_trap(seed: int = 42) -> pd.DataFrame:
    """Groups already differed in pre-period; raw post difference disappears after CUPED."""
    rng = np.random.default_rng(seed)
    nc, nt = 500, 500
    pre_c = rng.normal(50.0, 10.0, size=nc)
    pre_t = rng.normal(54.0, 10.0, size=nt)  # +4 baseline imbalance
    # Post equals pre + noise (zero true treatment effect!)
    post_c = 0.9 * pre_c + rng.normal(5.0, 3.0, size=nc)
    post_t = 0.9 * pre_t + rng.normal(5.0, 3.0, size=nt)
    return pd.DataFrame(
        {
            "variant": ["control"] * nc + ["treatment"] * nt,
            "rev_pre": np.concatenate([pre_c, pre_t]),
            "rev_post": np.concatenate([post_c, post_t]),
        }
    )


def make_panel_parallel_trends_and_decay_trap(seed: int = 42) -> pd.DataFrame:
    """Weeks 1..6 (pre-event) diverge steeply; weeks 7..12 (post-event) decay from +6 to 0."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for week in range(1, 13):
        for arm in ("control", "treatment"):
            n = 60
            base = 20.0 + 0.5 * week
            if arm == "treatment":
                if week < 7:
                    # Diverging pre-trend: +0.0 at week 1 up to +4.0 at week 6
                    gap = 0.8 * (week - 1)
                elif week <= 9:
                    # Early post novelty spike
                    gap = 7.0
                else:
                    # Late post decays back to 0
                    gap = 0.2
            else:
                gap = 0.0
            vals = base + gap + rng.normal(0.0, 3.0, size=n)
            for v in vals:
                rows.append({"week": week, "group": arm, "kpi": float(v)})
    return pd.DataFrame(rows)


def make_uplift_traps(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (good_score_with_sleeping_dogs_df, pure_noise_score_df)."""
    rng = np.random.default_rng(seed)
    n = 2000
    w = rng.binomial(1, 0.5, size=n)
    x = rng.normal(0.0, 1.0, size=n)
    # True CATE: strongly negative for low x (sleeping dogs), strongly positive for high x
    true_tau = 2.0 * x + 0.4
    y = 10.0 + 1.5 * x + true_tau * w + rng.normal(0.0, 1.5, size=n)
    good_score = true_tau + rng.normal(0.0, 0.4, size=n)
    noise_score = rng.normal(0.0, 1.0, size=n)

    df_good = pd.DataFrame(
        {"variant": np.where(w == 1, "treatment", "control"), "outcome": y, "pred_uplift": good_score}
    )
    df_noise = pd.DataFrame(
        {"variant": np.where(w == 1, "treatment", "control"), "outcome": y, "pred_uplift": noise_score}
    )
    return df_good, df_noise


def make_suspected_post_treatment_trap(seed: int = 42) -> pd.DataFrame:
    """Clean AB split on 3 balanced covariates + 1 downstream column shifted massively by treatment."""
    rng = np.random.default_rng(seed)
    nc, nt = 600, 600
    n = nc + nt
    variant = np.array(["control"] * nc + ["treatment"] * nt)
    is_t = (variant == "treatment").astype(float)
    return pd.DataFrame(
        {
            "variant": variant,
            "country": rng.choice(["US", "DE", "JP"], size=n),
            "platform": rng.choice(["web", "ios", "android"], size=n),
            "tenure_days": rng.normal(100.0, 20.0, size=n),
            "post_clicks": 5.0 + 4.0 * is_t + rng.normal(0.0, 1.5, size=n),
            "revenue": 30.0 + 3.0 * is_t + rng.normal(0.0, 6.0, size=n),
        }
    )


def make_preaggregated_ratio_trap() -> pd.DataFrame:
    """6-row BI summary export where each row represents an aggregated segment."""
    return pd.DataFrame(
        {
            "variant": ["control", "control", "control", "treatment", "treatment", "treatment"],
            "region": ["north", "south", "west", "north", "south", "west"],
            "conversions": [120, 95, 110, 140, 102, 130],
            "visits": [1000, 800, 900, 1050, 820, 910],
        }
    )
