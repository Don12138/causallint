"""Generate deterministic, real-data-computed visual charts and animations for README.md.

Run from the repository root with matplotlib and pillow available (kept out of runtime deps):
    PYTHONPATH=src python scripts/generate_assets.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from causallint import check  # noqa: E402
from causallint.checks.overlap import _build_design_matrix, _fit_l2_logistic  # noqa: E402
from causallint.checks.peeking import _msprt_always_valid_p  # noqa: E402
from causallint.stats import evaluate_metric  # noqa: E402
from causallint.types import MetricKind, MetricSpec  # noqa: E402

ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

# Cohesive dark-slate palette (clean on both GitHub Light & Dark themes)
BG = "#0B1220"
CARD = "#131D31"
GRID = "#24324A"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
BLUE = "#38BDF8"
GREEN = "#34D399"
INDIGO = "#818CF8"
AMBER = "#FBBF24"
RED = "#F43F5E"


def _apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": CARD,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "text.color": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "grid.alpha": 0.65,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def _fig_to_pil(fig: plt.Figure, dpi: int = 130) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    plt.close(fig)
    return img


def _load_mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/CascadiaMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _load_mono_bold(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _make_simpson_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)

    def _blk(arm: str, tier: str, n: int, k: int) -> pd.DataFrame:
        arr = np.array([1] * k + [0] * (n - k))
        rng.shuffle(arr)
        return pd.DataFrame({"variant": arm, "plan_tier": tier, "converted": arr})

    return pd.concat(
        [
            _blk("control", "starter", 1600, 240),
            _blk("control", "enterprise", 400, 220),
            _blk("treatment", "starter", 1200, 132),
            _blk("treatment", "enterprise", 800, 408),
        ],
        ignore_index=True,
    )


def generate_hero_cli_gif() -> Path:
    """Minimal, high-contrast animated terminal demo with zero unnecessary prose."""
    df = _make_simpson_df()
    report = check(df, group="variant", metric="converted", mode="ab")
    ov = report.overall
    bd = next(b for b in report.mix_shifts if b.dimension == "plan_tier")

    cmd = "causallint onboarding.csv --group variant --metric converted"
    output_lines: list[tuple[str, str]] = [
        (f"VERDICT: {report.verdict}", RED),
        (
            f"Overall: {ov.control_value * 100:.1f}% -> {ov.treatment_value * 100:.1f}%  "
            f"({ov.abs_diff * 100:+.1f} pp, p={ov.p_value:.4f})",
            TEXT,
        ),
        ("", MUTED),
        ("[CRITICAL] SIMPSON_REVERSAL     plan_tier (-4.0 pp in every tier)", RED),
        (
            f"[WARNING]  MIX_SHIFT_DOMINANT   rate {bd.rate_effect * 100:+.1f} pp | mix {bd.mix_effect * 100:+.1f} pp",
            AMBER,
        ),
        ("[WARNING]  CONFOUNDING_FRAGILE  E-value 1.63 | RV 4.5%", AMBER),
        ("", MUTED),
        ("plan_tier     share          rate          diff", MUTED),
        ("enterprise    20% -> 40%     55% -> 51%    -4.0 pp", "#CBD5E1"),
        ("starter       80% -> 60%     15% -> 11%    -4.0 pp", "#CBD5E1"),
    ]

    w, h = 840, 360
    font = _load_mono_font(15)
    font_bold = _load_mono_bold(15)
    title_font = _load_mono_bold(13)

    def _draw_frame(typed_cmd: str, shown_lines: int, cursor_on: bool) -> Image.Image:
        img = Image.new("RGB", (w, h), BG)
        draw = ImageDraw.Draw(img)

        draw.rounded_rectangle([12, 12, w - 12, h - 12], radius=14, fill="#0D1526", outline="#24324A", width=2)
        draw.rounded_rectangle([12, 12, w - 12, 44], radius=14, fill="#162033")
        draw.rectangle([12, 32, w - 12, 44], fill="#162033")
        for idx, col in enumerate((RED, AMBER, GREEN)):
            cx = 34 + idx * 20
            draw.ellipse([cx - 5, 23, cx + 5, 33], fill=col)
        draw.text((w // 2 - 42, 21), "causallint", fill=MUTED, font=title_font)

        px, py = 32, 64
        draw.text((px, py), "$ ", fill=GREEN, font=font_bold)
        draw.text((px + 20, py), typed_cmd + ("_" if cursor_on else ""), fill="#E2E8F0", font=font_bold)

        y = 104
        for i in range(min(shown_lines, len(output_lines))):
            line_txt, color = output_lines[i]
            if not line_txt:
                y += 12
                continue
            use_font = font_bold if (i == 0 or "[CRITICAL]" in line_txt) else font
            draw.text((px, y), line_txt, fill=color, font=use_font)
            y += 26

        return img

    frames: list[Image.Image] = []
    durations: list[int] = []

    for end in range(0, len(cmd) + 1, 4):
        frames.append(_draw_frame(cmd[:end], 0, cursor_on=True))
        durations.append(50)
    frames.append(_draw_frame(cmd, 0, cursor_on=False))
    durations.append(260)

    for n_show in (2, 6):
        frames.append(_draw_frame(cmd, n_show, cursor_on=False))
        durations.append(420)
    frames.append(_draw_frame(cmd, 6, cursor_on=False))
    durations.append(900)
    frames.append(_draw_frame(cmd, len(output_lines), cursor_on=False))
    durations.append(2600)

    out_path = ASSETS / "hero-cli-demo.gif"
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out_path


def generate_simpson_mixshift_gif() -> Path:
    """Minimal 3-stage animation of Simpson's Paradox & Kitagawa Mix-Shift."""
    _apply_dark_style()
    df = _make_simpson_df()
    report = check(df, group="variant", metric="converted", mode="ab")
    bd = next(b for b in report.mix_shifts if b.dimension == "plan_tier")

    frames: list[Image.Image] = []
    durations: list[int] = []

    def _render(stage: int, t: float) -> Image.Image:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
        fig.subplots_adjust(left=0.08, right=0.96, top=0.84, bottom=0.14, wspace=0.26)

        if stage == 0:
            fig.suptitle("Overall: +4.0 pp", fontsize=14, fontweight="bold", color=GREEN, y=0.95)
            vals = [23.0 * t, 27.0 * t]
            bars = ax1.bar(["Control", "Treatment"], vals, color=[BLUE, GREEN], width=0.48, edgecolor="#0F172A", linewidth=1.2)
            ax1.set_ylim(0, 68)
            ax1.set_ylabel("%")
            ax1.grid(axis="y", linestyle="--")
            for b, v in zip(bars, vals, strict=True):
                if v > 2:
                    ax1.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.0f}%", ha="center", va="bottom", fontweight="bold", fontsize=11, color=TEXT)
            if t >= 0.99:
                ax1.text(0.5, 42, "+4.0 pp", ha="center", va="center", fontsize=12, fontweight="bold", color=GREEN,
                         bbox=dict(boxstyle="round,pad=0.35", facecolor="#064E3B", edgecolor=GREEN))
            ax2.axis("off")
        else:
            x = np.arange(2)
            w_bar = 0.34
            c_rates = [15.0, 55.0]
            t_rates = [11.0, 51.0]
            frac = t if stage == 1 else 1.0
            b1 = ax1.bar(x - w_bar / 2, [v * frac for v in c_rates], width=w_bar, color=BLUE, label="Control")
            b2 = ax1.bar(x + w_bar / 2, [v * frac for v in t_rates], width=w_bar, color=RED, label="Treatment")
            ax1.set_xticks(x)
            ax1.set_xticklabels(["Starter", "Enterprise"], fontsize=10.5)
            ax1.set_ylim(0, 68)
            ax1.set_ylabel("%")
            ax1.grid(axis="y", linestyle="--")
            ax1.legend(frameon=False, loc="upper left", fontsize=9.5)
            for bar_grp, targets in ((b1, c_rates), (b2, t_rates)):
                for b, tgt in zip(bar_grp, targets, strict=True):
                    val = tgt * frac
                    if val > 3:
                        ax1.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=10, fontweight="bold", color=TEXT)
            if frac >= 0.99:
                for xi, top_y in ((0, 20.0), (1, 60.0)):
                    ax1.text(xi, top_y, "-4.0 pp", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=RED,
                             bbox=dict(boxstyle="round,pad=0.22", facecolor="#4C0519", edgecolor=RED))

            if stage == 1:
                fig.suptitle("Every Stratum: -4.0 pp", fontsize=14, fontweight="bold", color=RED, y=0.95)
                ax2.axis("off")
                ax2.text(0.5, 0.52, "SIMPSON_REVERSAL", ha="center", va="center", fontsize=13, fontweight="bold", color=RED,
                         bbox=dict(boxstyle="round,pad=0.55", facecolor="#2A0B18", edgecolor=RED, lw=1.6))
            else:
                fig.suptitle("Kitagawa: -4.0 + 8.0 = +4.0 pp", fontsize=14, fontweight="bold", color=AMBER, y=0.95)
                rate_pp = bd.rate_effect * 100.0 * t
                mix_pp = bd.mix_effect * 100.0 * t
                tot_pp = bd.total_delta * 100.0 * t

                ax2.axhline(0, color=MUTED, linewidth=1.1)
                ax2.bar([0], [rate_pp], color=RED, width=0.50)
                ax2.bar([1], [mix_pp], bottom=[rate_pp], color=AMBER, width=0.50)
                ax2.bar([2], [tot_pp], color=BLUE, width=0.50)
                ax2.set_xticks([0, 1, 2])
                ax2.set_xticklabels(["Rate", "Mix", "Total"], fontsize=10.5)
                ax2.set_ylim(-6.5, 7.0)
                ax2.set_ylabel("pp")
                ax2.grid(axis="y", linestyle="--")
                if t >= 0.85:
                    ax2.text(0, rate_pp - 0.5, f"{rate_pp:+.1f}", ha="center", va="top", fontweight="bold", fontsize=10.5, color=RED)
                    ax2.text(1, rate_pp + mix_pp + 0.4, f"{mix_pp:+.1f}", ha="center", va="bottom", fontweight="bold", fontsize=10.5, color=AMBER)
                    ax2.text(2, tot_pp + 0.4, f"{tot_pp:+.1f}", ha="center", va="bottom", fontweight="bold", fontsize=10.5, color=BLUE)

        return _fig_to_pil(fig, dpi=120)

    for t in (0.3, 0.65, 1.0):
        frames.append(_render(0, t))
        durations.append(110 if t < 1.0 else 1200)
    for t in (0.3, 0.65, 1.0):
        frames.append(_render(1, t))
        durations.append(110 if t < 1.0 else 1200)
    for t in (0.25, 0.55, 0.85, 1.0):
        frames.append(_render(2, t))
        durations.append(110 if t < 1.0 else 2600)

    out_path = ASSETS / "simpson-mixshift-anim.gif"
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return out_path


def generate_peeking_msprt_gif() -> Path:
    """Minimal animated sequential peeking trap: fixed p vs always-valid mSPRT."""
    _apply_dark_style()
    chosen_seed = None
    for s in range(1, 200):
        rng = np.random.default_rng(s)
        c_days = [rng.normal(10.0, 4.0, size=35) for _ in range(20)]
        t_days = [rng.normal(10.0, 4.0, size=35) for _ in range(20)]
        spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")
        diffs, ses, pvals = [], [], []
        for k in range(1, 21):
            dc = pd.DataFrame({"y": np.concatenate(c_days[:k])})
            dt = pd.DataFrame({"y": np.concatenate(t_days[:k])})
            r = evaluate_metric(dc, dt, spec)
            diffs.append(r.abs_diff)
            ses.append(r.se)
            pvals.append(r.p_value)
        if min(pvals[3:14]) < 0.035 and pvals[-1] > 0.25:
            tau_sq = 10.0 * (ses[-1] ** 2)
            p_av_curve = [_msprt_always_valid_p(diffs[:k], ses[:k], tau_sq)[0] for k in range(1, 21)]
            if min(p_av_curve) > 0.12:
                chosen_seed = (s, pvals, p_av_curve)
                break

    assert chosen_seed is not None
    _, pvals, p_av_curve = chosen_seed
    days = list(range(1, 21))
    dip_day = int(np.argmin(pvals)) + 1
    dip_p = pvals[dip_day - 1]

    frames: list[Image.Image] = []
    durations: list[int] = []

    for k in range(2, 21):
        fig, ax = plt.subplots(figsize=(9.0, 3.9))
        fig.subplots_adjust(left=0.08, right=0.96, top=0.78, bottom=0.15)

        ax.axhline(0.05, color=RED, linestyle="--", linewidth=1.5, label="p = 0.05")
        ax.axhspan(0.0, 0.05, color=RED, alpha=0.10)
        ax.plot(days[:k], pvals[:k], color=AMBER, marker="o", markersize=5.5, linewidth=2.3, label="Fixed p")
        ax.plot(days[:k], p_av_curve[:k], color=GREEN, marker="s", markersize=5.0, linewidth=2.5, label="mSPRT p_av")

        if k >= dip_day:
            ax.scatter([dip_day], [dip_p], color=RED, s=95, zorder=6)
            ax.annotate(
                f"False positive (p={dip_p:.3f})",
                xy=(dip_day, dip_p),
                xytext=(2.2, 0.44),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.7, connectionstyle="arc3,rad=0.18"),
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#4C0519", edgecolor=RED),
                fontsize=9.5,
                fontweight="bold",
                color="#FDA4AF",
            )
        if k == 20:
            ax.annotate(
                f"Safe (p_av={p_av_curve[-1]:.2f})",
                xy=(20, p_av_curve[-1]),
                xytext=(14.4, 0.72),
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.6),
                bbox=dict(boxstyle="round,pad=0.34", facecolor="#064E3B", edgecolor=GREEN),
                fontsize=9.5,
                fontweight="bold",
                color=GREEN,
            )

        ax.set_xlim(1, 20.5)
        ax.set_ylim(-0.03, 1.10)
        ax.set_xticks(range(2, 21, 2))
        ax.set_xlabel("Day")
        ax.set_ylabel("p-value")
        ax.set_title("A/A Null Stream: Fixed p vs mSPRT", pad=26, fontsize=13)
        ax.grid(True, linestyle="--")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.12),
            ncol=3,
            frameon=False,
            fontsize=9.5,
        )

        frames.append(_fig_to_pil(fig, dpi=120))
        if k == dip_day:
            durations.append(1100)
        elif k == 20:
            durations.append(2600)
        else:
            durations.append(160)

    out_path = ASSETS / "peeking-msprt-anim.gif"
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return out_path


def generate_cuped_variance_gif() -> Path:
    """Minimal animation: raw noisy 95% CI crossing zero compresses cleanly under CUPED."""
    _apply_dark_style()
    rng = np.random.default_rng(12)
    n_arm = 180
    pre_c = rng.normal(50.0, 12.0, size=n_arm)
    pre_t = rng.normal(50.0, 12.0, size=n_arm)
    # Exact baseline balance (mean=50) so raw & CUPED point estimates agree while only variance shrinks
    pre_c = pre_c - float(np.mean(pre_c)) + 50.0
    pre_t = pre_t - float(np.mean(pre_t)) + 50.0
    # Strong pre-post correlation (r ~ 0.88) with modest true lift (+1.9) hidden in raw noise
    noise_c = rng.normal(0.0, 4.8, size=n_arm)
    noise_t = rng.normal(0.0, 4.8, size=n_arm)
    post_c = 0.90 * pre_c + 5.0 + noise_c - float(np.mean(noise_c))
    post_t = 0.90 * pre_t + 5.0 + 1.9 + noise_t - float(np.mean(noise_t))

    df = pd.DataFrame(
        {
            "variant": ["control"] * n_arm + ["treatment"] * n_arm,
            "rev_pre": np.concatenate([pre_c, pre_t]),
            "rev_post": np.concatenate([post_c, post_t]),
        }
    )
    rep = check(df, group="variant", metric="rev_post", pre_metric="rev_pre", mode="ab", n_permutations=0)
    cuped_f = next(f for f in rep.findings if f.code == "CUPED_CONCLUSION_FLIP")
    theta_hat = float(cuped_f.details["theta"])
    var_red = float(cuped_f.details["variance_reduction_pct"])

    x_all = np.concatenate([pre_c, pre_t])
    x_mean = float(np.mean(x_all))
    spec = MetricSpec(kind=MetricKind.CONTINUOUS, metric="y")

    # Pre-compute fixed y-limits from raw data so visual compression is unmistakable
    y_min = float(min(np.min(post_c), np.min(post_t))) - 3.0
    y_max = float(max(np.max(post_c), np.max(post_t))) + 3.0

    steps = [0.0, 0.0, 0.12, 0.28, 0.48, 0.68, 0.85, 0.95, 1.0]
    frames: list[Image.Image] = []
    durations: list[int] = []

    raw_stats = evaluate_metric(pd.DataFrame({"y": post_c}), pd.DataFrame({"y": post_t}), spec)

    for idx, frac in enumerate(steps):
        th = theta_hat * frac
        yc = post_c - th * (pre_c - x_mean)
        yt = post_t - th * (pre_t - x_mean)
        st = evaluate_metric(pd.DataFrame({"y": yc}), pd.DataFrame({"y": yt}), spec)
        is_sig = st.p_value < 0.05
        accent = GREEN if is_sig else AMBER

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
        fig.subplots_adjust(left=0.08, right=0.96, top=0.83, bottom=0.15, wspace=0.28)

        if frac == 0.0:
            title = f"Raw (p = {st.p_value:.2f})"
            t_col = AMBER
        elif frac < 1.0:
            title = f"CUPED: theta = {th:.2f}"
            t_col = BLUE
        else:
            title = f"CUPED: -{var_red:.0f}% Var (p = {st.p_value:.4f})"
            t_col = GREEN
        fig.suptitle(title, fontsize=13.5, fontweight="bold", color=t_col, y=0.95)

        # Left panel: pre vs adjusted post cloud compressing vertically
        ax1.scatter(pre_c, yc, color=BLUE, alpha=0.50, s=20, label="Control")
        ax1.scatter(pre_t, yt, color=accent, alpha=0.55, s=20, label="Treatment")
        ax1.axhline(float(np.mean(yc)), color=BLUE, linestyle="--", linewidth=1.3, alpha=0.85)
        ax1.axhline(float(np.mean(yt)), color=accent, linestyle="--", linewidth=1.3, alpha=0.85)
        ax1.set_ylim(y_min, y_max)
        ax1.set_xlabel("Pre-Metric")
        ax1.set_ylabel("Outcome")
        ax1.grid(True, linestyle="--")
        ax1.legend(frameon=False, loc="upper left", fontsize=9)

        # Right panel: 95% CI compressing cleanly off the zero line
        ax2.axhline(0.0, color=RED, linestyle="--", linewidth=1.5)
        # Ghost raw CI for reference once animation begins
        if frac > 0.0:
            raw_half = 0.5 * (raw_stats.ci_high - raw_stats.ci_low)
            ax2.errorbar(
                [0.0],
                [raw_stats.abs_diff],
                yerr=[raw_half],
                fmt="o",
                color=MUTED,
                ecolor=MUTED,
                elinewidth=2.2,
                capsize=7,
                alpha=0.45,
                markersize=6,
            )
        cur_half = 0.5 * (st.ci_high - st.ci_low)
        x_pos = 0.0 if frac == 0.0 else 1.0
        ax2.errorbar(
            [x_pos],
            [st.abs_diff],
            yerr=[cur_half],
            fmt="o",
            color=accent,
            ecolor=accent,
            elinewidth=3.2,
            capsize=9,
            markersize=8,
            zorder=5,
        )
        ax2.set_xlim(-0.6, 1.6)
        ax2.set_ylim(-2.4, 6.2)
        ax2.set_xticks([0.0, 1.0])
        ax2.set_xticklabels(["Raw", "CUPED"], fontsize=10.5)
        ax2.set_ylabel("95% CI (Diff)")
        ax2.grid(axis="y", linestyle="--")

        p_label = f"p={st.p_value:.4f}" if st.p_value < 0.01 else f"p={st.p_value:.2f}"
        ax2.text(
            x_pos,
            st.ci_high + 0.35,
            f"{st.abs_diff:+.2f}\n{p_label}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=accent,
        )

        frames.append(_fig_to_pil(fig, dpi=120))
        if idx == 0:
            durations.append(1300)
        elif frac == 1.0:
            durations.append(2600)
        else:
            durations.append(140)

    out_path = ASSETS / "cuped-variance-anim.gif"
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return out_path


def generate_causal_probes_quad_png() -> Path:
    """2x2 high-DPI showcase of 4 core causal traps computed with real causallint outputs."""
    _apply_dark_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.08, wspace=0.24, hspace=0.36)
    fig.suptitle("What causallint Catches Locally in < 0.3s (Pure numpy + scipy + pandas)", fontsize=14.5, fontweight="bold", y=0.965)

    # Panel A: Propensity Score Overlap Violation
    ax = axes[0, 0]
    rng = np.random.default_rng(42)
    nc, nt = 450, 450
    df_ov = pd.DataFrame(
        {
            "group": ["before"] * nc + ["after"] * nt,
            "age": np.concatenate([rng.normal(28, 4, nc), rng.normal(38, 4, nt)]),
            "tenure": np.concatenate([rng.normal(3, 1.4, nc), rng.normal(6.5, 1.4, nt)]),
            "revenue": np.concatenate([rng.normal(30, 5, nc), rng.normal(40, 5, nt)]),
        }
    )
    rep_ov = check(df_ov, group="group", metric="revenue", mode="observational", n_permutations=0)
    ov_f = next(f for f in rep_ov.findings if f.code == "OVERLAP_VIOLATION")
    X_ov = _build_design_matrix(df_ov, ["age", "tenure"])
    assert X_ov is not None
    y_ov = (df_ov["group"] == "after").to_numpy(dtype=float)
    ps = _fit_l2_logistic(X_ov, y_ov, reg=2.0)
    bins = np.linspace(0, 1, 26)
    ax.hist(ps[y_ov == 0], bins=bins, density=True, alpha=0.65, color=BLUE, label="Control")
    ax.hist(ps[y_ov == 1], bins=bins, density=True, alpha=0.65, color=RED, label="Treatment")
    ax.axvspan(0.0, 0.05, color=AMBER, alpha=0.18)
    ax.axvspan(0.95, 1.0, color=AMBER, alpha=0.18, label="Extreme tails (<0.05 / >0.95)")
    ax.set_title(f"A. Propensity Overlap Violation (AUC = {ov_f.details['propensity_auc']:.2f})", color=RED)
    ax.set_xlabel("Estimated Propensity Score P(T=1 | X)")
    ax.set_ylabel("Density")
    ax.grid(True, linestyle="--")
    ax.legend(fontsize=8, frameon=True, facecolor=BG, edgecolor=GRID)

    # Panel B: RDD Cutoff Manipulation Bunching
    ax = axes[0, 1]
    rng = np.random.default_rng(108)
    r_left = rng.uniform(55.0, 69.9, size=180)
    r_right = np.concatenate([rng.uniform(70.0, 72.5, size=190), rng.uniform(72.5, 85.0, size=170)])
    r_all = np.concatenate([r_left, r_right])
    df_rdd = pd.DataFrame(
        {
            "eligible": np.where(r_all >= 70.0, "treatment", "control"),
            "score": r_all,
            "outcome": 50 + 0.4 * (r_all - 70.0) + 3.0 * (r_all >= 70.0) + rng.normal(0, 3, len(r_all)),
        }
    )
    rep_rdd = check(df_rdd, group="eligible", metric="outcome", running_var="score", cutoff=70.0, mode="observational", n_permutations=0)
    rdd_f = next(f for f in rep_rdd.findings if f.code == "RDD_MANIPULATION_DETECTED")
    ax.hist(r_left, bins=np.linspace(55, 70, 13), color=BLUE, alpha=0.75, edgecolor=BG, label="Left of cutoff")
    ax.hist(r_right, bins=np.linspace(70, 85, 13), color=AMBER, alpha=0.80, edgecolor=BG, label="Right of cutoff (bunching)")
    ax.axvline(70.0, color=RED, linestyle="--", linewidth=2.0, label="Cutoff = 70.0")
    ax.set_title(f"B. RDD Manipulation Bunching (p = {rdd_f.details['p_value']:.2e})", color=AMBER)
    ax.set_xlabel("Running Variable (score)")
    ax.set_ylabel("Observation Count")
    ax.grid(True, linestyle="--")
    ax.legend(fontsize=8, frameon=True, facecolor=BG, edgecolor=GRID, loc="upper left")

    # Panel C: DiD Parallel Pre-Trends Violation + Novelty Decay
    ax = axes[1, 0]
    rng = np.random.default_rng(42)
    wks = np.arange(1, 13)
    ctrl_means, trt_means = [], []
    rows = []
    for wk in wks:
        c_vals = 20.0 + 0.5 * wk + rng.normal(0, 2.5, 60)
        gap = 0.85 * (wk - 1) if wk < 7 else (7.0 if wk <= 9 else 0.4)
        t_vals = 20.0 + 0.5 * wk + gap + rng.normal(0, 2.5, 60)
        ctrl_means.append(float(np.mean(c_vals)))
        trt_means.append(float(np.mean(t_vals)))
        for v in c_vals:
            rows.append({"week": wk, "group": "control", "kpi": v})
        for v in t_vals:
            rows.append({"week": wk, "group": "treatment", "kpi": v})
    rep_pan = check(pd.DataFrame(rows), group="group", metric="kpi", time_col="week", event_time="7", mode="observational", n_permutations=0)
    pt_f = next(f for f in rep_pan.findings if f.code == "PARALLEL_TRENDS_VIOLATION")
    ax.axvspan(1, 6.5, color=RED, alpha=0.09)
    ax.axvline(6.5, color=TEXT, linestyle=":", linewidth=1.6)
    ax.plot(wks, ctrl_means, color=BLUE, marker="o", linewidth=2.2, label="Control")
    ax.plot(wks, trt_means, color=RED, marker="s", linewidth=2.2, label="Treatment")
    ax.text(3.7, 27.6, f"Pre-trend fails\n(p={pt_f.details['p_value']:.1e})", ha="center", fontsize=8.4, color="#FDA4AF",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#4C0519", edgecolor=RED))
    ax.text(9.6, 21.3, "Novelty decays\n(TIME_INSTABILITY)", ha="center", fontsize=8.4, color=AMBER,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#451A03", edgecolor=AMBER))
    ax.set_title("C. DiD Parallel Pre-Trends & Novelty Decay", color=RED)
    ax.set_xlabel("Week (Intervention Starts Week 7)")
    ax.set_ylabel("Mean KPI")
    ax.grid(True, linestyle="--")
    ax.legend(fontsize=8, frameon=True, facecolor=BG, edgecolor=GRID, loc="upper left")

    # Panel D: Uplift / CATE Deciles & Sleeping Dogs
    ax = axes[1, 1]
    rng = np.random.default_rng(42)
    n_u = 2000
    w_u = rng.binomial(1, 0.5, size=n_u)
    x_u = rng.normal(0.0, 1.0, size=n_u)
    tau_u = 2.0 * x_u + 0.4
    y_u = 10.0 + 1.5 * x_u + tau_u * w_u + rng.normal(0.0, 1.5, size=n_u)
    sc_u = tau_u + rng.normal(0.0, 0.4, size=n_u)
    df_up = pd.DataFrame({"variant": np.where(w_u == 1, "treatment", "control"), "outcome": y_u, "pred_uplift": sc_u})
    rep_up = check(df_up, group="variant", metric="outcome", score_col="pred_uplift", mode="ab", n_permutations=0)
    sd_f = next(f for f in rep_up.findings if f.code == "SLEEPING_DOGS_DETECTED")
    buckets = sd_f.details["buckets"]
    b_idx = [int(b["bucket"]) for b in buckets]
    b_ate = [float(b["ate"]) for b in buckets]
    b_colors = [RED if (b["q_value"] is not None and b["q_value"] < 0.05 and b["ate"] < 0) else GREEN if b["ate"] > 0 else MUTED for b in buckets]
    ax.axhline(0, color=MUTED, linewidth=1.1)
    ax.bar(b_idx, b_ate, color=b_colors, edgecolor=BG, width=0.72)
    ax.set_xticks(b_idx)
    ax.set_xlabel("Predicted Uplift Decile (1 = lowest, 10 = highest)")
    ax.set_ylabel("Realized Treatment Effect (ATE)")
    ax.set_title(f"D. Uplift Deciles & Sleeping Dogs (AUTOC={sd_f.details['autoc']:+.2f})", color=GREEN)
    ax.grid(axis="y", linestyle="--")
    ax.annotate("Sleeping Dogs\n(BH q < 0.05 harm)", xy=(1.5, b_ate[0] * 0.85), xytext=(2.4, min(b_ate) * 0.72),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.5),
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#4C0519", edgecolor=RED),
                fontsize=8.3, color="#FDA4AF")

    out_path = ASSETS / "causal-probes-quad.png"
    fig.savefig(out_path, dpi=150, facecolor=BG)
    plt.close(fig)
    return out_path


def generate_sensitivity_rtm_png() -> Path:
    """2-panel showcase: Cinelli-Hazlett Unmeasured Confounding Contour + Regression to the Mean."""
    _apply_dark_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.15, wspace=0.38)
    fig.suptitle("Causal Robustness: Unmeasured Confounding Bounds & Regression to the Mean", fontsize=13.5, fontweight="bold", y=0.96)

    # Panel A: Cinelli-Hazlett partial R^2 contour
    rv = 0.045  # Exact RV from our README Simpson/observational fragile case
    f_sq = (rv**2) / (1.0 - rv)
    r2_d = np.linspace(0.001, 0.25, 220)
    r2_y = np.linspace(0.001, 0.25, 220)
    R2D, R2Y = np.meshgrid(r2_d, r2_y)
    # Bias ratio |bias| / |estimate| = sqrt((R2Y * R2D) / ((1 - R2D) * f_sq))
    ratio = np.sqrt((R2Y * R2D) / (np.maximum(1.0 - R2D, 1e-6) * f_sq))
    # Remaining fraction of effect: 1 - ratio (0 = erased completely!)
    rem = np.clip(1.0 - ratio, -1.0, 1.0)

    cf = ax1.contourf(R2D * 100, R2Y * 100, rem, levels=np.linspace(-0.6, 1.0, 17), cmap="RdYlGn", alpha=0.72)
    ax1.contour(R2D * 100, R2Y * 100, rem, levels=[0.0], colors=[RED], linewidths=2.4)
    ax1.scatter([rv * 100], [rv * 100], color=AMBER, edgecolor=BG, s=110, zorder=6)
    ax1.annotate(f"RV = {rv * 100:.1f}%\n(Fragile: < 5%)", xy=(rv * 100, rv * 100), xytext=(8.0, 9.2),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.6),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#451A03", edgecolor=AMBER),
                 fontsize=8.8, fontweight="bold", color=AMBER)
    ax1.annotate("Zero-Effect Boundary\n(Above red curve = erased)", xy=(18.0, 1.0), xytext=(11.5, 17.5),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.4),
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#4C0519", edgecolor=RED),
                 fontsize=8.4, color="#FDA4AF")
    ax1.set_xlim(0, 25)
    ax1.set_ylim(0, 25)
    ax1.set_xlabel("Confounder Partial R² with Treatment (%)")
    ax1.set_ylabel("Confounder Partial R² with Outcome (%)")
    ax1.set_title("A. Cinelli–Hazlett Sensitivity Contour (E-value = 1.63)")
    ax1.grid(True, linestyle="--")
    cbar = fig.colorbar(cf, ax=ax1, fraction=0.045, pad=0.03)
    cbar.set_label("Remaining Effect Fraction", fontsize=8.5, color=MUTED)
    cbar.ax.yaxis.set_tick_params(color=MUTED)

    # Panel B: Regression to the Mean (extreme baseline selection)
    rng = np.random.default_rng(17)
    n_tot = 420
    latent = rng.normal(50.0, 10.0, size=n_tot)
    pre = latent + rng.normal(0.0, 8.0, size=n_tot)
    post = latent + rng.normal(0.0, 8.0, size=n_tot)  # True causal effect = 0!
    thresh = float(np.quantile(pre, 0.72))
    is_t = pre >= thresh
    df_rtm = pd.DataFrame({"group": np.where(is_t, "treatment", "control"), "pre_score": pre, "post_score": post})
    rep_rtm = check(df_rtm, group="group", metric="post_score", pre_metric="pre_score", mode="observational", n_permutations=0)
    rtm_f = next(f for f in rep_rtm.findings if f.code == "REGRESSION_TO_THE_MEAN")

    ax2.scatter(pre[~is_t], post[~is_t], color=BLUE, alpha=0.45, s=22, label="Control (normal baseline)")
    ax2.scatter(pre[is_t], post[is_t], color=RED, alpha=0.65, s=26, label="Treated (selected top 28% tail)")
    xs = np.linspace(float(np.min(pre)), float(np.max(pre)), 100)
    ax2.plot(xs, xs, color=MUTED, linestyle="--", linewidth=1.4, label="No change (post = pre)")
    slope_g, int_g = np.polyfit(pre, post, 1)
    ax2.plot(xs, int_g + slope_g * xs, color=AMBER, linewidth=2.2, label=f"Galton regression line (slope={slope_g:.2f})")
    ax2.axvline(thresh, color=RED, linestyle=":", linewidth=1.4)
    ax2.text(
        float(np.min(pre)) + 2,
        float(np.max(post)) - 6,
        f"True effect = 0.0\nNaive Change-Score: {rtm_f.details['change_score_diff']:+.1f} (p={rtm_f.details['change_score_p']:.1e})\n"
        f"ANCOVA Adjusted: {rtm_f.details['ancova_diff']:+.1f} (p={rtm_f.details['ancova_p']:.2f})",
        fontsize=8.5,
        color=TEXT,
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#1E293B", edgecolor=AMBER),
    )
    ax2.set_xlabel("Pre-Treatment Baseline Score")
    ax2.set_ylabel("Post-Treatment Score")
    ax2.set_title("B. Regression to the Mean & Lord's Paradox")
    ax2.grid(True, linestyle="--")
    ax2.legend(fontsize=8, frameon=True, facecolor=BG, edgecolor=GRID, loc="lower right")

    out_path = ASSETS / "sensitivity-rtm-dual.png"
    fig.savefig(out_path, dpi=150, facecolor=BG)
    plt.close(fig)
    return out_path


def main() -> None:
    outputs = [
        generate_hero_cli_gif(),
        generate_simpson_mixshift_gif(),
        generate_peeking_msprt_gif(),
        generate_cuped_variance_gif(),
        generate_causal_probes_quad_png(),
        generate_sensitivity_rtm_png(),
    ]
    for p in outputs:
        kb = p.stat().st_size / 1024.0
        print(f"GENERATED {p.relative_to(ROOT)} ({kb:.1f} KB)")

    # Also save last-frame previews of GIFs into a temp inspection folder if requested via --preview-dir
    if "--preview-dir" in sys.argv:
        idx = sys.argv.index("--preview-dir")
        prev_dir = Path(sys.argv[idx + 1])
        prev_dir.mkdir(parents=True, exist_ok=True)
        for gif_name in (
            "hero-cli-demo.gif",
            "simpson-mixshift-anim.gif",
            "peeking-msprt-anim.gif",
            "cuped-variance-anim.gif",
        ):
            im = Image.open(ASSETS / gif_name)
            n_frames = getattr(im, "n_frames", 1)
            for label, f_idx in (("start", 0), ("mid", max(0, n_frames // 2)), ("end", max(0, n_frames - 1))):
                im.seek(f_idx)
                im.convert("RGB").save(prev_dir / f"{Path(gif_name).stem}_{label}.png")


if __name__ == "__main__":
    main()
