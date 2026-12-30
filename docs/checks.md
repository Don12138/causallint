# `causallint` Checks & Mathematical Reference

Every check in `causallint` is 100% local, deterministic (fixed seed for resampling), and implemented with `numpy`, `scipy`, and `pandas`.

You can also inspect any code directly from the CLI via `causallint list-checks` and `causallint explain <CODE>`.

---

## 1. Automatic Metric Inference (`stats.py`)

- **Continuous metric (`--metric`)**: Welch two-sample t-test (two-sided p-value, 95% Welch-Satterthwaite CI) plus Mann-Whitney U nonparametric reference p-value.
- **0/1 Binary metric (auto-detected when non-null values $\subseteq \{0, 1\}$ or booleans)**: two-proportion z-test with pooled null SE and unpooled 95% Wald CI.
- **Ratio metric (`--num` + `--den`, optional `--unit`)**:
  - When `--unit` is provided, rows are first summed by `(group, unit)` to eliminate within-entity correlation.
  - Asymptotic Delta Method variance for $\hat{R} = \sum N_i / \sum D_i = \bar{N} / \bar{D}$:
    $$\widehat{\mathrm{Var}}(\hat{R}) = \frac{1}{m \bar{D}^2}\left(s_N^2 - 2\hat{R} s_{ND} + \hat{R}^2 s_D^2\right)$$
  - Guardrail: `SUSPECTED_PREAGGREGATED_TABLE` fires if `--unit` is omitted, arm row count `< 30`, and median denominator `>= 50`, warning that row-level Delta Method treats row count as sample size $m$.
- **Power / MDE**: two-sided asymptotic Minimum Detectable Effect at 80% power and significance level $\alpha$:
  $$\text{MDE}_{80\%} = (z_{1-\alpha/2} + z_{0.80}) \cdot \widehat{\mathrm{SE}}$$

---

## 2. Exact Kitagawa Mix-Shift & Confounding Attenuation (`checks/mixshift.py`)

For each candidate dimension (missing values kept in an explicit `(missing)` stratum; continuous covariates quantile-binned; small two-arm strata `< min_stratum_n` merged into `__OTHER__` while single-arm zero-support strata stay explicit):

- Let $w_{0,i}, w_{1,i}$ be stratum weights (sample share for mean/binary metrics, denominator share $D_i / \sum D$ for ratio metrics) and $r_{0,i}, r_{1,i}$ be stratum means/ratios.
- Across common-support strata $S_{\text{both}}$ (present in both arms):
  $$\text{rate\_effect} = \sum_{i \in S_{\text{both}}} \frac{w_{1,i} + w_{0,i}}{2}(r_{1,i} - r_{0,i}), \qquad \text{mix\_effect} = \sum_{i \in S_{\text{both}}} \frac{r_{1,i} + r_{0,i}}{2}(w_{1,i} - w_{0,i})$$
- Across zero-support strata (present in only one arm):
  $$\text{support\_gap\_effect} = \sum_{i \in S_{\text{only } 1}} w_{1,i} r_{1,i} - \sum_{i \in S_{\text{only } 0}} w_{0,i} r_{0,i}$$
- **Exact identity** (holds to $< 10^{-9}$ for both mean and ratio metrics):
  $$\text{total\_delta} = \text{rate\_effect} + \text{mix\_effect} + \text{support\_gap\_effect}$$
- Findings:
  - `SUPPORT_GAP`: zero-support strata exist with `>= 2%` average weight or `>= 10%` of `|total_delta|`.
  - `MIX_SHIFT_DOMINANT`: `mix_effect` accounts for `>= 50%` of `total_delta` or opposes `rate_effect` by at least half its magnitude.
  - `CONFOUNDING_ATTENUATION`: overall is significant, sign does not flip, but direct-standardized rate effect shrinks naive `total_delta` by `>= 40%`.

---

## 3. Simpson's Paradox (`checks/simpson.py`)

- Evaluates all valid non-merged common-support strata (`n_control >= min_stratum_n` and `n_treatment >= min_stratum_n`).
- `SIMPSON_REVERSAL` (`CRITICAL`): overall shift is meaningful (`p < 0.10` or `|delta| > 0.5 SE` with `|rate_effect| > SE`), **all** valid strata move in the opposite direction of `total_delta`, and `rate_effect` also reverses sign.
- `PARTIAL_SIMPSON` (`WARNING`): `>= 70%` of valid stratum weight reverses sign (with `rate_effect` reversed), or `rate_effect` flips sign with magnitude `> 1.5 SE`.
- **Boundary**: statistical reversal alone cannot distinguish a pre-treatment confounder from a post-treatment mediator/collider.

---

## 4. Mode-Aware SRM, Covariate Balance & Data Hygiene (`checks/srm.py`)

- `SRM_DETECTED`: Chi-square goodness-of-fit test on control vs treatment counts (unique `--unit` counts when `--unit` is set). Active **only** in `--mode ab` or when `--expected-ratio` is passed (`p < 0.001` -> `CRITICAL`, `p < 0.01` -> `WARNING`).
- `SAMPLE_RATIO_UNEVEN` (`INFO`): in `observational` mode, emits a non-blocking note only if split is more skewed than 35/65.
- `COVARIATE_IMBALANCE`: numeric covariates with `|SMD| > 0.10`; categorical covariates with Chi-square `p < 0.01` and Cramér's $V \ge 0.05$.
- `SUSPECTED_POST_TREATMENT`: in `ab` mode where SRM passed and `>= 2` other covariates are balanced, flags 1–2 covariates exhibiting sharp shift (`|SMD| >= 0.10` or Cramér's $V \ge 0.08$, `p < 1e-6`) as potential post-treatment variables.
- `POTENTIAL_LEAKAGE`: numeric `|r_group| >= 0.95` or `|r_metric| >= 0.98`, or categorical Cramér's $V \ge 0.95$ with group.
- `DUPLICATE_ROWS`: `>= 5%` exact duplicate rows (`>= 5` duplicates).

---

## 5. Positivity / Propensity Overlap (`checks/overlap.py`)

- Fits an L2-regularized logistic regression via `scipy.optimize.minimize` (L-BFGS-B) on standardized pre-treatment covariates (excluding `--post-treatment` columns) to estimate $\hat{e}(X) = P(T=1 \mid X)$.
- Computes exact ROC-AUC via Mann-Whitney U and measures share of rows in extreme propensity tails (scaled to base treatment share so intentional unequal splits do not false-alarm).
- `OVERLAP_VIOLATION` (`CRITICAL`): `AUC >= 0.85` or extreme tail share `>= 20%`.
- `OVERLAP_THIN` (`WARNING`): `AUC >= 0.72` or extreme tail share `>= 5%`.

---

## 6. Differential Missingness (`checks/missing.py`)

- Two-proportion z-test on target column (and numerator/denominator) missingness rates across arms.
- `DIFF_MISSINGNESS`: `p < 0.01` and absolute difference `>= 5 pp` (`CRITICAL`) or `>= 1 pp` (`WARNING`).
- `HIGH_MISSINGNESS` (`WARNING`): overall missing rate `>= 20%`.

---

## 7. Outliers & Zero-Inflation Protection (`checks/outliers.py`)

- Applies to continuous and ratio metrics (`n >= 30` per arm).
- Compares full-sample estimate against 1% trimmed (per arm), 99% winsorized, and Mann-Whitney U.
- **Zero-inflation guard**: if `> 50%` of values are zero and 1% trimming collapses variance to zero, emits `ZERO_INFLATED_METRIC` (`INFO`) instead of a false `OUTLIER_FLIP`.
- `OUTLIER_FLIP` (`WARNING`): trimming 1% reverses sign, or full-sample `p < alpha` drops to `p >= 0.10` under both 1% trim and either winsorization or Mann-Whitney U.

---

## 8. Multiplicity (BH-FDR) & Bad Controls (`checks/multiplicity.py`)

- Applies global Benjamini-Hochberg FDR across all valid non-merged subgroup p-values across every scanned dimension and writes `q_value` back onto each `StratumRow`.
- `FDR_NOISE_SUBGROUPS` (`WARNING`): overall effect is non-significant (`p >= alpha`), yet one or more strata show raw `p < alpha` and corrected `q >= alpha`.
- `FDR_SUBGROUP_CAUTION` (`INFO`): overall effect is significant, while `>= 2` strata have raw `p < alpha` and `q >= alpha`.
- `BAD_CONTROL_RISK`: documents `--post-treatment` columns excluded from baseline confounder/overlap models.

---

## 9. Unmeasured Confounding, Power, Placebo & Subset Stability (`checks/sensitivity.py`)

- **E-value** (VanderWeele & Ding, 2017): for binary/ratio $RR = \max(R_1/R_0, R_0/R_1)$, $\text{E-value} = RR + \sqrt{RR(RR - 1)}$ (and Cohen's $d \mapsto RR \approx \exp(0.91 d)$ for continuous metrics).
- **Cinelli–Hazlett Robustness Value** (Cinelli & Hazlett, 2020, JRSS-B): from $|t| = |\hat{\Delta}|/\widehat{\mathrm{SE}}$ and $df = n_c + n_t - 2$, with $f = |t|/\sqrt{df}$:
  $$RV_{q=1} = \frac{1}{2}\left(\sqrt{f^4 + 4f^2} - f^2\right)$$
  Represents the minimum residual variance share an omitted confounder would have to explain in *both* treatment and outcome to drive the estimate to zero.
- `UNMEASURED_CONFOUNDING_FRAGILE` (`WARNING`): in observational mode (or when SRM/imbalance fired) with `p < alpha`, flags `E-value < 1.50` or `RV < 5%`.
- `UNDERPOWERED_NULL` (`INFO`) / `WINNERS_CURSE_RISK` (`INFO`): contextualizes null tests via MDE and borderline small-sample hits (`n < 200/arm`, `|z| < 2.3`).
- `PLACEBO_PERMUTATION_MISMATCH` (`WARNING`): fixed-seed label permutation test disagrees with parametric significance (`p_param < alpha` but `p_perm >= 0.10`).
- `SUBSET_INSTABILITY` (`WARNING`): effect sign reverses in `>= 12%` of 25 fixed-seed 80% random subsamples despite full-sample significance.

---

## 10. Optional Probes (Conditioned on Extra Columns)

- **Unit Integrity (`--unit`, `checks/unit.py`)**:
  - `UNIT_FLICKERING`: unique entities appearing in both control and treatment (`CRITICAL` if `>= 1%`, or `>= 5` units and `>= 0.5%`).
  - `PSEUDO_REPLICATION`: naive row-level p-value is significant while unit-clustered p-value is not, or clustered SE `>= 1.5x` naive SE.
- **Pre-Period Placebo & CUPED (`--pre-metric`, `checks/pre_metric.py`)**:
  - `PRE_PERIOD_IMBALANCE`: Welch t-test on `pre_metric` (`p < 0.01` -> `CRITICAL`, `p < 0.05` -> `WARNING`).
  - `CUPED_CONCLUSION_FLIP`: $Y_{\text{cuped}} = Y - \hat{\theta}(X_{\text{pre}} - \bar{X}_{\text{pre}})$ changes significance or direction relative to raw estimate.
- **Temporal & Panel Validity (`--time`, optional `--event-time`, `checks/temporal.py`)**:
  - `PARALLEL_TRENDS_VIOLATION`: inverse-variance weighted linear trend across `>= 3` pre-event periods (with overdispersion guard) yields `p < 0.05` (`CRITICAL` at `p < 0.01`).
  - `TIME_INSTABILITY`: early half vs late half of the active time window differs at `p < 0.05` with sign flip or `>= 50%` decay / `>= 2x` surge.
- **Uplift / CATE Score Diagnostics (`--score`, `checks/uplift.py`)**:
  - Normalized **Qini** incremental gain above random targeting.
  - **RATE / AUTOC** (Yadlowsky et al., 2021) averaged over 20 targeting quantiles with stratified bootstrap SE and two-sided p-value.
  - `UPLIFT_NO_SIGNAL`: `AUTOC <= 0` or `p >= alpha`.
  - `UPLIFT_NON_MONOTONIC`: `AUTOC > 0` yet top bucket ATE < bottom bucket ATE or Spearman $\rho < 0.30$.
  - `SLEEPING_DOGS_DETECTED`: any score bucket has BH-FDR significant negative realized ATE (`q < alpha`) while overall ATE `>= 0`.
  - `UPLIFT_SCORE_SUMMARY` (`INFO`): summarizes exact `AUTOC`, bootstrap `SE`, `p`, `Qini`, and `Spearman rho` when all checks pass.
- **Cross-Stratum HTE (`checks/hte.py`)**:
  - `HTE_SIGNIFICANT_HETEROGENEITY`: inverse-variance Cochran's $Q = \sum w_i (\hat{\delta}_i - \bar{\delta}_w)^2 \sim \chi^2_{K-1}$ and Higgins' $I^2 \ge 50\%$ with BH-FDR `q < alpha` across candidate dimensions.

---

## 11. Additional Quasi-Experimental & Structural Bias Probes

- **Lord's Paradox (`checks/pre_metric.py`)**:
  - `LORDS_PARADOX_DIVERGENCE`: when `--pre-metric` has `|SMD| >= 0.15`, compares change-score $(Y_{\text{post}} - X_{\text{pre}})$ DiD against HC1 ANCOVA $(Y_{\text{post}} \sim 1 + T + X_{\text{pre}})$ and flags sign or significance divergence.
- **Peeking / Optional Stopping (`checks/peeking.py`)**:
  - `PEEKING_RISK` / `SEQUENTIAL_CONFIRMED`: Johari et al. normal mixture SPRT always-valid p-value $p_{\text{av}} = \min(1, 1/\max_k \Lambda_k)$ across chronological checkpoints along `--time`, plus alpha-crossing stability count.
- **Regression to the Mean (`checks/rtm.py`)**:
  - `REGRESSION_TO_THE_MEAN`: detects extreme baseline selection (`|SMD_pre| >= 0.50`), negative Galton baseline-gain correlation (`r < -0.25`, `p < 0.01`), gain reverting opposite to baseline gap, and ANCOVA collapse.
- **Weak Instruments & Imperfect Compliance (`checks/iv_compliance.py`)**:
  - `WEAK_INSTRUMENT`: HC1 heteroskedasticity-robust effective first-stage $F$ (`CRITICAL < 10`, `WARNING < 23.1`; records Lee et al. 104.7 $tF$ threshold).
  - `NONCOMPLIANCE_DILUTION`: binary complier share `< 70%`, reporting never-taker/always-taker shares, ITT, and HC1 2SLS LATE.
- **RDD Manipulation & Cutoff Continuity (`checks/rdd.py`)**:
  - `RDD_MANIPULATION_DETECTED`: local symmetric two-sided binomial bunching test around `--cutoff`.
  - `RDD_COVARIATE_JUMP`: BH-FDR-adjusted local linear covariate continuity jumps at `--cutoff`.
  - `RDD_GLOBAL_VS_LOCAL_FLIP` / `RDD_LOCAL_SUMMARY`: triangular-kernel local linear RDD with HC1 SE compared against global naive diff.
- **Staggered DiD Adoption & TWFE Negative Weights (`checks/staggered.py`)**:
  - `STAGGERED_ADOPTION_TWFE_RISK`: detects `>= 2` distinct adoption cohorts (`--cohort-time` or `--unit` + `--time`) and dynamic post-adoption slope / missing never-treated group (`CRITICAL` when `>= 3` cohorts without never-treated or with dynamic post trend).
  - `TREATMENT_SWITCHING_OFF`: detects units reverting from `1 -> 0`.
- **Immortal Time, Ecological Fallacy & Measurement Error (`checks/structural_bias.py`)**:
  - `IMMORTAL_TIME_BIAS_RISK`: detects delayed post-baseline treatment initiation (`--exposure-time`) or asymmetric follow-up windows (`--followup-time`).
  - `ECOLOGICAL_FALLACY_RISK`: detects small non-ratio tables (`<= 100` rows) carrying aggregate count/frequency columns (`Freq`, `count`, `n`, `population`, etc., median `>= 20`).
  - `MEASUREMENT_ERROR_ATTENUATION`: quantifies classical attenuation $(1 - \lambda)$ and disattenuated effect $\hat{\Delta}/\lambda$ when `--reliability < 0.85` or replicate `--proxy-col` correlation `< 0.85`.
