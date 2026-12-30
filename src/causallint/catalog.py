"""Machine-readable catalog of every causallint finding code for CLI explain and docs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckDoc:
    code: str
    probe: str
    activation: str
    what_it_checks: str
    false_positive_boundary: str
    agent_guidance: str


CHECK_CATALOG: dict[str, CheckDoc] = {
    "SIMPSON_REVERSAL": CheckDoc(
        code="SIMPSON_REVERSAL",
        probe="simpson",
        activation="Always on (when candidate dimensions exist)",
        what_it_checks=(
            "Overall metric moves in one direction while ALL valid strata of a dimension move in the opposite direction "
            "and the within-stratum Kitagawa rate effect also reverses sign."
        ),
        false_positive_boundary=(
            "Statistical reversal alone does NOT tell you whether to trust the overall or stratified estimate. "
            "If the dimension is a post-treatment mediator or collider, stratifying introduces bias."
        ),
        agent_guidance=(
            "Ask the user whether the flagged dimension was measured BEFORE treatment/change (confounder -> trust strata) "
            "or affected BY it (mediator/collider -> do not condition on it)."
        ),
    ),
    "PARTIAL_SIMPSON": CheckDoc(
        code="PARTIAL_SIMPSON",
        probe="simpson",
        activation="Always on (when candidate dimensions exist)",
        what_it_checks=(
            ">=70% of valid stratum weight moves opposite to the overall effect, or the weighted within-stratum "
            "rate effect reverses sign with magnitude > 1.5 SE."
        ),
        false_positive_boundary="Same temporal-ordering caveat as SIMPSON_REVERSAL.",
        agent_guidance="Inspect per-stratum weights and rates with --verbose and confirm temporal ordering.",
    ),
    "MIX_SHIFT_DOMINANT": CheckDoc(
        code="MIX_SHIFT_DOMINANT",
        probe="mixshift",
        activation="Always on (when candidate dimensions exist)",
        what_it_checks=(
            "Exact symmetric Kitagawa decomposition (total_delta = rate_effect + mix_effect + support_gap_effect). "
            "Triggers when traffic/weight composition shift accounts for >=50% of total_delta or opposes rate_effect."
        ),
        false_positive_boundary=(
            "If the treatment intentionally shifts traffic mix across downstream states (a mediator), "
            "the mix shift is part of the causal mechanism rather than confounding."
        ),
        agent_guidance="Report both rate_effect and mix_effect verbatim and confirm whether the dimension is pre-treatment.",
    ),
    "CONFOUNDING_ATTENUATION": CheckDoc(
        code="CONFOUNDING_ATTENUATION",
        probe="mixshift",
        activation="Always on (when overall p < alpha)",
        what_it_checks=(
            "Direct-standardized within-stratum difference shrinks the crude overall difference by >=40% "
            "without flipping sign."
        ),
        false_positive_boundary="Do not adjust if the dimension is a post-treatment mediator.",
        agent_guidance="Flag that the headline magnitude is likely inflated by baseline imbalance along that dimension.",
    ),
    "SUPPORT_GAP": CheckDoc(
        code="SUPPORT_GAP",
        probe="mixshift",
        activation="Always on (when candidate dimensions exist)",
        what_it_checks="One or more strata appear in only one arm (zero support in the other arm).",
        false_positive_boundary="Expected if a feature intentionally targets only a new segment, but breaks ATE comparability.",
        agent_guidance="Report unsupported strata and recommend restricting comparisons to common support.",
    ),
    "SRM_DETECTED": CheckDoc(
        code="SRM_DETECTED",
        probe="srm",
        activation="Active in --mode ab or when --expected-ratio is provided",
        what_it_checks="Chi-square goodness-of-fit test on control vs treatment counts (at --unit level if given).",
        false_positive_boundary="False alarm if an unequal allocation (e.g. 20/80) was intended without passing --expected-ratio.",
        agent_guidance="Ask for the planned allocation ratio first; if 50/50 was intended, treat downstream lifts as untrusted.",
    ),
    "SAMPLE_RATIO_UNEVEN": CheckDoc(
        code="SAMPLE_RATIO_UNEVEN",
        probe="srm",
        activation="Active in observational mode when split is more skewed than 35/65",
        what_it_checks="Informational notice that arm sizes are uneven without assuming 50/50 randomization.",
        false_positive_boundary="Normal in observational or before/after comparisons.",
        agent_guidance="Confirm whether the data is a randomized A/B test; if yes, re-run with --mode ab --expected-ratio.",
    ),
    "COVARIATE_IMBALANCE": CheckDoc(
        code="COVARIATE_IMBALANCE",
        probe="srm",
        activation="Always on (when candidate dimensions exist)",
        what_it_checks="Standardized Mean Difference (|SMD| > 0.1) for numeric covariates and Chi-square + Cramer's V >= 0.05 for categoricals.",
        false_positive_boundary="Expected in observational data; in A/B tests, signals broken randomization or post-treatment variables.",
        agent_guidance="Separate pre-treatment baseline imbalances from post-treatment outcomes.",
    ),
    "SUSPECTED_POST_TREATMENT": CheckDoc(
        code="SUSPECTED_POST_TREATMENT",
        probe="srm",
        activation="Active in --mode ab when SRM passes and >=2 covariates are balanced",
        what_it_checks="Single covariate shifts sharply (|SMD| >= 0.10 or Cramer's V >= 0.08, p < 1e-6) while other covariates and SRM are clean.",
        false_positive_boundary="Heuristic signal only; requires confirming timestamp / causal ordering.",
        agent_guidance="Ask if the column is recorded after treatment assignment and suggest --post-treatment <col>.",
    ),
    "POTENTIAL_LEAKAGE": CheckDoc(
        code="POTENTIAL_LEAKAGE",
        probe="srm",
        activation="Always on",
        what_it_checks="Covariate nearly collinear with group assignment (|r| >= 0.95 or Cramer's V >= 0.95) or metric (|r| >= 0.98).",
        false_positive_boundary="Can trigger on redundant alias columns exported alongside the group or metric.",
        agent_guidance="Exclude alias/leakage columns from stratification and propensity models.",
    ),
    "DUPLICATE_ROWS": CheckDoc(
        code="DUPLICATE_ROWS",
        probe="srm",
        activation="Always on (when n >= 20)",
        what_it_checks=">=5% exact duplicate rows across all columns.",
        false_positive_boundary="Low-granularity discrete tables without ID columns can naturally share identical feature tuples.",
        agent_guidance="Confirm whether duplicates are genuine discrete records or an accidental SQL join blowup.",
    ),
    "OVERLAP_VIOLATION": CheckDoc(
        code="OVERLAP_VIOLATION",
        probe="overlap",
        activation="Always on (when pre-treatment covariates exist)",
        what_it_checks=(
            "L2-regularized logistic propensity score model finds AUC >= 0.85 or >=20% of rows in extreme "
            "propensity tails (<0.05 or >0.95 scaled to base share)."
        ),
        false_positive_boundary="Can fire if a post-treatment variable was not marked via --post-treatment.",
        agent_guidance="Check for leaked post-treatment columns first; otherwise warn that causal comparison relies on extrapolation.",
    ),
    "OVERLAP_THIN": CheckDoc(
        code="OVERLAP_THIN",
        probe="overlap",
        activation="Always on (when pre-treatment covariates exist)",
        what_it_checks="Propensity AUC >= 0.72 or >=5% of rows in extreme propensity tails.",
        false_positive_boundary="Mild targeting imbalance in observational cohorts.",
        agent_guidance="Recommend reporting overlap-trimmed or stratified estimates.",
    ),
    "DIFF_MISSINGNESS": CheckDoc(
        code="DIFF_MISSINGNESS",
        probe="missing",
        activation="Always on",
        what_it_checks="Two-proportion z-test on target metric (or ratio numerator/denominator) missingness between arms (p < 0.01, diff >= 1pp/5pp).",
        false_positive_boundary="Can occur legitimately when a metric only applies to activated users, which still signals selection bias.",
        agent_guidance="Warn about differential attrition / survivorship bias; do not interpret complete-case differences as ITT effects.",
    ),
    "HIGH_MISSINGNESS": CheckDoc(
        code="HIGH_MISSINGNESS",
        probe="missing",
        activation="Always on",
        what_it_checks="Overall target missingness >= 20% even when balanced across arms.",
        false_positive_boundary="Expected for conditional metrics like revenue-among-buyers.",
        agent_guidance="Clarify whether missing values represent true zeros or unobserved outcomes.",
    ),
    "OUTLIER_FLIP": CheckDoc(
        code="OUTLIER_FLIP",
        probe="outliers",
        activation="Always on for continuous and ratio metrics (n >= 30 per arm)",
        what_it_checks="Compares full sample vs 1% trimmed, 99% winsorized, and Mann-Whitney U results.",
        false_positive_boundary="In heavy-tailed revenue metrics, top 1% whales can be economically real, though risky to generalize.",
        agent_guidance="Distinguish data-error spikes from real high-value whales; report both mean and trimmed/median views.",
    ),
    "ZERO_INFLATED_METRIC": CheckDoc(
        code="ZERO_INFLATED_METRIC",
        probe="outliers",
        activation="Continuous metrics with >50% zeros where 1% trim collapses variance",
        what_it_checks="Guards against false outlier alerts on sparse conversion/revenue distributions.",
        false_positive_boundary="Informational guidance.",
        agent_guidance="Decompose into binary incidence (non-zero rate) and conditional intensity among non-zero units.",
    ),
    "FDR_NOISE_SUBGROUPS": CheckDoc(
        code="FDR_NOISE_SUBGROUPS",
        probe="multiplicity",
        activation="Always on (when subgroup tests run and overall p >= alpha)",
        what_it_checks="Benjamini-Hochberg FDR across all tested dimension strata; flags raw p < 0.05 that become q >= 0.05.",
        false_positive_boundary="A genuinely pre-registered single subgroup hypothesis has lower multiplicity burden.",
        agent_guidance="Do not claim winning subgroups when overall is null and BH-FDR q >= 0.05.",
    ),
    "FDR_SUBGROUP_CAUTION": CheckDoc(
        code="FDR_SUBGROUP_CAUTION",
        probe="multiplicity",
        activation="Active when overall p < alpha and >=2 strata have raw p < alpha but q >= alpha",
        what_it_checks="Reminds that small strata failing FDR may reflect low power rather than distinct heterogeneity.",
        false_positive_boundary="Informational.",
        agent_guidance="Avoid claiming subgroup-specific heterogeneity without formal interaction testing.",
    ),
    "BAD_CONTROL_RISK": CheckDoc(
        code="BAD_CONTROL_RISK",
        probe="multiplicity",
        activation="Active when --post-treatment columns are passed",
        what_it_checks="Confirms user-marked post-treatment columns are excluded from baseline confounder/overlap checks.",
        false_positive_boundary="Preventive guardrail.",
        agent_guidance="Do not stratify or filter causal estimates on listed post-treatment columns.",
    ),
    "UNMEASURED_CONFOUNDING_FRAGILE": CheckDoc(
        code="UNMEASURED_CONFOUNDING_FRAGILE",
        probe="sensitivity",
        activation="Active when p < alpha in observational mode or when SRM/imbalance triggered",
        what_it_checks="VanderWeele & Ding E-value (<1.50) and Cinelli-Hazlett Robustness Value RV_{q=1} (<5%).",
        false_positive_boundary="Small true effects in clean randomized experiments naturally have small E-values.",
        agent_guidance="Explain concretely how weak an omitted confounder could erase the observed difference.",
    ),
    "UNMEASURED_CONFOUNDING_BOUND": CheckDoc(
        code="UNMEASURED_CONFOUNDING_BOUND",
        probe="sensitivity",
        activation="Active when p < alpha in observational mode and bounds exceed fragility cutoff",
        what_it_checks="Reports exact E-value and Cinelli-Hazlett RV_{q=1} for transparent sensitivity reporting.",
        false_positive_boundary="Large E-value reduces fragility but never proves absence of confounding.",
        agent_guidance="Quote E-value and RV alongside the point estimate.",
    ),
    "UNDERPOWERED_NULL": CheckDoc(
        code="UNDERPOWERED_NULL",
        probe="sensitivity",
        activation="Active when overall p >= alpha with large MDE (>=15% relative) or small N (<200/arm)",
        what_it_checks="Computes 80%-power Minimum Detectable Effect (MDE).",
        false_positive_boundary="Informational.",
        agent_guidance="State that the test is underpowered rather than claiming the effect is zero.",
    ),
    "WINNERS_CURSE_RISK": CheckDoc(
        code="WINNERS_CURSE_RISK",
        probe="sensitivity",
        activation="Active when overall p < alpha on small samples (n < 200/arm) with borderline |z| < 2.3",
        what_it_checks="Gelman & Carlin Type-M magnitude exaggeration warning.",
        false_positive_boundary="Informational.",
        agent_guidance="Warn that point estimates near the significance threshold in small samples often overstate true effect size.",
    ),
    "PLACEBO_PERMUTATION_MISMATCH": CheckDoc(
        code="PLACEBO_PERMUTATION_MISMATCH",
        probe="sensitivity",
        activation="Active when overall p < alpha (fixed-seed label permutation test)",
        what_it_checks="Randomly permutes treatment labels to obtain an empirical null p-value; flags when parametric p < 0.05 but permutation p >= 0.10.",
        false_positive_boundary="Can reflect extreme heavy tails or small-sample asymmetry violating asymptotic normality.",
        agent_guidance="Prefer permutation/nonparametric inference and inspect outliers.",
    ),
    "SUBSET_INSTABILITY": CheckDoc(
        code="SUBSET_INSTABILITY",
        probe="sensitivity",
        activation="Active when overall p < alpha (25 fixed-seed 80% subsamples)",
        what_it_checks="Measures how frequently random 80% subsamples reverse the headline effect sign.",
        false_positive_boundary="Borderline effects near p=0.04 occasionally flip in subsamples.",
        agent_guidance="Check whether a small cluster or outlier group carries the sign.",
    ),
    "UNIT_FLICKERING": CheckDoc(
        code="UNIT_FLICKERING",
        probe="unit",
        activation="Active when --unit <col> is provided",
        what_it_checks="Detects entities appearing in both control and treatment arms (cross-group contamination / SUTVA violation).",
        false_positive_boundary="In within-subject crossover designs this is expected, but standard two-sample tests are invalid.",
        agent_guidance="Investigate bucketing/ID merge bugs before interpreting results.",
    ),
    "PSEUDO_REPLICATION": CheckDoc(
        code="PSEUDO_REPLICATION",
        probe="unit",
        activation="Active when --unit <col> has repeated rows per entity",
        what_it_checks="Compares naive row-level p-value and SE against unit-clustered / Delta Method p-value and SE.",
        false_positive_boundary="Informational safeguard; causallint already reports the unit-clustered Overall result.",
        agent_guidance="Emphasize that row-level tests overstate precision and use the unit-clustered Overall estimate.",
    ),
    "PRE_PERIOD_IMBALANCE": CheckDoc(
        code="PRE_PERIOD_IMBALANCE",
        probe="pre_metric",
        activation="Active when --pre-metric <col> is provided",
        what_it_checks="Placebo / AA Welch t-test on the pre-treatment outcome column.",
        false_positive_boundary="Random 1-in-20 false positive at p < 0.05; p < 0.01 is strong evidence of baseline bias.",
        agent_guidance="Treat post-period raw differences as contaminated by pre-existing group differences.",
    ),
    "CUPED_CONCLUSION_FLIP": CheckDoc(
        code="CUPED_CONCLUSION_FLIP",
        probe="pre_metric",
        activation="Active when --pre-metric <col> is provided for non-ratio metrics",
        what_it_checks="Compares raw estimate against CUPED covariance-adjusted estimate.",
        false_positive_boundary="A flip from non-significant to significant with balanced pre-period can be genuine variance reduction; check PRE_PERIOD_IMBALANCE.",
        agent_guidance="Report both raw and CUPED estimates together with pre-period balance.",
    ),
    "PARALLEL_TRENDS_VIOLATION": CheckDoc(
        code="PARALLEL_TRENDS_VIOLATION",
        probe="temporal",
        activation="Active when both --time and --event-time are provided (>=3 pre-periods)",
        what_it_checks="Inverse-variance weighted linear trend test on pre-treatment period gaps.",
        false_positive_boundary="Passing parallel trends does not prove trends would remain parallel post-treatment; failing strongly undermines DiD.",
        agent_guidance="Warn that standard DiD assumptions fail because groups were already diverging before the event.",
    ),
    "TIME_INSTABILITY": CheckDoc(
        code="TIME_INSTABILITY",
        probe="temporal",
        activation="Active when --time <col> is provided",
        what_it_checks="Compares treatment effect in the early half vs late half of the active time window.",
        false_positive_boundary="Legitimate ramp-up or seasonality changes can cause early/late divergence.",
        agent_guidance="Ask about novelty/primacy effects or external calendar events before projecting steady-state impact.",
    ),
    "UPLIFT_NO_SIGNAL": CheckDoc(
        code="UPLIFT_NO_SIGNAL",
        probe="uplift",
        activation="Active when --score <col> is provided",
        what_it_checks="Normalized Qini and RATE AUTOC with stratified bootstrap SE/p-value.",
        false_positive_boundary="Low-power holdouts can produce wide AUTOC CIs even for modest real heterogeneity.",
        agent_guidance="Do not deploy uplift targeting unless AUTOC > 0 is statistically supported on randomized holdout data.",
    ),
    "UPLIFT_NON_MONOTONIC": CheckDoc(
        code="UPLIFT_NON_MONOTONIC",
        probe="uplift",
        activation="Active when --score <col> is provided and AUTOC > 0",
        what_it_checks="Spearman rank correlation and top-vs-bottom bucket realized ATE monotonicity.",
        false_positive_boundary="Noisy middle buckets in small samples can lower Spearman rho.",
        agent_guidance="Inspect bucket table in JSON details before picking a score threshold.",
    ),
    "SLEEPING_DOGS_DETECTED": CheckDoc(
        code="SLEEPING_DOGS_DETECTED",
        probe="uplift",
        activation="Active when --score <col> is provided",
        what_it_checks="Flags score buckets with BH-FDR significant negative realized treatment effect when overall lift >= 0.",
        false_positive_boundary="Verify randomization holds within score buckets.",
        agent_guidance="Highlight the negatively impacted segment and suggest evaluating suppression rules.",
    ),
    "UPLIFT_SCORE_SUMMARY": CheckDoc(
        code="UPLIFT_SCORE_SUMMARY",
        probe="uplift",
        activation="Active when --score <col> is provided and passes signal/monotonicity/sleeping-dogs checks",
        what_it_checks="Reports exact Qini, RATE (AUTOC + bootstrap SE/p-value), and bucket Spearman monotonicity.",
        false_positive_boundary="In-sample scores overfit dramatically; confirm out-of-sample evaluation.",
        agent_guidance="Quote exact AUTOC, SE, p-value, and Qini, and verify out-of-sample holdout integrity.",
    ),
    "SUSPECTED_PREAGGREGATED_TABLE": CheckDoc(
        code="SUSPECTED_PREAGGREGATED_TABLE",
        probe="engine",
        activation="Active for ratio metrics without --unit when row counts are very small (<30/arm) and denominators are large (>=50)",
        what_it_checks="Guards against running row-level Delta Method on BI-exported pre-aggregated summary tables.",
        false_positive_boundary="Genuine small-N cluster-level tables (e.g. 20 stores with large visits per store) can trigger this legitimately.",
        agent_guidance="Ask whether each row is an independent experimental unit (e.g. store/region) or a pre-aggregated segment summary.",
    ),
    "LORDS_PARADOX_DIVERGENCE": CheckDoc(
        code="LORDS_PARADOX_DIVERGENCE",
        probe="pre_metric",
        activation="Active when --pre-metric is provided and baseline |SMD| >= 0.15",
        what_it_checks="Compares change-score (post - pre) DiD against HC1 ANCOVA (post ~ T + pre); flags opposing signs or significance divergence.",
        false_positive_boundary="Expected in non-randomized pre-post studies with baseline differences when pre-post slope != 1.",
        agent_guidance="Explain both estimates and clarify whether the DGP satisfies parallel growth (change-score) or baseline conditional independence (ANCOVA).",
    ),
    "HTE_SIGNIFICANT_HETEROGENEITY": CheckDoc(
        code="HTE_SIGNIFICANT_HETEROGENEITY",
        probe="hte",
        activation="Always on (when candidate dimensions have >=2 valid strata)",
        what_it_checks="Cochran's Q interaction test and Higgins' I^2 (>=50%, BH q < alpha) across strata of each covariate.",
        false_positive_boundary="High heterogeneity along a post-treatment variable reflects downstream mechanism rather than baseline HTE.",
        agent_guidance="Highlight subgroup range and ask whether the dimension is pre-treatment before recommending targeted rollout.",
    ),
    "PEEKING_RISK": CheckDoc(
        code="PEEKING_RISK",
        probe="peeking",
        activation="Active when --time is provided (>=4 chronological checkpoints)",
        what_it_checks="Johari et al. always-valid mSPRT sequential p-value and fixed-horizon alpha-crossing stability over time.",
        false_positive_boundary="If sample size and stop date were strictly pre-committed (no peeking), a fixed-horizon p < 0.05 can be valid even if mSPRT is conservative.",
        agent_guidance="Ask whether the experiment end date was pre-registered or stopped upon seeing p < 0.05.",
    ),
    "SEQUENTIAL_CONFIRMED": CheckDoc(
        code="SEQUENTIAL_CONFIRMED",
        probe="peeking",
        activation="Active when --time is provided and both fixed-horizon p and always-valid mSPRT p < alpha",
        what_it_checks="Confirms the observed effect remains significant under anytime-valid sequential boundaries.",
        false_positive_boundary="Does not override SRM, overlap, or confounding blockers.",
        agent_guidance="Report always-valid p_av alongside fixed-horizon p.",
    ),
    "REGRESSION_TO_THE_MEAN": CheckDoc(
        code="REGRESSION_TO_THE_MEAN",
        probe="rtm",
        activation="Active when --pre-metric is provided and |SMD_pre| >= 0.50",
        what_it_checks="Detects extreme-baseline selection paired with negative Galton baseline-gain correlation and change-score collapse under ANCOVA.",
        false_positive_boundary="True interventions targeted at worst performers can exhibit both RTM and real effects; inspect ANCOVA/matched controls.",
        agent_guidance="Warn that extreme baseline groups naturally revert toward the mean without causal impact.",
    ),
    "WEAK_INSTRUMENT": CheckDoc(
        code="WEAK_INSTRUMENT",
        probe="iv_compliance",
        activation="Active when --received or --instrument is provided",
        what_it_checks="Heteroskedasticity-robust HC1 effective first-stage F-statistic (CRITICAL < 10, WARNING < 23.1; reports Lee et al. 104.7 tF cutoff).",
        false_positive_boundary="Even with F > 100, IV fails if the exclusion restriction is violated.",
        agent_guidance="Refuse to trust standard 2SLS CIs when F < 10; recommend Anderson-Rubin inference or stronger instruments.",
    ),
    "NONCOMPLIANCE_DILUTION": CheckDoc(
        code="NONCOMPLIANCE_DILUTION",
        probe="iv_compliance",
        activation="Active when binary --received or --instrument has complier share < 70%",
        what_it_checks="Measures complier share, never-takers, always-takers, ITT reduced form, and 2SLS LATE.",
        false_positive_boundary="Low compliance is common in encouragement designs; ITT remains valid for policy intent while LATE applies only to compliers.",
        agent_guidance="Report both ITT and 2SLS LATE with complier share and warn about exclusion restriction.",
    ),
    "IV_ESTIMATE_SUMMARY": CheckDoc(
        code="IV_ESTIMATE_SUMMARY",
        probe="iv_compliance",
        activation="Active when --received or --instrument passes strong-IV and compliance thresholds",
        what_it_checks="Summarizes effective F, compliance rate, ITT, and 2SLS LATE with HC1 SE.",
        false_positive_boundary="Exclusion restriction and monotonicity cannot be proven from data alone.",
        agent_guidance="Quote exact F, ITT, LATE, and remind the user to justify the exclusion restriction.",
    ),
    "RDD_MANIPULATION_DETECTED": CheckDoc(
        code="RDD_MANIPULATION_DETECTED",
        probe="rdd",
        activation="Active when --running-var and --cutoff are provided",
        what_it_checks="Local symmetric density discontinuity (binomial bunching test) around the RDD cutoff.",
        false_positive_boundary="Natural discrete rounding at round cutoffs can create bunching even without strategic gaming; inspect histogram.",
        agent_guidance="Warn that sorting/bunching around the cutoff invalidates standard RDD continuity.",
    ),
    "RDD_COVARIATE_JUMP": CheckDoc(
        code="RDD_COVARIATE_JUMP",
        probe="rdd",
        activation="Active when --running-var and --cutoff are provided with numeric covariates",
        what_it_checks="Local linear discontinuity tests with BH-FDR on pre-treatment covariates at the cutoff.",
        false_positive_boundary="Ensure post-treatment variables are marked with --post-treatment.",
        agent_guidance="Flag that covariates jump discontinuously at the threshold, violating local randomization.",
    ),
    "RDD_GLOBAL_VS_LOCAL_FLIP": CheckDoc(
        code="RDD_GLOBAL_VS_LOCAL_FLIP",
        probe="rdd",
        activation="Active when --running-var and --cutoff are provided",
        what_it_checks="Compares triangular-kernel local linear RDD at the cutoff against naive global group difference.",
        false_positive_boundary="Sensitive to bandwidth; inspect multiple bandwidths.",
        agent_guidance="Warn against using naive full-sample averages in RDD designs; report local RDD estimate.",
    ),
    "RDD_LOCAL_SUMMARY": CheckDoc(
        code="RDD_LOCAL_SUMMARY",
        probe="rdd",
        activation="Active when --running-var and --cutoff pass manipulation and continuity checks",
        what_it_checks="Reports local linear triangular-kernel RDD estimate, HC1 SE, and p-value.",
        false_positive_boundary="Check bandwidth sensitivity and donut-hole robustness.",
        agent_guidance="Quote local RDD estimate and bandwidth alongside cutoff checks.",
    ),
    "STAGGERED_ADOPTION_TWFE_RISK": CheckDoc(
        code="STAGGERED_ADOPTION_TWFE_RISK",
        probe="staggered",
        activation="Active when --cohort-time is provided or when panel (--unit + --time) has >=2 adoption times",
        what_it_checks="Detects staggered rollout cohorts and dynamic post-adoption trends where naive TWFE assigns negative weights.",
        false_positive_boundary="If treatment effects are strictly constant across cohorts and over time, TWFE is unbiased, which rarely holds in practice.",
        agent_guidance="Recommend Callaway & Sant'Anna, Sun & Abraham, or Borusyak-Jaravel-Spiess instead of naive TWFE.",
    ),
    "TREATMENT_SWITCHING_OFF": CheckDoc(
        code="TREATMENT_SWITCHING_OFF",
        probe="staggered",
        activation="Active when panel (--unit + --time) shows units reverting from treated (1) back to control (0)",
        what_it_checks="Detects non-absorbing treatment trajectories that violate staggered DiD irreversibility.",
        false_positive_boundary="Intentional switchback designs switch off by construction, but require carryover-aware estimators.",
        agent_guidance="Warn about carryover contamination if previously treated units re-enter the control pool.",
    ),
    "IMMORTAL_TIME_BIAS_RISK": CheckDoc(
        code="IMMORTAL_TIME_BIAS_RISK",
        probe="structural_bias",
        activation="Active when --exposure-time or --followup-time is provided",
        what_it_checks="Detects delayed treatment initiation after baseline or asymmetric follow-up windows between arms.",
        false_positive_boundary="Verify whether treatment status was defined at baseline or conditioned on surviving to a later milestone.",
        agent_guidance="Recommend landmark analysis, time-varying exposure Cox regression, or target-trial cloning.",
    ),
    "ECOLOGICAL_FALLACY_RISK": CheckDoc(
        code="ECOLOGICAL_FALLACY_RISK",
        probe="structural_bias",
        activation="Active on small non-ratio tables (<=100 rows) containing an aggregate count/Freq column (median >= 20)",
        what_it_checks="Guards against unweighted row-level inference on pre-aggregated contingency/region tables.",
        false_positive_boundary="Can fire on genuine small cluster-level tables if a population/count covariate is present.",
        agent_guidance="Ask whether each row represents an aggregate cell weighted by the count column; expand or weight appropriately.",
    ),
    "MEASUREMENT_ERROR_ATTENUATION": CheckDoc(
        code="MEASUREMENT_ERROR_ATTENUATION",
        probe="structural_bias",
        activation="Active when --reliability < 0.85 or replicate --proxy-col correlation < 0.85",
        what_it_checks="Quantifies classical measurement-error attenuation factor (1 - lambda) and disattenuated effect.",
        false_positive_boundary="Non-classical (differential) measurement error can bias in either direction, not solely toward zero.",
        agent_guidance="Report reliability lambda and warn that naive estimates underestimate magnitude under classical noise.",
    ),
}
