---
name: causallint
description: Deterministic local statistical and causal validity linting for CSV/TSV/Parquet tables, A/B experiments, before/after comparisons, panel data, RDD/IV designs, and uplift/CATE score exports. Trigger whenever the user asks to analyze a tabular dataset, explain why a metric moved, validate an experiment, or evaluate uplift model scores.
---

# `causallint` Agent Playbook

Run deterministic checks **before** making any causal or statistical claim from a tabular file. Never eyeball raw group averages and guess why a metric moved.

## Mandatory Workflow

### 1. Inspect the file if column names or delimiters are unknown
```bash
causallint <file> --format json
```
- When `--format json` is passed, controlled errors (`ParseHintError`, `InputValidationError`) return exit code `1` with a structured JSON object containing `ok: false`, `error`, `error_type`, `hint`, and (when applicable) `preview_lines` or `available_columns`. Read `hint` and retry with `--sep`, `--encoding`, `--control`, or `--treatment`.

### 2. Map the user's question to exact CLI flags
Choose the right flags so conditional probes activate cleanly without false alarms:
- **Randomized A/B test**: pass `--mode ab` (and `--expected-ratio <r>` if allocation is not 50/50).
- **Observational / before-after comparison**: pass `--mode observational` (default for non-AB group names; avoids false SRM alarms).
- **Continuous or 0/1 binary metric**: `--metric <col>`.
- **Ratio metric** (e.g. orders/visits, clicks/impressions): `--num <col> --den <col>`.
- **Repeated observations per entity** (user/store/account ID column exists): always pass `--unit <col>` to activate cross-group flickering and cluster SE checks.
- **Known post-treatment variables** (mediators / downstream outcomes): pass `--post-treatment col1,col2` so they are excluded from confounder/overlap checks.
- **Pre-treatment baseline outcome exists**: pass `--pre-metric <col>` for placebo AA, CUPED, Lord's Paradox, and Regression to the Mean checks.
- **Time / panel column exists**: pass `--time <col>` (and `--event-time <val>` if there is a known intervention start date/period) for parallel pre-trends, early-vs-late stability, and always-valid mSPRT peeking checks.
- **Uplift / CATE score column exists** (e.g. exported from CausalML or EconML): pass `--score <col>` for Qini, RATE (AUTOC), monotonicity, and sleeping-dogs checks.
- **Imperfect compliance or IV exists**: pass `--received <col>` (actual receipt in RCT) or `--instrument <col>` (observational IV) for effective first-stage $F$ and ITT vs 2SLS LATE checks.
- **RDD design**: pass `--running-var <col> --cutoff <val>` for cutoff manipulation, covariate jumps, and local linear RDD comparison.
- **Staggered DiD rollout**: pass `--cohort-time <col>` (or `--unit <id> --time <t>`) to detect negative-weight TWFE risk and treatment switching off.
- **Survival / follow-up duration or noisy proxy exists**: pass `--followup-time` / `--exposure-time` (immortal time bias) or `--reliability` / `--proxy-col` (measurement-error attenuation).

### 3. Run the deterministic check in JSON mode
```bash
causallint check <file> --group <col> (--metric <col> | --num <col> --den <col>) [optional flags] --format json
```
Runtime self-discovery commands (no web access required):
```bash
causallint list-checks --format json      # all finding codes & activation rules
causallint explain <CODE> --format json   # exact boundary & agent guidance
causallint schema --target all            # JSON Schema (Draft 2020-12) for outputs & flags
causallint prime                          # print compact agent instructions on demand
```

### 4. Interpret results with strict causal boundaries
- **Always report exact numbers** from `overall`: control value, treatment value, absolute/relative difference, p-value, 95% CI, test name, sample/unit counts, and MDE when underpowered.
- **If `SIMPSON_REVERSAL`, `PARTIAL_SIMPSON`, or `MIX_SHIFT_DOMINANT` triggers**:
  - Do **NOT** claim the stratified rate effect is automatically the true causal effect.
  - Explicitly ask the user whether the flagged dimension occurred **BEFORE** the treatment/change (confounder -> adjust/stratify) or **AFTER** it (mediator/collider -> bad control, do not condition on it).
- **If `SRM_DETECTED`, `UNIT_FLICKERING`, `DIFF_MISSINGNESS`, `OVERLAP_VIOLATION`, `PRE_PERIOD_IMBALANCE`, or `PARALLEL_TRENDS_VIOLATION` triggers**:
  - Lead with the validity blocker before discussing any lift magnitude.
- **If `UNMEASURED_CONFOUNDING_FRAGILE` or `UNMEASURED_CONFOUNDING_BOUND` appears**:
  - Quote the exact E-value and Cinelli–Hazlett Robustness Value (`RV`) to state how strong an omitted confounder would need to be to erase the result.
- **If `UNDERPOWERED_NULL` appears**:
  - State clearly that the sample lacks power to detect effects smaller than the reported MDE; never write "proves there is no effect".
- **Inspect `skipped_checks`**:
  - If an important column (like `user_id`, `date`, or `pre_revenue`) might exist outside this export, tell the user what additional check could be unlocked by providing it.
