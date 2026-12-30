<div align="center">

# causallint

**LLM-friendly, deterministic causal & statistical linting for CSVs and AI agents.**

![AI Agent Ready](https://img.shields.io/badge/AI%20Agents-llms.txt%20%7C%20SKILL.md-A78BFA?style=flat-square)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-38BDF8?style=flat-square&logo=python&logoColor=white)
![Dependencies: 3](https://img.shields.io/badge/runtime%20deps-numpy%20%7C%20scipy%20%7C%20pandas-34D399?style=flat-square)
![Probes: 20](https://img.shields.io/badge/causal%20probes-20%20problems-818CF8?style=flat-square)
![Offline](https://img.shields.io/badge/offline-zero%20LLM%20SDK-FBBF24?style=flat-square)
![License: MIT](https://img.shields.io/badge/license-MIT-94A3B8?style=flat-square)

<br/>

<img src="docs/assets/hero-cli-demo.gif" alt="causallint CLI demo catching Simpson's Paradox and Mix-Shift locally" width="880"/>

</div>

`causallint` is designed first so your AI coding agent (Claude Code, Codex, Cursor, Antigravity, or any tool-calling LLM) can discover, run, and interpret 20 local statistical and causal validity checks on CSV, TSV, Parquet, or stdin tables without memorizing flags or writing ad-hoc scripts.

---

## Built First for AI Agents & LLMs

An agent reading this repository or invoking the CLI can self-discover the schema, commands, flags, and finding definitions in two shell calls—with zero LLM SDKs, zero API keys, and zero network calls (`numpy`, `scipy`, `pandas` only):

- **Machine-first entry points**: root [`llms.txt`](llms.txt) (compact index), [`llms-full.txt`](llms-full.txt) (complete single-file reference), [`AGENTS.md`](AGENTS.md), [`docs/agent-playbook.md`](docs/agent-playbook.md), [`docs/checks.md`](docs/checks.md), and standard-path [`skills/causallint/SKILL.md`](skills/causallint/SKILL.md).
- **Zero-config discovery & strict JSON**: `causallint <file> --format json` inspects delimiters, encodings, and columns and returns ready-to-run commands; `causallint check ... --format json` emits strict RFC 8259 JSON (`NaN`-free) containing `verdict`, `overall`, `findings`, `skipped_checks` (with exact unlock flags), and `interpretation_guardrails`.
- **Self-describing JSON errors & offline lookup**: with `--format json`, parse or validation failures exit `1` with structured JSON (`ok: false`, `error`, `hint`, `preview_lines` / `available_columns`); agents can query `causallint prime`, `causallint schema`, `causallint list-checks --format json`, and `causallint explain <CODE> --format json` without web access.

### Agent 3-Step Protocol (Zero-Install with `uvx`)

```bash
# 1. Discover columns, delimiters, and suggested commands (works on messy CSV/TSV/Parquet)
uvx causallint data.csv --format json

# 2. Run deterministic causal checks and read verdict + findings + skipped_checks
uvx causallint check data.csv --group variant --metric revenue --mode ab --format json

# 3. Look up exact formula, JSON schema, or compact agent instructions offline
uvx causallint explain SIMPSON_REVERSAL --format json
uvx causallint schema --target all
uvx causallint prime
```

### Install as a Portable Agent Skill

```bash
pip install causallint
causallint init-skill --target antigravity   # presets: claude, codex, cursor, antigravity, custom
```

Or hand this prompt directly to any agent alongside [`llms.txt`](llms.txt):

```text
Before drawing any conclusion from my CSV/table, run `causallint <file> --format json` to inspect columns,
then run `causallint check <file> ... --format json` with the appropriate --group, --metric (or --num/--den),
--mode (ab or observational), and any available --unit, --pre-metric, --time, --event-time, --score,
--received/--instrument, --running-var/--cutoff, --cohort-time, --followup-time/--exposure-time,
--reliability/--proxy-col, or --post-treatment flags. Quote exact numbers from `overall`, report every
CRITICAL/WARNING finding and `skipped_checks`, and ask me about temporal ordering whenever a Simpson
reversal or mix shift appears.
```

---

## Visual Walkthrough: Traps Caught Locally

### 1. Simpson's Paradox & Exact Kitagawa Mix-Shift

Raw averages—and generic LLM scripts that only run `groupby().mean()` and a t-test—routinely miss structural reversals. On a synthetic SaaS onboarding table (`control` vs `treatment`, stratified by `plan_tier`), overall conversion looks **+4.0 pp higher (`p = 0.0035`)**, while **every single tier actually dropped by -4.0 pp**:

<p align="center">
  <img src="docs/assets/simpson-mixshift-anim.gif" alt="Animated Simpson's Paradox and Kitagawa Mix-Shift Decomposition" width="860"/>
</p>

```bash
causallint check onboarding.csv --group variant --metric converted --mode ab
```

```text
VERDICT: DO_NOT_TRUST_YET  [mode=ab, metric=converted]
Overall (control -> treatment): 0.2300 -> 0.2700 (diff=+0.04 (+17.4%), p=0.0035, 95% CI=[0.0132, 0.0668], test=two_proportion_z, n=2000/2000)
  [CRITICAL] SIMPSON_REVERSAL: Simpson's reversal along 'plan_tier': overall moves +0.04, but ALL 2 valid strata move in the opposite direction (enterprise: -0.04, starter: -0.04; within-stratum rate effect = -0.04).
  [WARNING] COVARIATE_IMBALANCE: Covariate distribution differs between groups on 1 column(s): plan_tier (cramers_v=0.22).
  [WARNING] MIX_SHIFT_DOMINANT: Mix shift along 'plan_tier' accounts for +0.08 (200%) of the +0.04 total change; within-stratum rate effect is -0.04.
  [WARNING] UNMEASURED_CONFOUNDING_FRAGILE: Effect is fragile to unmeasured confounding (E-value=1.63, Cinelli-Hazlett RV=4.5%): a relatively weak unobserved confounder associated with both treatment and outcome could fully explain away this result.
Next question: Was 'plan_tier' determined BEFORE the treatment/change (confounder -> trust strata) or affected BY it (mediator/collider -> do not stratify blindly)?
Summary: 4 alert(s), 3 check group(s) passed, 5 optional check(s) skipped. Run with --verbose for tables.
```

---

### 2. Optional Stopping / Peeking vs Always-Valid Sequential mSPRT

When monitoring an A/B test day by day, a pure null (A/A) stream frequently dips below `p = 0.05` mid-experiment. Passing `--time` evaluates both cumulative fixed-horizon crossings and Johari et al.'s always-valid mixture SPRT (`p_av`):

<p align="center">
  <img src="docs/assets/peeking-msprt-anim.gif" alt="Animated Peeking Trap vs Always-Valid mSPRT" width="860"/>
</p>

---

### 3. CUPED Variance Reduction (`--pre-metric`)

When pre-experiment data correlates with the outcome, passing `--pre-metric` checks pre-period balance, tests for Lord's Paradox / Regression to the Mean, and compares the raw estimate against CUPED ($Y - \theta(X_{\text{pre}} - \bar{X}_{\text{pre}})$):

<p align="center">
  <img src="docs/assets/cuped-variance-anim.gif" alt="Animated CUPED variance reduction compressing 95% CI" width="860"/>
</p>

---

### 4. Overlap, RDD Manipulation, Panel Pre-Trends & Uplift Sleeping Dogs

Every diagnostic below runs deterministically from the same lightweight CLI (and outputs exact statistics in `--format json`):

<p align="center">
  <img src="docs/assets/causal-probes-quad.png" alt="Four causal diagnostic probes: Propensity Overlap, RDD Manipulation, DiD Pre-Trends, and Uplift Sleeping Dogs" width="900"/>
</p>

---

### 5. Unmeasured Confounding Bounds & Regression to the Mean

Even when observed covariates look balanced, `causallint` quantifies how weak an omitted confounder could erase an observational lift (VanderWeele–Ding **E-value** & Cinelli–Hazlett **Robustness Value $RV_{q=1}$**), and detects **Regression to the Mean** / **Lord's Paradox** when `--pre-metric` is present:

<p align="center">
  <img src="docs/assets/sensitivity-rtm-dual.png" alt="Cinelli-Hazlett Sensitivity Contour and Regression to the Mean" width="900"/>
</p>

---

## Architecture: Local Math + AI Agent Reasoning

<p align="center">
  <img src="docs/assets/architecture-workflow.svg" alt="causallint offline engine and AI agent workflow" width="900"/>
</p>

---

## Installation

```bash
pip install causallint
# Optional Parquet support:
pip install "causallint[parquet]"
# Zero-install execution with uv:
uvx causallint data.csv
```

> Note on runtime speed: in-process `check(df)` takes ~0.05–0.3 s on typical tables (<50k rows) and ~2.3 s on 300k rows; CLI cold start includes Python importing `numpy`/`scipy`/`pandas` (~1 s depending on OS/hardware).

---

## Quickstart & Scenario Cheat Sheet

Don't know the column names or delimiter? Pass only the file path:

```bash
causallint messy_export.csv
```

| Scenario | Exact Command |
|---|---|
| Inspect unknown / dirty CSV (auto-detects `;`, `\|`, `@`, `\t`, `GBK`, `%`, `$`, commas) | `causallint data.csv` |
| Randomized A/B test (continuous or 0/1 binary metric) | `causallint check ab.csv --group variant --metric revenue --mode ab` |
| Unequal A/B split (e.g. 20% treatment, 80% control) | `causallint check ab.csv --group variant --metric converted --mode ab --expected-ratio 0.2` |
| Ratio metric with repeated rows per user (Delta Method + flickering + cluster SE + ICC) | `causallint check events.csv --group variant --num orders --den visits --unit user_id --mode ab` |
| Observational / before-after comparison (no false SRM CRITICAL alarms) | `causallint check kpi.csv --group period --control before --treatment after --metric retention --mode observational` |
| Panel / DiD table with pre-treatment parallel trends, novelty decay & mSPRT peeking | `causallint check panel.csv --group treated --metric revenue --time week --event-time 6 --mode observational` |
| Pre-period AA placebo, CUPED, Lord's Paradox & Regression to the Mean | `causallint check ab.csv --group variant --metric revenue_post --pre-metric revenue_pre --mode ab` |
| Mark known post-treatment columns (avoid Bad Control / Collider bias) | `causallint check ab.csv --group variant --metric revenue --post-treatment clicks,session_length` |
| Validate Uplift / CATE model scores (e.g. from CausalML or EconML) | `causallint check holdout.csv --group variant --metric converted --score pred_uplift --mode ab` |
| Weak instrument or RCT noncompliance (effective $F$, ITT vs 2SLS LATE) | `causallint check rct.csv --group assigned --received treated --metric y --mode ab` (or `--instrument z`) |
| Regression Discontinuity (cutoff manipulation, covariate jumps, local linear RDD) | `causallint check rdd.csv --group eligible --metric y --running-var score --cutoff 70` |
| Staggered DiD rollout (negative-weight TWFE risk & switching off) | `causallint check panel.csv --group treated --metric y --unit store_id --time week` (or `--cohort-time adopt_wk`) |
| Immortal time / follow-up bias & measurement-error attenuation | `causallint check cohort.csv --group treated --metric survived --exposure-time wait_days --followup-time obs_days` / `--reliability 0.7` |
| Machine-readable JSON for agents / Markdown for PRs / CI strict gate | `causallint check ab.csv --group variant --metric y --format json` (`--format md`, `--strict` exits 2 on CRITICAL) |
| Look up any finding code's formula and false-positive boundary | `causallint list-checks` / `causallint explain SIMPSON_REVERSAL` |

---

## Diagnostic Probe Matrix (20 Core Causal & Experimentation Problems)

Probes are split into **always-on** checks and **opt-in conditional** checks (which activate only when the relevant column is passed, and otherwise appear in `skipped_checks` with unlock hints so agents never miss what wasn't checked).

| # | Causal Problem Covered | Activation | Key Finding Codes |
|---|---|---|---|
| 1 | **Simpson's Paradox & Aggregation Reversal** | Always on | `SIMPSON_REVERSAL`, `PARTIAL_SIMPSON` |
| 2 | **Mix-Shift & Confounding Attenuation** (exact Kitagawa + direct standardization) | Always on | `MIX_SHIFT_DOMINANT`, `CONFOUNDING_ATTENUATION`, `SUPPORT_GAP` |
| 3 | **SRM & Broken Randomization** (mode-aware unit/row SRM + BH-FDR covariate balance) | Always on (`SRM_DETECTED` in `ab` mode / `--expected-ratio`) | `SRM_DETECTED`, `COVARIATE_IMBALANCE`, `DUPLICATE_ROWS` |
| 4 | **Positivity / Common Support / Propensity Overlap** (pure-`scipy` L2 logistic AUC) | Always on | `OVERLAP_VIOLATION`, `OVERLAP_THIN` |
| 5 | **Bad Controls: Post-Treatment Mediators, Colliders & Leakage** | Always on + `--post-treatment` | `SUSPECTED_POST_TREATMENT`, `BAD_CONTROL_RISK`, `POTENTIAL_LEAKAGE` |
| 6 | **Differential Attrition / Survivorship Missingness** | Always on | `DIFF_MISSINGNESS`, `HIGH_MISSINGNESS` |
| 7 | **Whale Outliers, Heavy Tails & Zero-Inflation** | Continuous & ratio metrics | `OUTLIER_FLIP`, `ZERO_INFLATED_METRIC` |
| 8 | **Multiple Testing / Post-Hoc Subgroup Fishing** (global BH-FDR) | Always on | `FDR_NOISE_SUBGROUPS`, `FDR_SUBGROUP_CAUTION` |
| 9 | **Unmeasured Confounding & Resampling Fragility** (E-value, Cinelli–Hazlett RV, Placebo, Subset) | Always on | `UNMEASURED_CONFOUNDING_FRAGILE`, `PLACEBO_PERMUTATION_MISMATCH`, `SUBSET_INSTABILITY` |
| 10 | **Underpowered Nulls, MDE & Winner's Curse (Type-M)** | Always on | `UNDERPOWERED_NULL`, `WINNERS_CURSE_RISK` |
| 11 | **SUTVA Unit Flickering & Cluster Pseudo-Replication (ICC + $N_{\text{eff}}$)** | `--unit <col>` | `UNIT_FLICKERING`, `PSEUDO_REPLICATION` |
| 12 | **Pre-Period Imbalance, CUPED & Lord's Paradox (Change-Score vs ANCOVA)** | `--pre-metric <col>` | `PRE_PERIOD_IMBALANCE`, `CUPED_CONCLUSION_FLIP`, `LORDS_PARADOX_DIVERGENCE` |
| 13 | **DiD Parallel Pre-Trends & Novelty / Primacy Decay** | `--time <col>` (+ `--event-time`) | `PARALLEL_TRENDS_VIOLATION`, `TIME_INSTABILITY` |
| 14 | **Heterogeneous Treatment Effects (Cochran's $Q$/$I^2$) & Uplift / Sleeping Dogs** | Always on (`HTE`) + `--score <col>` | `HTE_SIGNIFICANT_HETEROGENEITY`, `UPLIFT_NO_SIGNAL`, `UPLIFT_NON_MONOTONIC`, `SLEEPING_DOGS_DETECTED` |
| 15 | **Peeking / Optional Stopping (Always-Valid mSPRT Sequential Boundary)** | `--time <col>` | `PEEKING_RISK`, `SEQUENTIAL_CONFIRMED` |
| 16 | **Regression to the Mean (Extreme-Baseline Selection & Galton Shrinkage)** | `--pre-metric <col>` | `REGRESSION_TO_THE_MEAN` |
| 17 | **Weak Instruments & Imperfect Compliance (HC1 Effective $F$, ITT vs 2SLS LATE)** | `--received` / `--instrument` | `WEAK_INSTRUMENT`, `NONCOMPLIANCE_DILUTION`, `IV_ESTIMATE_SUMMARY` |
| 18 | **RDD Running-Variable Manipulation & Cutoff Covariate Jumps** | `--running-var` + `--cutoff` | `RDD_MANIPULATION_DETECTED`, `RDD_COVARIATE_JUMP`, `RDD_GLOBAL_VS_LOCAL_FLIP` |
| 19 | **Staggered DiD Adoption & Negative-Weight TWFE Risk** | `--cohort-time` or `--unit` + `--time` | `STAGGERED_ADOPTION_TWFE_RISK`, `TREATMENT_SWITCHING_OFF` |
| 20 | **Immortal Time Bias, Ecological Fallacy & Measurement-Error Attenuation** | Always on (ecological) + `--followup-time`/`--exposure-time`/`--reliability`/`--proxy-col` | `IMMORTAL_TIME_BIAS_RISK`, `ECOLOGICAL_FALLACY_RISK`, `MEASUREMENT_ERROR_ATTENUATION` |

---

## Python API

```python
import pandas as pd
from causallint import check

df = pd.read_csv("experiment.csv")
report = check(
    df,
    group="variant",
    num="orders",
    den="visits",
    unit="user_id",
    mode="ab",
    expected_ratio=0.5,
)

print(report.verdict)          # "DO_NOT_TRUST_YET" | "PROCEED_WITH_CAUTION" | "LOOKS_SOUND"
print(report.to_text())        # concise 5-10 line verdict
print(report.to_markdown())    # paste into PR / doc
payload = report.to_dict()     # full JSON-serializable dict
```

---

## Documentation for Humans & LLMs

- [`llms.txt`](llms.txt) — compact machine-friendly index of CLI commands, flags, JSON contract, and doc paths.
- [`llms-full.txt`](llms-full.txt) — single-file complete reference (generated deterministically by [`scripts/generate_llms_full.py`](scripts/generate_llms_full.py) with all flags, `CHECK_CATALOG` entries, formulas, and Draft 2020-12 JSON Schemas).
- [`AGENTS.md`](AGENTS.md) — repository entry guide and engineering invariants for coding agents.
- [`skills/causallint/SKILL.md`](skills/causallint/SKILL.md) — portable Agent Skill at the standard repository discovery path (byte-identical to `src/causallint/skill/SKILL.md`).
- [`docs/agent-playbook.md`](docs/agent-playbook.md) — step-by-step execution protocol and causal interpretation rules for AI agents.
- [`docs/checks.md`](docs/checks.md) — exact mathematical formulas, thresholds, and known false-positive boundaries for every probe.
- [`scripts/generate_assets.py`](scripts/generate_assets.py) — deterministic script to regenerate all README charts and GIF animations from real `causallint` outputs (requires `matplotlib` and `pillow` only at doc-generation time).

---

## License

MIT
