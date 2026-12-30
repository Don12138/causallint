<div align="center">

# causallint

**LLM-friendly, offline causal & statistical linting for CSVs and AI agents.**

[![PyPI](https://img.shields.io/pypi/v/causallint?style=flat-square&color=38BDF8)](https://pypi.org/project/causallint/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Don12138/causallint/blob/main/examples/causallint_demo.ipynb)
[![AI Agents](https://img.shields.io/badge/AI%20Agents-llms.txt%20%7C%20SKILL.md-A78BFA?style=flat-square)](llms.txt)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-38BDF8?style=flat-square&logo=python&logoColor=white)
![Dependencies: 3](https://img.shields.io/badge/deps-numpy%20%7C%20scipy%20%7C%20pandas-34D399?style=flat-square)
![Probes: 20](https://img.shields.io/badge/probes-20%20causal%20traps-818CF8?style=flat-square)
![Offline](https://img.shields.io/badge/offline-zero%20LLM%20SDK-FBBF24?style=flat-square)
![License: MIT](https://img.shields.io/badge/license-MIT-94A3B8?style=flat-square)

<br/>

<img src="docs/assets/hero-cli-demo.gif" alt="causallint CLI catching Simpson's Paradox and Mix-Shift locally" width="880"/>

</div>

Deterministic local causal diagnostics for CSV, TSV, Parquet, and stdin tables—built so AI coding agents and analysts catch statistical traps before drawing conclusions. Zero LLM SDKs, zero network calls, 3 runtime dependencies (`numpy`, `scipy`, `pandas`).

---

## Quickstart (AI Agents & Humans)

```bash
pip install causallint                    # optional Parquet: pip install "causallint[parquet]"
uvx causallint data.csv --format json     # zero-install delimiter, encoding & column inspection
causallint init-skill --target claude     # install SKILL.md (antigravity | claude | codex | cursor | custom)
```

Hand this to your AI coding agent:

```text
Before drawing conclusions from my CSV/table, run `uvx causallint prime` (or read `llms.txt`),
inspect columns via `uvx causallint <file> --format json`, then run `uvx causallint check ... --format json`.
Quote exact numbers from `overall`, report every CRITICAL/WARNING finding and `skipped_checks`,
and ask about temporal ordering before acting on a Simpson reversal or mix shift.
```

- **Agent Docs**: [`llms.txt`](llms.txt) · [`llms-full.txt`](llms-full.txt) · [`AGENTS.md`](AGENTS.md) · [`skills/causallint/SKILL.md`](skills/causallint/SKILL.md) · [`docs/agent-playbook.md`](docs/agent-playbook.md) · [`docs/checks.md`](docs/checks.md) · [`Colab Demo`](examples/causallint_demo.ipynb)
- **Offline Runtime Discovery**: `causallint prime` · `causallint schema` · `causallint list-checks --format json` · `causallint explain <CODE> --format json` (strict RFC 8259 JSON for both reports and controlled errors)
- **Optional Local MCP Server** (`pip install "causallint[mcp]"`): `uvx --from "causallint[mcp]" causallint-mcp` exposes `inspect_table`, `check_table`, `list_checks`, `explain_check` over stdio.

---

## What It Catches

### Simpson's Paradox & Exact Kitagawa Mix-Shift

```bash
causallint check onboarding.csv --group variant --metric converted --mode ab
```

<p align="center">
  <img src="docs/assets/simpson-mixshift-anim.gif" alt="Simpson's Paradox and Kitagawa Mix-Shift Decomposition" width="860"/>
</p>

### Optional Stopping / Peeking vs Always-Valid mSPRT (`--time`)

<p align="center">
  <img src="docs/assets/peeking-msprt-anim.gif" alt="Peeking Trap vs Always-Valid mSPRT" width="860"/>
</p>

### CUPED Variance Reduction (`--pre-metric`)

<p align="center">
  <img src="docs/assets/cuped-variance-anim.gif" alt="CUPED Variance Reduction Compressing 95% CI" width="860"/>
</p>

### Overlap, RDD Manipulation, DiD Pre-Trends & Uplift Sleeping Dogs

<p align="center">
  <img src="docs/assets/causal-probes-quad.png" alt="Propensity Overlap, RDD Manipulation, DiD Pre-Trends, and Uplift Sleeping Dogs" width="900"/>
</p>

### Unmeasured Confounding (E-value / $RV_{q=1}$) & Regression to the Mean

<p align="center">
  <img src="docs/assets/sensitivity-rtm-dual.png" alt="Cinelli-Hazlett Sensitivity Contour and Regression to the Mean" width="900"/>
</p>

### Local Math + AI Agent Workflow

<p align="center">
  <img src="docs/assets/architecture-workflow.svg" alt="causallint offline engine and AI agent workflow" width="900"/>
</p>

---

## Common Commands

```bash
# 1. Inspect dirty/unknown CSV (auto-detects ; | @ \t GBK % $ commas)
causallint messy.csv

# 2. Randomized A/B test (continuous or 0/1 binary; add --expected-ratio 0.2 for unequal splits)
causallint check ab.csv --group variant --metric revenue --mode ab

# 3. Ratio metric with repeated rows per user (Delta Method + flickering + cluster SE + ICC)
causallint check events.csv --group variant --num orders --den visits --unit user_id --mode ab

# 4. Pre-period AA placebo, CUPED, Lord's Paradox & Regression to the Mean
causallint check ab.csv --group variant --metric y_post --pre-metric y_pre --mode ab

# 5. Panel DiD pre-trends, novelty decay & always-valid mSPRT peeking (CI gate: --strict exits 2)
causallint check panel.csv --group treated --metric y --time week --event-time 6 --mode observational --format json
```

<details>
<summary><strong>All 20 Causal Probes & Activation Flags</strong> (click to expand)</summary>

| # | Causal Problem | Activation | Key Finding Codes |
|---|---|---|---|
| 1 | Simpson's Paradox & Aggregation Reversal | Always on | `SIMPSON_REVERSAL`, `PARTIAL_SIMPSON` |
| 2 | Exact Kitagawa Mix-Shift & Confounding Attenuation | Always on | `MIX_SHIFT_DOMINANT`, `CONFOUNDING_ATTENUATION`, `SUPPORT_GAP` |
| 3 | Mode-Aware SRM, Covariate Balance & Duplicates | Always on (`--mode ab` / `--expected-ratio`) | `SRM_DETECTED`, `COVARIATE_IMBALANCE`, `DUPLICATE_ROWS` |
| 4 | Positivity / Propensity Overlap (pure-`scipy` L2 logistic) | Always on | `OVERLAP_VIOLATION`, `OVERLAP_THIN` |
| 5 | Bad Controls, Post-Treatment Mediators & Leakage | Always on + `--post-treatment` | `SUSPECTED_POST_TREATMENT`, `BAD_CONTROL_RISK`, `POTENTIAL_LEAKAGE` |
| 6 | Differential Attrition / Missingness | Always on | `DIFF_MISSINGNESS`, `HIGH_MISSINGNESS` |
| 7 | Whale Outliers & Zero-Inflation | Continuous & ratio metrics | `OUTLIER_FLIP`, `ZERO_INFLATED_METRIC` |
| 8 | Subgroup Multiplicity (Global BH-FDR) | Always on | `FDR_NOISE_SUBGROUPS`, `FDR_SUBGROUP_CAUTION` |
| 9 | Unmeasured Confounding (E-value, $RV_{q=1}$, Placebo, Subset) | Always on | `UNMEASURED_CONFOUNDING_FRAGILE`, `PLACEBO_PERMUTATION_MISMATCH`, `SUBSET_INSTABILITY` |
| 10 | Underpowered Nulls, MDE & Winner's Curse | Always on | `UNDERPOWERED_NULL`, `WINNERS_CURSE_RISK` |
| 11 | SUTVA Unit Flickering & Cluster Pseudo-Replication (ICC/$N_{\text{eff}}$) | `--unit` | `UNIT_FLICKERING`, `PSEUDO_REPLICATION` |
| 12 | Pre-Period Imbalance, CUPED & Lord's Paradox | `--pre-metric` | `PRE_PERIOD_IMBALANCE`, `CUPED_CONCLUSION_FLIP`, `LORDS_PARADOX_DIVERGENCE` |
| 13 | DiD Parallel Pre-Trends & Novelty Decay | `--time` (+ `--event-time`) | `PARALLEL_TRENDS_VIOLATION`, `TIME_INSTABILITY` |
| 14 | Cross-Stratum HTE ($Q$/$I^2$) & Uplift / Sleeping Dogs | Always on + `--score` | `HTE_SIGNIFICANT_HETEROGENEITY`, `UPLIFT_NO_SIGNAL`, `UPLIFT_NON_MONOTONIC`, `SLEEPING_DOGS_DETECTED` |
| 15 | Peeking / Optional Stopping (Always-Valid mSPRT) | `--time` | `PEEKING_RISK`, `SEQUENTIAL_CONFIRMED` |
| 16 | Regression to the Mean | `--pre-metric` | `REGRESSION_TO_THE_MEAN` |
| 17 | Weak IV (HC1 Effective $F$) & Noncompliance (ITT vs 2SLS LATE) | `--received` / `--instrument` | `WEAK_INSTRUMENT`, `NONCOMPLIANCE_DILUTION`, `IV_ESTIMATE_SUMMARY` |
| 18 | RDD Manipulation, Covariate Jumps & Local Linear RDD | `--running-var` + `--cutoff` | `RDD_MANIPULATION_DETECTED`, `RDD_COVARIATE_JUMP`, `RDD_GLOBAL_VS_LOCAL_FLIP` |
| 19 | Staggered DiD Negative-Weight TWFE & Switching Off | `--cohort-time` or `--unit` + `--time` | `STAGGERED_ADOPTION_TWFE_RISK`, `TREATMENT_SWITCHING_OFF` |
| 20 | Immortal Time, Ecological Fallacy & Measurement Error | Always on + `--followup-time` / `--exposure-time` / `--reliability` / `--proxy-col` | `IMMORTAL_TIME_BIAS_RISK`, `ECOLOGICAL_FALLACY_RISK`, `MEASUREMENT_ERROR_ATTENUATION` |

See [`docs/checks.md`](docs/checks.md) for formulas and [`scripts/generate_assets.py`](scripts/generate_assets.py) to regenerate visuals.

</details>

---

## Python API

```python
import pandas as pd
from causallint import check

df = pd.read_csv("experiment.csv")
report = check(df, group="variant", num="orders", den="visits", unit="user_id", mode="ab")

print(report.verdict)        # "DO_NOT_TRUST_YET" | "PROCEED_WITH_CAUTION" | "LOOKS_SOUND"
print(report.to_text())      # concise verdict (or .to_markdown() / .to_json())
```

<details>
<summary><strong>Integrations: MCP Client Config, GitHub Action &amp; pre-commit</strong></summary>

**MCP (`mcp.json` / Claude Desktop / Cursor)**
```json
{
  "mcpServers": {
    "causallint": {
      "command": "uvx",
      "args": ["--from", "causallint[mcp]", "causallint-mcp"]
    }
  }
}
```

**GitHub Actions (`action.yml`)**
```yaml
- uses: Don12138/causallint@v0.2.0
  with:
    file: data/experiment.csv
    group: variant
    metric: revenue
    mode: ab
    strict: "true"
```

**pre-commit (`.pre-commit-config.yaml`)**
```yaml
- repo: https://github.com/Don12138/causallint
  rev: v0.2.0
  hooks:
    - id: causallint
      files: ^data/experiment\.csv$
      args: ["--group", "variant", "--metric", "revenue", "--mode", "ab", "--strict"]
```

</details>

---

## License

MIT
