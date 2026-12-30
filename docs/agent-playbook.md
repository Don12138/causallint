# Agent Playbook for `causallint`

This document defines the recommended operating procedure for AI coding agents (Claude Code, Codex, Cursor, Antigravity, or custom tool-calling agents) using `causallint` to audit tabular datasets before answering metric or causal questions.

---

## Step 1: Discover schema safely (never guess column names or delimiters)

Run zero-argument inspection in JSON mode:

```bash
causallint <file> --format json
```

- If exit code is `1` with `Preview:` and `Hint:`, read the delimiter or encoding hint and re-run with `--sep` / `--encoding`.
- Inspect `group`, `metric`, `numerator`/`denominator`, `unit`, `time_col`, `score_col`, and `candidate_dims`.

## Step 2: Select flags matching the study design

Choose flags deliberately so optional probes run and mode-specific thresholds stay calibrated:

- **Randomized A/B experiment**: set `--mode ab`. If the planned treatment share is not 50%, pass `--expected-ratio <float>` (e.g. `0.2`).
- **Before/after or observational cohort**: set `--mode observational`. This prevents false `CRITICAL` SRM alarms when natural group sizes differ.
- **Multi-value group column**: if `--group` has >2 unique values, `causallint` will return exit code `1` with observed value counts and a ready-to-run `--control X --treatment Y` suggestion.
- **Ratio metrics**: always prefer `--num <num_col> --den <den_col>` over pre-dividing rows (`num / den`), so `causallint` computes proper Delta Method variance and denominator-weighted Kitagawa decomposition.
- **Entity ID column exists**: pass `--unit <id_col>` to aggregate within entities, detect cross-group flickering (`UNIT_FLICKERING`), and verify whether naive row-level p-values are inflated (`PSEUDO_REPLICATION`).
- **Post-treatment columns exist**: pass `--post-treatment col1,col2` for columns measured after treatment assignment so they are not treated as baseline confounders.
- **Pre-treatment outcome exists**: pass `--pre-metric <col>` to run an AA placebo check and CUPED reference comparison.
- **Time/panel column exists**: pass `--time <col>` (and `--event-time <val>` if a known launch time separates pre and post periods).
- **Uplift/CATE prediction column exists**: pass `--score <col>` to validate Qini, RATE (`AUTOC`), bucket monotonicity, and negative-lift segments.
- **Imperfect compliance or Instrumental Variable exists**: pass `--received <col>` (actual receipt in RCT) or `--instrument <col>` (observational IV) to verify HC1 effective first-stage $F$ and ITT vs 2SLS LATE.
- **RDD cutoff design**: pass `--running-var <col> --cutoff <float>` to check density manipulation, covariate continuity jumps, and local linear RDD vs global diff.
- **Staggered DiD rollout**: pass `--cohort-time <col>` (or `--unit <id> --time <t>`) to detect staggered adoption TWFE negative-weight risk and treatment switching off.
- **Follow-up / exposure delay or measurement noise**: pass `--followup-time` / `--exposure-time` for immortal time bias, or `--reliability` / `--proxy-col` for measurement-error attenuation.

## Step 3: Run the deterministic lint in JSON mode

```bash
causallint check <file> --group <col> (--metric <col> | --num <col> --den <col>) [flags] --format json
```

For exact mathematical definitions or false-positive caveats of any returned finding code, call:

```bash
causallint explain <CODE> --format json
```

## Step 4: Enforce causal interpretation guardrails

When presenting findings to the user:

- **Lead with the verdict and validity blockers**: if `verdict` is `DO_NOT_TRUST_YET`, state the `CRITICAL` blockers before discussing headline lift numbers.
- **Always report exact statistics from `overall`**: control value, treatment value, absolute & relative diff, p-value, 95% CI, test name, sample/unit counts.
- **Never auto-resolve Simpson's Paradox or Mix-Shift**:
  - `SIMPSON_REVERSAL`, `PARTIAL_SIMPSON`, and `MIX_SHIFT_DOMINANT` are statistical facts, not causal proofs.
  - Explicitly ask the user whether the flagged dimension occurred **before** treatment/change (confounder -> prefer stratified rate effect) or **after** treatment/change (mediator/collider -> conditioning introduces Bad Control bias).
- **Handle `UNDERPOWERED_NULL` accurately**: report the 80%-power MDE; never write "proves there is no effect" when `p >= 0.05`.
- **Quote sensitivity bounds in observational runs**: report exact `e_value` and `robustness_value_rv` from `UNMEASURED_CONFOUNDING_FRAGILE` or `UNMEASURED_CONFOUNDING_BOUND`.
- **Surface `skipped_checks`**: tell the user concisely which optional checks could not run (e.g. unit flickering, parallel trends, pre-period placebo) and which column would unlock them if available.
- **Never claim `LOOKS_SOUND` proves causality**: state clearly that no red flags fired across the *observed* variables, while unobserved confounding or mis-specified temporal ordering remains outside the table.
