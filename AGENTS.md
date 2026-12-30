# AGENTS.md — `causallint`

Instructions for AI coding agents working with or invoking `causallint`.

## Using `causallint` on Tabular Data

If you are auditing a CSV, TSV, Parquet file, or stdin stream, do not write ad-hoc scripts before running `causallint`:

```bash
# 1. Inspect columns, delimiters, and suggested commands
causallint <file> --format json

# 2. Run deterministic causal checks (or `uvx causallint ...` without local install)
causallint check <file> --group <col> (--metric <col> | --num <col> --den <col>) [flags] --format json

# 3. Runtime self-discovery (offline, no web fetch needed)
causallint prime
causallint schema --target all
causallint list-checks --format json
causallint explain <CODE> --format json
```

- Single-file complete reference: [`llms-full.txt`](llms-full.txt) (or compact index [`llms.txt`](llms.txt)).
- Portable Agent Skill: [`skills/causallint/SKILL.md`](skills/causallint/SKILL.md) (mirrored in `src/causallint/skill/SKILL.md` for wheel distribution).
- Detailed causal formulas and false-positive boundaries: [`docs/checks.md`](docs/checks.md) and [`docs/agent-playbook.md`](docs/agent-playbook.md).

## Repository Architecture & Invariants

- `src/causallint/`: core package (`loader.py`, `stats.py`, `engine.py`, `formatters.py`, `catalog.py`, `schema.py`, `cli.py`, `mcp_server.py`, `types.py`, `checks/`).
- `action.yml`, `.pre-commit-hooks.yaml`, `context7.json`, `examples/causallint_demo.ipynb`: CI/pre-commit/Context7/Colab integrations.
- `tests/`: unit tests plus 20 dedicated problem suites in `tests/problems/test_p01_*.py` .. `test_p20_*.py`.
- `scripts/generate_llms_full.py`: regenerates `llms-full.txt` deterministically from `llms.txt`, `schema.py`, `catalog.py`, `docs/agent-playbook.md`, and `docs/checks.md`.
- `scripts/generate_assets.py`: regenerates README charts/GIFs under `docs/assets/` (requires optional `matplotlib` and `pillow` at doc-build time only).

Hard engineering invariants:
- Keep runtime dependencies strictly to `numpy`, `scipy`, and `pandas` (Python 3.10+). Do not add LLM SDKs, `scikit-learn`, `statsmodels`, `xgboost`, `torch`, or network calls to runtime code.
- All JSON output (`to_json()`, CLI `--format json`, and JSON errors) must remain strict RFC 8259 JSON (`allow_nan=False`, no `NaN`/`Infinity`).
- Keep `skills/causallint/SKILL.md` and `src/causallint/skill/SKILL.md` byte-identical.
- Whenever `src/causallint/catalog.py`, `src/causallint/schema.py`, `docs/agent-playbook.md`, or `docs/checks.md` changes, run `python scripts/generate_llms_full.py` to keep `llms-full.txt` in sync.

## Local Verification Commands

```bash
pytest -W error::RuntimeWarning -q
ruff check src tests scripts
python scripts/generate_llms_full.py --check
```
