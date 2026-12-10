# market-prob-lean

**Lean 4 formally verified calibration and anytime-valid edge auditing for probabilistic market forecasts.**

`market-prob-lean` combines a zero-dependency **Lean 4** verification library (`lean/`) with a strictly causal **Python** walk-forward modeling pipeline (`src/market_prob_lean/`). Instead of asking a theorem prover to predict prices directly, Lean 4 serves as an **unbribable mathematical auditor**: it proves the statistical validity of the evaluation protocol and runs the exact audited scoring and anytime-valid hypothesis tests over every out-of-sample forecast stream.

---

## What Lean 4 Proves vs. What Python Computes

| Component | Role | Language |
|---|---|---|
| Causal prefix invariance (`obs.take t`) | Proves future observations cannot alter forecast `t` | Lean 4 (`MarketProbLean.Basic`) |
| Brier strict propriety & Murphy decomposition | Proves expected Brier loss is uniquely minimized by true probabilities | Lean 4 (`MarketProbLean.Brier`) |
| Anytime-valid Ville inequality & floored mixture E-processes | Proves false-discovery bound `P(∃ t, E_t ≥ 1/α) ≤ α` under no-skill / calibration nulls, even under daily peeking | Lean 4 (`MarketProbLean.EProcess`) |
| Exact rational TSV audit & verdict CLI | Quantized rational arithmetic (`Rat`) with `10^-9` conservative wealth flooring | Lean 4 (`MarketProbLean.Audit`, `Main`) |
| Market data loading, previous-day features & walk-forward models | Loads indices, sector ETFs, and VIX; runs expanding-window k-NN analog and L2 logistic models | Python (`src/market_prob_lean/`) |

All Lean theorems compile with `warn.sorry = true` and `warningAsError = true` on `leanprover/lean4:v4.36.0` using only Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`) — zero `sorry`, zero Mathlib dependency.

---

## Repository Layout

```text
market-prob-lean/
├── lean/
│   ├── lean-toolchain               # leanprover/lean4:v4.36.0
│   ├── lakefile.toml                # Builds MarketProbLean + market-prob-verify
│   ├── MarketProbLean/
│   │   ├── Basic.lean               # Prob [0,1], CausalForecaster, floorToScale
│   │   ├── Brier.lean               # Strict propriety, Murphy decomposition, BSS
│   │   ├── EProcess.lean            # ProbTree, Ville's inequality, floored mixtures
│   │   └── Audit.lean               # Strict TSV parser, Skill/Cal E-values, ECE, JSON
│   ├── Main.lean                    # CLI: market-prob-verify <tsv> | --self-test
│   └── AxiomCheck.lean              # #print axioms audit script
├── src/market_prob_lean/
│   ├── data.py                      # CSV, read-only PostgreSQL, and yfinance loaders
│   ├── features.py                  # Strictly causal previous-day feature builder
│   ├── targets.py                   # 1-day direction, tail/vol, and non-overlapping 5d targets
│   ├── models.py                    # Expanding base rate, Analog k-NN, L2 Logistic
│   ├── lean_bridge.py               # Exact rational TSV serializer + Lean subprocess runner
│   ├── pipeline.py                  # Walk-forward audit runner + Markdown/JSON reports
│   └── cli.py                       # `mpl` CLI
├── tests/                           # Lookahead regression, model, Lean CLI, and pipeline tests
├── docs/FEATURES.md
├── BACKLOG.md
└── LICENSE                          # MIT
```

---

## Quick Start

### 1. Build the Lean 4 Verifier

Requires [elan](https://github.com/leanprover/elan) (which automatically installs `leanprover/lean4:v4.36.0` from `lean/lean-toolchain`):

```bash
cd lean
lake build --wfail
./.lake/build/bin/market-prob-verify --self-test
lake env lean AxiomCheck.lean
cd ..
```

### 2. Install the Python Package & Run Tests

```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check src tests
```

### 3. Run an Empirical Audit

**Using a local CSV folder** (`<SYMBOL>.csv` with `date,open,high,low,close,volume` for `SPY`, `QQQ`, `IWM`, `XLB`, `XLE`, `XLF`, `XLI`, `XLK`, `XLP`, `XLU`, `XLV`, `XLY`, and optional `^VIX`, `^VIX3M`):

```bash
uv run mpl audit --data-source csv --csv-dir path/to/csvs --targets all --out-dir reports/csv-audit
```

**Using optional Yahoo Finance downloads** (requires `uv sync --extra yfinance`):

```bash
uv run mpl audit --data-source yfinance --targets core --out-dir reports/yf-audit
```

**Using read-only PostgreSQL (`MARKET_DATA_DSN` or local `market_data`):**

```bash
uv run mpl audit --data-source postgres --targets all --out-dir reports/pg-audit
```

---

## Interpreting Lean Verdicts

For every `(target, model)` pair, `market-prob-verify` evaluates two anytime-valid floored mixture E-processes over exact rational forecasts:

- **`skill_e_max`**: Tests whether the model strictly beats the causal expanding base rate in Brier loss (`skillFactor`). Under the null hypothesis of no skill, `P(∃ t, skill_e_t ≥ 20) ≤ 0.05` and `P(∃ t, skill_e_t ≥ 100) ≤ 0.01`.
- **`cal_e_max`**: Two-sided test of unconditional mean calibration (`E[Y_t - p_t | F_{t-1}] = 0`). Values `≥ 20` indicate systematic bias / miscalibration at the 5% anytime-valid level.

| Verdict | Meaning |
|---|---|
| `VERIFIED_EDGE_99` | `skill_e_max ≥ 100` (1% FWER) and `cal_e_max < 20` |
| `VERIFIED_EDGE_95` | `20 ≤ skill_e_max < 100` (5% FWER) and `cal_e_max < 20` |
| `EDGE_BUT_MISCALIBRATED` | `skill_e_max ≥ 20` but `cal_e_max ≥ 20` |
| `MISCALIBRATED_NO_EDGE` | `skill_e_max < 20` and `cal_e_max ≥ 20` |
| `NO_EDGE_PROVEN` | `skill_e_max < 20` and `cal_e_max < 20` (no statistically verified advantage over base rate) |

*Research and verification tooling only — not investment advice or live trading software.*
