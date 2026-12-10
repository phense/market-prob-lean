# market-prob-lean

**Lean 4 formally verified calibration and anytime-valid edge auditing for probabilistic market forecasts.**

`market-prob-lean` combines a zero-dependency **Lean 4** verification library (`lean/`) with a strictly causal **Python** walk-forward modeling pipeline (`src/market_prob_lean/`). Instead of asking a theorem prover to predict prices directly, Lean 4 serves as an **unbribable mathematical auditor**: it proves the statistical validity of the evaluation protocol and runs the exact audited scoring and anytime-valid hypothesis tests over every out-of-sample forecast stream.

---

## Key Empirical Findings (Out-of-Sample & Lean Verified)

Across three empirical studies (`2015–2026` daily EOD, `2015–2026` 5-day regime analogs, and `2021–2026` `< 08:45 ET` pre-market snapshots), Lean 4 cleanly separates genuine calibrated signal from lookahead traps and historical overfitting (see [docs/EMPIRICAL_FINDINGS.md](docs/EMPIRICAL_FINDINGS.md)):

| Question Tested | Best Model | OOS $N$ | BSS | Skill E-max | Cal E-max | Lean Verdict |
|---|---|---:|---:|---:|---:|---|
| 1d & 5d market/sector **direction** from EOD data only | `analog_knn` | 2712 / 532 | -0.0004 to +0.0063 | $\le 1.37$ | — | **`NO_EDGE_PROVEN`** |
| **$\ge 75\%$ consensus** 5-day trajectory analogs for direction | `regime_analog_7d` | 148 / 34 | -0.060 / +0.004 | 1.00 / 1.31 | 2.78 / 1.22 | **`NO_EDGE_PROVEN`** |
| 5-day volatility (`\|SPY 5d\| > 2%`) via 7D regime analogs | `regime_analog_7d_recal` | 535 | **+0.1630** | **8273.48** | **2.14** | **`VERIFIED_EDGE_99`** |
| 1d downside tail (`SPY < -1%`) via 7D analogs + online recal | `regime_analog_7d_recal` | 2727 | **+0.0421** | **620.90** | **11.50** | **`VERIFIED_EDGE_99`** |
| Full-day direction (`c2c`) at **08:45 ET** (SPY, XLK, XLF, XLE) | `logistic` | 1068 | +0.038 to **+0.164** | up to `5.89e10` | $\le 10.96$ | **`VERIFIED_EDGE_99`** |
| Intraday RTH swing (`\|O→C\| > 1%`) at **08:45 ET** | `regime_analog_recal` | 1068 | **+0.1299** | **`1.87e5`** | **3.00** | **`VERIFIED_EDGE_99`** |
| **Post-08:45 / Open-to-Close direction** (`08:45 → 16:00`) | all models | 1068 | -0.041 to -0.001 | $\le 1.61$ | $\le 2.61$ | **`NO_EDGE_PROVEN`** |

---

## What Lean 4 Proves vs. What Python Computes

| Component | Role | Language |
|---|---|---|
| Causal prefix invariance (`obs.take t`) | Proves future observations cannot alter forecast `t` | Lean 4 (`MarketProbLean.Basic`) |
| Brier strict propriety & Murphy decomposition | Proves expected Brier loss is uniquely minimized by true probabilities | Lean 4 (`MarketProbLean.Brier`) |
| Anytime-valid Ville inequality & floored mixture E-processes | Proves false-discovery bound `P(∃ t, E_t ≥ 1/α) ≤ α` under no-skill / calibration nulls, even under daily peeking | Lean 4 (`MarketProbLean.EProcess`) |
| Exact rational TSV audit & verdict CLI | Quantized rational arithmetic (`Rat`) with `10^-9` conservative wealth flooring | Lean 4 (`MarketProbLean.Audit`, `Main`) |
| Market data loading, previous-day features, 5d regime analogs, `< 08:45 ET` snapshots & walk-forward models | Loads indices, sector ETFs, VIX, and minute-bar pre-market snapshots; runs expanding-window k-NN, L2 logistic, and online-recalibrated analog models | Python (`src/market_prob_lean/`) |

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
│   ├── analogs.py                   # 7D 5-day regime analogs + causal online recalibration
│   ├── premarket.py                 # Strict < 08:45 ET DuckDB minute extractor & split guard
│   ├── live.py                      # Live daily Lean-gated regime analog predictor
│   ├── lean_bridge.py               # Exact rational TSV serializer + Lean subprocess runner
│   ├── pipeline.py                  # EOD, analog, and pre-market audit runners + reports
│   └── cli.py                       # `mpl` CLI
├── tests/                           # Lookahead, split guard, analog, Lean CLI, pipeline tests
├── docs/
│   ├── FEATURES.md
│   └── EMPIRICAL_FINDINGS.md        # Verified & disproved hypotheses across Studies 1-3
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

### 3. Run Audits

**Study 1 — Daily EOD walk-forward audit** (CSV, optional `yfinance`, or read-only PostgreSQL via `MARKET_DATA_DSN`):

```bash
uv run mpl audit --data-source csv --csv-dir path/to/csvs --targets all --out-dir reports/csv-audit
```

**Study 2 — 5-day regime analog & selective consensus audit:**

```bash
uv run mpl audit-analogs --data-source postgres --out-dir reports/analog-audit
```

**Study 3 — Point-in-time `< 08:45 ET` pre-market snapshot extraction & audit:**

```bash
uv run mpl extract-premarket --parquet-dir path/to/minute_parquet --out-csv data/cache/premarket_0845.csv
uv run mpl audit-premarket --data-source postgres --premarket-csv data/cache/premarket_0845.csv --targets all --out-dir reports/premarket-audit
```

**Live Daily Lean-Gated Prediction:**

```bash
uv run mpl predict-daily --data-source auto --cutoff-date 2026-12-10 --json
```

Evaluates the full causal walk-forward history through `market-prob-verify` on every call and automatically sets `publishable: false` if any target fails the `VERIFIED_EDGE_99` / `VERIFIED_EDGE_95` calibration or skill gates.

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
