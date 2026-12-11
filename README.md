# market-prob-lean

[![CI](https://github.com/phense/market-prob-lean/actions/workflows/ci.yml/badge.svg)](https://github.com/phense/market-prob-lean/actions/workflows/ci.yml)
![Lean 4](https://img.shields.io/badge/Lean%204-v4.36.0-blue)
![Python](https://img.shields.io/badge/Python-%3E%3D3.12-3776AB)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

**Lean 4 formally verified calibration and anytime-valid edge auditing for probabilistic market forecasts.**

`market-prob-lean` pairs a zero-dependency **Lean 4** verification library (`lean/`) with a strictly causal **Python** walk-forward modeling pipeline (`src/market_prob_lean/`). Instead of asking a theorem prover to predict prices directly, Lean 4 serves as an **unbribable mathematical auditor**: it proves end-to-end false-discovery and miscalibration bounds over the actual executable audit pipeline and runs exact rational hypothesis tests over every out-of-sample forecast stream.

---

## Audit Your Own Model in 10 Seconds (Bring Your Own Forecasts)

You do not need our Python models or market database to use the Lean 4 auditor. Export any model's causal probability forecasts alongside its baseline (e.g., expanding historical base rate) into a 6-column tab-separated file:

- **Columns (optional exact header):** `date`, `pred_num`, `pred_den`, `base_num`, `base_den`, `outcome`
- **Constraints enforced by `market-prob-verify`:** strictly increasing ISO dates (`YYYY-MM-DD`), integer rationals satisfying `0 <= num <= den` with `den > 0`, and binary `0`/`1` outcomes.

Example (`examples/tsv/verified_edge.tsv`):

```tsv
date	pred_num	pred_den	base_num	base_den	outcome
2025-01-02	9	10	1	2	1
2025-01-03	9	10	1	2	1
2025-01-06	9	10	1	2	1
```

Build the standalone Lean binary and run it on the bundled canonical fixtures ([examples/README.md](examples/README.md)):

```bash
cd lean && lake build --wfail && cd ..

# 1. Strong calibrated skill -> VERIFIED_EDGE_99
./lean/.lake/build/bin/market-prob-verify examples/tsv/verified_edge.tsv

# 2. Forecast equals base rate -> NO_EDGE_PROVEN
./lean/.lake/build/bin/market-prob-verify examples/tsv/coin_flip_no_edge.tsv

# 3. Overconfident 85% forecast on 50% base-rate outcomes -> MISCALIBRATED_NO_EDGE
./lean/.lake/build/bin/market-prob-verify examples/tsv/miscalibrated.tsv
```

Want to run the full Python walk-forward pipeline offline with zero credentials or downloads? Use the bundled 420-session, 14-symbol synthetic panel in `examples/sample_csv/`:

```bash
uv sync --extra dev
uv run mpl audit \
  --data-source csv \
  --csv-dir examples/sample_csv \
  --targets core \
  --min-train-1d 120 \
  --min-train-5d 25 \
  --out-dir /tmp/demo-audit
```

---

## Key Empirical Findings (Out-of-Sample & Lean Verified)

Across three empirical studies (`2015–2026` daily EOD, `2015–2026` 5-day regime analogs, and `2021–2026` `< 08:45 ET` pre-market snapshots), Lean 4 separates genuine calibrated signal from lookahead traps and historical overfitting (full tables in [docs/EMPIRICAL_FINDINGS.md](docs/EMPIRICAL_FINDINGS.md)):

| Question Tested | Best Model | OOS $N$ | BSS | Skill E-max | Cal E-max | Lean Verdict |
|---|---|---:|---:|---:|---:|---|
| 1d & 5d market/sector **direction** from EOD data only | `analog_knn` | 2712 / 532 | -0.0004 to +0.0063 | $\le 1.37$ | — | **`NO_EDGE_PROVEN`** |
| **$\ge 75\%$ consensus** 5-day trajectory analogs for direction | `regime_analog_7d` | 148 / 34 | -0.060 / +0.004 | 1.00 / 1.31 | 2.78 / 1.22 | **`NO_EDGE_PROVEN`** |
| 5-day volatility (`\|SPY 5d\| > 2%`) via 7D regime analogs | `regime_analog_7d_recal` | 535 | **+0.1630** | **8273.48** | **2.14** | **`VERIFIED_EDGE_99`** |
| 1d downside tail (`SPY < -1%`) via 7D analogs + online recal | `regime_analog_7d_recal` | 2727 | **+0.0421** | **620.90** | **11.50** | **`VERIFIED_EDGE_99`** |
| Full-day direction (`c2c`) at **08:45 ET** (SPY, XLK, XLF, XLE) | `logistic` | 1068 | +0.038 to **+0.164** | up to `5.89e10` | $\le 10.96$ | **`VERIFIED_EDGE_99`** |
| Intraday RTH swing (`\|O→C\| > 1%`) at **08:45 ET** | `regime_analog_recal` | 1068 | **+0.1299** | **`1.87e5`** | **3.00** | **`VERIFIED_EDGE_99`** |
| **Post-08:45 / Open-to-Close direction** (`08:45 → 16:00`) | all models | 1068 | -0.041 to -0.001 | $\le 1.61$ | $\le 2.61$ | **`NO_EDGE_PROVEN`** |

### Anytime-Valid Skill vs. Calibration Drift (Study 2, 2015–2026 OOS)

On 5-day and 1-day risk targets, volatility and tail signals clear the `E >= 100` (`alpha = 1%`) threshold (`SkillE = 8,273.5` on `|SPY 5d| > 2%` and `SkillE = 620.9` on `SPY 1d < -1%`), while causal EWMA recalibration cures secular regime drift (`CalE = 3,401.4 -> 11.5`):

![Lean 4 Anytime-Valid E-Process Trajectories](docs/images/eprocess_trajectories.svg)

### Calibration Reliability & High-Consensus Analog Selection Bias

Filtering historical 5-day analogs for $\ge 75\%$ directional consensus claims `79.6%` (`1d`) and `78.1%` (`5d`), only to regress toward base rate out-of-sample (`60.1%` and `70.6%` realized, `NO_EDGE_PROVEN`). Volatility consensus holds (`88.7% -> 88.6%` over 5d non-overlapping horizons and `90.1% -> 90.5%` on 1d moves):

![Out-of-Sample Reliability & High-Consensus Selection Bias](docs/images/calibration_reliability.svg)

---

## Architecture & Formal Guarantees

```mermaid
flowchart LR
    Data["Market Bars (CSV / yfinance / Read-only PG / Minute Parquet)"] --> Features["Causal Features and Analogs (strictly prior to t)"]
    Features --> Models["Probabilistic Models (Base Rate, k-NN, L2 Logistic, 7D Regime + Online Recal)"]
    Models --> TSV["6-Column Exact Rational TSV (1e-4 fractions, monotonic ISO dates)"]
    TSV --> Lean["Lean 4 Verifier: market-prob-verify (Zero sorry, 1e-9 wealth flooring, Std Axioms)"]
    Lean --> Verdict["Audited JSON Verdict (VERIFIED_EDGE_99 / 95 / NO_EDGE_PROVEN / MISCALIBRATED)"]
```

### What Lean 4 Proves vs. What Python Computes

| Component | Role | Language |
|---|---|---|
| Causal prefix invariance (`obs.take t`) | Proves future observations cannot alter forecast `t` | Lean 4 (`MarketProbLean.Basic`) |
| Brier strict propriety & Murphy decomposition | Proves expected Brier loss is uniquely minimized by true probabilities | Lean 4 (`MarketProbLean.Brier`) |
| Anytime-valid Ville inequality & floored mixtures | Proves `P(∃ t, E_t ≥ 1/α) ≤ α` under no-skill / calibration nulls, even under daily peeking | Lean 4 (`MarketProbLean.EProcess`) |
| End-to-end executable pipeline soundness | Proves false-discovery (`≤ 5%` / `≤ 1%`) and calibration-alarm (`≤ 5%`) bounds directly for `runAudit` + `classifyVerdict` | Lean 4 (`MarketProbLean.Audit`, `Main`) |
| Market ingestion, 5d regime analogs, `< 08:45 ET` snapshots & walk-forward models | Loads indices, sector ETFs, VIX, and minute snapshots; runs strictly causal k-NN, L2 logistic, and online-recalibrated analog models | Python (`src/market_prob_lean/`) |

All Lean theorems compile with `warn.sorry = true` and `warningAsError = true` on `leanprover/lean4:v4.36.0` using only Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`) — audited by [lean/AxiomCheck.lean](lean/AxiomCheck.lean) with zero `sorry` and zero Mathlib dependencies.

---

## Trust Boundary & Limitations

Formal verification is only useful when its boundary is stated explicitly:

1. **Inside the Lean 4 Formal Proof Boundary:**
   - Every proved theorem in `MarketProbLean.{Basic, Brier, EProcess, Audit}` depends solely on `[propext, Classical.choice, Quot.sound]`, enforced on every build and CI run via `AxiomCheck.lean`.
   - `runAudit_verified_edge_95_sound`, `runAudit_verified_edge_99_sound`, and `runAudit_miscalibration_alarm_sound` directly link the concrete executable TSV wealth updates (`skillGrid`, `calGrid`, `wealthScale = 10^9`) and `classifyVerdict` strings to Ville's anytime-valid probability bounds over `ProbTree`.
2. **Outside the Lean 4 Formal Proof Boundary (Empirical & Runtime Assumptions):**
   - **Python-side causality (`< t` slicing):** Lean proves `causal_prefix_invariance` for abstract `CausalForecaster` functions and rejects non-monotonic TSV dates, while guaranteeing that Python feature/analog builders in `features.py`, `analogs.py`, and `premarket.py` never read index `>= t` relies on unit/perturbation tests (`tests/test_features_causal.py`, `tests/test_premarket.py`).
   - **Non-overlapping martingale horizons:** Ville's inequality assumes each scored `(pred_t, base_t, y_t)` transition is a martingale difference step conditional on past outcomes `F_{t-1}`. Multi-day (`5d`) evaluations therefore use strictly non-overlapping 5-session blocks (`*_5d_nonoverlap` in `targets.py`); overlapping multi-day windows violate that assumption.
   - **Rational quantization & conservative flooring:** `lean_bridge.py` quantizes floating-point probabilities to `10^-4` rationals (`scale = 10000`) and `Audit.lean` floors compounded wealth multipliers at `10^-9` (`floorToScale`), proved conservative (`floorToScale_le`) to prevent denominator blowup in exact `Rat` arithmetic.
   - **Data hygiene & binary TCB:** Consistent bar adjustment per symbol (never mixing adjusted and unadjusted feeds) and `< 08:45 ET` timestamp filtering are enforced in Python loaders and tests rather than Lean proofs; running `market-prob-verify` trusts the Lean 4 runtime, C compiler toolchain, and CLI TSV file I/O in `Main.lean`.

---

## Repository Layout

```text
market-prob-lean/
├── .github/workflows/
│   └── ci.yml                       # GitHub Actions: Lean build, AxiomCheck, TSVs, ruff, pytest, CSV audit
├── lean/
│   ├── lean-toolchain               # leanprover/lean4:v4.36.0
│   ├── lakefile.toml                # Builds MarketProbLean + market-prob-verify
│   ├── MarketProbLean/
│   │   ├── Basic.lean               # Prob [0,1], CausalForecaster, floorToScale
│   │   ├── Brier.lean               # Strict propriety, Murphy decomposition, BSS
│   │   ├── EProcess.lean            # ProbTree, Ville's inequality, floored mixtures
│   │   └── Audit.lean               # TSV parser, runAudit, end-to-end soundness theorems, JSON
│   ├── Main.lean                    # CLI: market-prob-verify <tsv> | --self-test
│   └── AxiomCheck.lean              # #print axioms verification for 9 theorems
├── src/market_prob_lean/
│   ├── data.py                      # CSV, optional yfinance, and read-only PostgreSQL loaders
│   ├── features.py                  # Strictly causal previous-day feature builder
│   ├── targets.py                   # 1-day direction, tail/vol, and non-overlapping 5d targets
│   ├── models.py                    # Expanding base rate, Analog k-NN, L2 Logistic
│   ├── analogs.py                   # 7D 5-day regime analogs + causal online recalibration
│   ├── premarket.py                 # Strict < 08:45 ET DuckDB minute extractor & split guard
│   ├── live.py                      # Live daily Lean-gated regime analog predictor
│   ├── lean_bridge.py               # Exact rational TSV serializer + Lean subprocess runner
│   ├── pipeline.py                  # EOD, analog, and pre-market audit runners + reports
│   └── cli.py                       # `mpl` CLI
├── examples/
│   ├── README.md                    # Standalone TSV + synthetic CSV walkthrough
│   ├── tsv/                         # verified_edge.tsv, coin_flip_no_edge.tsv, miscalibrated.tsv
│   └── sample_csv/                  # Deterministic 420-session 14-symbol synthetic panel
├── scripts/
│   ├── generate_demo_data.py        # Reproduces examples/tsv and examples/sample_csv
│   └── generate_charts.py           # Reproduces docs/images/*.svg from audit outputs
├── tests/                           # Lookahead, split guard, analog, example, Lean CLI, pipeline tests
├── docs/
│   ├── FEATURES.md
│   ├── EMPIRICAL_FINDINGS.md        # Verified & disproved hypotheses across Studies 1-3
│   └── images/
│       ├── eprocess_trajectories.svg
│       └── calibration_reliability.svg
├── AGENTS.md
├── BACKLOG.md
└── LICENSE                          # MIT
```

---

## Quick Start

### 1. Build the Lean 4 Verifier & Verify Axioms

Requires [elan](https://github.com/leanprover/elan) (which installs `leanprover/lean4:v4.36.0` automatically from `lean/lean-toolchain`):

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
uv run ruff check src tests scripts
```

### 3. Run Audits (Offline CSV, Optional `yfinance`, or Optional Read-Only PostgreSQL)

**Study 1 — Daily EOD walk-forward audit** (works out of the box with `examples/sample_csv/`):

```bash
uv run mpl audit --data-source csv --csv-dir examples/sample_csv --targets core --min-train-1d 120 --min-train-5d 25 --out-dir reports/csv-audit
```

**Study 2 — 5-day regime analog & selective consensus audit** (`csv`, optional `yfinance`, or read-only PostgreSQL via `MARKET_DATA_DSN`):

```bash
uv run mpl audit-analogs --data-source csv --csv-dir examples/sample_csv --min-sim 0.70 --min-matches 10 --min-train-1d 120 --min-train-5d 25 --out-dir reports/analog-audit
```

**Study 3 — Point-in-time `< 08:45 ET` pre-market snapshot extraction & audit** (optional local minute Parquet + EOD bars):

```bash
uv run mpl extract-premarket --parquet-dir path/to/minute_parquet --out-csv data/cache/premarket_0845.csv
uv run mpl audit-premarket --data-source csv --csv-dir path/to/daily_csv --premarket-csv data/cache/premarket_0845.csv --targets all --out-dir reports/premarket-audit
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
