# Implemented Features

## 1. Lean 4 Formal Verification Core (`lean/MarketProbLean/`)

Pure Lean `v4.36.0` library with zero Mathlib dependencies (`warn.sorry = true`, `warningAsError = true`), audited under standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).

- **`Basic.lean`:** Defines bounded rational probabilities `Prob` in `[0, 1]`, `ForecastRecord`, the `CausalForecaster` interface with `causal_prefix_invariance` and `causal_future_invariant`, and conservative rational flooring `floorToScale` with proved monotonicity/nonnegativity lemmas (`floorToScale_le`, `floorToScale_nonneg`).
- **`Brier.lean`:** Implements Brier loss, expected Brier loss, Murphy quadratic decomposition (`expectedBrier_eq_variance_add_sq`), strict propriety (`brier_strictly_proper`), and finite-sample Brier Skill Score aggregation.
- **`EProcess.lean`:** Defines history-dependent finite-horizon probability trees (`ProbTree`), bounded Brier-skill and calibration betting multipliers (`skillFactor`, `calFactor`), single-process Ville inequality (`ville_inequality`), and floored convex-mixture Ville inequalities (`floored_mixture_ville_inequality`, `skill_mixture_ville_inequality`, `calibration_mixture_ville_inequality`).
- **`Audit.lean` & `Main.lean`:** Executable `market-prob-verify` binary validating strictly increasing ISO dates and bounded rational TSV inputs, executing the exact theorem-backed floored mixture wealth updates at scale `10^9`, computing 10-bin ECE, and emitting JSON verdicts.

## 2. Source-Coherent Market Data Loaders (`src/market_prob_lean/data.py`)

Provides `MarketPanel` alignment across `SPY`, `QQQ`, `IWM`, the 9 core US sector ETFs (`XLB`, `XLE`, `XLF`, `XLI`, `XLK`, `XLP`, `XLU`, `XLV`, `XLY`), and volatility series (`^VIX`, `^VIX3M`) from local CSV directories, read-only PostgreSQL (`default_transaction_read_only=on`, never mixing raw and adjusted bars per symbol), or optional `yfinance`.

## 3. Causal Previous-Day Features & Walk-Forward Audit (`src/market_prob_lean/`)

- **`features.py`:** Computes 11 previous-day market state features (1d/5d SPY returns, QQQ/IWM relative strength, VIX level/change/term-structure ratio, core sector breadth and cross-sectional dispersion, 5d/20d SPY realized volatility) strictly from slices `[:t]`.
- **`targets.py`:** Builds 1-day direction (`spy_up_1d`, `{sector}_up_1d`), volatility/tail (`spy_abs_move_1pct`, `spy_down_tail_1pct`), and strictly non-overlapping 5-day direction and sector-relative targets (`spy_up_5d_nonoverlap`, `{sector}_outperform_spy_5d`).
- **`models.py`:** Implements expanding-window `ExpandingBaseRate`, Gaussian-kernel `AnalogKNNModel` with Beta-Binomial shrinkage toward the causal base rate, and L2-regularized `CausalLogisticModel`.
- **`lean_bridge.py`, `pipeline.py`, `cli.py`:** Quantizes walk-forward probability streams to exact rationals, invokes `market-prob-verify` on every stream, and writes summary tables plus `audit_summary.md` and `audit_summary.json`.
