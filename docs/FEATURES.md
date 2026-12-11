# Implemented Features

## 1. Lean 4 Formal Verification Core (`lean/MarketProbLean/`)

Pure Lean `v4.36.0` library with zero Mathlib dependencies (`warn.sorry = true`, `warningAsError = true`), audited under standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).

- **`Basic.lean`:** Defines bounded rational probabilities `Prob` in `[0, 1]`, `ForecastRecord`, the `CausalForecaster` interface with `causal_prefix_invariance` and `causal_future_invariant`, and conservative rational flooring `floorToScale` with proved monotonicity/nonnegativity lemmas (`floorToScale_le`, `floorToScale_nonneg`).
- **`Brier.lean`:** Implements Brier loss, expected Brier loss, Murphy quadratic decomposition (`expectedBrier_eq_variance_add_sq`), strict propriety (`brier_strictly_proper`), and finite-sample Brier Skill Score aggregation.
- **`EProcess.lean`:** Defines history-dependent finite-horizon probability trees (`ProbTree`), bounded Brier-skill and calibration betting multipliers (`skillFactor`, `calFactor`), single-process Ville inequality (`ville_inequality`), and floored convex-mixture Ville inequalities (`floored_mixture_ville_inequality`, `skill_mixture_ville_inequality`, `calibration_mixture_ville_inequality`).
- **`Audit.lean` & `Main.lean`:** Executable `market-prob-verify` binary validating strictly increasing ISO dates and bounded rational TSV inputs, executing the exact theorem-backed floored mixture wealth updates at scale `10^9`, computing 10-bin ECE, and emitting JSON verdicts. Includes end-to-end soundness theorems directly over `runAudit` and `classifyVerdict` (`runAudit_verified_edge_95_sound`, `runAudit_verified_edge_99_sound`, `runAudit_miscalibration_alarm_sound`), audited in `AxiomCheck.lean`.

## 2. Source-Coherent Market Data Loaders (`src/market_prob_lean/data.py`)

Provides `MarketPanel` alignment across `SPY`, `QQQ`, `IWM`, the 9 core US sector ETFs (`XLB`, `XLE`, `XLF`, `XLI`, `XLK`, `XLP`, `XLU`, `XLV`, `XLY`), and volatility series (`^VIX`, `^VIX3M`) from local CSV directories, read-only PostgreSQL (`default_transaction_read_only=on`, never mixing raw and adjusted bars per symbol), or optional `yfinance`.

## 3. Causal Previous-Day Features & Walk-Forward Audit (`src/market_prob_lean/`)

- **`features.py` & `targets.py`:** Computes 11 previous-day market state features strictly from slices `[:t]` and evaluates 1-day direction, tail/volatility, and non-overlapping 5-day direction/sector-relative targets.
- **`models.py`:** Implements expanding-window `ExpandingBaseRate`, Gaussian-kernel `AnalogKNNModel` with Beta-Binomial shrinkage toward the causal base rate, and L2-regularized `CausalLogisticModel`.
- **`analogs.py`:** Compresses the trailing 5 days into a 7-dim regime fingerprint (`build_regime_5d_matrix`), finds non-overlapping historical twins (`select_nonoverlap_analogs`), applies Beta-Binomial shrinkage plus strictly causal online EWMA residual recalibration (`RegimeAnalogModel`), and logs concrete top-$K$ historical analog matches (`explain_recent_windows`).
- **`premarket.py`:** Extracts point-in-time `< 08:45:00 ET` pre-market snapshots from Hive-partitioned minute Parquets via DuckDB (`extract_premarket_from_parquet`), applies a causal overnight split detector (`causal_split_factor`), builds 13-dim scenario fingerprints (`7D 5d-regime + 6D pre-market` including `EWG`), and evaluates `c2c`, `0845 → close`, and `open → close` direction and volatility/tail targets.
- **`lean_bridge.py`, `pipeline.py`, `cli.py`:** Quantizes every forecast stream to exact rationals, runs `market-prob-verify`, and emits Markdown + JSON reports (`audit`, `audit-analogs`, `extract-premarket`, `audit-premarket`).
- **`live.py` (`mpl predict-daily`):** Loads coherent daily bars strictly `< cutoff_date` (`yfinance` batch with read-only PostgreSQL 6D/7D fallback or local CSVs), verifies full walk-forward out-of-sample history live via `market-prob-verify`, emits `spy_down_tail_1pct` and `spy_abs_5d_gt_2pct` analog probabilities with top matches, and automatically abstains (`publishable: false`) whenever `skill_e_max` or `cal_e_max` fails the Lean verification gate.

## 4. Documented Empirical Evidence (`docs/EMPIRICAL_FINDINGS.md`)

Records both **disproved** (`NO_EDGE_PROVEN` on EOD direction, high-consensus directional analogs, and post-08:45 intraday continuation) and **Lean-verified** (`VERIFIED_EDGE_99` on 5d/1d volatility, 1d downside tail with online recalibration, and `c2c` / `o2c_abs_1pct` conditioned on `< 08:45 ET` snapshots) out-of-sample findings.

## 5. Reproducible Demo Datasets, Charts & CI (`examples/`, `docs/images/`, `.github/workflows/ci.yml`)

- **`examples/` & `scripts/generate_demo_data.py`:** Self-contained 100-session Lean TSV streams (`verified_edge.tsv`, `coin_flip_no_edge.tsv`, `miscalibrated.tsv`) plus a deterministic 420-session 14-symbol synthetic CSV panel (`examples/sample_csv/`), verified by `tests/test_examples.py`.
- **`docs/images/` & `scripts/generate_charts.py`:** Publication-quality SVG visualizations of Lean 4 anytime-valid skill/calibration E-process trajectories and out-of-sample reliability vs. high-consensus selection bias.
- **`.github/workflows/ci.yml`:** GitHub Actions pipeline executing `lake build --wfail`, `--self-test`, `AxiomCheck.lean` (`no sorryAx`, standard axioms only), example TSV verdict checks, `ruff check src tests scripts`, `pytest -v`, and the offline `examples/sample_csv` audit.
