# Reproducible Demo Datasets (`examples/`)

Everything in this directory is self-contained and generated deterministically by [scripts/generate_demo_data.py](../scripts/generate_demo_data.py) so you can run the Lean 4 verifier and walk-forward pipeline in under 30 seconds with zero external data downloads or credentials.

## 1. Standalone Lean 4 TSV Verification (`examples/tsv/`)

Run the compiled Lean binary directly on three canonical 100-session streams:

```bash
# Well-calibrated signal (skill_e_max > 100, cal_e_max < 20) -> VERIFIED_EDGE_99
./lean/.lake/build/bin/market-prob-verify examples/tsv/verified_edge.tsv

# Coin-flip predictions matching the base rate -> NO_EDGE_PROVEN
./lean/.lake/build/bin/market-prob-verify examples/tsv/coin_flip_no_edge.tsv

# Overconfident predictions (85% vs 50% realized) -> MISCALIBRATED_NO_EDGE
./lean/.lake/build/bin/market-prob-verify examples/tsv/miscalibrated.tsv
```

## 2. Offline Synthetic Market CSV Panel (`examples/sample_csv/`)

Contains 420 daily sessions across all 14 symbols (`SPY`, `QQQ`, `IWM`, 9 US sector ETFs, `^VIX`, `^VIX3M`) with alternating low- and high-volatility regimes and zero directional drift:

```bash
# Study 1 baseline audit (4 core targets)
uv run mpl audit --data-source csv --csv-dir examples/sample_csv --targets core --min-train-1d 120 --min-train-5d 25 --out-dir /tmp/demo-audit

# Study 2 5-day regime analog audit
uv run mpl audit-analogs --data-source csv --csv-dir examples/sample_csv --min-sim 0.70 --min-matches 10 --min-train-1d 120 --min-train-5d 25 --out-dir /tmp/demo-analogs

# Live Lean-gated daily risk summary
uv run mpl predict-daily --data-source csv --csv-dir examples/sample_csv
```
