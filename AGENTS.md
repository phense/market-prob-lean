# market-prob-lean

Standalone Lean 4 formal forecast-verification library and Python walk-forward empirical audit framework for calibrated daily/multi-day market probability forecasts.

## Scope & Hard Rails

- **Isolation & publishability:** Keep this repository self-contained and GitHub-ready. Never hardcode private filesystem paths, secrets, or private host config in tracked files. Do not modify sibling or parent repositories.
- **Read-only data access:** PostgreSQL reads (`market_data`) must open in read-only mode (`default_transaction_read_only=on`) and must never mix different bar adjustment sources (e.g., `yfinance` adjusted vs. raw `index`) within the same symbol return series.
- **Zero `sorry`, zero lookahead:** Every Lean theorem must compile with `warn.sorry = true` and `warningAsError = true` under standard Lean axioms only. Every Python feature and model must slice strictly to indices `< t` before predicting date `t`.
- **Lean build RAM discipline:** Build Lean from `lean/` (`cd lean && lake build --wfail`) with `PATH="$HOME/.elan/bin:$PATH"` so `elan` honors `lean/lean-toolchain`.
- **Language:** All code, docs, tests, configs, and commit messages are in English.

## Procedure Map

- **Build Lean 4 library & verifier:** `PATH="$HOME/.elan/bin:$PATH" bash -c 'cd lean && lake build --wfail'`
- **Verify Lean self-test:** `./lean/.lake/build/bin/market-prob-verify --self-test`
- **Sync Python env:** `uv sync --extra dev`
- **Run tests & lint:** `uv run pytest -v` and `uv run ruff check src tests`
- **Run empirical audits:**
  - Daily EOD: `uv run mpl audit --data-source postgres --targets all --out-dir reports/initial-audit`
  - 5-day regime analogs: `uv run mpl audit-analogs --data-source postgres --out-dir reports/analog-audit`
  - Pre-market (`< 08:45 ET`): `uv run mpl audit-premarket --data-source postgres --premarket-csv data/cache/premarket_0845.csv --targets all --out-dir reports/premarket-audit`
- **Project docs:** `README.md`, `docs/FEATURES.md`, `docs/EMPIRICAL_FINDINGS.md`, `BACKLOG.md`
