# Backlog

Open roadmap stages ordered by blocker priority.

1. **[DONE — Stage 2] Point-in-time `08:45 ET` Pre-Market Snapshots & 5-Day Regime Analogs**
   - Implemented in `src/market_prob_lean/analogs.py` and `src/market_prob_lean/premarket.py`, verified by 16 unit/integration tests and audited on `2015–2026` daily / `2021–2026` minute datasets via Lean 4 (`docs/EMPIRICAL_FINDINGS.md`).

2. **[DONE — Stage 3 (Daily Core)] Live Daily Lean-Gated Inference (`live.py` / `mpl predict-daily`)**
   - Implemented in `src/market_prob_lean/live.py` and `cli.py`: emits daily Lean-4-gated regime risk probabilities (`spy_down_tail_1pct`, `spy_abs_5d_gt_2pct`) strictly from bars `< cutoff_date` with automatic abstention if calibration or skill E-values drift outside `VERIFIED_EDGE_99`/`VERIFIED_EDGE_95`.

3. **[OPEN] Stage 3b — Live `< 08:45 ET` Pre-Market Quote Integration**
   - *Status:* Unblocked empirically (`docs/EMPIRICAL_FINDINGS.md`: `c2c` gap conditioning & `|O→C| > 1%` volatility); awaits a reliable live `< 08:45 ET` quote feed for `SPY`, `QQQ`, `IWM`, `XLK`, `XLF`, `XLE`, `EWG`.
   - *Resumes when:* A live pre-market quote provider is connected to the daily pre-stage pipeline.

4. **[OPEN] Stage 4 — GitHub Release Hygiene & CI Workflow**
   - *Status:* Blocked on Peter's decision to publish the repository to GitHub.
   - *Why it matters:* Adding a GitHub Actions workflow (`lake build --wfail`, `lake env lean AxiomCheck.lean`, `pytest`, `ruff`) and a compact public sample CSV fixture keeps external CI reproducible without private market databases.
   - *Resumes when:* Public repository creation and CI setup are requested.
