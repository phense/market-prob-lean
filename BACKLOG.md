# Backlog

Open roadmap stages ordered by blocker priority.

1. **[DONE — Stage 2] Point-in-time `08:45 ET` Pre-Market Snapshots & 5-Day Regime Analogs**
   - Implemented in `src/market_prob_lean/analogs.py` and `src/market_prob_lean/premarket.py`, verified by 16 unit/integration tests and audited on `2015–2026` daily / `2021–2026` minute datasets via Lean 4 (`docs/EMPIRICAL_FINDINGS.md`).

2. **[OPEN] Stage 3 — Newsletter Integration (Strictly Gated on `VERIFIED_EDGE_99` Targets)**
   - *Status:* Unblocked empirically (`docs/EMPIRICAL_FINDINGS.md`); awaiting explicit integration decision for the parent briefing pipeline.
   - *Scope:* Only surface Lean-verified outputs (`spy_abs_move_2pct_5d_nonoverlap`, `spy_down_tail_1pct` with `regime_analog_7d_recal`, `spy_o2c_abs_1pct_at_0845`, and `c2c` full-day conditioning at `08:45 ET`) alongside live `cal_e` drift alerts and explicit non-edge disclosures.
   - *Resumes when:* Briefing schema and live data-source hookup (08:45 ET snapshot feed) are approved.

3. **[OPEN] Stage 4 — GitHub Release Hygiene & CI Workflow**
   - *Status:* Blocked on Peter's decision to publish the repository to GitHub.
   - *Why it matters:* Adding a GitHub Actions workflow (`lake build --wfail`, `lake env lean AxiomCheck.lean`, `pytest`, `ruff`) and a compact public sample CSV fixture keeps external CI reproducible without private market databases.
   - *Resumes when:* Public repository creation and CI setup are requested.
