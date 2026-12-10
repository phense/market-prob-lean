# Backlog

Open roadmap stages ordered by blocker priority.

1. **[OPEN] Stage 2 — Point-in-time 08:45 ET Pre-Market & London Session Snapshots**
   - *Status:* Not started (blocked on designing a leak-free intraday snapshot extractor from retained minute bars / futures archives).
   - *Why it matters:* Daily EOD bars of European indices (`^FTSE`, `^GDAXI`) close after 08:45 ET and would introduce lookahead bias for a pre-open US newsletter; extracting exact historical 08:45 ET snapshots (US pre-market `SPY`/`QQQ`, overnight futures, and London mid-session) enables fair Lean-verified testing of overnight-to-close and gap-fade probabilities.
   - *Resumes when:* Intraday snapshot alignment spec and read-only loader for minute bars are designed and tested.

2. **[OPEN] Stage 3 — Newsletter Integration (Gated on Lean-Verified Targets)**
   - *Status:* Blocked on Stage 1 empirical audit evidence and Stage 2 intraday features.
   - *Why it matters:* Only forecast targets that achieve `VERIFIED_EDGE_95` or `VERIFIED_EDGE_99` in out-of-sample Lean auditing should surface in an automated market briefing, alongside live confidence intervals and drift monitoring.
   - *Resumes when:* Target selection policy and briefing export schema are finalized for verified targets.

3. **[OPEN] Stage 4 — GitHub Release Hygiene & CI Workflow**
   - *Status:* Blocked on Peter's decision to publish the repository to GitHub.
   - *Why it matters:* Adding a GitHub Actions workflow (`lake build --wfail`, `lake env lean AxiomCheck.lean`, `pytest`, `ruff`) and a public sample CSV fixture keeps external CI reproducible without private market databases.
   - *Resumes when:* Public repository creation and CI setup are requested.
