"""Integration tests exercising the compiled Lean 4 `market-prob-verify` executable."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from market_prob_lean.lean_bridge import (
    AuditRecord,
    verifier_binary,
    verify_with_lean,
    write_audit_tsv,
)


def _dates(n: int) -> list[str]:
    start = dt.date(2026, 1, 1)
    return [(start + dt.timedelta(days=i)).isoformat() for i in range(n)]


def test_lean_verifies_calibrated_edge(tmp_path: Path) -> None:
    assert verifier_binary().is_file(), "Build Lean binary first via `mpl build-lean`"
    # 160 days in 10-day blocks where p=0.8 has 8/10 positives and p=0.2 has 2/10 positives
    ds = _dates(160)
    records: list[AuditRecord] = []
    for i, d in enumerate(ds):
        block_pos = i % 10
        if (i // 10) % 2 == 0:
            p = 0.8
            y = block_pos < 8
        else:
            p = 0.2
            y = block_pos < 2
        records.append(AuditRecord(date=d, pred=p, baseline=0.5, outcome=y))

    tsv = write_audit_tsv(records, tmp_path / "edge.tsv")
    verdict = verify_with_lean(tsv)
    assert verdict["n"] == 160
    assert verdict["verdict"] == "VERIFIED_EDGE_99"
    assert verdict["skill_e_max"] >= 100.0
    assert verdict["cal_e_max"] < 20.0
    assert verdict["brier_skill_score"] > 0.3


def test_lean_reports_no_edge_on_coin_flip(tmp_path: Path) -> None:
    ds = _dates(120)
    records = [
        AuditRecord(date=d, pred=0.51 if i % 2 == 0 else 0.49, baseline=0.5, outcome=(i % 2 == 0))
        for i, d in enumerate(ds)
    ]
    tsv = write_audit_tsv(records, tmp_path / "noise.tsv")
    verdict = verify_with_lean(tsv)
    assert verdict["verdict"] == "NO_EDGE_PROVEN"
    assert verdict["skill_e_max"] < 20.0
    assert verdict["cal_e_max"] < 20.0


def test_lean_flags_systematically_biased_forecasts(tmp_path: Path) -> None:
    ds = _dates(120)
    # Outcomes are 50% positive, but forecasts claim 85% every single day
    records = [
        AuditRecord(date=d, pred=0.85, baseline=0.5, outcome=(i % 2 == 0))
        for i, d in enumerate(ds)
    ]
    tsv = write_audit_tsv(records, tmp_path / "miscal.tsv")
    verdict = verify_with_lean(tsv)
    assert "MISCALIBRATED" in verdict["verdict"]
    assert verdict["cal_e_max"] >= 20.0


def test_lean_rejects_non_monotonic_dates_and_bad_probs(tmp_path: Path) -> None:
    bad_dates = tmp_path / "bad_dates.tsv"
    bad_dates.write_text(
        "date\tpred_num\tpred_den\tbase_num\tbase_den\toutcome\n"
        "2026-01-05\t1\t2\t1\t2\t1\n"
        "2026-01-05\t1\t2\t1\t2\t0\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        verify_with_lean(bad_dates)

    bad_prob = tmp_path / "bad_prob.tsv"
    bad_prob.write_text(
        "date\tpred_num\tpred_den\tbase_num\tbase_den\toutcome\n"
        "2026-01-05\t11\t10\t1\t2\t1\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        verify_with_lean(bad_prob)
