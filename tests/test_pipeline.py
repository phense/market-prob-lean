"""End-to-end pipeline smoke test using synthetic CSV files and Lean 4 auditing."""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

import numpy as np

from market_prob_lean.data import DEFAULT_SYMBOLS
from market_prob_lean.pipeline import AuditConfig, run_audit


def _write_synthetic_csv_dir(csv_dir: Path, n_days: int = 340) -> None:
    rng = np.random.default_rng(123)
    csv_dir.mkdir(parents=True, exist_ok=True)
    start = dt.date(2024, 1, 2)
    dates = [(start + dt.timedelta(days=i)).isoformat() for i in range(n_days)]

    for sym in DEFAULT_SYMBOLS:
        if sym == "^VIX":
            close = np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.6, size=n_days)), 11.0, 60.0)
        elif sym == "^VIX3M":
            close = np.clip(20.0 + np.cumsum(rng.normal(0.0, 0.3, size=n_days)), 13.0, 55.0)
        else:
            close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, size=n_days)))

        path = csv_dir / f"{sym}.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["date", "open", "high", "low", "close", "volume"])
            for d, c in zip(dates, close, strict=True):
                writer.writerow(
                    [d, f"{c:.4f}", f"{c * 1.005:.4f}", f"{c * 0.995:.4f}", f"{c:.4f}", "1000000"]
                )


def test_end_to_end_csv_audit(tmp_path: Path) -> None:
    csv_dir = tmp_path / "csv"
    out_dir = tmp_path / "reports"
    _write_synthetic_csv_dir(csv_dir, n_days=340)

    cfg = AuditConfig(
        data_source="csv",
        csv_dir=csv_dir,
        models=("analog_knn", "logistic"),
        targets_scope="core",
        min_train_1d=150,
        min_train_5d=30,
        out_dir=out_dir,
    )
    summary = run_audit(cfg)

    assert summary["num_sessions"] == 340
    assert len(summary["results"]) == 8  # 4 core targets * 2 models
    assert (out_dir / "audit_summary.json").is_file()
    assert (out_dir / "audit_summary.md").is_file()

    targets_seen = {r["target"] for r in summary["results"]}
    assert targets_seen == {
        "spy_up_1d",
        "spy_abs_move_1pct",
        "spy_down_tail_1pct",
        "spy_up_5d_nonoverlap",
    }
    for row in summary["results"]:
        assert row["verdict"] in {
            "VERIFIED_EDGE_99",
            "VERIFIED_EDGE_95",
            "EDGE_BUT_MISCALIBRATED",
            "MISCALIBRATED_NO_EDGE",
            "NO_EDGE_PROVEN",
        }
        assert (out_dir / "tsv" / row["tsv_file"]).is_file()
