"""Tests for point-in-time 08:45 ET pre-market extraction, split guard, and Lean audit."""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np

from market_prob_lean.data import DEFAULT_SYMBOLS
from market_prob_lean.pipeline import PremarketAuditConfig, run_premarket_audit
from market_prob_lean.premarket import (
    PREMARKET_SYMBOLS,
    _build_panel_from_raw_rows,
    causal_split_factor,
    extract_premarket_from_parquet,
    load_premarket_csv,
    save_premarket_csv,
)

ET = ZoneInfo("America/New_York")


def _write_daily_csv_dir(csv_dir: Path, n_days: int = 300) -> None:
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
        with (csv_dir / f"{sym}.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["date", "open", "high", "low", "close", "volume"])
            for d, c in zip(dates, close, strict=True):
                writer.writerow(
                    [d, f"{c:.4f}", f"{c * 1.01:.4f}", f"{c * 0.99:.4f}", f"{c:.4f}", "1"]
                )


def _write_tiny_minute_parquets(parquet_dir: Path) -> None:
    """Create 2-day Hive-partitioned Parquets with 08:44 vs 08:45 boundary and a 2:1 split."""
    day1 = dt.date(2025, 1, 2)
    day2 = dt.date(2025, 1, 3)

    rows = []
    # Day 1: SPY closes RTH at 100.0; XLK closes RTH at 200.0 (will split 2:1 before Day 2)
    for d, spy_0844, spy_0845, spy_0930, spy_1559, spy_1600, xlk_pre, xlk_open, xlk_close in [
        (day1, 99.1, 99.9, 99.5, 100.0, 100.8, 199.0, 199.5, 200.0),
        (day2, 101.2, 109.9, 102.0, 103.5, 105.0, 100.5, 100.8, 101.0),
    ]:
        for hh, mm, sc, xc in [
            (8, 44, spy_0844, xlk_pre),
            (8, 45, spy_0845, xlk_pre + 5.0),  # Must be EXCLUDED by < 08:45:00
            (9, 30, spy_0930, xlk_open),
            (15, 59, spy_1559, xlk_close),
            (16, 0, spy_1600, xlk_close + 2.0),  # Must be EXCLUDED by < 16:00:00
        ]:
            ts_utc = dt.datetime(d.year, d.month, d.day, hh, mm, tzinfo=ET).astimezone(
                dt.UTC
            )
            rows.append(("SPY", ts_utc, sc, sc, sc, sc, 1000.0, 10, d))
            rows.append(("XLK", ts_utc, xc, xc, xc, xc, 1000.0, 10, d))

    con = duckdb.connect()
    try:
        con.execute(
            """
            CREATE TABLE tmp_bars (
                ticker VARCHAR,
                ts TIMESTAMPTZ,
                o DOUBLE,
                h DOUBLE,
                l DOUBLE,
                c DOUBLE,
                v DOUBLE,
                n INTEGER,
                date DATE
            )
            """
        )
        con.executemany("INSERT INTO tmp_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        for d in (day1, day2):
            part = parquet_dir / f"date={d.isoformat()}"
            part.mkdir(parents=True, exist_ok=True)
            con.execute(
                f"COPY (SELECT * FROM tmp_bars WHERE date = DATE '{d.isoformat()}') "
                f"TO '{part / 'bars.parquet'}' (FORMAT PARQUET)"
            )
    finally:
        con.close()


def test_extract_premarket_strict_cutoff_0845_and_split_guard(tmp_path: Path) -> None:
    parquet_dir = tmp_path / "minute"
    _write_tiny_minute_parquets(parquet_dir)

    csv_out = tmp_path / "premarket.csv"
    pm = extract_premarket_from_parquet(
        parquet_dir=parquet_dir,
        cutoff_et="08:45:00",
        symbols=("SPY", "XLK"),
        out_csv=csv_out,
        threads=1,
    )

    spy_d2 = pm.bars["SPY"]["2025-01-03"]
    # Strictly < 08:45:00 selects 08:44 (101.2), NOT 08:45 (109.9)
    assert spy_d2.pre_close == 101.2
    # RTH open = 09:30 (102.0), RTH close = 15:59 (103.5), NOT 16:00 (105.0)
    assert spy_d2.rth_open == 102.0
    assert spy_d2.rth_close == 103.5
    assert spy_d2.split_factor == 1.0
    assert np.isclose(spy_d2.pre_gap, 0.012)

    # XLK had a 2:1 split overnight between 200.0 -> 100.5 pre-market
    xlk_d2 = pm.bars["XLK"]["2025-01-03"]
    assert xlk_d2.split_factor == 2.0
    assert np.isclose(xlk_d2.prev_rth_close_adj, 100.0)
    assert np.isclose(xlk_d2.pre_gap, 0.005)

    reloaded = load_premarket_csv(csv_out)
    assert reloaded.bars["SPY"]["2025-01-03"].pre_close == 101.2
    assert reloaded.bars["XLK"]["2025-01-03"].split_factor == 2.0


def test_causal_split_factor_forward_reverse_and_normal() -> None:
    assert causal_split_factor(100.0, 102.0) == 1.0
    assert causal_split_factor(100.0, 50.3) == 2.0
    assert causal_split_factor(10.0, 101.0) == 0.1


def test_run_premarket_audit_end_to_end_csv(tmp_path: Path) -> None:
    csv_dir = tmp_path / "daily"
    _write_daily_csv_dir(csv_dir, n_days=300)

    # Build matching synthetic PremarketPanel aligned to daily CSV dates
    rng = np.random.default_rng(99)
    start = dt.date(2024, 1, 2)
    dates = [(start + dt.timedelta(days=i)).isoformat() for i in range(300)]
    raw_grouped: dict[str, list[tuple[str, float, float, float]]] = {}
    for sym in PREMARKET_SYMBOLS:
        c = 100.0
        rows = []
        for d in dates:
            gap = float(rng.normal(0.0, 0.004))
            pre_c = c * (1.0 + gap)
            rth_o = pre_c * (1.0 + float(rng.normal(0.0, 0.001)))
            rth_c = rth_o * (1.0 + float(rng.normal(0.0002, 0.008)))
            rows.append((d, pre_c, rth_o, rth_c))
            c = rth_c
        raw_grouped[sym] = rows

    pm_panel = _build_panel_from_raw_rows(raw_grouped)
    pm_csv = tmp_path / "pm.csv"
    save_premarket_csv(pm_panel, pm_csv)

    out_dir = tmp_path / "premarket-out"
    summary = run_premarket_audit(
        PremarketAuditConfig(
            data_source="csv",
            csv_dir=csv_dir,
            premarket_csv=pm_csv,
            targets_scope="core",
            min_train=120,
            out_dir=out_dir,
        )
    )
    assert len(summary["results"]) == 21  # 7 core premarket targets * 3 models
    assert (out_dir / "premarket_audit_summary.json").is_file()
    assert (out_dir / "premarket_audit_summary.md").is_file()
