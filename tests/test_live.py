"""Offline tests for live Lean-gated daily 5-day regime inference."""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

from market_prob_lean.cli import main as cli_main
from market_prob_lean.data import BarSeries, MarketPanel, align_series
from market_prob_lean.features import CORE_SECTORS
from market_prob_lean.live import (
    BASE_LIVE_SYMBOLS,
    LIVE_REGIME_SYMBOLS,
    PUBLISHABLE_VERDICTS,
    load_live_panel,
    predict_daily_verified,
    slice_panel_before,
)


def _make_clustered_panel(
    n_days: int = 600, *, include_sectors: bool = True, seed: int = 7
) -> MarketPanel:
    rng = np.random.default_rng(seed)
    start = dt.date(2024, 1, 2)
    dates = tuple((start + dt.timedelta(days=i)).isoformat() for i in range(n_days))

    # Alternating calm and stressed volatility regimes so regime analogs carry real signal
    spy_rets = np.empty(n_days, dtype=np.float64)
    vix = np.empty(n_days, dtype=np.float64)
    vix3m = np.empty(n_days, dtype=np.float64)
    for t in range(n_days):
        stressed = (t // 25) % 2 == 1
        sigma = 0.022 if stressed else 0.004
        spy_rets[t] = rng.normal(-0.002 if stressed else 0.0005, sigma)
        vix[t] = np.clip((30.0 if stressed else 14.0) + rng.normal(0.0, 1.0), 10.0, 65.0)
        vix3m[t] = np.clip((26.0 if stressed else 17.0) + rng.normal(0.0, 0.5), 11.0, 55.0)

    spy_close = 100.0 * np.exp(np.cumsum(spy_rets))
    series_map: dict[str, BarSeries] = {}

    syms = LIVE_REGIME_SYMBOLS if include_sectors else BASE_LIVE_SYMBOLS
    for sym in syms:
        if sym == "SPY":
            close = spy_close
        elif sym == "^VIX":
            close = vix
        elif sym == "^VIX3M":
            close = vix3m
        else:
            noise = rng.normal(0.0, 0.004, size=n_days)
            close = 100.0 * np.exp(np.cumsum(spy_rets * 0.9 + noise))
        series_map[sym] = BarSeries(
            symbol=sym,
            source="test",
            dates=dates,
            open=close.copy(),
            high=close * 1.01,
            low=close * 0.99,
            close=close,
            volume=np.full(n_days, 1_000_000.0),
        )

    return align_series(series_map, required=syms)


def _write_live_csv_dir(csv_dir: Path, panel: MarketPanel) -> None:
    csv_dir.mkdir(parents=True, exist_ok=True)
    for sym, close in panel.closes.items():
        with (csv_dir / f"{sym}.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["date", "open", "high", "low", "close", "volume"])
            for d, c in zip(panel.dates, close, strict=True):
                row = [d, f"{c:.4f}", f"{c * 1.01:.4f}", f"{c * 0.99:.4f}", f"{c:.4f}", "1000"]
                writer.writerow(row)


def test_slice_panel_before_strictly_excludes_cutoff_and_future() -> None:
    panel = _make_clustered_panel(100)
    cutoff = panel.dates[60]
    sliced = slice_panel_before(panel, cutoff)
    assert sliced.dates[-1] == panel.dates[59]
    assert all(d < cutoff for d in sliced.dates)
    assert len(sliced.dates) == 60

    with pytest.raises(ValueError, match="No completed sessions"):
        slice_panel_before(panel, panel.dates[0])


def test_predict_daily_verified_7d_gating_and_causality() -> None:
    panel = _make_clustered_panel(620, include_sectors=True)
    cutoff = panel.dates[550]

    res = predict_daily_verified(panel, cutoff_date=cutoff, min_train_1d=120, min_train_5d=30)
    assert res["schema_version"] == 1
    assert res["briefing_date"] == cutoff
    assert res["as_of"] == panel.dates[549]
    assert res["feature_dim"] == 7
    assert res["regime_snapshot"]["sector_breadth_5d"] is not None
    assert [t["name"] for t in res["targets"]] == ["spy_down_tail_1pct", "spy_abs_5d_gt_2pct"]

    for tgt in res["targets"]:
        verdict = tgt["lean_audit"]["verdict"]
        assert tgt["publishable"] == (verdict in PUBLISHABLE_VERDICTS)
        if tgt["publishable"]:
            assert tgt["abstain_reason"] is None
        else:
            assert tgt["abstain_reason"] == f"lean_gate:{verdict}"
        assert 0.01 <= tgt["live_prob"] <= 0.99
        assert all(a["date"] < cutoff for a in tgt["top_analogs"])

    # Invariance check: mutate all bars >= cutoff -> identical output
    mut_closes = {sym: arr.copy() for sym, arr in panel.closes.items()}
    for sym in mut_closes:
        mut_closes[sym][550:] *= 3.0
    mutated = MarketPanel(
        dates=panel.dates,
        closes=mut_closes,
        opens=panel.opens,
        highs=panel.highs,
        lows=panel.lows,
        volumes=panel.volumes,
        sources=panel.sources,
    )
    res_mut = predict_daily_verified(mutated, cutoff_date=cutoff, min_train_1d=120, min_train_5d=30)
    assert res == res_mut


def test_predict_daily_verified_6d_fallback() -> None:
    panel_6d = _make_clustered_panel(500, include_sectors=False)
    assert all(sec not in panel_6d.closes for sec in CORE_SECTORS)

    res = predict_daily_verified(panel_6d, min_train_1d=120, min_train_5d=30)
    assert res["feature_dim"] == 6
    assert res["regime_snapshot"]["sector_breadth_5d"] is None
    assert len(res["targets"]) == 2
    assert any(t["publishable"] for t in res["targets"])


def test_load_live_panel_csv_and_cli_predict_daily(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    panel = _make_clustered_panel(450, include_sectors=True)
    csv_dir = tmp_path / "csv"
    _write_live_csv_dir(csv_dir, panel)

    cutoff = panel.dates[400]
    loaded = load_live_panel("csv", cutoff_date=cutoff, csv_dir=csv_dir)
    assert loaded.dates[-1] == panel.dates[399]

    out_json = tmp_path / "live_pred.json"
    rc = cli_main(
        [
            "predict-daily",
            "--data-source",
            "csv",
            "--csv-dir",
            str(csv_dir),
            "--cutoff-date",
            cutoff,
            "--output",
            str(out_json),
            "--json",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert captured == written
    assert written["as_of"] == panel.dates[399]
    assert written["feature_dim"] == 7
