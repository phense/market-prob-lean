"""Tests for 5-day regime analog matching, non-overlap spacing, and causal recalibration."""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

import numpy as np

from market_prob_lean.analogs import (
    MIN_REGIME_5D_BARS,
    RegimeAnalogModel,
    build_regime_5d_matrix,
    select_nonoverlap_analogs,
)
from market_prob_lean.data import DEFAULT_SYMBOLS, BarSeries, MarketPanel, align_series
from market_prob_lean.pipeline import AnalogAuditConfig, run_analog_audit


def _build_panel(n_days: int = 60, seed: int = 42) -> MarketPanel:
    rng = np.random.default_rng(seed)
    start = dt.date(2025, 1, 2)
    dates = tuple((start + dt.timedelta(days=i)).isoformat() for i in range(n_days))
    series_map: dict[str, BarSeries] = {}
    for sym in DEFAULT_SYMBOLS:
        if sym == "^VIX":
            close = np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.5, size=n_days)), 10.0, 80.0)
        elif sym == "^VIX3M":
            close = np.clip(20.0 + np.cumsum(rng.normal(0.0, 0.3, size=n_days)), 12.0, 75.0)
        else:
            close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=n_days)))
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
    return align_series(series_map, required=("SPY", "QQQ", "IWM"))


def _write_csv_dir(csv_dir: Path, n_days: int = 340) -> None:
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


def test_regime_5d_matrix_invariant_to_future_mutation() -> None:
    panel = _build_panel(n_days=60)
    baseline = build_regime_5d_matrix(panel)
    assert not baseline.valid_mask[:MIN_REGIME_5D_BARS].any()
    assert baseline.valid_mask[MIN_REGIME_5D_BARS:].all()

    t_check = 30
    mut_closes = {sym: arr.copy() for sym, arr in panel.closes.items()}
    for sym in mut_closes:
        mut_closes[sym][t_check:] = mut_closes[sym][t_check:] * 5.0 + 100.0

    mutated = MarketPanel(
        dates=panel.dates,
        closes=mut_closes,
        opens=panel.opens,
        highs=panel.highs,
        lows=panel.lows,
        volumes=panel.volumes,
        sources=panel.sources,
    )
    mutated_mat = build_regime_5d_matrix(mutated)
    np.testing.assert_array_equal(baseline.values[t_check], mutated_mat.values[t_check])


def test_select_nonoverlap_analogs_respects_gap() -> None:
    cands = np.arange(10, 40)
    sims = np.linspace(0.5, 0.99, len(cands))
    chosen, chosen_sims = select_nonoverlap_analogs(sims, cands, min_gap=5, top_k=5)
    assert len(chosen) == 5
    assert chosen_sims == sorted(chosen_sims, reverse=True)
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            assert abs(chosen[i] - chosen[j]) >= 5


def test_online_recalibration_strictly_causal() -> None:
    rng = np.random.default_rng(11)
    n = 120
    start = dt.date(2025, 1, 1)
    dates = tuple((start + dt.timedelta(days=i)).isoformat() for i in range(n))
    x = rng.normal(0.0, 1.0, size=(n, 7))
    valid = np.ones(n, dtype=bool)
    y_a = rng.random(n) < 0.65
    y_b = y_a.copy()

    # Flip outcomes from t_cut onward: prediction AT t_cut must be identical!
    t_cut = 90
    y_b[t_cut:] = ~y_b[t_cut:]

    model = RegimeAnalogModel(
        min_sim=0.50,
        min_matches=10,
        fallback_top_k=15,
        min_gap=3,
        online_recal=True,
        recal_alpha=0.10,
    )
    eval_idx = np.arange(0, n, dtype=np.intp)
    res_a = model.predict_walk_forward_daily_pool(
        dates=dates,
        daily_features=x,
        daily_valid=valid,
        daily_outcomes=y_a,
        eval_indices=eval_idx,
        min_train_eval=40,
        horizon_days=1,
    )
    res_b = model.predict_walk_forward_daily_pool(
        dates=dates,
        daily_features=x,
        daily_valid=valid,
        daily_outcomes=y_b,
        eval_indices=eval_idx,
        min_train_eval=40,
        horizon_days=1,
    )
    cut_pos = list(res_a.positions).index(t_cut)
    np.testing.assert_array_equal(res_a.preds[: cut_pos + 1], res_b.preds[: cut_pos + 1])


def test_run_analog_audit_end_to_end_csv(tmp_path: Path) -> None:
    csv_dir = tmp_path / "csv"
    out_dir = tmp_path / "analog-out"
    _write_csv_dir(csv_dir, n_days=340)

    summary = run_analog_audit(
        AnalogAuditConfig(
            data_source="csv",
            csv_dir=csv_dir,
            min_sim=0.65,
            min_matches=10,
            fallback_top_k=20,
            min_train_1d=120,
            min_train_5d=25,
            out_dir=out_dir,
        )
    )
    assert summary["num_sessions"] == 340
    assert len(summary["results"]) == 10  # 5 targets * 2 models
    assert len(summary["recent_5d_windows"]) == 6
    assert (out_dir / "analog_audit_summary.json").is_file()
    assert (out_dir / "analog_audit_summary.md").is_file()
