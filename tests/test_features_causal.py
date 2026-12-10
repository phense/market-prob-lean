"""Lookahead regression tests for causal feature construction."""

from __future__ import annotations

import datetime as dt

import numpy as np

from market_prob_lean.data import (
    DEFAULT_SYMBOLS,
    EQUITY_CORE_SYMBOLS,
    BarSeries,
    MarketPanel,
    align_series,
)
from market_prob_lean.features import MIN_HISTORY_BARS, build_causal_features


def _make_panel(symbols: tuple[str, ...], n_days: int = 80, seed: int = 42) -> MarketPanel:
    rng = np.random.default_rng(seed)
    start = dt.date(2025, 1, 2)
    dates = tuple((start + dt.timedelta(days=i)).isoformat() for i in range(n_days))
    series_map: dict[str, BarSeries] = {}
    for sym in symbols:
        if sym == "^VIX":
            close = 18.0 + np.cumsum(rng.normal(0.0, 0.5, size=n_days))
            close = np.clip(close, 10.0, 80.0)
        elif sym == "^VIX3M":
            close = 20.0 + np.cumsum(rng.normal(0.0, 0.3, size=n_days))
            close = np.clip(close, 12.0, 75.0)
        else:
            rets = rng.normal(0.0005, 0.01, size=n_days)
            close = 100.0 * np.exp(np.cumsum(rets))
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
    req = tuple(s for s in EQUITY_CORE_SYMBOLS if s in symbols)
    return align_series(series_map, required=req)


def test_causal_features_invariant_to_future_mutation() -> None:
    panel = _make_panel(DEFAULT_SYMBOLS, n_days=80)
    baseline = build_causal_features(panel)

    assert not baseline.valid_mask[:MIN_HISTORY_BARS].any()
    assert baseline.valid_mask[MIN_HISTORY_BARS:].all()

    t_check = 45
    mut_closes = {sym: arr.copy() for sym, arr in panel.closes.items()}
    for sym in mut_closes:
        mut_closes[sym][t_check:] = mut_closes[sym][t_check:] * 10.0 + 500.0

    mutated_panel = MarketPanel(
        dates=panel.dates,
        closes=mut_closes,
        opens=panel.opens,
        highs=panel.highs,
        lows=panel.lows,
        volumes=panel.volumes,
        sources=panel.sources,
    )
    mutated_features = build_causal_features(mutated_panel)

    np.testing.assert_array_equal(
        baseline.values[t_check],
        mutated_features.values[t_check],
    )
    # Earlier rows must also match identically
    np.testing.assert_array_equal(
        baseline.values[MIN_HISTORY_BARS : t_check + 1],
        mutated_features.values[MIN_HISTORY_BARS : t_check + 1],
    )


def test_causal_features_without_vix_fallback() -> None:
    panel = _make_panel(EQUITY_CORE_SYMBOLS, n_days=50)
    feats = build_causal_features(panel)
    assert feats.valid_mask[MIN_HISTORY_BARS:].all()
    assert not np.isnan(feats.values[MIN_HISTORY_BARS:]).any()
