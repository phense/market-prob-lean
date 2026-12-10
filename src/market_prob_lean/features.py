"""Strictly causal previous-day market feature construction (zero lookahead)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from market_prob_lean.data import MarketPanel

CORE_SECTORS: tuple[str, ...] = (
    "XLB",
    "XLE",
    "XLF",
    "XLI",
    "XLK",
    "XLP",
    "XLU",
    "XLV",
    "XLY",
)

FEATURE_NAMES: tuple[str, ...] = (
    "spy_ret_1d",
    "spy_ret_5d",
    "qqq_minus_spy_1d",
    "iwm_minus_spy_1d",
    "vix_level",
    "vix_chg_1d",
    "vix_term_ratio",
    "sector_breadth_1d",
    "sector_dispersion_1d",
    "spy_rv_5d",
    "spy_rv_20d",
)

MIN_HISTORY_BARS = 21


@dataclass(frozen=True)
class FeatureMatrix:
    """Causal feature matrix aligned 1-to-1 with `panel.dates`."""

    dates: tuple[str, ...]
    feature_names: tuple[str, ...]
    values: np.ndarray
    valid_mask: np.ndarray


def _compute_row_from_prefix(prefix_closes: dict[str, np.ndarray]) -> np.ndarray:
    """Compute one feature row using strictly prefix slices `arr[:t]` (last index = t - 1)."""
    spy = prefix_closes["SPY"]
    if len(spy) < MIN_HISTORY_BARS:
        raise ValueError(f"Need at least {MIN_HISTORY_BARS} historical bars, got {len(spy)}")

    spy_ret_1d = float(spy[-1] / spy[-2] - 1.0)
    spy_ret_5d = float(spy[-1] / spy[-6] - 1.0)

    qqq = prefix_closes["QQQ"]
    qqq_ret_1d = float(qqq[-1] / qqq[-2] - 1.0)
    qqq_minus_spy_1d = qqq_ret_1d - spy_ret_1d

    iwm = prefix_closes["IWM"]
    iwm_ret_1d = float(iwm[-1] / iwm[-2] - 1.0)
    iwm_minus_spy_1d = iwm_ret_1d - spy_ret_1d

    spy_20_rets = spy[-20:] / spy[-21:-1] - 1.0
    spy_5_rets = spy[-5:] / spy[-6:-1] - 1.0
    spy_rv_5d = float(np.std(spy_5_rets, ddof=0))
    spy_rv_20d = float(np.std(spy_20_rets, ddof=0))

    if "^VIX" in prefix_closes:
        vix = prefix_closes["^VIX"]
        vix_level = float(vix[-1])
        vix_chg_1d = float(vix[-1] / vix[-2] - 1.0) if vix[-2] > 0 else 0.0
    else:
        vix_level = spy_rv_20d * math.sqrt(252.0) * 100.0
        vix_chg_1d = 0.0

    if "^VIX" in prefix_closes and "^VIX3M" in prefix_closes:
        vix3m = prefix_closes["^VIX3M"]
        vix_term_ratio = float(vix_level / vix3m[-1]) if vix3m[-1] > 0 else 1.0
    else:
        vix_term_ratio = 1.0

    sector_rets = []
    for sec in CORE_SECTORS:
        if sec in prefix_closes:
            s_arr = prefix_closes[sec]
            sector_rets.append(float(s_arr[-1] / s_arr[-2] - 1.0))
    if not sector_rets:
        raise ValueError("At least one core sector ETF is required for breadth/dispersion")

    sector_arr = np.array(sector_rets, dtype=np.float64)
    sector_breadth_1d = float(np.mean(sector_arr > 0.0))
    sector_dispersion_1d = float(np.std(sector_arr, ddof=0))

    return np.array(
        [
            spy_ret_1d,
            spy_ret_5d,
            qqq_minus_spy_1d,
            iwm_minus_spy_1d,
            vix_level,
            vix_chg_1d,
            vix_term_ratio,
            sector_breadth_1d,
            sector_dispersion_1d,
            spy_rv_5d,
            spy_rv_20d,
        ],
        dtype=np.float64,
    )


def build_causal_features(panel: MarketPanel) -> FeatureMatrix:
    """Build causal feature matrix where row `t` uses strictly indices `< t`."""
    n_dates = len(panel.dates)
    n_feat = len(FEATURE_NAMES)
    values = np.full((n_dates, n_feat), np.nan, dtype=np.float64)
    valid_mask = np.zeros(n_dates, dtype=bool)

    for t in range(MIN_HISTORY_BARS, n_dates):
        # Explicitly slice every array strictly before t so index t is never touched.
        prefix_closes = {sym: arr[:t] for sym, arr in panel.closes.items()}
        values[t] = _compute_row_from_prefix(prefix_closes)
        valid_mask[t] = True

    return FeatureMatrix(
        dates=panel.dates,
        feature_names=FEATURE_NAMES,
        values=values,
        valid_mask=valid_mask,
    )
