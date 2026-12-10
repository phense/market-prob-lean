"""Target definitions aligned cleanly with causal feature indices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from market_prob_lean.data import MarketPanel
from market_prob_lean.features import CORE_SECTORS, MIN_HISTORY_BARS


@dataclass(frozen=True)
class TargetSeries:
    """Binary classification target evaluated strictly at `eval_indices`."""

    name: str
    description: str
    horizon_days: int
    eval_indices: np.ndarray
    dates: tuple[str, ...]
    outcomes: np.ndarray


def _one_day_indices(n_dates: int) -> np.ndarray:
    return np.arange(MIN_HISTORY_BARS, n_dates, dtype=np.intp)


def _five_day_nonoverlap_indices(n_dates: int) -> np.ndarray:
    return np.arange(MIN_HISTORY_BARS, n_dates - 4, 5, dtype=np.intp)


def build_targets(panel: MarketPanel, scope: str = "all") -> list[TargetSeries]:
    """Build 1-day and non-overlapping 5-day binary targets from `MarketPanel`."""
    if scope not in {"core", "all"}:
        raise ValueError(f"Unknown target scope '{scope}' (expected 'core' or 'all')")

    n_dates = len(panel.dates)
    idx_1d = _one_day_indices(n_dates)
    idx_5d = _five_day_nonoverlap_indices(n_dates)

    spy = panel.close_array("SPY")
    spy_ret_1d = spy[idx_1d] / spy[idx_1d - 1] - 1.0
    spy_ret_5d = spy[idx_5d + 4] / spy[idx_5d - 1] - 1.0

    targets: list[TargetSeries] = [
        TargetSeries(
            name="spy_up_1d",
            description="SPY 1-day close-to-close return > 0",
            horizon_days=1,
            eval_indices=idx_1d,
            dates=tuple(panel.dates[i] for i in idx_1d),
            outcomes=(spy_ret_1d > 0.0),
        ),
        TargetSeries(
            name="spy_abs_move_1pct",
            description="SPY 1-day absolute return > 1.0% (volatility / move regime)",
            horizon_days=1,
            eval_indices=idx_1d,
            dates=tuple(panel.dates[i] for i in idx_1d),
            outcomes=(np.abs(spy_ret_1d) > 0.01),
        ),
        TargetSeries(
            name="spy_down_tail_1pct",
            description="SPY 1-day return < -1.0% (downside tail risk)",
            horizon_days=1,
            eval_indices=idx_1d,
            dates=tuple(panel.dates[i] for i in idx_1d),
            outcomes=(spy_ret_1d < -0.01),
        ),
        TargetSeries(
            name="spy_up_5d_nonoverlap",
            description="SPY non-overlapping 5-trading-day return > 0",
            horizon_days=5,
            eval_indices=idx_5d,
            dates=tuple(panel.dates[i] for i in idx_5d),
            outcomes=(spy_ret_5d > 0.0),
        ),
    ]

    if scope == "all":
        for sec in CORE_SECTORS:
            if sec not in panel.closes:
                continue
            sec_close = panel.close_array(sec)
            sec_ret_1d = sec_close[idx_1d] / sec_close[idx_1d - 1] - 1.0
            sec_ret_5d = sec_close[idx_5d + 4] / sec_close[idx_5d - 1] - 1.0
            targets.append(
                TargetSeries(
                    name=f"{sec.lower()}_up_1d",
                    description=f"{sec} 1-day close-to-close return > 0",
                    horizon_days=1,
                    eval_indices=idx_1d,
                    dates=tuple(panel.dates[i] for i in idx_1d),
                    outcomes=(sec_ret_1d > 0.0),
                )
            )
            targets.append(
                TargetSeries(
                    name=f"{sec.lower()}_outperform_spy_5d",
                    description=f"{sec} non-overlapping 5-day return > SPY 5-day return",
                    horizon_days=5,
                    eval_indices=idx_5d,
                    dates=tuple(panel.dates[i] for i in idx_5d),
                    outcomes=(sec_ret_5d > spy_ret_5d),
                )
            )

    return targets
