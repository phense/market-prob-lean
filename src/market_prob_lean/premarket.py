"""Point-in-time pre-market (08:45 ET) snapshot extractor and scenario feature builder."""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from market_prob_lean.analogs import REGIME_7D_NAMES, build_regime_5d_matrix
from market_prob_lean.data import MarketPanel
from market_prob_lean.features import CORE_SECTORS

PREMARKET_SYMBOLS: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "XLB",
    "XLE",
    "XLF",
    "XLI",
    "XLK",
    "XLP",
    "XLU",
    "XLV",
    "XLY",
    "EWG",
)

PREMARKET_FEATURE_NAMES: tuple[str, ...] = (
    "spy_pre_gap",
    "qqq_minus_spy_pre_gap",
    "iwm_minus_spy_pre_gap",
    "sector_pre_breadth",
    "sector_pre_dispersion",
    "ewg_pre_gap",
)

SCENARIO_13D_NAMES: tuple[str, ...] = REGIME_7D_NAMES + PREMARKET_FEATURE_NAMES
LIQUID_SECTOR_TARGETS: tuple[str, ...] = ("XLK", "XLF", "XLE")
_TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2}$")


@dataclass(frozen=True)
class PremarketBar:
    """Point-in-time pre-market snapshot paired with same-day RTH outcomes."""

    date: str
    symbol: str
    prev_rth_close_adj: float
    pre_close: float
    pre_gap: float
    rth_open: float
    rth_close: float
    split_factor: float


@dataclass(frozen=True)
class PremarketPanel:
    """Collection of pre-market snapshots keyed by symbol and date."""

    dates: tuple[str, ...]
    bars: dict[str, dict[str, PremarketBar]]


@dataclass(frozen=True)
class PremarketFeatureSet:
    """Aligned feature matrix for pre-market / scenario evaluation."""

    dates: tuple[str, ...]
    feature_names: tuple[str, ...]
    values: np.ndarray


@dataclass(frozen=True)
class PremarketTarget:
    """Binary target aligned to `PremarketFeatureSet.dates` with per-row validity mask."""

    name: str
    description: str
    valid_mask: np.ndarray
    outcomes: np.ndarray


def causal_split_factor(prev_close: float, pre_close: float) -> float:
    """Detect common forward/reverse overnight splits strictly from pre-market vs prev close."""
    if not (math.isfinite(prev_close) and math.isfinite(pre_close)):
        return 1.0
    if prev_close <= 0.0 or pre_close <= 0.0:
        return 1.0

    ratio = prev_close / pre_close
    for k in (2, 3, 4, 5, 10):
        if abs(ratio / float(k) - 1.0) <= 0.15:
            return float(k)

    rev_ratio = pre_close / prev_close
    for k in (2, 3, 4, 5, 10):
        if abs(rev_ratio / float(k) - 1.0) <= 0.15:
            return 1.0 / float(k)

    return 1.0


def _build_panel_from_raw_rows(
    grouped: dict[str, list[tuple[str, float, float, float]]],
) -> PremarketPanel:
    bars: dict[str, dict[str, PremarketBar]] = {}
    all_dates: set[str] = set()

    for sym, sym_rows in grouped.items():
        sym_rows.sort(key=lambda x: x[0])
        sym_map: dict[str, PremarketBar] = {}
        prev_rth_close: float | None = None

        for d, pre_c, rth_o, rth_c in sym_rows:
            if prev_rth_close is not None and prev_rth_close > 0.0:
                if math.isfinite(pre_c) and pre_c > 0.0:
                    sf = causal_split_factor(prev_rth_close, pre_c)
                    prev_adj = prev_rth_close / sf
                    pre_gap = pre_c / prev_adj - 1.0
                else:
                    sf = causal_split_factor(prev_rth_close, rth_o)
                    prev_adj = prev_rth_close / sf
                    pre_gap = math.nan

                sym_map[d] = PremarketBar(
                    date=d,
                    symbol=sym,
                    prev_rth_close_adj=prev_adj,
                    pre_close=pre_c,
                    pre_gap=pre_gap,
                    rth_open=rth_o,
                    rth_close=rth_c,
                    split_factor=sf,
                )
                all_dates.add(d)
            prev_rth_close = rth_c

        bars[sym] = sym_map

    return PremarketPanel(dates=tuple(sorted(all_dates)), bars=bars)


def save_premarket_csv(panel: PremarketPanel, out_csv: Path) -> Path:
    """Persist extracted pre-market snapshots to a portable CSV file."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "date",
                "symbol",
                "prev_rth_close_adj",
                "pre_close",
                "pre_gap",
                "rth_open",
                "rth_close",
                "split_factor",
            ]
        )
        for sym in sorted(panel.bars.keys()):
            for d in sorted(panel.bars[sym].keys()):
                b = panel.bars[sym][d]
                pre_str = f"{b.pre_close:.6f}" if math.isfinite(b.pre_close) else ""
                gap_str = f"{b.pre_gap:.8f}" if math.isfinite(b.pre_gap) else ""
                writer.writerow(
                    [
                        b.date,
                        b.symbol,
                        f"{b.prev_rth_close_adj:.6f}",
                        pre_str,
                        gap_str,
                        f"{b.rth_open:.6f}",
                        f"{b.rth_close:.6f}",
                        f"{b.split_factor:.6f}",
                    ]
                )
    return out_csv


def load_premarket_csv(csv_path: Path) -> PremarketPanel:
    """Load pre-market snapshots from a CSV produced by `save_premarket_csv`."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Pre-market CSV not found: {csv_path}")

    bars: dict[str, dict[str, PremarketBar]] = {}
    all_dates: set[str] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            d = row["date"].strip()
            sym = row["symbol"].strip()
            pre_raw = row["pre_close"].strip()
            gap_raw = row["pre_gap"].strip()
            bar = PremarketBar(
                date=d,
                symbol=sym,
                prev_rth_close_adj=float(row["prev_rth_close_adj"]),
                pre_close=float(pre_raw) if pre_raw else math.nan,
                pre_gap=float(gap_raw) if gap_raw else math.nan,
                rth_open=float(row["rth_open"]),
                rth_close=float(row["rth_close"]),
                split_factor=float(row["split_factor"]),
            )
            bars.setdefault(sym, {})[d] = bar
            all_dates.add(d)

    return PremarketPanel(dates=tuple(sorted(all_dates)), bars=bars)


def extract_premarket_from_parquet(
    parquet_dir: Path,
    cutoff_et: str = "08:45:00",
    symbols: tuple[str, ...] = PREMARKET_SYMBOLS,
    out_csv: Path | None = None,
    threads: int = 4,
) -> PremarketPanel:
    """Extract strict `< cutoff_et` pre-market snapshots from Hive-partitioned minute Parquets."""
    parquet_dir = Path(parquet_dir)
    if not parquet_dir.is_dir():
        raise FileNotFoundError(f"Minute Parquet directory not found: {parquet_dir}")
    if not _TIME_RE.match(cutoff_et):
        raise ValueError(f"cutoff_et must match HH:MM:SS, got '{cutoff_et}'")

    glob_pat = str(parquet_dir / "date=*" / "*.parquet")
    sym_literals = ", ".join(f"'{s}'" for s in symbols)
    con = duckdb.connect()
    try:
        con.execute(f"SET threads={int(threads)}")
        rows = con.execute(
            f"""
            WITH base AS (
                SELECT
                    CAST(date AS VARCHAR) AS session_date,
                    ticker,
                    arg_max(c, ts) FILTER (
                        WHERE CAST(ts AT TIME ZONE 'America/New_York' AS TIME)
                              < CAST(? AS TIME)
                    ) AS pre_close,
                    arg_min(o, ts) FILTER (
                        WHERE CAST(ts AT TIME ZONE 'America/New_York' AS TIME) >= TIME '09:30:00'
                          AND CAST(ts AT TIME ZONE 'America/New_York' AS TIME) < TIME '16:00:00'
                    ) AS rth_open,
                    arg_max(c, ts) FILTER (
                        WHERE CAST(ts AT TIME ZONE 'America/New_York' AS TIME) >= TIME '09:30:00'
                          AND CAST(ts AT TIME ZONE 'America/New_York' AS TIME) < TIME '16:00:00'
                    ) AS rth_close
                FROM read_parquet(?, hive_partitioning=true)
                WHERE ticker IN ({sym_literals})
                GROUP BY date, ticker
            )
            SELECT session_date, ticker, pre_close, rth_open, rth_close
            FROM base
            WHERE rth_open IS NOT NULL AND rth_close IS NOT NULL
            ORDER BY ticker, session_date
            """,
            [cutoff_et, glob_pat],
        ).fetchall()
    finally:
        con.close()

    grouped: dict[str, list[tuple[str, float, float, float]]] = {}
    for session_date, ticker, pre_c, rth_o, rth_c in rows:
        pre_val = float(pre_c) if pre_c is not None else math.nan
        grouped.setdefault(str(ticker), []).append(
            (str(session_date), pre_val, float(rth_o), float(rth_c))
        )

    panel = _build_panel_from_raw_rows(grouped)
    if out_csv is not None:
        save_premarket_csv(panel, out_csv)
    return panel


def build_premarket_features(
    panel: MarketPanel,
    premarket: PremarketPanel,
    include_regime: bool = True,
) -> PremarketFeatureSet:
    """Align 5-day causal daily regimes with same-day `< 08:45 ET` pre-market snapshots."""
    regime_mat = build_regime_5d_matrix(panel)
    panel_idx = {d: i for i, d in enumerate(panel.dates)}

    spy_bars = premarket.bars.get("SPY", {})
    qqq_bars = premarket.bars.get("QQQ", {})
    iwm_bars = premarket.bars.get("IWM", {})
    ewg_bars = premarket.bars.get("EWG", {})

    aligned_dates: list[str] = []
    rows: list[np.ndarray] = []

    for d in premarket.dates:
        idx = panel_idx.get(d)
        if idx is None or not bool(regime_mat.valid_mask[idx]):
            continue
        sb = spy_bars.get(d)
        qb = qqq_bars.get(d)
        ib = iwm_bars.get(d)
        if sb is None or qb is None or ib is None:
            continue
        if not (
            math.isfinite(sb.pre_gap)
            and math.isfinite(qb.pre_gap)
            and math.isfinite(ib.pre_gap)
        ):
            continue

        sec_gaps = []
        for sec in CORE_SECTORS:
            sec_bar = premarket.bars.get(sec, {}).get(d)
            if sec_bar is not None and math.isfinite(sec_bar.pre_gap):
                sec_gaps.append(sec_bar.pre_gap)

        if sec_gaps:
            sec_arr = np.array(sec_gaps, dtype=np.float64)
            sec_breadth = float(np.mean(sec_arr > 0.0))
            sec_disp = float(np.std(sec_arr, ddof=0))
        else:
            sec_breadth = 0.5
            sec_disp = 0.0

        eb = ewg_bars.get(d)
        ewg_gap = eb.pre_gap if (eb is not None and math.isfinite(eb.pre_gap)) else 0.0

        pre_vec = np.array(
            [
                sb.pre_gap,
                qb.pre_gap - sb.pre_gap,
                ib.pre_gap - sb.pre_gap,
                sec_breadth,
                sec_disp,
                ewg_gap,
            ],
            dtype=np.float64,
        )
        feat_vec = np.concatenate([regime_mat.values[idx], pre_vec]) if include_regime else pre_vec
        aligned_dates.append(d)
        rows.append(feat_vec)

    if not rows:
        raise ValueError("No aligned trading dates with valid regime and pre-market bars")

    names = SCENARIO_13D_NAMES if include_regime else PREMARKET_FEATURE_NAMES
    return PremarketFeatureSet(
        dates=tuple(aligned_dates),
        feature_names=names,
        values=np.stack(rows, axis=0),
    )


def build_premarket_targets(
    premarket: PremarketPanel,
    aligned_dates: tuple[str, ...],
    scope: str = "all",
) -> list[PremarketTarget]:
    """Build close-to-close, post-08:45, open-to-close, and tail targets on aligned dates."""
    if scope not in {"core", "all"}:
        raise ValueError(f"Unknown scope '{scope}' (expected 'core' or 'all')")

    n = len(aligned_dates)
    spy_bars = premarket.bars["SPY"]

    c2c_ret = np.array(
        [spy_bars[d].rth_close / spy_bars[d].prev_rth_close_adj - 1.0 for d in aligned_dates],
        dtype=np.float64,
    )
    post0845_ret = np.array(
        [spy_bars[d].rth_close / spy_bars[d].pre_close - 1.0 for d in aligned_dates],
        dtype=np.float64,
    )
    o2c_ret = np.array(
        [spy_bars[d].rth_close / spy_bars[d].rth_open - 1.0 for d in aligned_dates],
        dtype=np.float64,
    )
    all_valid = np.ones(n, dtype=bool)

    targets: list[PremarketTarget] = [
        PremarketTarget(
            name="spy_c2c_up_at_0845",
            description="SPY close-to-close > 0 given 08:45 ET pre-market",
            valid_mask=all_valid,
            outcomes=(c2c_ret > 0.0),
        ),
        PremarketTarget(
            name="spy_0845_to_close_up",
            description="SPY RTH close > 08:45 ET pre-market price (continuation vs fade)",
            valid_mask=all_valid,
            outcomes=(post0845_ret > 0.0),
        ),
        PremarketTarget(
            name="spy_o2c_up_at_0845",
            description="SPY regular session close > RTH open",
            valid_mask=all_valid,
            outcomes=(o2c_ret > 0.0),
        ),
        PremarketTarget(
            name="spy_c2c_abs_1pct_at_0845",
            description="SPY |close-to-close| > 1.0% given 08:45 ET pre-market",
            valid_mask=all_valid,
            outcomes=(np.abs(c2c_ret) > 0.01),
        ),
        PremarketTarget(
            name="spy_o2c_abs_1pct_at_0845",
            description="SPY |RTH open-to-close| > 1.0% given 08:45 ET pre-market",
            valid_mask=all_valid,
            outcomes=(np.abs(o2c_ret) > 0.01),
        ),
        PremarketTarget(
            name="spy_c2c_down_1pct_at_0845",
            description="SPY close-to-close < -1.0% given 08:45 ET pre-market",
            valid_mask=all_valid,
            outcomes=(c2c_ret < -0.01),
        ),
        PremarketTarget(
            name="spy_o2c_down_1pct_at_0845",
            description="SPY RTH open-to-close < -1.0% given 08:45 ET pre-market",
            valid_mask=all_valid,
            outcomes=(o2c_ret < -0.01),
        ),
    ]

    if scope == "all":
        for sec in LIQUID_SECTOR_TARGETS:
            sec_map = premarket.bars.get(sec, {})
            if not sec_map:
                continue
            valid_c2c = np.zeros(n, dtype=bool)
            out_c2c = np.zeros(n, dtype=bool)
            valid_cont = np.zeros(n, dtype=bool)
            out_cont = np.zeros(n, dtype=bool)
            for i, d in enumerate(aligned_dates):
                sb = sec_map.get(d)
                if sb is None:
                    continue
                valid_c2c[i] = True
                out_c2c[i] = sb.rth_close > sb.prev_rth_close_adj
                if math.isfinite(sb.pre_close) and sb.pre_close > 0.0:
                    valid_cont[i] = True
                    out_cont[i] = sb.rth_close > sb.pre_close

            if int(np.sum(valid_c2c)) > 0:
                targets.append(
                    PremarketTarget(
                        name=f"{sec.lower()}_c2c_up_at_0845",
                        description=f"{sec} close-to-close > 0 given 08:45 ET pre-market",
                        valid_mask=valid_c2c,
                        outcomes=out_c2c,
                    )
                )
            if int(np.sum(valid_cont)) > 0:
                targets.append(
                    PremarketTarget(
                        name=f"{sec.lower()}_0845_to_close_up",
                        description=f"{sec} RTH close > 08:45 ET pre-market price",
                        valid_mask=valid_cont,
                        outcomes=out_cont,
                    )
                )

    return targets
