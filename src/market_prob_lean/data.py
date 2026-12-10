"""Read-only market data loaders returning a source-coherent aligned MarketPanel."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EQUITY_CORE_SYMBOLS: tuple[str, ...] = (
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
)
VOLATILITY_SYMBOLS: tuple[str, ...] = ("^VIX", "^VIX3M")
DEFAULT_SYMBOLS: tuple[str, ...] = EQUITY_CORE_SYMBOLS + VOLATILITY_SYMBOLS


@dataclass(frozen=True)
class BarSeries:
    """Daily OHLCV arrays for a single symbol and coherent adjustment source."""

    symbol: str
    source: str
    dates: tuple[str, ...]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray


@dataclass(frozen=True)
class MarketPanel:
    """Aligned daily market panel across multiple symbols on a shared sorted calendar."""

    dates: tuple[str, ...]
    closes: dict[str, np.ndarray]
    opens: dict[str, np.ndarray]
    highs: dict[str, np.ndarray]
    lows: dict[str, np.ndarray]
    volumes: dict[str, np.ndarray]
    sources: dict[str, str]

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(self.closes.keys())

    def close_array(self, symbol: str) -> np.ndarray:
        return self.closes[symbol]


def align_series(series_map: dict[str, BarSeries], required: tuple[str, ...]) -> MarketPanel:
    """Align multiple BarSeries on the sorted intersection of their trading dates."""
    missing = [s for s in required if s not in series_map]
    if missing:
        raise ValueError(f"Missing required market series: {missing}")
    if not series_map:
        raise ValueError("Cannot align empty series map")

    date_sets = [set(s.dates) for s in series_map.values()]
    common_dates = tuple(sorted(set.intersection(*date_sets)))
    if not common_dates:
        raise ValueError("No overlapping trading dates across loaded symbols")

    closes: dict[str, np.ndarray] = {}
    opens: dict[str, np.ndarray] = {}
    highs: dict[str, np.ndarray] = {}
    lows: dict[str, np.ndarray] = {}
    volumes: dict[str, np.ndarray] = {}
    sources: dict[str, str] = {}

    for sym, bar_series in series_map.items():
        idx_map = {d: i for i, d in enumerate(bar_series.dates)}
        indices = np.array([idx_map[d] for d in common_dates], dtype=np.intp)
        closes[sym] = bar_series.close[indices]
        opens[sym] = bar_series.open[indices]
        highs[sym] = bar_series.high[indices]
        lows[sym] = bar_series.low[indices]
        volumes[sym] = bar_series.volume[indices]
        sources[sym] = bar_series.source

    return MarketPanel(
        dates=common_dates,
        closes=closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=volumes,
        sources=sources,
    )


def load_csv_dir(
    csv_dir: Path,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    required: tuple[str, ...] = EQUITY_CORE_SYMBOLS,
) -> MarketPanel:
    """Load `<SYMBOL>.csv` files (`date,open,high,low,close,volume`) from a directory."""
    csv_dir = Path(csv_dir)
    if not csv_dir.is_dir():
        raise FileNotFoundError(f"CSV directory does not exist: {csv_dir}")

    series_map: dict[str, BarSeries] = {}
    for sym in symbols:
        candidates = [csv_dir / f"{sym}.csv", csv_dir / f"{sym.lstrip('^')}.csv"]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            continue
        rows: list[tuple[str, float, float, float, float, float]] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                d = (row.get("date") or "").strip()
                c_raw = row.get("close")
                if not d or c_raw is None:
                    continue
                c = float(c_raw)
                o = float(row.get("open") or c)
                h = float(row.get("high") or c)
                l_val = float(row.get("low") or c)
                v = float(row.get("volume") or 0.0)
                rows.append((d, o, h, l_val, c, v))
        if not rows:
            continue
        rows.sort(key=lambda x: x[0])
        # Deduplicate dates preserving latest row if duplicated in CSV
        dedup: dict[str, tuple[float, float, float, float, float]] = {}
        for d, o, h, l_val, c, v in rows:
            dedup[d] = (o, h, l_val, c, v)
        dates = tuple(sorted(dedup.keys()))
        vals = np.array([dedup[d] for d in dates], dtype=np.float64)
        series_map[sym] = BarSeries(
            symbol=sym,
            source="csv",
            dates=dates,
            open=vals[:, 0],
            high=vals[:, 1],
            low=vals[:, 2],
            close=vals[:, 3],
            volume=vals[:, 4],
        )

    return align_series(series_map, required=required)


def _fetch_pg_symbol(
    cur: object, symbol: str, preferred_sources: tuple[str, ...]
) -> BarSeries | None:
    """Fetch a single symbol from one coherent active PostgreSQL source."""
    for src in preferred_sources:
        cur.execute(  # type: ignore[attr-defined]
            """
            SELECT b.session::text, b.o, b.h, b.l, b.c, b.v
            FROM equity.daily_bars b
            JOIN equity.daily_revisions r ON r.id = b.revision_id
            WHERE r.active
              AND b.symbol = %s
              AND r.source = %s
            ORDER BY b.session ASC
            """,
            (symbol, src),
        )
        rows = cur.fetchall()  # type: ignore[attr-defined]
        if rows:
            dates = tuple(str(r[0]) for r in rows)
            opens = np.array(
                [float(r[1] if r[1] is not None else r[4]) for r in rows], dtype=np.float64
            )
            highs = np.array(
                [float(r[2] if r[2] is not None else r[4]) for r in rows], dtype=np.float64
            )
            lows = np.array(
                [float(r[3] if r[3] is not None else r[4]) for r in rows], dtype=np.float64
            )
            closes = np.array([float(r[4]) for r in rows], dtype=np.float64)
            vols = np.array(
                [float(r[5] if r[5] is not None else 0.0) for r in rows], dtype=np.float64
            )
            return BarSeries(
                symbol=symbol,
                source=src,
                dates=dates,
                open=opens,
                high=highs,
                low=lows,
                close=closes,
                volume=vols,
            )
    return None


def load_postgres(
    dsn: str | None = None,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    required: tuple[str, ...] = EQUITY_CORE_SYMBOLS,
) -> MarketPanel:
    """Read daily bars from local PostgreSQL `market_data` in strict read-only mode."""
    import psycopg

    resolved_dsn = dsn or os.environ.get("MARKET_DATA_DSN") or "dbname=market_data"
    series_map: dict[str, BarSeries] = {}

    with psycopg.connect(
        resolved_dsn,
        options="-c default_transaction_read_only=on",
    ) as conn:
        with conn.cursor() as cur:
            for sym in symbols:
                prefs = ("index", "yfinance") if sym.startswith("^") else ("yfinance", "index")
                bs = _fetch_pg_symbol(cur, sym, prefs)
                if bs is not None:
                    series_map[sym] = bs

    return align_series(series_map, required=required)


def load_yfinance(
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    start: str = "2010-01-01",
    end: str | None = None,
    required: tuple[str, ...] = EQUITY_CORE_SYMBOLS,
) -> MarketPanel:
    """Load daily adjusted bars via optional `yfinance` dependency."""
    try:
        import yfinance as yf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "yfinance is not installed; install with `uv sync --extra yfinance`"
        ) from exc

    series_map: dict[str, BarSeries] = {}
    for sym in symbols:
        df = yf.download(sym, start=start, end=end, progress=False, auto_adjust=True)
        if df is None or df.empty:
            continue
        dates = tuple(idx.strftime("%Y-%m-%d") for idx in df.index)
        series_map[sym] = BarSeries(
            symbol=sym,
            source="yfinance_download",
            dates=dates,
            open=df["Open"].to_numpy(dtype=np.float64).reshape(-1),
            high=df["High"].to_numpy(dtype=np.float64).reshape(-1),
            low=df["Low"].to_numpy(dtype=np.float64).reshape(-1),
            close=df["Close"].to_numpy(dtype=np.float64).reshape(-1),
            volume=df["Volume"].to_numpy(dtype=np.float64).reshape(-1),
        )

    return align_series(series_map, required=required)
