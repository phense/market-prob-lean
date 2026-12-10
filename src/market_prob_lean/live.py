"""Live point-in-time daily regime inference gated by Lean 4 out-of-sample verification."""

from __future__ import annotations

import datetime as dt
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from market_prob_lean.analogs import (
    MIN_REGIME_5D_BARS,
    RegimeAnalogModel,
    build_regime_features,
    compute_live_regime_row,
    select_nonoverlap_analogs,
)
from market_prob_lean.data import (
    BarSeries,
    MarketPanel,
    _fetch_pg_symbol,
    align_series,
    load_csv_dir,
)
from market_prob_lean.features import CORE_SECTORS
from market_prob_lean.lean_bridge import AuditRecord, verify_with_lean, write_audit_tsv
from market_prob_lean.models import clip_prob, expanding_base_rate

BASE_LIVE_SYMBOLS: tuple[str, ...] = ("SPY", "^VIX", "^VIX3M")
LIVE_REGIME_SYMBOLS: tuple[str, ...] = BASE_LIVE_SYMBOLS + CORE_SECTORS
PUBLISHABLE_VERDICTS: frozenset[str] = frozenset({"VERIFIED_EDGE_99", "VERIFIED_EDGE_95"})


def slice_panel_before(panel: MarketPanel, cutoff_date: str | None) -> MarketPanel:
    """Return a strict point-in-time panel keeping only sessions `date < cutoff_date`."""
    if cutoff_date is None:
        return panel

    keep = [i for i, d in enumerate(panel.dates) if d < cutoff_date]
    if not keep:
        raise ValueError(f"No completed sessions strictly before {cutoff_date}")
    if len(keep) == len(panel.dates):
        return panel

    idx = np.array(keep, dtype=np.intp)
    return MarketPanel(
        dates=tuple(panel.dates[i] for i in keep),
        closes={sym: arr[idx] for sym, arr in panel.closes.items()},
        opens={sym: arr[idx] for sym, arr in panel.opens.items()},
        highs={sym: arr[idx] for sym, arr in panel.highs.items()},
        lows={sym: arr[idx] for sym, arr in panel.lows.items()},
        volumes={sym: arr[idx] for sym, arr in panel.volumes.items()},
        sources=dict(panel.sources),
    )


def _load_yfinance_live_panel(
    *, cutoff_date: str | None, start: str
) -> MarketPanel:
    try:
        import yfinance as yf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "yfinance is not installed; install with `uv sync --extra yfinance`"
        ) from exc

    raw = yf.download(
        list(LIVE_REGIME_SYMBOLS),
        start=start,
        end=cutoff_date,
        progress=False,
        auto_adjust=True,
        threads=True,
    )
    if raw is None or getattr(raw, "empty", True):
        raise ValueError("yfinance batch download returned empty frame")

    series_map: dict[str, BarSeries] = {}
    has_multi = getattr(raw.columns, "nlevels", 1) > 1
    for sym in LIVE_REGIME_SYMBOLS:
        if has_multi:
            if sym not in raw.columns.get_level_values(1):
                continue
            sub = raw.xs(sym, level=1, axis=1)
        else:
            if sym != LIVE_REGIME_SYMBOLS[0]:
                continue
            sub = raw

        sub = sub.dropna(subset=["Close"])
        if sub.empty:
            continue
        dates_all = [idx.strftime("%Y-%m-%d") for idx in sub.index]
        if cutoff_date is not None:
            mask = [d < cutoff_date for d in dates_all]
            sub = sub.loc[mask]
            dates_all = [d for d, keep in zip(dates_all, mask, strict=True) if keep]
        if not dates_all:
            continue

        close_arr = sub["Close"].to_numpy(dtype=np.float64).reshape(-1)
        series_map[sym] = BarSeries(
            symbol=sym,
            source="yfinance",
            dates=tuple(dates_all),
            open=sub["Open"].fillna(sub["Close"]).to_numpy(dtype=np.float64).reshape(-1),
            high=sub["High"].fillna(sub["Close"]).to_numpy(dtype=np.float64).reshape(-1),
            low=sub["Low"].fillna(sub["Close"]).to_numpy(dtype=np.float64).reshape(-1),
            close=close_arr,
            volume=sub["Volume"].fillna(0.0).to_numpy(dtype=np.float64).reshape(-1),
        )

    required = (
        LIVE_REGIME_SYMBOLS
        if all(s in series_map for s in CORE_SECTORS)
        else BASE_LIVE_SYMBOLS
    )
    return align_series(series_map, required=required)


def _filter_bar_series_before(bs: BarSeries, cutoff_date: str | None) -> BarSeries:
    if cutoff_date is None:
        return bs
    keep = [i for i, d in enumerate(bs.dates) if d < cutoff_date]
    if not keep:
        raise ValueError(f"No bars before {cutoff_date} for {bs.symbol}")
    if len(keep) == len(bs.dates):
        return bs
    idx = np.array(keep, dtype=np.intp)
    return BarSeries(
        symbol=bs.symbol,
        source=bs.source,
        dates=tuple(bs.dates[i] for i in keep),
        open=bs.open[idx],
        high=bs.high[idx],
        low=bs.low[idx],
        close=bs.close[idx],
        volume=bs.volume[idx],
    )


def _load_postgres_live_panel(
    *, cutoff_date: str | None, pg_dsn: str | None
) -> MarketPanel:
    import os

    import psycopg

    resolved_dsn = pg_dsn or os.environ.get("MARKET_DATA_DSN") or "dbname=market_data"
    series_map: dict[str, BarSeries] = {}

    with psycopg.connect(
        resolved_dsn,
        options="-c default_transaction_read_only=on",
    ) as conn:
        with conn.cursor() as cur:
            for sym in BASE_LIVE_SYMBOLS:
                bs = _fetch_pg_symbol(cur, sym, ("index", "yfinance"))
                if bs is not None:
                    series_map[sym] = _filter_bar_series_before(bs, cutoff_date)

            if "SPY" not in series_map:
                raise ValueError("SPY missing in PostgreSQL market_data")
            spy_last = dt.date.fromisoformat(series_map["SPY"].dates[-1])

            sector_series: dict[str, BarSeries] = {}
            sectors_fresh = True
            for sec in CORE_SECTORS:
                bs = _fetch_pg_symbol(cur, sec, ("yfinance", "index"))
                if bs is None:
                    sectors_fresh = False
                    break
                filtered = _filter_bar_series_before(bs, cutoff_date)
                sec_last = dt.date.fromisoformat(filtered.dates[-1])
                if abs((spy_last - sec_last).days) > 5:
                    sectors_fresh = False
                    break
                sector_series[sec] = filtered

            if sectors_fresh:
                series_map.update(sector_series)

    required = LIVE_REGIME_SYMBOLS if sectors_fresh else BASE_LIVE_SYMBOLS
    return align_series(series_map, required=required)


def load_live_panel(
    data_source: str = "auto",
    *,
    cutoff_date: str | None = None,
    pg_dsn: str | None = None,
    csv_dir: Path | None = None,
    start: str = "2015-01-01",
) -> MarketPanel:
    """Load the freshest coherent panel strictly before `cutoff_date`."""
    if data_source == "yfinance":
        return _load_yfinance_live_panel(cutoff_date=cutoff_date, start=start)
    if data_source == "postgres":
        return _load_postgres_live_panel(cutoff_date=cutoff_date, pg_dsn=pg_dsn)
    if data_source == "csv":
        if csv_dir is None:
            raise ValueError("csv_dir is required when data_source='csv'")
        panel = load_csv_dir(csv_dir, symbols=LIVE_REGIME_SYMBOLS, required=BASE_LIVE_SYMBOLS)
        return slice_panel_before(panel, cutoff_date)
    if data_source == "auto":
        try:
            return _load_yfinance_live_panel(cutoff_date=cutoff_date, start=start)
        except Exception:
            return _load_postgres_live_panel(cutoff_date=cutoff_date, pg_dsn=pg_dsn)
    raise ValueError(f"Unsupported data_source: {data_source}")


def _live_analog_step(
    *,
    dates: tuple[str, ...],
    daily_features: np.ndarray,
    daily_valid: np.ndarray,
    daily_outcomes: np.ndarray,
    eval_indices: np.ndarray,
    horizon_days: int,
    live_x: np.ndarray,
    bias_ema: float,
    model: RegimeAnalogModel,
) -> dict[str, Any]:
    n = len(dates)
    max_cand_exclusive = n - horizon_days + 1
    cands = np.nonzero(daily_valid[:max_cand_exclusive])[0]
    if len(cands) < model.min_matches:
        raise ValueError(f"Insufficient analog candidates ({len(cands)} < {model.min_matches})")

    xc = daily_features[cands]
    mu = np.mean(xc, axis=0)
    sd = np.std(xc, axis=0, ddof=0)
    safe_sd = np.where(sd < 1e-12, 1.0, sd)

    zc = (xc - mu) / safe_sd
    zn = (live_x - mu) / safe_sd
    norm_now = float(np.linalg.norm(zn))
    if norm_now < 1e-12:
        raise ValueError("Degenerate zero-norm live regime vector")

    norms = np.linalg.norm(zc, axis=1)
    sims = (zc @ zn) / np.maximum(norms * norm_now, 1e-12)

    chosen: list[int] = []
    chosen_sims: list[float] = []
    used_threshold = False
    if model.min_sim is not None:
        chosen, chosen_sims = select_nonoverlap_analogs(
            sims, cands, min_gap=model.min_gap, min_sim=model.min_sim
        )
        if len(chosen) >= model.min_matches:
            used_threshold = True
    if not used_threshold:
        chosen, chosen_sims = select_nonoverlap_analogs(
            sims, cands, min_gap=model.min_gap, top_k=model.fallback_top_k
        )
    if not chosen:
        raise ValueError("No historical analogs matched live regime")

    base_p = expanding_base_rate(daily_outcomes[eval_indices])
    ym = daily_outcomes[chosen].astype(np.float64)
    raw_rate = float(np.mean(ym))
    p_raw = (float(np.sum(ym)) + model.prior_strength * base_p) / (
        float(len(chosen)) + model.prior_strength
    )
    applied_bias = min(0.15, max(-0.15, bias_ema)) if model.online_recal else 0.0
    p_live = clip_prob(p_raw + applied_bias)

    return {
        "live_prob": float(p_live),
        "base_rate": float(base_p),
        "raw_analog_rate": float(raw_rate),
        "match_count": int(len(chosen)),
        "used_threshold": bool(used_threshold),
        "mean_sim": float(np.mean(chosen_sims)),
        "bias_ema": float(applied_bias),
        "top_analogs": [
            {
                "date": str(dates[idx]),
                "similarity": float(round(sim, 4)),
                "outcome": bool(daily_outcomes[idx]),
            }
            for idx, sim in zip(chosen[:5], chosen_sims[:5], strict=True)
        ],
    }


def predict_daily_verified(
    panel: MarketPanel,
    *,
    cutoff_date: str | None = None,
    lean_dir: Path | None = None,
    min_sim: float = 0.80,
    min_matches: int = 15,
    fallback_top_k: int = 25,
    min_gap: int = 5,
    prior_strength: float = 10.0,
    recal_alpha: float = 0.03,
    min_train_1d: int = 252,
    min_train_5d: int = 50,
) -> dict[str, Any]:
    """Run Lean-4 walk-forward verification and emit gated live regime risk probabilities."""
    sliced = slice_panel_before(panel, cutoff_date)
    regime = build_regime_features(sliced)
    live_x, feature_names = compute_live_regime_row(
        sliced, include_sectors=(len(regime.feature_names) == 7)
    )

    n = len(sliced.dates)
    spy = sliced.close_array("SPY")
    ret_1d = np.zeros(n, dtype=np.float64)
    ret_1d[1:] = spy[1:] / spy[:-1] - 1.0
    ret_5d = np.full(n, np.nan, dtype=np.float64)
    ret_5d[1 : n - 4] = spy[5:n] / spy[0 : n - 5] - 1.0

    idx_1d = np.arange(MIN_REGIME_5D_BARS, n, dtype=np.intp)
    idx_5d = np.arange(MIN_REGIME_5D_BARS, n - 4, 5, dtype=np.intp)

    target_specs = (
        (
            "spy_down_tail_1pct",
            "Next-session S&P 500 drop exceeding 1%",
            1,
            idx_1d,
            ret_1d < -0.01,
            min_train_1d,
        ),
        (
            "spy_abs_5d_gt_2pct",
            "Five-session S&P 500 swing exceeding 2%",
            5,
            idx_5d,
            np.abs(ret_5d) > 0.02,
            min_train_5d,
        ),
    )

    model = RegimeAnalogModel(
        min_sim=min_sim,
        min_matches=min_matches,
        fallback_top_k=fallback_top_k,
        min_gap=min_gap,
        prior_strength=prior_strength,
        online_recal=True,
        recal_alpha=recal_alpha,
        name="regime_analog_live_recal",
    )

    target_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="mpl-live-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for name, label, horizon, eval_idx, daily_out, min_train in target_specs:
            wf = model.predict_walk_forward_daily_pool(
                dates=sliced.dates,
                daily_features=regime.values,
                daily_valid=regime.valid_mask,
                daily_outcomes=daily_out,
                eval_indices=eval_idx,
                min_train_eval=min_train,
                horizon_days=horizon,
            )
            records = [
                AuditRecord(
                    date=d.date,
                    pred=float(d.pred),
                    baseline=float(d.baseline),
                    outcome=bool(d.outcome),
                )
                for d in wf.details
            ]
            tsv_path = write_audit_tsv(records, tmp_root / f"{name}.tsv")
            lean_audit = verify_with_lean(tsv_path, lean_dir=lean_dir)
            verdict = str(lean_audit["verdict"])
            publishable = verdict in PUBLISHABLE_VERDICTS

            live_step = _live_analog_step(
                dates=sliced.dates,
                daily_features=regime.values,
                daily_valid=regime.valid_mask,
                daily_outcomes=daily_out,
                eval_indices=eval_idx,
                horizon_days=horizon,
                live_x=live_x,
                bias_ema=wf.final_bias_ema,
                model=model,
            )

            target_results.append(
                {
                    "name": name,
                    "label": label,
                    "horizon_days": horizon,
                    "publishable": publishable,
                    "abstain_reason": None if publishable else f"lean_gate:{verdict}",
                    **live_step,
                    "lean_audit": lean_audit,
                }
            )

    regime_snapshot: dict[str, float | None] = {
        feat: float(val) for feat, val in zip(feature_names, live_x, strict=True)
    }
    if "sector_breadth_5d" not in regime_snapshot:
        regime_snapshot["sector_breadth_5d"] = None

    return {
        "schema_version": 1,
        "briefing_date": cutoff_date or sliced.dates[-1],
        "as_of": sliced.dates[-1],
        "history_start": sliced.dates[0],
        "history_bars": int(n),
        "data_source": str(sliced.sources.get("SPY", "unknown")),
        "feature_dim": len(feature_names),
        "feature_names": list(feature_names),
        "regime_snapshot": regime_snapshot,
        "targets": target_results,
    }
