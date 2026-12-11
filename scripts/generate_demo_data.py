"""Generate deterministic, self-contained demo TSV and CSV datasets for `examples/`."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
from pathlib import Path

import numpy as np

from market_prob_lean.data import DEFAULT_SYMBOLS


def _trading_days(start: dt.date, count: int) -> list[str]:
    days: list[str] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return days


def _write_tsv(path: Path, rows: list[tuple[str, int, int, int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["date\tpred_num\tpred_den\tbase_num\tbase_den\toutcome"]
    for d, pn, pd, bn, bd, out in rows:
        lines.append(f"{d}\t{pn}\t{pd}\t{bn}\t{bd}\t{out}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_example_tsvs(tsv_dir: Path) -> None:
    """Create 3 100-row TSV files demonstrating VERIFIED_EDGE_99, NO_EDGE, and MISCALIBRATED."""
    dates = _trading_days(dt.date(2025, 1, 2), 100)

    # 1. Calibrated skill: alternating strong regime signals matching outcomes 90% / 10% (ECE = 0)
    verified_rows: list[tuple[str, int, int, int, int, int]] = []
    for i, d in enumerate(dates):
        block = (i // 10) % 2 == 0
        pos_in_block = i % 10
        outcome = 1 if (pos_in_block < 9 if block else pos_in_block == 0) else 0
        pred_num = 9 if block else 1
        verified_rows.append((d, pred_num, 10, 1, 2, outcome))
    _write_tsv(tsv_dir / "verified_edge.tsv", verified_rows)

    # 2. Pure baseline / no skill: predicts 50% every session on 50% outcomes
    no_edge_rows = [(d, 1, 2, 1, 2, i % 2) for i, d in enumerate(dates)]
    _write_tsv(tsv_dir / "coin_flip_no_edge.tsv", no_edge_rows)

    # 3. Overconfident miscalibration: predicts 85% while reality is 50%
    miscal_rows = [(d, 85, 100, 1, 2, i % 2) for i, d in enumerate(dates)]
    _write_tsv(tsv_dir / "miscalibrated.tsv", miscal_rows)


def generate_sample_csv(csv_dir: Path, n_days: int = 420, seed: int = 2026) -> None:
    """Create a synthetic 14-symbol daily CSV panel with realistic volatility clustering."""
    rng = np.random.default_rng(seed)
    dates = _trading_days(dt.date(2025, 1, 2), n_days)

    spy_rets = np.empty(n_days, dtype=np.float64)
    vix = np.empty(n_days, dtype=np.float64)
    vix3m = np.empty(n_days, dtype=np.float64)
    for t in range(n_days):
        stressed = (t // 25) % 2 == 1
        sigma = 0.019 if stressed else 0.0055
        spy_rets[t] = rng.normal(-0.0005 if stressed else 0.0004, sigma)
        vix[t] = np.clip((29.0 if stressed else 14.5) + rng.normal(0.0, 0.9), 10.5, 60.0)
        vix3m[t] = np.clip((25.5 if stressed else 17.5) + rng.normal(0.0, 0.5), 11.5, 50.0)

    csv_dir.mkdir(parents=True, exist_ok=True)
    for sym in DEFAULT_SYMBOLS:
        if sym == "SPY":
            close = 500.0 * np.exp(np.cumsum(spy_rets))
        elif sym == "^VIX":
            close = vix
        elif sym == "^VIX3M":
            close = vix3m
        else:
            beta = 1.15 if sym in {"QQQ", "IWM", "XLK", "XLY"} else 0.85
            idio = rng.normal(0.0, 0.0045, size=n_days)
            close = 100.0 * np.exp(np.cumsum(beta * spy_rets + idio))

        spread = np.where(sym.startswith("^"), 0.02, 0.008)
        out_path = csv_dir / f"{sym}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["date", "open", "high", "low", "close", "volume"])
            for d, c in zip(dates, close, strict=True):
                o = c * (1.0 - spread * 0.2)
                h = max(o, c) * (1.0 + spread * 0.5)
                low = min(o, c) * (1.0 - spread * 0.5)
                vol = 0 if sym.startswith("^") else 2_500_000
                writer.writerow([d, f"{o:.4f}", f"{h:.4f}", f"{low:.4f}", f"{c:.4f}", str(vol)])


def generate_all(project_root: Path) -> None:
    """Populate `examples/tsv/` and `examples/sample_csv/` under `project_root`."""
    generate_example_tsvs(project_root / "examples" / "tsv")
    generate_sample_csv(project_root / "examples" / "sample_csv")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args(argv)
    generate_all(args.project_root.resolve())
    print(f"Generated demo TSVs and CSVs under {args.project_root / 'examples'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
