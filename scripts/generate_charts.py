"""Generate publication-quality SVG charts from Lean-audited Study 2 OOS results."""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

SKILL_GRID = (
    Fraction(1, 20),
    Fraction(1, 10),
    Fraction(1, 5),
    Fraction(1, 2),
    Fraction(9, 10),
)
CAL_GRID = (
    Fraction(-1, 2),
    Fraction(-1, 4),
    Fraction(-1, 10),
    Fraction(1, 10),
    Fraction(1, 4),
    Fraction(1, 2),
)
WEALTH_SCALE = 10**9


def replay_eprocess_tsv(
    path: Path,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Replay exact Lean floored mixture E-process wealth trajectories for a TSV."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()][1:]
    skill_ws = [Fraction(1)] * len(SKILL_GRID)
    cal_ws = [Fraction(1)] * len(CAL_GRID)

    dates: list[str] = []
    preds = np.empty(len(lines), dtype=np.float64)
    outcomes = np.empty(len(lines), dtype=np.float64)
    skill_e = np.empty(len(lines), dtype=np.float64)
    cal_e = np.empty(len(lines), dtype=np.float64)

    for idx, line in enumerate(lines):
        d_str, p_num, p_den, b_num, b_den, out_str = line.split("\t")
        p = Fraction(int(p_num), int(p_den))
        b = Fraction(int(b_num), int(b_den))
        y_int = int(out_str)
        y = Fraction(y_int)

        brier_diff = (y - b) * (y - b) - (y - p) * (y - p)
        cal_diff = y - p

        skill_ws = [
            Fraction(math.floor(w * (1 + lam * brier_diff) * WEALTH_SCALE), WEALTH_SCALE)
            for lam, w in zip(SKILL_GRID, skill_ws, strict=True)
        ]
        cal_ws = [
            Fraction(math.floor(w * (1 + lam * cal_diff) * WEALTH_SCALE), WEALTH_SCALE)
            for lam, w in zip(CAL_GRID, cal_ws, strict=True)
        ]

        dates.append(d_str)
        preds[idx] = float(p)
        outcomes[idx] = float(y_int)
        skill_e[idx] = max(1e-3, float(sum(skill_ws) / len(SKILL_GRID)))
        cal_e[idx] = max(1e-3, float(sum(cal_ws) / len(CAL_GRID)))

    return dates, preds, outcomes, skill_e, cal_e


def _to_epoch_years(dates: list[str]) -> np.ndarray:
    out = np.empty(len(dates), dtype=np.float64)
    for i, d_str in enumerate(dates):
        d = dt.date.fromisoformat(d_str)
        out[i] = d.year + (d.timetuple().tm_yday - 1) / 365.25
    return out


def _downsample_xy(
    x: np.ndarray, y: np.ndarray, max_points: int = 240
) -> tuple[np.ndarray, np.ndarray]:
    """Preserve peaks and endpoints while keeping SVG path compact."""
    n = len(x)
    if n <= max_points:
        return x, y
    step = max(1, n // max_points)
    keep: set[int] = {0, n - 1, int(np.argmax(y))}
    for start in range(0, n, step):
        seg = y[start : min(n, start + step)]
        keep.add(start + int(np.argmin(seg)))
        keep.add(start + int(np.argmax(seg)))
    idx = np.array(sorted(keep), dtype=np.intp)
    return x[idx], y[idx]


def _svg_header(w: int, h: int, title: str) -> list[str]:
    font = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" role="img" aria-label="{html.escape(title)}">',
        "<style>",
        f"  text {{ font-family: {font}; }}",
        "  .title { font-size: 16px; font-weight: 700; fill: #0f172a; }",
        "  .subtitle { font-size: 12px; fill: #475569; }",
        "  .panel-title { font-size: 13.5px; font-weight: 700; fill: #0f172a; }",
        "  .axis { font-size: 11px; fill: #475569; }",
        "  .axis-title { font-size: 11.5px; font-weight: 600; fill: #334155; }",
        "  .legend { font-size: 11.5px; font-weight: 500; fill: #1e293b; }",
        "  .annot { font-size: 10.5px; font-weight: 600; }",
        "</style>",
        f'<rect width="{w}" height="{h}" rx="10" fill="#ffffff" '
        'stroke="#d0d7de" stroke-width="1"/>',
    ]


def build_eprocess_svg(tsv_dir: Path) -> str:
    """Build two-panel E-process trajectory SVG comparing skill vs. calibration drift."""
    w, h = 1100, 455
    lines = _svg_header(w, h, "Lean 4 Anytime-Valid E-Process Trajectories (2016-2026 OOS)")
    lines.append(
        '<text x="28" y="32" class="title">Lean 4 Anytime-Valid E-Process Trajectories '
        "(2016–2026 Out-of-Sample)</text>"
    )
    lines.append(
        '<text x="28" y="50" class="subtitle">Exact rational floored mixture wealth '
        "(scale 10⁹). Thresholds: E ≥ 20 (α = 5%) and E ≥ 100 (α = 1%).</text>"
    )

    series_spec = [
        (
            "spy_abs_move_2pct_5d_nonoverlap__regime_analog_7d_recal.tsv",
            "|SPY 5d| > 2% (7D + recal)",
            "#0284c7",
            "",
        ),
        (
            "spy_down_tail_1pct__regime_analog_7d_recal.tsv",
            "SPY 1d < -1% (7D + recal)",
            "#16a34a",
            "",
        ),
        (
            "spy_down_tail_1pct__regime_analog_7d.tsv",
            "SPY 1d < -1% (raw, no recal)",
            "#dc2626",
            "5 4",
        ),
        (
            "spy_up_1d__regime_analog_7d_recal.tsv",
            "SPY 1d Up (direction, recal)",
            "#64748b",
            "2 3",
        ),
    ]
    loaded: list[tuple[str, str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for fname, label, color, dash in series_spec:
        dates, _, _, sk_e, ca_e = replay_eprocess_tsv(tsv_dir / fname)
        loaded.append((label, color, dash, _to_epoch_years(dates), sk_e, ca_e))

    x_min, x_max = 2016.0, 2027.0
    panels = [
        (
            "A. Skill E-Process — Edge vs. Causal Base Rate",
            "Skill E (log₁₀ scale)",
            -1.2,
            4.4,
            68.0,
            466.0,
            True,
        ),
        (
            "B. Calibration E-Process — Online Recalibration Cures Drift",
            "Cal E (log₁₀ scale)",
            -1.5,
            4.0,
            594.0,
            466.0,
            False,
        ),
    ]
    pt, ph = 92.0, 250.0

    for title, y_label, ly_min, ly_max, px, pw, is_skill in panels:
        lines.append(
            f'<text x="{px:.1f}" y="78" class="panel-title">{html.escape(title)}</text>'
        )
        lines.append(
            f'<rect x="{px:.1f}" y="{pt:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
            'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
        )

        def _tx(x_val: float, _px: float = px, _pw: float = pw) -> float:
            return _px + ((x_val - x_min) / (x_max - x_min)) * _pw

        def _ty(e_val: float, _lmin: float = ly_min, _lmax: float = ly_max) -> float:
            lv = max(_lmin, min(_lmax, math.log10(max(1e-6, e_val))))
            return pt + ph - ((lv - _lmin) / (_lmax - _lmin)) * ph

        tick_exps = [-1, 0, 1, 2, 3, 4] if is_skill else [-1, 0, 1, 2, 3]
        for exp in tick_exps:
            val = 10.0**exp
            yy = _ty(val)
            lines.append(
                f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px + pw:.1f}" y2="{yy:.1f}" '
                'stroke="#e2e8f0" stroke-width="1"/>'
            )
            lbl_map = {-1: "0.1", 0: "1", 1: "10", 2: "100", 3: "1,000", 4: "10,000"}
            lbl = lbl_map[exp]
            lines.append(
                f'<text x="{px - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" '
                f'class="axis">{lbl}</text>'
            )

        for yr in (2016, 2018, 2020, 2022, 2024, 2026):
            xx = _tx(float(yr))
            lines.append(
                f'<line x1="{xx:.1f}" y1="{pt:.1f}" x2="{xx:.1f}" y2="{pt + ph:.1f}" '
                'stroke="#e2e8f0" stroke-width="1"/>'
            )
            lines.append(
                f'<text x="{xx:.1f}" y="{pt + ph + 17:.1f}" text-anchor="middle" '
                f'class="axis">{yr}</text>'
            )

        rot_x, rot_y = px - 50.0, pt + ph / 2.0
        lines.append(
            f'<text x="{rot_x:.1f}" y="{rot_y:.1f}" text-anchor="middle" class="axis-title" '
            f'transform="rotate(-90 {rot_x:.1f} {rot_y:.1f})">{html.escape(y_label)}</text>'
        )

        thresholds = (
            [(20.0, "#d97706", "E = 20 (α = 5%)", 8.0, 13.0),
             (100.0, "#0f172a", "E = 100 (α = 1%)", 8.0, -5.0)]
            if is_skill
            else [(20.0, "#dc2626", "E = 20 alarm (α = 5%)", 305.0, -6.0)]
        )
        for tval, tcol, tlbl, x_off, y_off in thresholds:
            yy = _ty(tval)
            lines.append(
                f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px + pw:.1f}" y2="{yy:.1f}" '
                f'stroke="{tcol}" stroke-width="1.3" stroke-dasharray="6 4"/>'
            )
            lines.append(
                f'<text x="{px + x_off:.1f}" y="{yy + y_off:.1f}" class="annot" fill="{tcol}">'
                f"{html.escape(tlbl)}</text>"
            )

        panel_items = (
            [loaded[0], loaded[1], loaded[3]] if is_skill else [loaded[2], loaded[1], loaded[0]]
        )
        for _, color, dash, xyrs, sk_e, ca_e in panel_items:
            vals = sk_e if is_skill else ca_e
            xs, ys = _downsample_xy(xyrs, vals)
            pts = " ".join(
                f"{_tx(float(xv)):.1f},{_ty(float(yv)):.1f}"
                for xv, yv in zip(xs, ys, strict=True)
            )
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.2" '
                f'stroke-linejoin="round" stroke-linecap="round"{dash_attr} points="{pts}"/>'
            )

        if is_skill:
            annots = [
                ("max 8,273", 2023.8, 9500.0, "#0284c7"),
                ("max 621", 2023.7, 130.0, "#16a34a"),
                ("max 1.2 (no edge)", 2021.0, 0.55, "#475569"),
            ]
        else:
            annots = [
                ("raw spikes to 3,401", 2019.3, 2400.0, "#dc2626"),
                ("1d recal stays ≤ 11.5", 2020.4, 4.8, "#16a34a"),
                ("5d recal ≤ 2.1", 2022.4, 0.14, "#0284c7"),
            ]
        for txt, tx_yr, ty_v, col in annots:
            lines.append(
                f'<text x="{_tx(tx_yr):.1f}" y="{_ty(ty_v):.1f}" class="annot" fill="{col}">'
                f"{html.escape(txt)}</text>"
            )

        ly = pt + ph + 44.0
        for label, color, dash, *_ in panel_items:
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(
                f'<line x1="{px:.1f}" y1="{ly - 4:.1f}" x2="{px + 18:.1f}" y2="{ly - 4:.1f}" '
                f'stroke="{color}" stroke-width="2.4"{dash_attr}/>'
            )
            lines.append(
                f'<text x="{px + 23:.1f}" y="{ly:.1f}" class="legend">'
                f"{html.escape(label)}</text>"
            )
            ly += 19.0

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _compute_reliability_points(
    path: Path, min_bin_count: int = 10
) -> tuple[list[float], list[float]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()][1:]
    ps = np.array([int(r.split("\t")[1]) / int(r.split("\t")[2]) for r in lines], dtype=np.float64)
    ys = np.array([int(r.split("\t")[5]) for r in lines], dtype=np.float64)
    xs: list[float] = []
    rs: list[float] = []
    for k in range(10):
        lo, hi = k / 10.0, (k + 1) / 10.0
        mask = (ps >= lo) & (ps <= hi if k == 9 else ps < hi)
        if int(mask.sum()) >= min_bin_count:
            xs.append(float(ps[mask].mean()))
            rs.append(float(ys[mask].mean()))
    return xs, rs


def build_reliability_svg(tsv_dir: Path, summary_json: Path) -> str:
    """Build two-panel SVG showing reliability curves + >=75% analog selection bias."""
    w, h = 1100, 475
    lines = _svg_header(w, h, "Out-of-Sample Calibration & High-Consensus Analog Selection Bias")
    lines.append(
        '<text x="28" y="32" class="title">Out-of-Sample Reliability &amp; High-Consensus '
        "Selection Bias (2016–2026)</text>"
    )
    lines.append(
        '<text x="28" y="50" class="subtitle">Volatility probabilities track realized frequencies '
        "along the diagonal; directional calls revert toward ~55–60% base rates.</text>"
    )

    px, py, pw, ph = 70.0, 92.0, 430.0, 255.0
    lines.append(
        f'<text x="{px:.1f}" y="78" class="panel-title">A. Out-of-Sample Reliability Diagram '
        "(Populated 10% Bins, n ≥ 10)</text>"
    )
    lines.append(
        f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )

    def _rx(v: float) -> float:
        return px + (v / 0.90) * pw

    def _ry(v: float) -> float:
        return py + ph - (v / 0.90) * ph

    for tick in (0.0, 0.2, 0.4, 0.6, 0.8):
        xx, yy = _rx(tick), _ry(tick)
        lines.append(
            f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px + pw:.1f}" y2="{yy:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        lines.append(
            f'<line x1="{xx:.1f}" y1="{py:.1f}" x2="{xx:.1f}" y2="{py + ph:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        pct = f"{int(round(tick * 100))}%"
        lines.append(
            f'<text x="{px - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" '
            f'class="axis">{pct}</text>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{py + ph + 17:.1f}" text-anchor="middle" '
            f'class="axis">{pct}</text>'
        )

    lines.append(
        f'<text x="{px + pw / 2:.1f}" y="{py + ph + 35:.1f}" text-anchor="middle" '
        'class="axis-title">Mean Predicted Probability</text>'
    )
    ry_mid = py + ph / 2.0
    lines.append(
        f'<text x="{px - 44:.1f}" y="{ry_mid:.1f}" text-anchor="middle" class="axis-title" '
        f'transform="rotate(-90 {px - 44:.1f} {ry_mid:.1f})">Realized Outcome Frequency</text>'
    )

    lines.append(
        f'<line x1="{_rx(0.0):.1f}" y1="{_ry(0.0):.1f}" x2="{_rx(0.85):.1f}" '
        f'y2="{_ry(0.85):.1f}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    lines.append(
        f'<text x="{_rx(0.68):.1f}" y="{_ry(0.75):.1f}" class="annot" fill="#64748b">Perfect</text>'
    )

    rel_specs = [
        (
            "spy_abs_move_2pct_5d_nonoverlap__regime_analog_7d_recal.tsv",
            "|SPY 5d| > 2% (recal, ECE 0.033)",
            "#0284c7",
            "",
        ),
        (
            "spy_down_tail_1pct__regime_analog_7d_recal.tsv",
            "SPY 1d < -1% (recal, ECE 0.015)",
            "#16a34a",
            "",
        ),
        (
            "spy_up_1d__regime_analog_7d.tsv",
            "SPY 1d Up (raw, ECE 0.074 — flat)",
            "#dc2626",
            "5 4",
        ),
    ]
    for idx, (fname, label, color, dash) in enumerate(rel_specs):
        xs, ys = _compute_reliability_points(tsv_dir / fname)
        pts = " ".join(f"{_rx(xv):.1f},{_ry(yv):.1f}" for xv, yv in zip(xs, ys, strict=True))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.3"{dash_attr} points="{pts}"/>'
        )
        for xv, yv in zip(xs, ys, strict=True):
            lines.append(
                f'<circle cx="{_rx(xv):.1f}" cy="{_ry(yv):.1f}" r="3.8" fill="{color}" '
                'stroke="#ffffff" stroke-width="1.2"/>'
            )
        ly = py + ph + 58.0 + idx * 19.0
        lines.append(
            f'<line x1="{px:.1f}" y1="{ly - 4:.1f}" x2="{px + 18:.1f}" y2="{ly - 4:.1f}" '
            f'stroke="{color}" stroke-width="2.4"{dash_attr}/>'
        )
        lines.append(
            f'<text x="{px + 23:.1f}" y="{ly:.1f}" class="legend">{html.escape(label)}</text>'
        )

    summary: dict[str, Any] = json.loads(summary_json.read_text(encoding="utf-8"))
    by_tgt = {row["target"]: row for row in summary["selective_high_consensus"]}
    groups = [
        ("1d Direction\n(n=148)", by_tgt["spy_up_1d"], False),
        ("5d Direction\n(n=34)", by_tgt["spy_up_5d_nonoverlap"], False),
        ("5d Volatility\n(n=237)", by_tgt["spy_abs_move_2pct_5d_nonoverlap"], True),
        ("1d Volatility\n(n=1218)", by_tgt["spy_abs_move_1pct"], True),
    ]

    bx, by, bw, bh = 584.0, 92.0, 480.0, 255.0
    lines.append(
        f'<text x="{bx:.1f}" y="78" class="panel-title">B. High-Consensus (≥ 75%) '
        "5-Day Analogs: Claimed vs. Realized OOS</text>"
    )
    lines.append(
        f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )

    def _by_pos(pct_val: float) -> float:
        return by + bh - (pct_val / 100.0) * bh

    for tick in (0, 20, 40, 60, 80, 100):
        yy = _by_pos(float(tick))
        lines.append(
            f'<line x1="{bx:.1f}" y1="{yy:.1f}" x2="{bx + bw:.1f}" y2="{yy:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        lines.append(
            f'<text x="{bx - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" '
            f'class="axis">{tick}%</text>'
        )

    slot_w = bw / len(groups)
    bar_w = 34.0
    gap_w = 8.0
    for idx, (raw_lbl, row, is_vol) in enumerate(groups):
        cx = bx + (idx + 0.5) * slot_w
        claimed = float(row["analog_claimed_rate"]) * 100.0
        realized = float(row["realized_oos_rate"]) * 100.0
        real_col = "#16a34a" if is_vol else "#dc2626"

        x_c = cx - bar_w - gap_w / 2.0
        y_c = _by_pos(claimed)
        lines.append(
            f'<rect x="{x_c:.1f}" y="{y_c:.1f}" width="{bar_w:.1f}" '
            f'height="{by + bh - y_c:.1f}" rx="3" fill="#94a3b8"/>'
        )
        lines.append(
            f'<text x="{x_c + bar_w / 2:.1f}" y="{y_c - 6:.1f}" text-anchor="middle" '
            f'class="annot" fill="#475569">{claimed:.1f}%</text>'
        )

        x_r = cx + gap_w / 2.0
        y_r = _by_pos(realized)
        lines.append(
            f'<rect x="{x_r:.1f}" y="{y_r:.1f}" width="{bar_w:.1f}" '
            f'height="{by + bh - y_r:.1f}" rx="3" fill="{real_col}"/>'
        )
        lines.append(
            f'<text x="{x_r + bar_w / 2:.1f}" y="{y_r - 6:.1f}" text-anchor="middle" '
            f'class="annot" fill="{real_col}">{realized:.1f}%</text>'
        )

        top_l, sub_l = raw_lbl.split("\n")
        lines.append(
            f'<text x="{cx:.1f}" y="{by + bh + 18:.1f}" text-anchor="middle" '
            f'class="axis">{html.escape(top_l)}</text>'
        )
        lines.append(
            f'<text x="{cx:.1f}" y="{by + bh + 32:.1f}" text-anchor="middle" '
            f'class="subtitle">{html.escape(sub_l)}</text>'
        )

    leg_items = [
        ("#94a3b8", "Claimed Analog Consensus Rate (≥75% match filter)"),
        ("#dc2626", "Realized OOS Rate — Direction (reverts toward base rate)"),
        ("#16a34a", "Realized OOS Rate — Volatility (holds out-of-sample)"),
    ]
    ly = by + bh + 58.0
    for col, txt in leg_items:
        lines.append(
            f'<rect x="{bx:.1f}" y="{ly - 10:.1f}" width="12" height="12" rx="2" fill="{col}"/>'
        )
        lines.append(
            f'<text x="{bx + 18:.1f}" y="{ly:.1f}" class="legend">{html.escape(txt)}</text>'
        )
        ly += 19.0

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Regenerate both empirical Study 2 SVG figures in `docs/images/`."""
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--report-dir", type=Path, default=root / "reports" / "analog-audit")
    parser.add_argument("--out-dir", type=Path, default=root / "docs" / "images")
    args = parser.parse_args(argv)

    tsv_dir = args.report_dir / "tsv"
    summary_json = args.report_dir / "analog_audit_summary.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ep_svg = args.out_dir / "eprocess_trajectories.svg"
    rel_svg = args.out_dir / "calibration_reliability.svg"
    ep_svg.write_text(build_eprocess_svg(tsv_dir), encoding="utf-8")
    rel_svg.write_text(build_reliability_svg(tsv_dir, summary_json), encoding="utf-8")
    print(f"Wrote {ep_svg} ({ep_svg.stat().st_size} bytes)")
    print(f"Wrote {rel_svg} ({rel_svg.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
