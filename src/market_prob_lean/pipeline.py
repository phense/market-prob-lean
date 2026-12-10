"""End-to-end walk-forward empirical audit orchestration and reporting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from market_prob_lean.analogs import (
    AnalogStepDetail,
    RegimeAnalogModel,
    build_regime_5d_matrix,
    explain_recent_windows,
)
from market_prob_lean.data import MarketPanel, load_csv_dir, load_postgres, load_yfinance
from market_prob_lean.features import build_causal_features
from market_prob_lean.lean_bridge import AuditRecord, verify_with_lean, write_audit_tsv
from market_prob_lean.models import make_model
from market_prob_lean.premarket import (
    build_premarket_features,
    build_premarket_targets,
    extract_premarket_from_parquet,
    load_premarket_csv,
)
from market_prob_lean.targets import build_targets


@dataclass(frozen=True)
class AuditConfig:
    """Configuration for an empirical Lean-verified walk-forward audit run."""

    data_source: str
    csv_dir: Path | None = None
    pg_dsn: str | None = None
    models: tuple[str, ...] = ("analog_knn", "logistic")
    targets_scope: str = "all"
    min_train_1d: int = 252
    min_train_5d: int = 60
    lean_dir: Path | None = None
    out_dir: Path = Path("reports/latest-audit")


@dataclass(frozen=True)
class AnalogAuditConfig:
    """Configuration for a 5-day regime analog audit with selective high-consensus checks."""

    data_source: str
    csv_dir: Path | None = None
    pg_dsn: str | None = None
    min_sim: float = 0.80
    min_matches: int = 15
    fallback_top_k: int = 25
    min_train_1d: int = 252
    min_train_5d: int = 60
    lean_dir: Path | None = None
    out_dir: Path = Path("reports/analog-audit")


@dataclass(frozen=True)
class PremarketAuditConfig:
    """Configuration for a 08:45 ET pre-market + 5-day regime Lean audit."""

    data_source: str
    csv_dir: Path | None = None
    pg_dsn: str | None = None
    premarket_csv: Path | None = None
    parquet_dir: Path | None = None
    cutoff_et: str = "08:45:00"
    targets_scope: str = "all"
    include_regime: bool = True
    min_train: int = 200
    lean_dir: Path | None = None
    out_dir: Path = Path("reports/premarket-audit")


def load_panel_from_source(
    data_source: str, csv_dir: Path | None = None, pg_dsn: str | None = None
) -> MarketPanel:
    """Load a source-coherent `MarketPanel` from csv, postgres, or yfinance."""
    if data_source == "csv":
        if csv_dir is None:
            raise ValueError("--csv-dir is required when --data-source=csv")
        return load_csv_dir(csv_dir)
    if data_source == "postgres":
        return load_postgres(dsn=pg_dsn)
    if data_source == "yfinance":
        return load_yfinance()
    raise ValueError(f"Unsupported data_source: {data_source}")


def load_panel(config: AuditConfig) -> MarketPanel:
    """Load a source-coherent `MarketPanel` according to `config.data_source`."""
    return load_panel_from_source(config.data_source, config.csv_dir, config.pg_dsn)


def _audit_stream(
    records: list[AuditRecord],
    tsv_path: Path,
    lean_dir: Path | None,
    meta: dict[str, Any],
) -> dict[str, Any]:
    write_audit_tsv(records, tsv_path)
    verdict = verify_with_lean(tsv_path, lean_dir=lean_dir)
    return {
        **meta,
        "tsv_file": tsv_path.name,
        **verdict,
    }


def _render_results_table(results: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Target | Horizon | Model | N (OOS) | Pos Rate | Model Brier | "
        "Base Brier | BSS | Skill E-max | Cal E-max | ECE | Lean Verdict |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in results:
        bss = row["brier_skill_score"]
        bss_str = f"{bss:+.4f}" if isinstance(bss, (int, float)) else "n/a"
        lines.append(
            f"| `{row['target']}` | {row['horizon_days']}d | `{row['model']}` | "
            f"{row['n']} | {row['positive_rate']:.3f} | {row['model_brier']:.4f} | "
            f"{row['baseline_brier']:.4f} | {bss_str} | {row['skill_e_max']:.2f} | "
            f"{row['cal_e_max']:.2f} | {row['ece']:.4f} | `{row['verdict']}` |"
        )
    return lines


def _render_markdown(
    title: str,
    dates: tuple[str, ...],
    sources: dict[str, str],
    results: list[dict[str, Any]],
    extra_sections: list[str] | None = None,
) -> str:
    lines = [
        f"# {title}",
        "",
        f"- **Aligned trading dates:** `{dates[0]}` to `{dates[-1]}` ({len(dates)} sessions)",
        "- **Sources:** "
        + ", ".join(f"`{sym}={src}`" for sym, src in sorted(sources.items())),
        "",
        *_render_results_table(results),
        "",
    ]
    if extra_sections:
        lines.extend(extra_sections)
    return "\n".join(lines)


def run_audit(config: AuditConfig) -> dict[str, Any]:
    """Run causal walk-forward forecasting, verify every stream via Lean 4, and write artifacts."""
    panel = load_panel(config)
    feat_matrix = build_causal_features(panel)
    target_list = build_targets(panel, scope=config.targets_scope)

    out_dir = Path(config.out_dir)
    tsv_dir = out_dir / "tsv"
    tsv_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []

    for target in target_list:
        min_train = config.min_train_1d if target.horizon_days == 1 else config.min_train_5d
        if len(target.eval_indices) <= min_train:
            raise ValueError(
                f"Target {target.name} has {len(target.eval_indices)} samples, "
                f"which is <= min_train={min_train}"
            )
        assert bool(feat_matrix.valid_mask[target.eval_indices].all())
        x_eval = feat_matrix.values[target.eval_indices]
        y_eval = target.outcomes

        for model_name in config.models:
            model = make_model(model_name)
            positions, preds, bases = model.predict_walk_forward(
                x_eval=x_eval,
                y_eval=y_eval,
                min_train=min_train,
                horizon_days=target.horizon_days,
            )
            records = [
                AuditRecord(
                    date=target.dates[pos],
                    pred=float(p),
                    baseline=float(b),
                    outcome=bool(y_eval[pos]),
                )
                for pos, p, b in zip(positions, preds, bases, strict=True)
            ]
            results.append(
                _audit_stream(
                    records,
                    tsv_dir / f"{target.name}__{model_name}.tsv",
                    config.lean_dir,
                    {
                        "target": target.name,
                        "description": target.description,
                        "horizon_days": target.horizon_days,
                        "model": model_name,
                    },
                )
            )

    summary = {
        "start_date": panel.dates[0],
        "end_date": panel.dates[-1],
        "num_sessions": len(panel.dates),
        "sources": panel.sources,
        "results": results,
    }
    (out_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "audit_summary.md").write_text(
        _render_markdown(
            "Market Probability Lean Audit Report", panel.dates, panel.sources, results
        ),
        encoding="utf-8",
    )
    return summary


def _summarize_selective_bucket(
    details: tuple[AnalogStepDetail, ...],
    tsv_dir: Path,
    target_name: str,
    lean_dir: Path | None,
) -> dict[str, Any] | None:
    sub = [
        d
        for d in details
        if d.used_threshold and (d.raw_analog_rate >= 0.75 or d.raw_analog_rate <= 0.25)
    ]
    if len(sub) < 5:
        return None

    claimed = float(
        np.mean(
            [
                d.raw_analog_rate if d.raw_analog_rate >= 0.5 else 1.0 - d.raw_analog_rate
                for d in sub
            ]
        )
    )
    realized = float(
        np.mean(
            [
                (d.raw_analog_rate >= 0.5 and d.outcome)
                or (d.raw_analog_rate < 0.5 and not d.outcome)
                for d in sub
            ]
        )
    )
    recs = [
        AuditRecord(date=d.date, pred=d.pred, baseline=d.baseline, outcome=d.outcome)
        for d in sub
    ]
    verdict = _audit_stream(
        recs,
        tsv_dir / f"{target_name}__selective75.tsv",
        lean_dir,
        {
            "target": target_name,
            "n_triggered": len(sub),
            "analog_claimed_rate": claimed,
            "realized_oos_rate": realized,
        },
    )
    return verdict


def run_analog_audit(config: AnalogAuditConfig) -> dict[str, Any]:
    """Run 7D 5-day regime analog matching and selective consensus checks via Lean 4."""
    panel = load_panel_from_source(config.data_source, config.csv_dir, config.pg_dsn)
    regime = build_regime_5d_matrix(panel)
    spy = panel.close_array("SPY")
    n = len(panel.dates)

    # Daily 1d and 5d outcome arrays indexed by decision date t (strictly valid for u <= t - h)
    ret_1d = np.zeros(n, dtype=np.float64)
    ret_1d[1:] = spy[1:] / spy[:-1] - 1.0
    ret_5d = np.full(n, np.nan, dtype=np.float64)
    ret_5d[1 : n - 4] = spy[5:n] / spy[0 : n - 5] - 1.0

    idx_1d = np.arange(6, n, dtype=np.intp)
    idx_5d = np.arange(6, n - 4, 5, dtype=np.intp)

    target_specs = [
        ("spy_up_1d", "SPY 1-day return > 0", 1, idx_1d, ret_1d > 0.0),
        ("spy_abs_move_1pct", "SPY |1-day return| > 1.0%", 1, idx_1d, np.abs(ret_1d) > 0.01),
        ("spy_down_tail_1pct", "SPY 1-day return < -1.0%", 1, idx_1d, ret_1d < -0.01),
        ("spy_up_5d_nonoverlap", "SPY non-overlapping 5-day return > 0", 5, idx_5d, ret_5d > 0.0),
        (
            "spy_abs_move_2pct_5d_nonoverlap",
            "SPY non-overlapping |5-day return| > 2.0%",
            5,
            idx_5d,
            np.abs(ret_5d) > 0.02,
        ),
    ]

    models = (
        RegimeAnalogModel(
            min_sim=config.min_sim,
            min_matches=config.min_matches,
            fallback_top_k=config.fallback_top_k,
            online_recal=False,
            name="regime_analog_7d",
        ),
        RegimeAnalogModel(
            min_sim=config.min_sim,
            min_matches=config.min_matches,
            fallback_top_k=config.fallback_top_k,
            online_recal=True,
            name="regime_analog_7d_recal",
        ),
    )

    out_dir = Path(config.out_dir)
    tsv_dir = out_dir / "tsv"
    tsv_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    selective_results: list[dict[str, Any]] = []
    recent_5d_windows: list[dict[str, Any]] = []

    for t_name, desc, horizon, eval_idx, daily_out in target_specs:
        min_train = config.min_train_1d if horizon == 1 else config.min_train_5d
        for model in models:
            wf = model.predict_walk_forward_daily_pool(
                dates=panel.dates,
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
                    pred=d.pred,
                    baseline=d.baseline,
                    outcome=d.outcome,
                )
                for d in wf.details
            ]
            results.append(
                _audit_stream(
                    records,
                    tsv_dir / f"{t_name}__{model.name}.tsv",
                    config.lean_dir,
                    {
                        "target": t_name,
                        "description": desc,
                        "horizon_days": horizon,
                        "model": model.name,
                    },
                )
            )
            if model.name == "regime_analog_7d":
                sel = _summarize_selective_bucket(wf.details, tsv_dir, t_name, config.lean_dir)
                if sel is not None:
                    selective_results.append(sel)
                if t_name == "spy_up_5d_nonoverlap":
                    for det in explain_recent_windows(wf, count=6):
                        recent_5d_windows.append(
                            {
                                "date": det.date,
                                "raw_analog_rate": det.raw_analog_rate,
                                "pred": det.pred,
                                "baseline": det.baseline,
                                "outcome": det.outcome,
                                "match_count": det.match_count,
                                "mean_sim": det.mean_sim,
                                "used_threshold": det.used_threshold,
                                "top5_analogs": [
                                    {"date": ad, "cos_sim": round(sim, 4), "outcome": out}
                                    for ad, sim, out in det.top5_analogs
                                ],
                            }
                        )

    extra: list[str] = []
    if selective_results:
        extra.extend(
            [
                "## Selective High-Consensus Analogs (`cos >= "
                f"{config.min_sim:.2f}`, `>= {config.min_matches}` matches, "
                "consensus >= 75% or <= 25%)",
                "",
                "| Target | N | Claimed Analog Rate | Realized OOS Rate | "
                "BSS | Skill E-max | Cal E-max | Lean Verdict |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in selective_results:
            bss = row["brier_skill_score"]
            bss_str = f"{bss:+.4f}" if isinstance(bss, (int, float)) else "n/a"
            extra.append(
                f"| `{row['target']}` | {row['n']} | "
                f"{100.0 * row['analog_claimed_rate']:.1f}% | "
                f"{100.0 * row['realized_oos_rate']:.1f}% | "
                f"{bss_str} | {row['skill_e_max']:.2f} | {row['cal_e_max']:.2f} | "
                f"`{row['verdict']}` |"
            )
        extra.append("")

    if recent_5d_windows:
        extra.extend(
            [
                "## Recent 6 Non-Overlapping 5-Day Windows (`spy_up_5d_nonoverlap`)",
                "",
                "| Week Start | Matches | Mean Cos | Raw Analog | Shrunk Pred | "
                "Base | Realized | Top-3 Analogs |",
                "|---|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for w in recent_5d_windows:
            top3 = ", ".join(
                f"{a['date']} ({a['cos_sim']:.3f}, {'+' if a['outcome'] else '-'})"
                for a in w["top5_analogs"][:3]
            )
            extra.append(
                f"| {w['date']} | {w['match_count']} | {w['mean_sim']:.3f} | "
                f"{100.0 * w['raw_analog_rate']:.1f}% | {100.0 * w['pred']:.1f}% | "
                f"{100.0 * w['baseline']:.1f}% | {'UP' if w['outcome'] else 'DOWN'} | {top3} |"
            )
        extra.append("")

    summary = {
        "start_date": panel.dates[0],
        "end_date": panel.dates[-1],
        "num_sessions": len(panel.dates),
        "sources": panel.sources,
        "results": results,
        "selective_high_consensus": selective_results,
        "recent_5d_windows": recent_5d_windows,
    }
    (out_dir / "analog_audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "analog_audit_summary.md").write_text(
        _render_markdown(
            "5-Day Regime Analog Lean Audit Report",
            panel.dates,
            panel.sources,
            results,
            extra_sections=extra,
        ),
        encoding="utf-8",
    )
    return summary


def run_premarket_audit(config: PremarketAuditConfig) -> dict[str, Any]:
    """Run causal 08:45 ET pre-market + 5-day regime walk-forward audit verified by Lean 4."""
    panel = load_panel_from_source(config.data_source, config.csv_dir, config.pg_dsn)
    if config.premarket_csv is not None and config.premarket_csv.is_file():
        premarket = load_premarket_csv(config.premarket_csv)
    elif config.parquet_dir is not None:
        premarket = extract_premarket_from_parquet(
            config.parquet_dir,
            cutoff_et=config.cutoff_et,
            out_csv=config.premarket_csv,
        )
    else:
        raise ValueError("Provide an existing --premarket-csv or --parquet-dir")

    feat_set = build_premarket_features(
        panel, premarket, include_regime=config.include_regime
    )
    targets = build_premarket_targets(
        premarket, feat_set.dates, scope=config.targets_scope
    )

    models = (
        make_model("analog_knn"),
        make_model("logistic"),
        RegimeAnalogModel(
            min_sim=0.70,
            min_matches=15,
            fallback_top_k=25,
            min_gap=3,
            prior_strength=10.0,
            online_recal=True,
            name="regime_analog_recal",
        ),
    )

    out_dir = Path(config.out_dir)
    tsv_dir = out_dir / "tsv"
    tsv_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []

    for target in targets:
        mask = target.valid_mask
        x_eval = feat_set.values[mask]
        y_eval = target.outcomes[mask]
        dates_eval = [d for d, ok in zip(feat_set.dates, mask, strict=True) if ok]
        if len(y_eval) <= config.min_train:
            raise ValueError(
                f"Premarket target {target.name} has {len(y_eval)} rows "
                f"<= min_train={config.min_train}"
            )

        for model in models:
            positions, preds, bases = model.predict_walk_forward(
                x_eval=x_eval,
                y_eval=y_eval,
                min_train=config.min_train,
                horizon_days=1,
            )
            records = [
                AuditRecord(
                    date=dates_eval[pos],
                    pred=float(p),
                    baseline=float(b),
                    outcome=bool(y_eval[pos]),
                )
                for pos, p, b in zip(positions, preds, bases, strict=True)
            ]
            results.append(
                _audit_stream(
                    records,
                    tsv_dir / f"{target.name}__{model.name}.tsv",
                    config.lean_dir,
                    {
                        "target": target.name,
                        "description": target.description,
                        "horizon_days": 1,
                        "model": model.name,
                    },
                )
            )

    summary = {
        "start_date": feat_set.dates[0],
        "end_date": feat_set.dates[-1],
        "num_sessions": len(feat_set.dates),
        "cutoff_et": config.cutoff_et,
        "include_regime": config.include_regime,
        "feature_names": feat_set.feature_names,
        "sources": panel.sources,
        "results": results,
    }
    (out_dir / "premarket_audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "premarket_audit_summary.md").write_text(
        _render_markdown(
            f"Pre-Market ({config.cutoff_et} ET) Lean Audit Report",
            feat_set.dates,
            panel.sources,
            results,
        ),
        encoding="utf-8",
    )
    return summary
