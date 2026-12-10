"""End-to-end walk-forward empirical audit orchestration and reporting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from market_prob_lean.data import MarketPanel, load_csv_dir, load_postgres, load_yfinance
from market_prob_lean.features import build_causal_features
from market_prob_lean.lean_bridge import AuditRecord, verify_with_lean, write_audit_tsv
from market_prob_lean.models import make_model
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


def load_panel(config: AuditConfig) -> MarketPanel:
    """Load a source-coherent `MarketPanel` according to `config.data_source`."""
    if config.data_source == "csv":
        if config.csv_dir is None:
            raise ValueError("--csv-dir is required when --data-source=csv")
        return load_csv_dir(config.csv_dir)
    if config.data_source == "postgres":
        return load_postgres(dsn=config.pg_dsn)
    if config.data_source == "yfinance":
        return load_yfinance()
    raise ValueError(f"Unsupported data_source: {config.data_source}")


def _render_markdown(
    panel: MarketPanel,
    results: list[dict[str, Any]],
) -> str:
    lines = [
        "# Market Probability Lean Audit Report",
        "",
        f"- **Aligned trading dates:** `{panel.dates[0]}` to `{panel.dates[-1]}` "
        f"({len(panel.dates)} sessions)",
        "- **Sources:** "
        + ", ".join(f"`{sym}={src}`" for sym, src in sorted(panel.sources.items())),
        "",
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
    lines.append("")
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
            tsv_path = tsv_dir / f"{target.name}__{model_name}.tsv"
            write_audit_tsv(records, tsv_path)
            verdict = verify_with_lean(tsv_path, lean_dir=config.lean_dir)
            results.append(
                {
                    "target": target.name,
                    "description": target.description,
                    "horizon_days": target.horizon_days,
                    "model": model_name,
                    "tsv_file": tsv_path.name,
                    **verdict,
                }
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
        _render_markdown(panel, results), encoding="utf-8"
    )
    return summary
