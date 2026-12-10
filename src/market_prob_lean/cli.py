"""Command-line interface (`mpl`) for Lean verification and walk-forward market audits."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from market_prob_lean.lean_bridge import default_lean_dir, verify_with_lean
from market_prob_lean.live import load_live_panel, predict_daily_verified
from market_prob_lean.pipeline import (
    AnalogAuditConfig,
    AuditConfig,
    PremarketAuditConfig,
    run_analog_audit,
    run_audit,
    run_premarket_audit,
)
from market_prob_lean.premarket import extract_premarket_from_parquet


def _cmd_build_lean(lean_dir: Path) -> int:
    env = dict(os.environ)
    elan_bin = str(Path.home() / ".elan" / "bin")
    if elan_bin not in env.get("PATH", ""):
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    proc = subprocess.run(
        ["lake", "build", "--wfail"],
        cwd=str(lean_dir),
        env=env,
        check=False,
    )
    return int(proc.returncode)


def _format_table(results: list[dict[str, object]]) -> str:
    header = (
        f"{'Target':<28} {'Model':<22} {'N':>5} {'BSS':>8} "
        f"{'SkillE':>10} {'CalE':>10} {'ECE':>7}  {'Verdict'}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        bss = r["brier_skill_score"]
        bss_s = f"{bss:+.4f}" if isinstance(bss, (int, float)) else "n/a"
        sk_e = float(r["skill_e_max"])  # type: ignore[arg-type]
        ca_e = float(r["cal_e_max"])  # type: ignore[arg-type]
        sk_s = f"{sk_e:.2e}" if sk_e >= 1e5 else f"{sk_e:.2f}"
        ca_s = f"{ca_e:.2e}" if ca_e >= 1e5 else f"{ca_e:.2f}"
        lines.append(
            f"{str(r['target']):<28} {str(r['model']):<22} {int(r['n']):>5} {bss_s:>8} "  # type: ignore[arg-type]
            f"{sk_s:>10} {ca_s:>10} "
            f"{float(r['ece']):>7.4f}  {r['verdict']}"  # type: ignore[arg-type]
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the `mpl` argument parser."""
    parser = argparse.ArgumentParser(
        prog="mpl",
        description="Lean 4 verified probabilistic market forecasting & calibration auditor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-lean", help="Compile the Lean 4 library and verifier binary.")
    p_build.add_argument("--lean-dir", type=Path, default=default_lean_dir())

    p_ver = sub.add_parser("verify-lean", help="Run market-prob-verify on an existing TSV file.")
    p_ver.add_argument("tsv_path", type=Path)
    p_ver.add_argument("--lean-dir", type=Path, default=default_lean_dir())

    p_ext = sub.add_parser(
        "extract-premarket",
        help="Extract point-in-time < cutoff ET pre-market snapshots from minute Parquets.",
    )
    p_ext.add_argument("--parquet-dir", type=Path, required=True)
    p_ext.add_argument("--out-csv", type=Path, required=True)
    p_ext.add_argument("--cutoff-et", type=str, default="08:45:00")
    p_ext.add_argument("--threads", type=int, default=4)

    p_aud = sub.add_parser(
        "audit", help="Run walk-forward models and verify all streams via Lean 4."
    )
    p_aud.add_argument(
        "--data-source",
        choices=["csv", "postgres", "yfinance"],
        required=True,
    )
    p_aud.add_argument("--csv-dir", type=Path, default=None)
    p_aud.add_argument("--pg-dsn", type=str, default=None)
    p_aud.add_argument("--models", type=str, default="analog_knn,logistic")
    p_aud.add_argument("--targets", choices=["core", "all"], default="all")
    p_aud.add_argument("--min-train-1d", type=int, default=252)
    p_aud.add_argument("--min-train-5d", type=int, default=60)
    p_aud.add_argument("--lean-dir", type=Path, default=default_lean_dir())
    p_aud.add_argument("--out-dir", type=Path, default=Path("reports/latest-audit"))

    p_ana = sub.add_parser(
        "audit-analogs",
        help="Run 7D 5-day regime analog audit with online recalibration & selective consensus.",
    )
    p_ana.add_argument(
        "--data-source",
        choices=["csv", "postgres", "yfinance"],
        required=True,
    )
    p_ana.add_argument("--csv-dir", type=Path, default=None)
    p_ana.add_argument("--pg-dsn", type=str, default=None)
    p_ana.add_argument("--min-sim", type=float, default=0.80)
    p_ana.add_argument("--min-matches", type=int, default=15)
    p_ana.add_argument("--fallback-top-k", type=int, default=25)
    p_ana.add_argument("--min-train-1d", type=int, default=252)
    p_ana.add_argument("--min-train-5d", type=int, default=60)
    p_ana.add_argument("--lean-dir", type=Path, default=default_lean_dir())
    p_ana.add_argument("--out-dir", type=Path, default=Path("reports/analog-audit"))

    p_pre = sub.add_parser(
        "audit-premarket",
        help="Run 08:45 ET pre-market + 5-day regime walk-forward audit verified by Lean 4.",
    )
    p_pre.add_argument(
        "--data-source",
        choices=["csv", "postgres", "yfinance"],
        required=True,
    )
    p_pre.add_argument("--csv-dir", type=Path, default=None)
    p_pre.add_argument("--pg-dsn", type=str, default=None)
    p_pre.add_argument("--premarket-csv", type=Path, default=None)
    p_pre.add_argument("--parquet-dir", type=Path, default=None)
    p_pre.add_argument("--cutoff-et", type=str, default="08:45:00")
    p_pre.add_argument("--targets", choices=["core", "all"], default="all")
    p_pre.add_argument("--premarket-only", action="store_true")
    p_pre.add_argument("--min-train", type=int, default=200)
    p_pre.add_argument("--lean-dir", type=Path, default=default_lean_dir())
    p_pre.add_argument("--out-dir", type=Path, default=Path("reports/premarket-audit"))

    p_live = sub.add_parser(
        "predict-daily",
        help="Run Lean-4-verified live daily 5-day regime analog risk probabilities.",
    )
    p_live.add_argument(
        "--data-source",
        choices=["auto", "yfinance", "postgres", "csv"],
        default="auto",
    )
    p_live.add_argument("--csv-dir", type=Path, default=None)
    p_live.add_argument("--pg-dsn", type=str, default=None)
    p_live.add_argument("--cutoff-date", type=str, default=None)
    p_live.add_argument("--lean-dir", type=Path, default=default_lean_dir())
    p_live.add_argument("--output", type=Path, default=None)
    p_live.add_argument("--json", action="store_true", help="Print JSON payload to stdout.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build-lean":
        return _cmd_build_lean(args.lean_dir)

    if args.command == "verify-lean":
        verdict = verify_with_lean(args.tsv_path, lean_dir=args.lean_dir)
        print(json.dumps(verdict, indent=2))
        return 0

    if args.command == "extract-premarket":
        pm_panel = extract_premarket_from_parquet(
            parquet_dir=args.parquet_dir,
            cutoff_et=args.cutoff_et,
            out_csv=args.out_csv,
            threads=args.threads,
        )
        print(
            f"Extracted {len(pm_panel.dates)} pre-market sessions "
            f"({pm_panel.dates[0]} .. {pm_panel.dates[-1]}) -> {args.out_csv}"
        )
        return 0

    if args.command == "audit":
        models = tuple(m.strip() for m in args.models.split(",") if m.strip())
        cfg = AuditConfig(
            data_source=args.data_source,
            csv_dir=args.csv_dir,
            pg_dsn=args.pg_dsn,
            models=models,
            targets_scope=args.targets,
            min_train_1d=args.min_train_1d,
            min_train_5d=args.min_train_5d,
            lean_dir=args.lean_dir,
            out_dir=args.out_dir,
        )
        summary = run_audit(cfg)
        print(
            f"Aligned dates: {summary['start_date']} .. {summary['end_date']} "
            f"({summary['num_sessions']} sessions)"
        )
        print(_format_table(summary["results"]))
        print(f"\nWrote reports to {args.out_dir}/audit_summary.{{md,json}}")
        return 0

    if args.command == "audit-analogs":
        cfg_ana = AnalogAuditConfig(
            data_source=args.data_source,
            csv_dir=args.csv_dir,
            pg_dsn=args.pg_dsn,
            min_sim=args.min_sim,
            min_matches=args.min_matches,
            fallback_top_k=args.fallback_top_k,
            min_train_1d=args.min_train_1d,
            min_train_5d=args.min_train_5d,
            lean_dir=args.lean_dir,
            out_dir=args.out_dir,
        )
        summary = run_analog_audit(cfg_ana)
        print(
            f"Aligned dates: {summary['start_date']} .. {summary['end_date']} "
            f"({summary['num_sessions']} sessions)"
        )
        print(_format_table(summary["results"]))
        print(f"\nWrote reports to {args.out_dir}/analog_audit_summary.{{md,json}}")
        return 0

    if args.command == "audit-premarket":
        cfg_pre = PremarketAuditConfig(
            data_source=args.data_source,
            csv_dir=args.csv_dir,
            pg_dsn=args.pg_dsn,
            premarket_csv=args.premarket_csv,
            parquet_dir=args.parquet_dir,
            cutoff_et=args.cutoff_et,
            targets_scope=args.targets,
            include_regime=not args.premarket_only,
            min_train=args.min_train,
            lean_dir=args.lean_dir,
            out_dir=args.out_dir,
        )
        summary = run_premarket_audit(cfg_pre)
        print(
            f"Aligned pre-market dates: {summary['start_date']} .. {summary['end_date']} "
            f"({summary['num_sessions']} sessions, cutoff < {summary['cutoff_et']} ET)"
        )
        print(_format_table(summary["results"]))
        print(f"\nWrote reports to {args.out_dir}/premarket_audit_summary.{{md,json}}")
        return 0

    if args.command == "predict-daily":
        panel = load_live_panel(
            args.data_source,
            cutoff_date=args.cutoff_date,
            pg_dsn=args.pg_dsn,
            csv_dir=args.csv_dir,
        )
        payload = predict_daily_verified(
            panel,
            cutoff_date=args.cutoff_date,
            lean_dir=args.lean_dir,
        )
        text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        if args.json:
            print(text, end="")
        else:
            print(
                f"As of {payload['as_of']} | Source {payload['data_source']} "
                f"({payload['feature_dim']}D regime, {payload['history_bars']} bars)"
            )
            for tgt in payload["targets"]:
                la = tgt["lean_audit"]
                prob_s = (
                    f"{tgt['live_prob'] * 100:.1f}%"
                    if tgt["publishable"]
                    else f"ABSTAIN ({tgt['abstain_reason']})"
                )
                print(
                    f"- {tgt['name']}: {prob_s} (base {tgt['base_rate'] * 100:.1f}%, "
                    f"matches={tgt['match_count']}, verdict={la['verdict']}, "
                    f"SkillE={la['skill_e_max']:.2f}, CalE={la['cal_e_max']:.2f})"
                )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
