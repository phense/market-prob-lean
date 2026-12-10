"""Command-line interface (`mpl`) for Lean verification and walk-forward market audits."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from market_prob_lean.lean_bridge import default_lean_dir, verify_with_lean
from market_prob_lean.pipeline import AuditConfig, run_audit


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
        f"{'Target':<28} {'Model':<11} {'N':>5} {'BSS':>8} "
        f"{'SkillE':>8} {'CalE':>8} {'ECE':>7}  {'Verdict'}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        bss = r["brier_skill_score"]
        bss_s = f"{bss:+.4f}" if isinstance(bss, (int, float)) else "n/a"
        lines.append(
            f"{str(r['target']):<28} {str(r['model']):<11} {int(r['n']):>5} {bss_s:>8} "  # type: ignore[arg-type]
            f"{float(r['skill_e_max']):>8.2f} {float(r['cal_e_max']):>8.2f} "  # type: ignore[arg-type]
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

    return 2


if __name__ == "__main__":
    sys.exit(main())
