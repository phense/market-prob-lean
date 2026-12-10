"""Exact rational bridge between Python walk-forward forecasts and `market-prob-verify`."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AuditRecord:
    """One quantized out-of-sample forecast row for Lean verification."""

    date: str
    pred: float
    baseline: float
    outcome: bool


def default_lean_dir() -> Path:
    """Locate the bundled `lean/` package directory relative to this module."""
    return Path(__file__).resolve().parents[2] / "lean"


def verifier_binary(lean_dir: Path | None = None) -> Path:
    """Return path to the compiled `market-prob-verify` executable."""
    root = Path(lean_dir) if lean_dir is not None else default_lean_dir()
    return root / ".lake" / "build" / "bin" / "market-prob-verify"


def quantize_prob(p: float, scale: int = 10000) -> tuple[int, int]:
    """Quantize a probability float to an exact integer fraction in `[0, scale]`."""
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"probability must lie in [0, 1], got {p}")
    num = int(round(p * scale))
    num = min(scale, max(0, num))
    return num, scale


def write_audit_tsv(
    records: list[AuditRecord], path: Path, scale: int = 10000
) -> Path:
    """Write forecast records to the exact TSV schema expected by `market-prob-verify`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["date\tpred_num\tpred_den\tbase_num\tbase_den\toutcome"]
    for rec in records:
        p_num, p_den = quantize_prob(rec.pred, scale=scale)
        b_num, b_den = quantize_prob(rec.baseline, scale=scale)
        out_int = 1 if rec.outcome else 0
        lines.append(f"{rec.date}\t{p_num}\t{p_den}\t{b_num}\t{b_den}\t{out_int}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def verify_with_lean(
    tsv_path: Path, lean_dir: Path | None = None, timeout_seconds: int = 60
) -> dict[str, Any]:
    """Run the compiled Lean 4 auditor on `tsv_path` and parse its JSON verdict."""
    exe = verifier_binary(lean_dir)
    if not exe.is_file():
        raise FileNotFoundError(
            f"Lean verifier binary not found at {exe}. "
            "Build it first via `mpl build-lean` (or `cd lean && lake build --wfail`)."
        )
    proc = subprocess.run(
        [str(exe), str(tsv_path)],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"market-prob-verify failed (exit {proc.returncode}): {msg}")
    return dict(json.loads(proc.stdout))
