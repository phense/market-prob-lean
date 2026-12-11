"""Tests verifying the reproducible public demo datasets in `examples/`."""

from __future__ import annotations

from pathlib import Path

from market_prob_lean.data import DEFAULT_SYMBOLS, load_csv_dir
from market_prob_lean.lean_bridge import verify_with_lean

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_example_tsvs_match_expected_lean_verdicts() -> None:
    expected = {
        "verified_edge.tsv": "VERIFIED_EDGE_99",
        "coin_flip_no_edge.tsv": "NO_EDGE_PROVEN",
        "miscalibrated.tsv": "MISCALIBRATED_NO_EDGE",
    }
    tsv_dir = REPO_ROOT / "examples" / "tsv"
    for filename, verdict in expected.items():
        res = verify_with_lean(tsv_dir / filename)
        assert res["verdict"] == verdict
        assert res["n"] == 100


def test_example_csv_panel_loads_all_default_symbols() -> None:
    panel = load_csv_dir(REPO_ROOT / "examples" / "sample_csv")
    assert len(panel.dates) == 420
    assert set(panel.symbols) == set(DEFAULT_SYMBOLS)
