"""Unit tests for walk-forward causal probability models."""

from __future__ import annotations

import numpy as np

from market_prob_lean.models import AnalogKNNModel, CausalLogisticModel


def _brier(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((probs - y.astype(np.float64)) ** 2))


def test_models_detect_planted_signal() -> None:
    rng = np.random.default_rng(7)
    n = 400
    x = rng.normal(0.0, 1.0, size=(n, 4))
    # Clear deterministic signal with 10% label noise
    logits = 2.5 * x[:, 0] - 1.5 * x[:, 1]
    true_p = 1.0 / (1.0 + np.exp(-logits))
    y = rng.random(n) < true_p

    for model in (AnalogKNNModel(k=60, prior_strength=15.0), CausalLogisticModel(l2=2.0)):
        pos, preds, bases = model.predict_walk_forward(
            x_eval=x, y_eval=y, min_train=120, horizon_days=1
        )
        assert len(pos) == n - 120
        assert np.all((preds >= 0.01) & (preds <= 0.99))
        assert np.all((bases >= 0.01) & (bases <= 0.99))
        y_oos = y[list(pos)]
        assert _brier(preds, y_oos) < _brier(bases, y_oos) - 0.03


def test_models_stay_conservative_on_pure_noise() -> None:
    rng = np.random.default_rng(19)
    n = 360
    x = rng.normal(0.0, 1.0, size=(n, 6))
    y = rng.random(n) < 0.5

    for model in (AnalogKNNModel(), CausalLogisticModel()):
        pos, preds, bases = model.predict_walk_forward(
            x_eval=x, y_eval=y, min_train=150, horizon_days=1
        )
        y_oos = y[list(pos)]
        # On pure noise, BSS should not artificially look hugely positive
        bss = 1.0 - _brier(preds, y_oos) / _brier(bases, y_oos)
        assert bss < 0.02
