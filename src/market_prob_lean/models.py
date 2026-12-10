"""Causal walk-forward probability estimators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import minimize


def clip_prob(p: float) -> float:
    """Clamp predicted probability strictly inside (0, 1)."""
    return float(min(0.99, max(0.01, p)))


def expanding_base_rate(y_hist: np.ndarray) -> float:
    """Laplace-smoothed historical base rate strictly from past outcomes."""
    n = len(y_hist)
    pos = float(np.sum(y_hist))
    return clip_prob((pos + 1.0) / (n + 2.0))


def _standardize_causal(
    x_train: np.ndarray, x_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x_train, axis=0)
    std = np.std(x_train, axis=0, ddof=0)
    safe_std = np.where(std < 1e-12, 1.0, std)
    return (x_train - mean) / safe_std, (x_test - mean) / safe_std


class CausalModel(Protocol):
    """Protocol implemented by all walk-forward probability estimators."""

    name: str

    def predict_walk_forward(
        self, x_eval: np.ndarray, y_eval: np.ndarray, min_train: int, horizon_days: int
    ) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
        """Return `(oos_positions, pred_probs, baseline_probs)` strictly out-of-sample."""
        ...


@dataclass(frozen=True)
class AnalogKNNModel:
    """Gaussian-kernel k-NN analog forecaster shrunk toward the expanding base rate."""

    k: int = 100
    prior_strength: float = 50.0
    name: str = "analog_knn"

    def predict_walk_forward(
        self, x_eval: np.ndarray, y_eval: np.ndarray, min_train: int, horizon_days: int
    ) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
        del horizon_days
        n = len(y_eval)
        if n <= min_train:
            raise ValueError(f"Need > {min_train} evaluation samples, got {n}")

        n_features = max(x_eval.shape[1], 1)
        preds: list[float] = []
        bases: list[float] = []
        positions: list[int] = []

        for j in range(min_train, n):
            x_tr = x_eval[:j]
            y_tr = y_eval[:j].astype(np.float64)
            base_p = expanding_base_rate(y_tr)

            x_tr_std, x_test_std = _standardize_causal(x_tr, x_eval[j])
            diff = x_tr_std - x_test_std
            d2 = np.sum(diff * diff, axis=1)

            k_eff = min(self.k, j)
            if k_eff < j:
                top_idx = np.argpartition(d2, k_eff - 1)[:k_eff]
            else:
                top_idx = np.arange(j)

            weights = np.exp(-0.5 * d2[top_idx] / float(n_features))
            w_tot = float(np.sum(weights))
            w_pos = float(np.sum(weights * y_tr[top_idx]))
            p_hat = (w_pos + self.prior_strength * base_p) / (w_tot + self.prior_strength)

            positions.append(j)
            preds.append(clip_prob(p_hat))
            bases.append(base_p)

        return (
            tuple(positions),
            np.array(preds, dtype=np.float64),
            np.array(bases, dtype=np.float64),
        )


@dataclass(frozen=True)
class CausalLogisticModel:
    """L2-regularized logistic regression refit periodically on expanding history."""

    l2: float = 10.0
    refit_every_1d: int = 21
    refit_every_5d: int = 5
    name: str = "logistic"

    def _fit(
        self, x_tr_std: np.ndarray, y_tr: np.ndarray, base_p: float
    ) -> tuple[float, np.ndarray]:
        n_samples, n_features = x_tr_std.shape
        init_b = math.log(base_p / (1.0 - base_p))
        theta0 = np.zeros(n_features + 1, dtype=np.float64)
        theta0[0] = init_b
        reg = self.l2

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            b = theta[0]
            w = theta[1:]
            logits = b + x_tr_std @ w
            # Numerically stable log(1 + exp(logits))
            log_1p_exp = np.logaddexp(0.0, logits)
            nll = float(np.mean(log_1p_exp - y_tr * logits))
            penalty = 0.5 * reg * float(np.dot(w, w)) / float(n_samples)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            err = (probs - y_tr) / float(n_samples)
            grad_b = float(np.sum(err))
            grad_w = (x_tr_std.T @ err) + (reg / float(n_samples)) * w
            grad = np.empty_like(theta)
            grad[0] = grad_b
            grad[1:] = grad_w
            return nll + penalty, grad

        res = minimize(loss_and_grad, theta0, jac=True, method="L-BFGS-B")
        return float(res.x[0]), res.x[1:].copy()

    def predict_walk_forward(
        self, x_eval: np.ndarray, y_eval: np.ndarray, min_train: int, horizon_days: int
    ) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
        n = len(y_eval)
        if n <= min_train:
            raise ValueError(f"Need > {min_train} evaluation samples, got {n}")

        refit_every = self.refit_every_1d if horizon_days == 1 else self.refit_every_5d
        preds: list[float] = []
        bases: list[float] = []
        positions: list[int] = []

        mean = np.zeros(x_eval.shape[1], dtype=np.float64)
        safe_std = np.ones(x_eval.shape[1], dtype=np.float64)
        b = 0.0
        w = np.zeros(x_eval.shape[1], dtype=np.float64)

        for step_idx, j in enumerate(range(min_train, n)):
            x_tr = x_eval[:j]
            y_tr = y_eval[:j].astype(np.float64)
            base_p = expanding_base_rate(y_tr)

            if step_idx % refit_every == 0:
                mean = np.mean(x_tr, axis=0)
                std = np.std(x_tr, axis=0, ddof=0)
                safe_std = np.where(std < 1e-12, 1.0, std)
                x_tr_std = (x_tr - mean) / safe_std
                b, w = self._fit(x_tr_std, y_tr, base_p)

            x_test_std = (x_eval[j] - mean) / safe_std
            logit = float(b + np.dot(x_test_std, w))
            logit = min(30.0, max(-30.0, logit))
            p_hat = 1.0 / (1.0 + math.exp(-logit))

            positions.append(j)
            preds.append(clip_prob(p_hat))
            bases.append(base_p)

        return (
            tuple(positions),
            np.array(preds, dtype=np.float64),
            np.array(bases, dtype=np.float64),
        )


def make_model(name: str) -> CausalModel:
    """Instantiate a registered causal model by name."""
    if name == "analog_knn":
        return AnalogKNNModel()
    if name == "logistic":
        return CausalLogisticModel()
    raise ValueError(f"Unknown model '{name}' (expected 'analog_knn' or 'logistic')")
