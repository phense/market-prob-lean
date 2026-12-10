"""5-day regime fingerprint analog matching and causal online recalibration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from market_prob_lean.data import MarketPanel
from market_prob_lean.features import CORE_SECTORS, FeatureMatrix
from market_prob_lean.models import clip_prob, expanding_base_rate

REGIME_6D_NAMES: tuple[str, ...] = (
    "spy_ret_5d",
    "spy_ret_1d",
    "spy_rv_5d",
    "vix_level",
    "vix_chg_5d",
    "vix_term_ratio",
)

REGIME_7D_NAMES: tuple[str, ...] = REGIME_6D_NAMES + ("sector_breadth_5d",)

MIN_REGIME_5D_BARS = 6


@dataclass(frozen=True)
class AnalogStepDetail:
    """Per-step diagnostic record for a historical analog prediction."""

    date: str
    pred: float
    raw_analog_rate: float
    baseline: float
    outcome: bool
    match_count: int
    mean_sim: float
    used_threshold: bool
    top5_analogs: tuple[tuple[str, float, bool], ...]


@dataclass(frozen=True)
class AnalogWalkForwardResult:
    """Walk-forward predictions and diagnostics from `RegimeAnalogModel`."""

    positions: tuple[int, ...]
    preds: np.ndarray
    baselines: np.ndarray
    details: tuple[AnalogStepDetail, ...]
    final_bias_ema: float = 0.0


def _compute_regime_5d_row(
    prefix_closes: dict[str, np.ndarray],
    *,
    include_sectors: bool = True,
) -> np.ndarray:
    """Compute the 6-dim or 7-dim 5-day regime fingerprint strictly from slices `arr[:t]`."""
    spy = prefix_closes["SPY"]
    if len(spy) < MIN_REGIME_5D_BARS:
        raise ValueError(f"Need at least {MIN_REGIME_5D_BARS} bars, got {len(spy)}")

    spy_ret_5d = float(spy[-1] / spy[-6] - 1.0)
    spy_ret_1d = float(spy[-1] / spy[-2] - 1.0)
    spy_5_rets = spy[-5:] / spy[-6:-1] - 1.0
    spy_rv_5d = float(np.std(spy_5_rets, ddof=0))

    if "^VIX" in prefix_closes:
        vix = prefix_closes["^VIX"]
        vix_level = float(vix[-1])
        vix_chg_5d = float(vix[-1] / vix[-6] - 1.0) if vix[-6] > 0 else 0.0
    else:
        vix_level = spy_rv_5d * math.sqrt(252.0) * 100.0
        vix_chg_5d = 0.0

    if "^VIX" in prefix_closes and "^VIX3M" in prefix_closes:
        vix3m = prefix_closes["^VIX3M"]
        vix_term_ratio = float(vix_level / vix3m[-1]) if vix3m[-1] > 0 else 1.0
    else:
        vix_term_ratio = 1.0

    base_feats = [spy_ret_5d, spy_ret_1d, spy_rv_5d, vix_level, vix_chg_5d, vix_term_ratio]
    if not include_sectors:
        return np.array(base_feats, dtype=np.float64)

    sector_flags = []
    for sec in CORE_SECTORS:
        if sec in prefix_closes:
            s_arr = prefix_closes[sec]
            s_rets = s_arr[-5:] / s_arr[-6:-1] - 1.0
            sector_flags.append(s_rets > 0.0)
    if not sector_flags:
        raise ValueError("At least one core sector ETF is required for sector_breadth_5d")

    sector_breadth_5d = float(np.mean(np.stack(sector_flags, axis=0)))
    return np.array(base_feats + [sector_breadth_5d], dtype=np.float64)


def build_regime_features(
    panel: MarketPanel,
    *,
    include_sectors: bool | None = None,
) -> FeatureMatrix:
    """Build causal 6D or 7D 5-day regime fingerprints where row `t` uses strictly `< t`."""
    use_sectors = (
        all(sec in panel.closes for sec in CORE_SECTORS)
        if include_sectors is None
        else include_sectors
    )
    feature_names = REGIME_7D_NAMES if use_sectors else REGIME_6D_NAMES
    n_dates = len(panel.dates)
    n_feat = len(feature_names)
    values = np.full((n_dates, n_feat), np.nan, dtype=np.float64)
    valid_mask = np.zeros(n_dates, dtype=bool)

    for t in range(MIN_REGIME_5D_BARS, n_dates):
        prefix_closes = {sym: arr[:t] for sym, arr in panel.closes.items()}
        values[t] = _compute_regime_5d_row(prefix_closes, include_sectors=use_sectors)
        valid_mask[t] = True

    return FeatureMatrix(
        dates=panel.dates,
        feature_names=feature_names,
        values=values,
        valid_mask=valid_mask,
    )


def compute_live_regime_row(
    panel: MarketPanel,
    *,
    include_sectors: bool | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Compute the latest regime vector using all completed bars through `panel.dates[-1]`."""
    use_sectors = (
        all(sec in panel.closes for sec in CORE_SECTORS)
        if include_sectors is None
        else include_sectors
    )
    feature_names = REGIME_7D_NAMES if use_sectors else REGIME_6D_NAMES
    return _compute_regime_5d_row(panel.closes, include_sectors=use_sectors), feature_names


def build_regime_5d_matrix(panel: MarketPanel) -> FeatureMatrix:
    """Build causal 7-dim 5-day regime fingerprints where row `t` uses strictly indices `< t`."""
    return build_regime_features(panel, include_sectors=True)


def select_nonoverlap_analogs(
    sims: np.ndarray,
    candidate_indices: np.ndarray,
    min_gap: int = 5,
    top_k: int | None = None,
    min_sim: float | None = None,
) -> tuple[list[int], list[float]]:
    """Select analogs greedily by descending cosine similarity with `>= min_gap` spacing."""
    order = np.argsort(-sims, kind="stable")
    chosen: list[int] = []
    chosen_sims: list[float] = []
    for pos in order:
        s = float(sims[int(pos)])
        if min_sim is not None and s < min_sim:
            break
        idx = int(candidate_indices[int(pos)])
        if all(abs(idx - prev) >= min_gap for prev in chosen):
            chosen.append(idx)
            chosen_sims.append(s)
            if top_k is not None and len(chosen) >= top_k:
                break
    return chosen, chosen_sims


@dataclass(frozen=True)
class RegimeAnalogModel:
    """Historical cosine-similarity analog matcher with Beta-Binomial shrinkage & online recal."""

    min_sim: float | None = 0.80
    min_matches: int = 15
    fallback_top_k: int = 25
    min_gap: int = 5
    prior_strength: float = 10.0
    online_recal: bool = False
    recal_alpha: float = 0.03
    abstain_below_min: bool = False
    name: str = "regime_analog"

    def predict_walk_forward_daily_pool(
        self,
        dates: tuple[str, ...],
        daily_features: np.ndarray,
        daily_valid: np.ndarray,
        daily_outcomes: np.ndarray,
        eval_indices: np.ndarray,
        min_train_eval: int,
        horizon_days: int,
    ) -> AnalogWalkForwardResult:
        """Run strict causal walk-forward analog matching over all realized daily windows."""
        n_eval = len(eval_indices)
        if n_eval <= min_train_eval:
            raise ValueError(f"Need > {min_train_eval} evaluation samples, got {n_eval}")

        positions: list[int] = []
        preds: list[float] = []
        baselines: list[float] = []
        details: list[AnalogStepDetail] = []

        # Online EWMA residual calibration state updated strictly AFTER realizations are known.
        bias_ema = 0.0
        pending_realizations: list[tuple[int, float, float]] = []
        y_eval_all = daily_outcomes[eval_indices]

        for j in range(min_train_eval, n_eval):
            t = int(eval_indices[j])
            if not bool(daily_valid[t]):
                continue

            # Flush any prior step whose outcome is strictly realized before t.
            if self.online_recal and pending_realizations:
                still_pending: list[tuple[int, float, float]] = []
                for realize_t, p_prev, y_prev in pending_realizations:
                    if realize_t < t:
                        residual = y_prev - p_prev
                        bias_ema = (1.0 - self.recal_alpha) * bias_ema + self.recal_alpha * residual
                    else:
                        still_pending.append((realize_t, p_prev, y_prev))
                pending_realizations = still_pending

            max_cand_t = t - horizon_days
            if max_cand_t < 0:
                continue

            cand_mask = daily_valid[: max_cand_t + 1]
            cands = np.nonzero(cand_mask)[0]
            if len(cands) < self.min_matches:
                continue

            x_cand = daily_features[cands]
            mu = np.mean(x_cand, axis=0)
            sd = np.std(x_cand, axis=0, ddof=0)
            safe_sd = np.where(sd < 1e-12, 1.0, sd)

            z_cand = (x_cand - mu) / safe_sd
            z_now = (daily_features[t] - mu) / safe_sd

            norm_now = float(np.linalg.norm(z_now))
            if norm_now < 1e-12:
                continue
            norms = np.linalg.norm(z_cand, axis=1)
            sims = (z_cand @ z_now) / np.maximum(norms * norm_now, 1e-12)

            chosen: list[int] = []
            chosen_sims: list[float] = []
            used_threshold = False
            if self.min_sim is not None:
                chosen, chosen_sims = select_nonoverlap_analogs(
                    sims, cands, min_gap=self.min_gap, min_sim=self.min_sim
                )
                if len(chosen) >= self.min_matches:
                    used_threshold = True
            if not used_threshold:
                if self.abstain_below_min and self.min_sim is not None:
                    continue
                chosen, chosen_sims = select_nonoverlap_analogs(
                    sims, cands, min_gap=self.min_gap, top_k=self.fallback_top_k
                )
            if not chosen:
                continue

            # Expanding base rate strictly from prior realized eval_indices < j
            realized_prior = [
                k for k in range(j) if int(eval_indices[k]) + horizon_days - 1 < t
            ]
            if not realized_prior:
                continue
            base_p = expanding_base_rate(y_eval_all[realized_prior])

            y_matched = daily_outcomes[chosen].astype(np.float64)
            raw_rate = float(np.mean(y_matched))
            p_raw = (float(np.sum(y_matched)) + self.prior_strength * base_p) / (
                float(len(chosen)) + self.prior_strength
            )
            if self.online_recal:
                clipped_bias = min(0.15, max(-0.15, bias_ema))
                p_pred = clip_prob(p_raw + clipped_bias)
            else:
                p_pred = clip_prob(p_raw)

            y_now = bool(daily_outcomes[t])
            if self.online_recal:
                pending_realizations.append((t + horizon_days - 1, p_pred, 1.0 if y_now else 0.0))

            top5 = tuple(
                (dates[idx], sim, bool(daily_outcomes[idx]))
                for idx, sim in zip(chosen[:5], chosen_sims[:5], strict=True)
            )
            positions.append(j)
            preds.append(p_pred)
            baselines.append(base_p)
            details.append(
                AnalogStepDetail(
                    date=dates[t],
                    pred=p_pred,
                    raw_analog_rate=raw_rate,
                    baseline=base_p,
                    outcome=y_now,
                    match_count=len(chosen),
                    mean_sim=float(np.mean(chosen_sims)),
                    used_threshold=used_threshold,
                    top5_analogs=top5,
                )
            )

        if self.online_recal and pending_realizations:
            n_total = len(dates)
            for realize_t, p_prev, y_prev in pending_realizations:
                if realize_t < n_total:
                    residual = y_prev - p_prev
                    bias_ema = (1.0 - self.recal_alpha) * bias_ema + self.recal_alpha * residual

        return AnalogWalkForwardResult(
            positions=tuple(positions),
            preds=np.array(preds, dtype=np.float64),
            baselines=np.array(baselines, dtype=np.float64),
            details=tuple(details),
            final_bias_ema=float(bias_ema),
        )

    def predict_walk_forward(
        self, x_eval: np.ndarray, y_eval: np.ndarray, min_train: int, horizon_days: int
    ) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
        """CausalModel-compatible wrapper over an aligned daily sequence."""
        n = len(y_eval)
        dummy_dates = tuple(f"2000-01-01-{i:05d}" for i in range(n))
        res = self.predict_walk_forward_daily_pool(
            dates=dummy_dates,
            daily_features=x_eval,
            daily_valid=np.ones(n, dtype=bool),
            daily_outcomes=y_eval.astype(bool),
            eval_indices=np.arange(n, dtype=np.intp),
            min_train_eval=min_train,
            horizon_days=horizon_days,
        )
        return res.positions, res.preds, res.baselines


def explain_recent_windows(
    result: AnalogWalkForwardResult, count: int = 6
) -> tuple[AnalogStepDetail, ...]:
    """Return the most recent `count` out-of-sample analog prediction explanations."""
    if count <= 0:
        return ()
    return result.details[-count:]
