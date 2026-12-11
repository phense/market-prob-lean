# Empirical Audit Findings (Lean 4 Verified)

All results below were generated out-of-sample by causal walk-forward models (`src/market_prob_lean/`) and verified by the compiled Lean 4 auditor (`market-prob-verify`) using exact rational arithmetic, strict chronological ordering, and anytime-valid mixture E-processes ($\alpha = 5\%$ at $E \ge 20$, $\alpha = 1\%$ at $E \ge 100$).

A negative result (`NO_EDGE_PROVEN`) is a **first-class deliverable** of this project: it establishes out-of-sample falsification rather than fitting noise.

---

## Executive Summary

| Question tested | Dataset & sample (OOS) | Best model | Lean Verdict | Conclusion |
|---|---|---|---|---|
| **1d & 5d market/sector direction** from EOD data only (`Study 1`) | `2015–2026` ($N = 2712$ / $532$) | `analog_knn`, `logistic` | **`NO_EDGE_PROVEN`** / `MISCALIBRATED_NO_EDGE` | **Disproved.** EOD features alone do not beat the expanding base rate on direction. |
| **High-consensus ($\ge 75\%$) 5-day trajectory analogs** for direction (`Study 2`) | `2015–2026` ($N = 148$ / $34$) | `regime_analog_7d` | **`NO_EDGE_PROVEN`** | **Disproved.** Claimed ~78–80% historical consensus regresses toward base rate OOS (60.1% / 70.6%). |
| **5-day volatility & 1d downside tail** from 7D regime analogs + online recalibration (`Study 2`) | `2015–2026` ($N = 535$ / $2727$) | `regime_analog_7d_recal` | **`VERIFIED_EDGE_99`** | **Confirmed.** Volatility clustering and tail risk hold OOS; online EWMA recalibration cures regime drift (`CalE < 20`). |
| **Close-to-close direction & tail** conditioned on `< 08:45 ET` pre-market (`Study 3`) | `2021–2026` ($N = 1068$) | `logistic`, `regime_analog_recal` | **`VERIFIED_EDGE_99`** | **Confirmed.** Incorporating the observed overnight gap yields calibrated full-day probabilities for SPY, XLK, XLF, XLE. |
| **Post-08:45 & Open-to-Close direction** (`08:45 → 16:00 ET`, `Study 3`) | `2021–2026` ($N = 1068$) | `analog_knn`, `logistic`, `regime_analog_recal` | **`NO_EDGE_PROVEN`** | **Disproved.** Once the overnight gap is priced by 08:45 ET, remaining intraday direction has negative BSS across SPY and sectors. |
| **Intraday RTH volatility (`|O→C| > 1%`)** at 08:45 ET (`Study 3`) | `2021–2026` ($N = 1068$) | `regime_analog_recal` | **`VERIFIED_EDGE_99`** | **Confirmed.** Combined 5-day regime + pre-market gap predicts large intraday swings (`BSS +0.1299`, `CalE 3.00`). |

---

## Study 1 — Previous-Day EOD Baseline (`mpl audit`)

- **Period:** `2015-01-02` to `2026-11-13` (2,985 aligned sessions across `SPY`, `QQQ`, `IWM`, 9 core sector ETFs `XLB`–`XLY`, `^VIX`, `^VIX3M`).
- **Models:** `analog_knn` ($k=100$, prior strength 50) and `logistic` (L2 = 10.0), 11 causal previous-day features.

### Disproved Hypotheses (20 directional targets)
Every 1-day directional target (`spy_up_1d` and all 9 `{sec}_up_1d`) and every non-overlapping 5-day directional/relative target (`spy_up_5d_nonoverlap` and all 9 `{sec}_outperform_spy_5d`) failed to beat the causal expanding base rate:

| Representative Target | Horizon | Model | N (OOS) | BSS | Skill E-max | Cal E-max | Lean Verdict |
|---|---:|---|---:|---:|---:|---:|---|
| `spy_up_1d` | 1d | `analog_knn` | 2712 | -0.0004 | 1.26 | 6.95 | `NO_EDGE_PROVEN` |
| `spy_up_1d` | 1d | `logistic` | 2712 | -0.0114 | 1.01 | 223.22 | `MISCALIBRATED_NO_EDGE` |
| `spy_up_5d_nonoverlap` | 5d | `analog_knn` | 532 | -0.0039 | 1.01 | 3.14 | `NO_EDGE_PROVEN` |
| `xly_outperform_spy_5d` (highest directional BSS) | 5d | `analog_knn` | 532 | +0.0063 | 1.37 | 1.14 | `NO_EDGE_PROVEN` |
| `xlk_up_1d` | 1d | `analog_knn` | 2712 | -0.0040 | 1.02 | 1.71 | `NO_EDGE_PROVEN` |

### Volatility & Tail Risk (Strong Skill, Secular Drift Without Recalibration)

| Target | Model | N (OOS) | Pos Rate | BSS | Skill E-max | Cal E-max | ECE | Lean Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `spy_abs_move_1pct` | `logistic` | 2712 | 0.235 | +0.1739 | `1.05e15` | 5147.38 | 0.0364 | `EDGE_BUT_MISCALIBRATED` |
| `spy_abs_move_1pct` | `analog_knn` | 2712 | 0.235 | +0.1059 | `3.03e17` | `1.44e6` | 0.0642 | `EDGE_BUT_MISCALIBRATED` |
| `spy_down_tail_1pct` | `analog_knn` | 2712 | 0.106 | +0.0278 | 109.45 | 4369.52 | 0.0145 | `EDGE_BUT_MISCALIBRATED` |

*Diagnosis:* Expanding-window models lag multi-year volatility regime shifts (e.g., low-volatility 2017 vs. 2020 shock vs. 2022–2026), causing `cal_e_max ≥ 20` even when skill is overwhelming.

---

## Study 2 — 5-Day Regime Analogs & Online Recalibration (`mpl audit-analogs`)

- **Period:** `2015-01-02` to `2026-11-13` (2,985 sessions).
- **Fingerprint:** Compact 7-dim 5-day regime (`spy_ret_5d`, `spy_ret_1d`, `spy_rv_5d`, `vix_level`, `vix_chg_5d`, `vix_term_ratio`, `sector_breadth_5d`), non-overlapping historical matches (`min_gap = 5`, cosine threshold `≥ 0.80` with `≥ 15` matches, fallback top-25), tested raw vs. causal EWMA residual recalibration (`recal_alpha = 0.03`).

### Full Walk-Forward Results

| Target | Horizon | Model | N (OOS) | BSS | Skill E-max | Cal E-max | ECE | Lean Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `spy_up_1d` | 1d | `regime_analog_7d` | 2727 | -0.0325 | 1.25 | 118.41 | 0.0744 | `MISCALIBRATED_NO_EDGE` |
| `spy_up_1d` | 1d | `regime_analog_7d_recal` | 2727 | -0.0256 | 1.20 | 1.65 | 0.0568 | `NO_EDGE_PROVEN` |
| `spy_up_5d_nonoverlap` | 5d | `regime_analog_7d_recal` | 535 | -0.0314 | 1.14 | 3.84 | 0.0646 | `NO_EDGE_PROVEN` |
| `spy_down_tail_1pct` | 1d | `regime_analog_7d` | 2727 | +0.0251 | 43.05 | 3401.39 | 0.0112 | `EDGE_BUT_MISCALIBRATED` |
| `spy_down_tail_1pct` | 1d | **`regime_analog_7d_recal`** | 2727 | **+0.0421** | **620.90** | **11.50** | 0.0145 | **`VERIFIED_EDGE_99`** |
| `spy_abs_move_2pct_5d_nonoverlap` | 5d | `regime_analog_7d` | 535 | +0.1620 | 21579.35 | 8.89 | 0.0344 | **`VERIFIED_EDGE_99`** |
| `spy_abs_move_2pct_5d_nonoverlap` | 5d | **`regime_analog_7d_recal`** | 535 | **+0.1630** | **8273.48** | **2.14** | 0.0325 | **`VERIFIED_EDGE_99`** |
| `spy_abs_move_1pct` | 1d | `regime_analog_7d_recal` | 2727 | +0.1625 | `6.85e19` | 68.63 | 0.0102 | `EDGE_BUT_MISCALIBRATED` |

*Key improvement:* Causal online recalibration reduces `cal_e_max` on `spy_abs_move_1pct` from `2.42e6` to `68.63` (ECE `0.0102`) and brings `spy_down_tail_1pct` cleanly under `cal_e_max < 20` (**`VERIFIED_EDGE_99`**).

![Lean 4 Anytime-Valid E-Process Trajectories](images/eprocess_trajectories.svg)

### Selective High-Consensus Analogs (`cos ≥ 0.80`, `≥ 15` matches, consensus `≥ 75%` or `≤ 25%`)

| Target | N | Claimed Analog Rate | Realized OOS Rate | BSS | Skill E-max | Cal E-max | Lean Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `spy_up_1d` | 148 | 79.6% | **60.1%** | -0.0602 | 1.00 | 2.78 | `NO_EDGE_PROVEN` |
| `spy_up_5d_nonoverlap` | 34 | 78.1% | **70.6%** | +0.0035 | 1.31 | 1.22 | `NO_EDGE_PROVEN` |
| `spy_abs_move_1pct` | 1218 | 90.1% | **90.5%** | +0.2188 | `1.65e9` | `1.74e6` | `EDGE_BUT_MISCALIBRATED` |
| `spy_abs_move_2pct_5d_nonoverlap` | 237 | 88.7% | **88.6%** | +0.1133 | 3.58 | 2.28 | `NO_EDGE_PROVEN` |

*Interpretation:* Filtering for extreme directional consensus (`≥ 75%`) in historical analogs suffers strong **selection / regression-to-the-mean** bias on direction (`79.6% → 60.1%` realized), whereas volatility consensus (`90.1% → 90.5%`, `88.7% → 88.6%`) remains well-aligned with reality.

![Out-of-Sample Reliability & High-Consensus Selection Bias](images/calibration_reliability.svg)

---

## Study 3 — Point-in-Time `< 08:45 ET` Pre-Market + 5-Day Regime (`mpl audit-premarket`)

- **Period:** `2021-06-15` to `2026-07-02` (1,268 aligned sessions, $N = 1068$ OOS after `min_train = 200`).
- **Inputs:** 7D 5-day causal regime + 6D `< 08:45:00 ET` pre-market snapshot (`spy_pre_gap`, `qqq_minus_spy_pre_gap`, `iwm_minus_spy_pre_gap`, `sector_pre_breadth`, `sector_pre_dispersion`, `ewg_pre_gap`), with causal overnight split detection (`causal_split_factor`).

### Verified Edges (`VERIFIED_EDGE_99` / `VERIFIED_EDGE_95`)

| Target | Best Model | N (OOS) | Pos Rate | BSS | Skill E-max | Cal E-max | ECE | Lean Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `spy_c2c_up_at_0845` | `logistic` | 1068 | 0.543 | **+0.1644** | **`5.89e10`** | **1.20** | 0.0192 | **`VERIFIED_EDGE_99`** |
| `spy_c2c_down_1pct_at_0845` | `logistic` | 1068 | 0.131 | **+0.1450** | **2452.96** | **3.99** | 0.0359 | **`VERIFIED_EDGE_99`** |
| `spy_c2c_down_1pct_at_0845` | `regime_analog_recal` | 1068 | 0.131 | +0.1208 | 6436.03 | **1.70** | **0.0149** | **`VERIFIED_EDGE_99`** |
| `spy_c2c_abs_1pct_at_0845` | `regime_analog_recal` | 1068 | 0.269 | **+0.1241** | **`3.65e6`** | **1.08** | 0.0370 | **`VERIFIED_EDGE_99`** |
| `spy_o2c_abs_1pct_at_0845` | `regime_analog_recal` | 1068 | 0.181 | **+0.1299** | **`1.87e5`** | **3.00** | 0.0342 | **`VERIFIED_EDGE_99`** |
| `xlk_c2c_up_at_0845` | `logistic` | 1068 | 0.566 | **+0.1571** | **`2.54e10`** | **1.29** | 0.0337 | **`VERIFIED_EDGE_99`** |
| `xlf_c2c_up_at_0845` | `logistic` | 1068 | 0.523 | **+0.1261** | **`1.10e7`** | 10.96 | 0.0342 | **`VERIFIED_EDGE_99`** |
| `xle_c2c_up_at_0845` | `logistic` | 1068 | 0.548 | **+0.0380** | **372.81** | **1.83** | 0.0500 | **`VERIFIED_EDGE_99`** |

### Disproved Post-08:45 / Intraday Continuation Hypotheses (`NO_EDGE_PROVEN`)

| Target | Model | N (OOS) | Pos Rate | BSS | Skill E-max | Cal E-max | Lean Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `spy_0845_to_close_up` | `analog_knn` | 1068 | 0.537 | -0.0073 | 1.04 | 2.22 | `NO_EDGE_PROVEN` |
| `spy_0845_to_close_up` | `logistic` | 1068 | 0.537 | -0.0224 | 1.01 | 1.94 | `NO_EDGE_PROVEN` |
| `spy_0845_to_close_up` | `regime_analog_recal` | 1068 | 0.537 | -0.0409 | 1.31 | 1.58 | `NO_EDGE_PROVEN` |
| `spy_o2c_up_at_0845` | `analog_knn` | 1068 | 0.533 | -0.0061 | 1.05 | 1.54 | `NO_EDGE_PROVEN` |
| `spy_o2c_down_1pct_at_0845` | `analog_knn` | 1068 | 0.094 | +0.0263 | 3.08 | 5.12 | `NO_EDGE_PROVEN` |
| `xlk_0845_to_close_up` | `analog_knn` | 1068 | 0.541 | -0.0017 | 1.08 | 1.53 | `NO_EDGE_PROVEN` |
| `xlf_0845_to_close_up` | `analog_knn` | 1068 | 0.529 | -0.0005 | 1.15 | 2.60 | `NO_EDGE_PROVEN` |
| `xle_0845_to_close_up` | `analog_knn` | 1068 | 0.531 | -0.0052 | 1.10 | 1.71 | `NO_EDGE_PROVEN` |

*Conclusion:* At 08:45 ET, the overnight gap is informative for where the close will finish **relative to yesterday's close** (`c2c`), and combined with the 5-day regime it strongly informs **how wide the regular trading session will swing** (`o2c_abs_1pct`). However, **directional drift after 08:45 ET (`08:45 → Close` and `Open → Close`) is statistically indistinguishable from a random coin flip around the expanding base rate** across SPY and sector ETFs.
