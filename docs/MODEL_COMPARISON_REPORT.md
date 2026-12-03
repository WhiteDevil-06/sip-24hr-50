# SoilCast — Phase 1 Model Comparison Report

**Date:** 2026-12-02  
**Branch:** `feat/research-evolution`  
**Experiment Directory:** `experiments/model_comparison/`  
**Evaluation Dataset:** Held-Out Chronological Test Split (`2024-01-01` to `2025-06-30`, $N = 52,014$ windows)  
**Target:** `SM_50cm` at $t + 96$ (24 hours ahead, % VWC)  
**Irrigation Threshold:** `SM_50cm < 18.0% VWC` (Management Allowed Depletion)

---

## 1. Experimental Protocol & Fairness Guarantees

All four models were evaluated under identical, leakage-free conditions:
- **Chronological Splits:** Train `2016–2022` excl. `2021` ($130,376$ windows; strided `stride=4` $\rightarrow$ $32,594$ training samples), Validation `2023` ($33,716$ windows), Test `2024–2025` ($52,014$ windows).
- **Scaling:** Training-only `MinMaxScaler(0, 1)` from `models/scaler_metadata.json` and `models/target_scaler.pkl`.
- **Candidate Models:**
  - **Naïve Persistence:** $\hat{y}_{t+96} = y_t$ (0 parameters).
  - **Multivariate LSTM (`models/best_model.pt`):** 2-layer `nn.LSTM`, `hidden_size=64`, `dropout=0.2` (`53,569` parameters).
  - **Multivariate GRU (`experiments/model_comparison/checkpoints/gru_best.pt`):** 2-layer `nn.GRU`, `hidden_size=64`, `dropout=0.2` (`40,705` parameters), selected over `hidden_size=96` (`Val RMSE 1.5756%` vs `1.6076%`) using identical `stride=4`, `batch_size=512`, `MSELoss`, `Adam`, `ReduceLROnPlateau`, and early stopping on `2023` validation data.
  - **Multivariate XGBoost (`experiments/model_comparison/checkpoints/xgb_best.json`):** `XGBRegressor(tree_method="hist")`, `max_depth=4`, `lr=0.05`, `best_iteration=73` trees, tuned over 3 depth/lr configurations on `2023` validation (`Val RMSE 1.5436%` vs `1.7069%` and `1.8673%`), trained on **81 leakage-free hydrological & lag features** extracted strictly from `X[:, 0:96, :]`.

---

## 2. Empirical Results: Regression & Computational Cost

| Model | MAE (% VWC) | RMSE (% VWC) | $R^2$ | Complexity | Train Time (s) | Batch 52k Infer (ms) | Single-Sample Latency (ms) |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **Naïve Persistence** | **0.6949** | 1.4206 | 0.8303 | 0 params ($\hat{y}=y_t$) | 0.0 | **3.79** | **0.001** |
| **Multivariate LSTM** | 0.7271 | **1.2798** | **0.8623** | 53,569 params | Reference (`best_model.pt`) | 13,867.44 | 1.5005 |
| **Multivariate GRU** | 0.7152 | 1.3488 | 0.8470 | 40,705 params | 27,714.45* | 16,957.35 | 9.9214 |
| **Multivariate XGBoost** | 0.8505 | 1.4984 | 0.8112 | 73 trees (`depth=4`, 81 feats) | **18.14** | 56.17 | 4.7123 |

*\*Methodological Timing & Latency Caveats (Audit-Verified):*
1. **GRU Training Duration Contamination:** `gru_best.pt` wall-clock `train_time_sec = 27,714.45s` reflects host machine sleep/idle suspension during execution rather than active compute time (`gru_h96` completed 7 epochs in `747.2s` active CPU time). Do not interpret `27,714.45s` as true computational training cost.
2. **Incomparable Inference Latency Scope:** Reported latencies were measured with asymmetric scopes across model families — LSTM (`1.5005 ms`) and GRU (`9.9214 ms`) single-sample timings include 5 warm-up passes on pre-scaled tensors (`model(x_t)` only), whereas XGBoost single-sample (`4.7123 ms`) includes on-the-fly `build_xgboost_features()` extraction with zero warm-up passes, while XGBoost batch inference (`56.17 ms` over `52,014` samples) excludes feature extraction entirely. Raw latency figures across neural and tree models are therefore not apples-to-apples benchmarks.

### Key Regression Observations
1. **Multivariate LSTM achieves the lowest RMSE (`1.2798%`) and highest $R^2$ (`0.8623`)**, reducing squared-error variance by ~10% RMSE compared to Persistence (`1.4206%`).
2. **Multivariate GRU** achieves slightly lower MAE (`0.7152%`) than LSTM (`0.7271%`) with 24% fewer parameters (`40,705` vs `53,569`), and cleanly outperforms Persistence on RMSE (`1.3488%` vs `1.4206%`) and $R^2$ (`0.8470` vs `0.8303`).
3. **Multivariate XGBoost** trains in just **18.14 seconds** and scores all 52,014 test windows in **56.17 ms** (~247× faster batch inference than LSTM), and achieved the best **validation** RMSE (`1.5436%`) among newly trained candidates, but exhibited higher test RMSE (`1.4984%`, $R^2 = 0.8112$) due to tree-boundary extrapolation limits under 2024–2025 distribution shift.

---

## 3. Hydrological Regime Breakdown (RMSE / $R^2$)

| Model | Rainfall Events ($N=19,281$) | Rapid Transitions $\|\Delta y\| > 1\%$ ($N=8,261$) | Steady Dry ($N=28,153$) |
| :--- | :---: | :---: | :---: |
| **Naïve Persistence** | 1.7278% ($R^2=0.5815$) | 3.4296% ($R^2=0.2296$) | **0.4081%** ($R^2=0.9853$) |
| **Multivariate LSTM** | **1.5153%** ($R^2=\mathbf{0.6782}$) | 2.9063% ($R^2=0.4467$) | 0.6137% ($R^2=0.9668$) |
| **Multivariate GRU** | 1.6652% ($R^2=0.6114$) | 3.1008% ($R^2=0.3702$) | 0.4935% ($R^2=0.9785$) |
| **Multivariate XGBoost** | 1.6690% ($R^2=0.6095$) | **2.8102%** ($R^2=\mathbf{0.4827}$) | 1.0094% ($R^2=0.9102$) |

- **Why Persistence has low overall MAE:** 54.1% of the test set (`28,153` windows) is `steady_dry`, where Persistence gets `0.4081%` RMSE. During `rapid_transitions`, Persistence collapses (`3.4296%` RMSE, $R^2 = 0.2296$).
- **LSTM wins on Rainfall Events (`1.5153%` RMSE):** Best captures delayed 6–18h vertical infiltration from surface rain to 50 cm.
- **XGBoost wins on Rapid Transitions (`2.8102%` RMSE, $R^2 = 0.4827$):** Tree splits on `SM_50cm_min_6h`, `SM_50cm_min_12h`, and `Temp_grad_mean_24h` react sharply to rapid shifts, though at the cost of step-function noise in `steady_dry` (`1.0094%` RMSE).
- **Non-Disjoint Regime Overlap Disclosure:** `rainfall_events` ($\sum \text{Rain}_{24\text{h}} > 0\text{ mm}$, $N=19,281$) and `rapid_transitions` ($|y_{t+96} - y_t| > 1.0\%$, $N=8,261$) are **not mutually exclusive** and overlap on **`3,681` test windows** ($19,281 + 8,261 + 28,153 - 3,681 = 52,014$). Regime metrics represent conditional performance on overlapping hydrological subsets rather than a disjoint partition.

---

## 4. Irrigation Decision Performance (`SM_50cm < 18.0% VWC`)

| Model | Precision | Recall | F1-Score | Decision Accuracy | False Alerts (FP) | Missed Irrigation (FN) | Onset Crossing Recall ($N=2,531$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naïve Persistence** | 0.9322 | 0.9343 | 0.9332 | 0.9010 | 2,618 | 2,531 | **0.00%** (0 / 2,531) |
| **Multivariate LSTM** | **0.9374** | 0.9409 | **0.9392** | **0.9098** | **2,419** | 2,275 | 36.98% (936 / 2,531) |
| **Multivariate GRU** | 0.8747 | **0.9927** | 0.9299 | 0.8892 | 5,478 | **283** | **89.17%** (2,257 / 2,531) |
| **Multivariate XGBoost** | 0.9157 | 0.9257 | 0.9207 | 0.8820 | 3,280 | 2,860 | 72.74% (1,841 / 2,531) |

### Why Each Decision Metric Matters
- **Onset Crossing Recall** measures whether a model warns the farmer **before** a currently optimal field (`>= 18.0%`) drops below `18.0%` within 24 hours. **Naïve Persistence scores `0.00%` by mathematical necessity** — it is 100% reactive.
- **Multivariate LSTM** achieves the best overall **Precision (`0.9374`)**, **F1-Score (`0.9392`)**, **Decision Accuracy (`90.98%`)**, and fewest **False Alerts (`2,419`)**, catching `36.98%` of new onset crossings.
- **Multivariate GRU** achieves **`99.27%` Recall** and **`89.17%` Onset Crossing Recall** (missing only `283` irrigation events across `52,014` windows), but its slight conservative bias produces `5,478` false alerts (`2,964` during safe optimal periods).
- **Multivariate XGBoost** catches `72.74%` of onset crossings, showing strong sensitivity to short-term depletion indicators, though with lower overall F1 (`0.9207`).

---

## 5. Honest Model Selection Verdict

1. **Primary Operational Model — Multivariate LSTM (`models/best_model.pt`):**  
   Retained as the primary balanced forecaster because it achieves the **best test RMSE (`1.2798%`)**, **best test $R^2$ (`0.8623`)**, **best rainfall-event accuracy (`1.5153%` RMSE)**, **highest decision F1-Score (`0.9392`)**, **lowest false-alert rate**, and **fastest single-sample neural inference (`1.50 ms`)**.
2. **High-Recall / Drought-Risk Candidate — Multivariate GRU (`gru_best.pt`):**  
   Valuable for risk-averse irrigation scheduling where missing a deficit (`FN`) is far costlier than a false alert (`FP`), reducing missed events by **87.6%** relative to LSTM (`283` vs `2,275`), at the expense of higher RMSE (`1.3488%`) and lower precision (`0.8747`).
3. **Rapid-Transition & Low-Latency Benchmark — Multivariate XGBoost (`xgb_best.json`):**  
   Fastest to train (`18.14s`) and batch-score (`56.17 ms`), and strongest during rapid transitions (`2.8102%` RMSE), but less suitable as the sole general-purpose forecaster due to steady-dry discretization error (`1.4984%` overall RMSE).

---

## 6. Generated Artifacts

- `experiments/model_comparison/results.json` — Full structured metrics, latencies, regimes, and XGBoost feature importances.
- `experiments/model_comparison/comparison_table.csv` — Tabular summary across all 4 models.
- `experiments/model_comparison/checkpoints/gru_best.pt` & `xgb_best.json` — Saved candidate checkpoints.
- `experiments/model_comparison/predictions/*.npy` — Test-set predictions for all 4 models (`52,014` samples each).
- `experiments/model_comparison/plots/*.png` — 4 visual comparison charts (`model_comparison_metrics.png`, `regime_rmse_comparison.png`, `irrigation_decision_comparison.png`, `xgb_feature_importance.png`).
