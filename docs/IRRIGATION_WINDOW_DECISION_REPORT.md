# SoilCast — Phase 3 Forecast-Window Irrigation Decision Report

**Date:** 2026-12-02  
**Branch:** `feat/research-evolution`  
**Experiment Directory:** `experiments/forecast_window/`  
**Evaluation Dataset:** Held-Out Chronological Test Split (`2024-01-01` to `2025-06-30`, $N = 52,014$ windows)  
**Irrigation Threshold:** `SM_50cm < 18.0% VWC`

---

## 1. Task A vs. Task B Problem Formulation

- **Task A (Fixed-Time Scalar Forecasting):** Predict `SM_50cm` at a single future timestamp $t + 24\text{h}$ (`t + 96`) and trigger irrigation if $\hat{y}_{t+96} < 18.0\%$.
- **Task B (Forecast-Window Irrigation Requirement):** Predict a 24-step hourly trajectory $\hat{\mathbf{y}} = [\hat{y}_{t+1\text{h}}, \dots, \hat{y}_{t+24\text{h}}]$ and determine whether $\min_{h \in [1, 24]} \hat{y}_{t+h} < 18.0\%$, along with estimated crossing hour and hours spent below threshold.

### Ground-Truth Window Labels (Zero Leakage)
Evaluated against actual 15-minute observations across $[t+1, t+96]$ in `data/raw/` (`2024–2025`):
- **Total Test Windows:** `52,014`
- **Actual Window Crossings ($\min SM_{50\text{cm}} < 18.0\%$):** `49,723`
- **Actual Endpoint Crossings ($SM_{50\text{cm}}(t+24\text{h}) < 18.0\%$):** `38,510`
- **Transient Intra-Day Dips ($\min < 18.0\%$ while $t+24\text{h} \ge 18.0\%$):** **`11,213` windows (`21.6%` of test set)**

---

## 2. Trajectory Architecture

Both Task B models (`SoilMoistureTrajectoryGRU` and `SoilMoistureTrajectoryLSTM` in `experiments/forecast_window/models.py`) use a 2-layer recurrent encoder (`hidden_size=64`, `dropout=0.2`) and a dense 24-output projection head (`Linear(64, 32) -> ReLU -> Dropout(0.2) -> Linear(32, 24)`), trained on `stride=4` (`32,594` windows) with early stopping on `2023` validation data:
- **Trajectory GRU:** `Val MSE = 0.000680`, Mean Hourly Test RMSE = **`1.1899% VWC`**, Crossing Time MAE = `1.30 hours`.
- **Trajectory LSTM:** `Val MSE = 0.000687`, Mean Hourly Test RMSE = `1.2085% VWC`, Crossing Time MAE = **`1.23 hours`**.

---

## 3. Task A vs. Task B Empirical Comparison (`N = 52,014`)

| Approach | Type | Precision | Recall | F1-Score | FPR | FNR | False Alerts (FP) | Missed Events (FN) | Onset Crossing Recall ($N=11,152$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Task A: Persistence (`y_t`)** | Fixed-Time Scalar | 0.9993 | 0.7757 | 0.8734 | 0.0113 | 0.2243 | 26 | 11,152 | **0.00%** (0) |
| **Task A: 24h Scalar LSTM** | Fixed-Time Scalar | **0.9994** | 0.7769 | 0.8742 | **0.0100** | 0.2231 | **23** | 11,092 | 11.59% (1,292) |
| **Task B: 24h Trajectory GRU** | Forecast-Window | 0.9981 | **0.8999** | **0.9465** | 0.0362 | **0.1001** | 83 | **4,978** | **55.96%** (6,241) |
| **Task B: 24h Trajectory LSTM** | Forecast-Window | 0.9985 | 0.8979 | 0.9455 | 0.0288 | 0.1021 | 66 | 5,079 | 55.09% (6,144) |

---

## 4. Does Forecast-Window Prediction Add Value?

**Yes — decisively.**
1. **Eliminates the Intra-Day Blind Spot:** Because `11,213` test windows dipped below `18.0%` during the 24-hour window and later recovered (e.g., via afternoon/evening infiltration), scalar `t+24h` models missed over `11,092` window crossings (`FNR = 22.3%`).
2. **Cuts Missed Irrigation Events by 55%:** Switching to Task B (`min trajectory < 18.0%`) reduced missed events from `11,092` to `4,978` (Trajectory GRU) and `5,079` (Trajectory LSTM), raising F1-Score from `0.8742` to **`0.9465`** and Accuracy from `78.63%` to **`90.27%`**.
3. **Nearly 5× Higher Onset Crossing Recall:** On windows currently `>= 18.0%` that cross `< 18.0%` during the next 24h, Task B caught **`55.96%`** (GRU) and **`55.09%`** (LSTM) vs only `11.59%` for scalar LSTM and `0.00%` for Persistence, with minimal false-alert overhead (`66–83` FP out of `52,014` windows, `Precision > 0.998`).
4. **Actionable Timing Estimate:** When a crossing is detected, the trajectory estimates the crossing hour within **`1.23–1.30 hours` MAE** on average.

---

## 5. Generated Artifacts

- `experiments/forecast_window/dataset.py` — Trajectory + ground-truth window crossing dataset builder.
- `experiments/forecast_window/models.py` — `SoilMoistureTrajectoryGRU`, `SoilMoistureTrajectoryLSTM`, and `analyze_trajectory_window()`.
- `experiments/forecast_window/run_forecast_window.py` — Task A vs Task B evaluation runner.
- `experiments/forecast_window/results.json` & `window_comparison.csv` — Complete empirical metrics.
- `experiments/forecast_window/plots/task_a_vs_task_b.png` — Precision/Recall/F1 and hourly trajectory RMSE plot.
- `tests/test_phase3_forecast_window.py` — Unit tests (**3/3 passed**).
