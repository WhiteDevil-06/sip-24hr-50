# SoilCast — Phase 2 Multi-Horizon Evaluation Report

**Date:** 2026-12-02  
**Branch:** `feat/research-evolution`  
**Experiment Directory:** `experiments/multi_horizon/`  
**Evaluation Dataset:** Held-Out Chronological Test Split (`2024-01-01` to `2025-06-30`, $N = 51,822$ aligned windows where all targets up to $t+48\text{h}$ exist)  
**Irrigation Threshold:** `SM_50cm < 18.0% VWC`

---

## 1. Horizon Definitions & Forecasting Strategies

All models were evaluated on the **exact same 51,822 test windows** (`128,089` train windows, `stride=4` $\rightarrow$ `32,023` training samples; `33,332` validation windows) using frozen training-only scalers from `models/`.

| Horizon Label | Step Offset ($H$) | Target Timestamp Definition | Agronomic Lead Time Role |
| :---: | :---: | :--- | :--- |
| **1h** | $t + 4$ | `t_end + 60 min` | Immediate short-term sensor check |
| **4h** | $t + 16$ | `t_end + 240 min` | Intra-day pump prep |
| **8h** | $t + 32$ | `t_end + 480 min` | Same-day shift planning |
| **12h** | $t + 48$ | `t_end + 720 min` | Half-day / overnight planning |
| **15h** | $t + 60$ | `t_end + 900 min` | Infiltration-lag midpoint (6–18h percolation) |
| **24h** | $t + 96$ | `t_end + 1440 min` | Full diurnal cycle / daily irrigation schedule |
| **48h** | $t + 192$ | `t_end + 2880 min` | 2-day early-warning outlook |

### Model Strategies Implemented (No Silent 24h Reuse)
- **Naïve Persistence:** $\hat{y}_{t+H} = y_t$ for each horizon $H$.
- **Multi-Output LSTM (`lstm_multi_horizon.pt`):** Shared 2-layer `nn.LSTM` (`hidden_size=64`, `dropout=0.2`) with a 7-dimensional linear projection head (`[batch, 7]`), trained jointly across all 7 horizons (`epochs=8`, `stride=4`, `Val MSE = 0.000801`).
- **Multi-Output GRU (`gru_multi_horizon.pt`):** Shared 2-layer `nn.GRU` (`hidden_size=64`, `dropout=0.2`) with a 7-dimensional linear projection head (`[batch, 7]`), trained identically (`Val MSE = 0.000680`).
- **Direct XGBoost (7 models, `xgb_1h.json` ... `xgb_48h.json`):** 7 separate `XGBRegressor(max_depth=4, lr=0.05, tree_method="hist")` models trained independently on the 81 leakage-free lag/hydrological features for each target horizon.

---

## 2. Model × Horizon Comparison Matrix (`Test N = 51,822`)

### 2.1 RMSE (% VWC) & $R^2$ Across Horizons

| Model | 1h | 4h | 8h | 12h | 15h | 24h | 48h |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Persistence** | 0.9329 (0.9269) | 1.1307 (0.8927) | 1.2240 (0.8743) | 1.2854 (0.8614) | 1.3200 (0.8538) | 1.4226 (0.8302) | 1.6510 (0.7714) |
| **Multi-Output LSTM** | 0.8424 (0.9404) | 1.0765 (0.9027) | 1.1815 (0.8829) | 1.6663 (0.7670) | 1.2151 (0.8761) | 1.4245 (0.8298) | 1.6223 (0.7793) |
| **Multi-Output GRU** | 0.8172 (0.9439) | 1.1091 (0.8968) | 1.1831 (0.8825) | 1.3133 (0.8553) | **1.1873** (**0.8817**) | **1.2689** (**0.8649**) | **1.5874** (**0.7887**) |
| **Direct XGBoost (7)** | **0.8046** (**0.9457**) | **0.9664** (**0.9216**) | **1.1093** (**0.8967**) | **1.2319** (**0.8727**) | 1.2919 (0.8600) | 1.5547 (0.7972) | 1.7317 (0.7486) |

*(Values shown as `RMSE (% VWC) (R²)` — bold indicates best RMSE/$R^2$ per horizon.)*

### 2.2 Decision F1-Score & Onset Crossing Recall (`< 18.0% VWC`)

| Model | 1h | 4h | 8h | 12h | 15h | 24h | 48h |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Persistence (F1 / Onset)** | 0.9609 / 0.00% | 0.9532 / 0.00% | 0.9483 / 0.00% | 0.9449 / 0.00% | 0.9424 / 0.00% | 0.9332 / 0.00% | 0.9083 / 0.00% |
| **Multi-Output LSTM** | 0.9624 / **76.33%** | 0.9550 / 84.51% | **0.9503** / **85.18%** | 0.8468 / 7.54% | 0.9305 / 24.11% | 0.9418 / **81.58%** | 0.8671 / 10.01% |
| **Multi-Output GRU** | **0.9640** / 67.82% | 0.9399 / **91.36%** | 0.9159 / 16.89% | 0.9291 / **93.65%** | 0.9381 / 28.50% | **0.9440** / 70.92% | **0.9174** / **87.03%** |
| **Direct XGBoost (7)** | 0.9630 / 28.92% | **0.9553** / 38.94% | 0.9471 / 43.35% | **0.9385** / 57.68% | **0.9354** / **60.29%** | 0.9240 / 68.34% | 0.8893 / 65.19% |

---

## 3. Key Experimental Findings

1. **Error Increases with Horizon, but Differently by Architecture:**
   - **Persistence & XGBoost** degrade steadily from `1h` (`0.93%` / `0.80%` RMSE) to `24h` (`1.42%` / `1.55%`) and `48h` (`1.65%` / `1.73%`).
   - **Short Horizons (`1h`, `4h`, `8h`, `12h`):** **Direct XGBoost** achieves the best RMSE (`0.8046%` to `1.2319%`) because immediate lag features dominate short-term dynamics and each XGBoost tree is dedicated to a single horizon.
   - **Longer Horizons (`15h`, `24h`, `48h`):** **Multi-Output GRU** takes the lead (`1.1873%` at `15h`, `1.2689%` at `24h`, `1.5874%` at `48h`), outperforming Persistence, Direct XGBoost, and the shared Multi-Output LSTM.
2. **Multi-Output Sharing Trade-off & Architectural Asymmetry (Audit-Verified):**
   - **Asymmetric Model Capacity:** `Direct XGBoost` trains **7 separate single-horizon models** (`xgb_1h.json` through `xgb_48h.json`), whereas `Multi-Output LSTM` and `Multi-Output GRU` each train **a single shared encoder and 7-output bottleneck** (`Linear(64, 32) -> ReLU -> Dropout(0.2) -> Linear(32, 7)`) under unweighted joint MSE for 8 epochs. Comparisons between 7 dedicated tree ensembles and 1 shared multi-output recurrent network are therefore structurally asymmetric, and `Multi-Output LSTM` at `24h` (`1.4245%` RMSE) should not be conflated with the dedicated single-output Phase 1 `models/best_model.pt` (`1.2798%` RMSE).
   - **Verified Root Cause of the 12h Multi-Output LSTM Spike (`1.6663%` RMSE):** Independent audit ruled out target-index misordering or inverse-scaling errors and verified that the exact same positive bias occurs on both splits — **`12h` Validation RMSE = `1.8850%` (`bias = +1.3068% VWC`)** and **`12h` Test RMSE = `1.6663%` (`bias = +1.1464% VWC`)**, flanked by alternating biases across horizons (`-0.5135%` at `8h`, `+0.4100%` at `15h`, `-0.5838%` at `24h`, `+0.6189%` at `48h`). This systematic `+1.15%` positive bias at `12h` also explains why Multi-Output LSTM's `12h` onset crossing recall drops to `7.54%`.
   - By contrast, **Multi-Output GRU** (`Val MSE = 0.000680`) converged more smoothly across the 7-output head, achieving `1.2689%` RMSE (`R² = 0.8649`) at `24h`.
3. **Practical Irrigation Horizon Selection:**
   - **`1h`–`4h`:** Highest numerical precision (`R² > 0.90`), but insufficient lead time for farm irrigation scheduling or pump allocation.
   - **`15h`–`24h`:** Best operational balance. `15h` aligns with the 6–18h vertical infiltration lag (`RMSE 1.1873%`, `R² 0.8817` with GRU), while **`24h`** provides a full diurnal planning cycle with strong accuracy (`RMSE 1.2689%` Multi-Output GRU / `1.2798%` dedicated LSTM, `R² > 0.86`) and high F1 (`0.9440`).
   - **`48h`:** Useful only as an advisory outlook (`R² ~0.79`, `RMSE ~1.59%`), as unmeasured future rainfall/evapotranspiration limits 2-day predictability.

---

## 4. Generated Artifacts

- `experiments/multi_horizon/dataset.py` — Aligned 7-horizon window builder (`51,822` test windows).
- `experiments/multi_horizon/models.py` — `SoilMoistureMultiHorizonLSTM` & `SoilMoistureMultiHorizonGRU`.
- `experiments/multi_horizon/run_multi_horizon.py` — Training & evaluation pipeline across all 4 models × 7 horizons.
- `experiments/multi_horizon/results.json` & `horizon_matrix.csv` — Complete empirical matrix.
- `experiments/multi_horizon/plots/multi_horizon_curves.png` — RMSE, $R^2$, and Onset Recall curves from `1h` to `48h`.
- `tests/test_phase2_multi_horizon.py` — Unit tests verifying multi-output shapes and exact horizon timestamp alignment (**2/2 passed**).
