# SoilCast — Phase 0 Baseline Implementation Report

**Audit Date:** 2026-12-02  
**Branch:** `feat/research-evolution` (branched from `main` at `776b031`)  
**Scope:** Read-only baseline inspection and verification prior to Phase 1 experiments.

---

## 1. Existing Functionality Summary

SoilCast currently operates as a full-stack, 24-hour ahead root-zone soil moisture forecasting and irrigation advisory application:
- **ML Pipeline (`src/`, `scripts/`):** Chronological data ingestion from IISc Berambadi 15-minute CSVs (2016–2025, excluding 2021), training-only `MinMaxScaler` fitting, gap-aware 96-step sliding window generation, Naïve Persistence baseline, Univariate LSTM, and Multivariate LSTM training/evaluation.
- **Serving Backend (`backend/`):** FastAPI service loading `models/best_model.pt` and `models/scaler_metadata.json` at startup, validating 96-step 5-feature payloads, running CPU PyTorch inference, computing agronomic irrigation advisories, and serving 5 curated 2024 historical test samples.
- **Web Frontend (`frontend/`):** Next.js 15 single-page dashboard (`frontend/app/page.tsx`) with 5 navigation views (`Simulation & Inference`, `Forecast Dynamics`, `Model Evaluation`, `Irrigation Guidance`, `Scenario Data`), supporting Custom Simulation (3 presets + custom parameter sliders) and Historical Dataset Replay (5 real 2024 test windows with retrospective ground-truth comparison).

---

## 2. Existing Model Architecture & Checkpoints

Verified directly from `src/model.py`, `models/model_metadata.json`, and checkpoint loading:

| Property | Multivariate LSTM (Deployed) | Univariate LSTM (Candidate) |
| :--- | :--- | :--- |
| **Class** | `SoilMoistureLSTM` (`src/model.py`) | `SoilMoistureLSTM` (`src/model.py`) |
| **Checkpoint File** | `models/best_model.pt` (219,061 bytes) | `models/lstm_univariate.pt` (215,055 bytes) |
| **Input Shape** | `[batch, 96, 5]` | `[batch, 96, 1]` |
| **Input Features** | `SM_50cm`, `SM_5cm`, `Temp_50cm`, `Temp_5cm`, `Precipitation` | `SM_50cm` |
| **Recurrent Core** | 2-layer `nn.LSTM`, `hidden_size=64`, `dropout=0.2` | 2-layer `nn.LSTM`, `hidden_size=64`, `dropout=0.2` |
| **Regression Head** | `Linear(64, 32) -> ReLU -> Dropout(0.2) -> Linear(32, 1)` | `Linear(64, 32) -> ReLU -> Dropout(0.2) -> Linear(32, 1)` |
| **Trainable Parameters** | **53,569** (verified via PyTorch load) | **52,545** (verified via PyTorch load) |
| **Training Config** | `epochs=8`, `batch_size=512`, `stride=4`, `lr=0.001`, `Adam(weight_decay=1e-5)`, `MSELoss`, `ReduceLROnPlateau`, `patience=3` | Same training pipeline (`stride=4` in `run_phase4_univariate_lstm.py`) |
| **Output** | Scalar `SM_50cm` at `t + 96` (24 hours ahead) | Scalar `SM_50cm` at `t + 96` (24 hours ahead) |

---

## 3. Existing Empirical Metrics (Held-Out Test Set: 52,014 Windows)

Recorded in `docs/EXPERIMENTS.md`, `models/model_metadata.json`, and `backend/app/main.py`:

| Model | Test MAE (% VWC) | Test RMSE (% VWC) | Test R² | Validation (2023) |
| :--- | :---: | :---: | :---: | :--- |
| **Naïve Persistence (`EXP-000`)** | 0.6949 | 1.4206 | 0.8303 | `y_hat(t+96) = y(t)` |
| **Univariate LSTM (`EXP-001`)** | **0.6639** | **1.2772** | **0.8628** | — |
| **Multivariate LSTM (`EXP-002`)** | 0.7271 | 1.2798 | 0.8623 | MAE 0.6594, RMSE 1.5628, R² 0.8268 |

*Note:* Multivariate LSTM was selected for serving because it responds to surface precipitation and multi-depth thermal gradients during infiltration/transition events, whereas Univariate LSTM and Persistence are blind to rainfall until it reaches 50 cm. However, **neither GRU nor XGBoost has been evaluated yet**, and **no irrigation classification metrics (Precision/Recall/F1) have been computed on the test set**.

---

## 4. Existing Data Splits & Leakage Audit

Verified directly on `src/preprocessing.py`, `data/processed/*.npy`, and `data/processed/meta_test.csv`:
- **Chronological Partitioning (`split_chronological`):**
  - **Train:** `2016-01-01` to `2022-12-31` (excluding `2021` hardware transition year) $\rightarrow$ `X_train.npy`: `(130376, 96, 5)`, `float32`, range `[0.0000, 1.0000]`.
  - **Validation:** `2023-01-01` to `2023-12-31` $\rightarrow$ `X_val.npy`: `(33716, 96, 5)`, `float32`, range `[0.0000, 0.9109]`.
  - **Test:** `2024-01-01` to `2025-06-30` (`meta_test.csv` first `input_start`: `2024-01-01 00:00:00`, last `target_time`: `2025-06-30 08:45:00`) $\rightarrow$ `X_test.npy`: `(52014, 96, 5)`, `float32`, range `[0.0000, 1.0000]`.
- **Scaler Isolation:** `MinMaxScaler(0, 1)` in `fit_scalers()` is fit strictly on `train_df` and serialized to `models/feature_scaler.pkl`, `models/target_scaler.pkl`, and `models/scaler_metadata.json` (`SM_50cm` max = `55.0`, `SM_5cm` max = `56.0`, `Temp_50cm` `[16.861, 33.8]`, `Temp_5cm` `[15.0, 35.7]`, `Precipitation` `[0.0, 26.8]`).
- **Gap & Horizon Integrity:** `create_sliding_windows()` segments across gaps `> 30.0 min` and enforces `t_target - t_end == 24h` exactly.
- **Minor Caveat Observed:** Inside `fit_scalers()` and `create_sliding_windows()`, `.ffill().bfill()` is applied per split. Using `.bfill()` at the very start of a split is minor, and within `create_sliding_windows()` the 30-minute segment check prevents bridging long outages, though any future multi-horizon preprocessing should avoid `.bfill()` across missing leading rows.

---

## 5. Existing API & Frontend Behaviour

### Backend (`backend/app/main.py`, `schemas.py`, `inference.py`)
- `GET /health` and `GET /api/health`: Return service status, `model_loaded`, `SoilMoistureLSTM-v1`, `features_count=5`, `device="cpu"`.
- `POST /api/v1/predict`: Validates 96 monotonic 15-min timestamps and 5 finite 96-element feature arrays, scales via `scaler_metadata.json`, runs `SoilMoistureLSTM`, inverts scaling, returns `predicted_sm_50cm`, `current_sm_50cm`, `predicted_change_24h`, and `irrigation_advisory`.
- `GET /api/v1/metrics`: Returns static benchmark dict for `persistence_baseline`, `univariate_lstm`, and `multivariate_lstm_champion`.
- `GET /api/v1/historical-samples` & `GET /api/v1/historical-samples/{sample_id}`: Serves 5 curated 2024 test samples from `data/historical_samples.json` without leaking `actual_future_sm_50cm` into `features`.
- `GET /api/forecast`: Dashboard-ready wrapper returning a 24h observed + 24h forecast trajectory.

### Frontend (`frontend/app/page.tsx`, `frontend/lib/api.ts`)
- Single-page Next.js 15 App Router dashboard (`package.json`: Next `^15.1.6`, React `^19.0.0`, Recharts `^2.15.0`).
- **Mode A (Custom Simulation):** Synthesizes 96-step curves (`synthesizeTimeSeries()`) for 3 presets (`drought`, `storm`, `drying`) or `custom` sliders, calling `POST /api/v1/predict`. Has an offline local fallback if backend is unreachable.
- **Mode B (Historical Dataset Replay):** Fetches 5 real 2024 test windows via `/api/v1/historical-samples/{id}`, runs `POST /api/v1/predict`, and displays a Retrospective Ground-Truth Comparison banner (`|y - y_hat|`).
- **Chart Note:** `chartTrajectory` currently interpolates intermediate hourly points (`+1h` to `+24h`) smoothly (`progress^0.85`) between `current_sm_50cm` and the scalar `predicted_sm_50cm` at `+24h` because the current model only outputs a single scalar at `t + 96`. (Phase 3 will address genuine multi-step trajectories.)

---

## 6. Existing Irrigation Decision Logic

Verified in `backend/app/inference.py` (`build_irrigation_advisory`) and aligned in `frontend/app/page.tsx`:
- `predicted_sm < 10.0%`: `CRITICAL_DEFICIT`, `action_required=True`, `urgency="immediate"` (frontend fallback uses `"emergency"` — minor string difference to standardize in Phase 3/7).
- `10.0% <= predicted_sm < 18.0%`: `DEFICIT_ALERT`, `action_required=True`, `urgency="high"`.
- `18.0% <= predicted_sm <= 35.0%`: `OPTIMAL_MOISTURE`, `action_required=False`, `urgency="none"`.
- `predicted_sm > 35.0%`: `EXCESS_MOISTURE`, `action_required=False`, `urgency="none"`.
- **Limitation:** Decision is based solely on the scalar `t + 24h` endpoint, not whether moisture crosses below `18.0%` or `10.0%` at any intermediate point in `[t+1, t+96]`.

---

## 7. Baseline Verification Results (2026-12-02)

Executed `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe -m pytest tests/ -v`:
- **Result:** **42 passed, 4 warnings in 221.35s** (Exit code `0`).
- **Coverage:** Health, `/api/v1/predict` validation & numerical parity (`< 10^-5`), historical samples API, irrigation threshold boundaries, persistence baseline, security checks, documentation checks, model artifact finite output, CORS, preprocessing split/leakage/scaler roundtrip.

---

## 8. Identified Implementation Risks & Gaps

1. **Missing `xgboost` Dependency:** `xgboost` is **not installed** in `.venv` (`torch 2.14.1+cpu`, `sklearn 1.9.1`, `numpy 2.5.4`, `pandas 3.0.6`, `matplotlib 3.11.2` are installed). Must install `xgboost` in `.venv` at the start of Phase 1.
2. **Hardcoded `24h` Horizon in `PreprocessingPipeline`:** `src/preprocessing.py` line 269 hardcodes `expected_delta = np.timedelta64(24, "h")`. Phase 2 (Multi-Horizon: 1h, 4h, 8h, 12h, 15h, 24h, 48h) must parameterize `expected_delta = np.timedelta64(horizon * 15, "m")` and generate horizon-specific datasets without overwriting existing `data/processed/` 24h tensors.
3. **Scalar vs. Trajectory Forecasting:** Current LSTM outputs 1 scalar (`t+96`), and the UI interpolates intermediate hours visually. Phase 3 requires genuine multi-step or multi-horizon trajectory forecasting to answer forecast-window threshold crossing (`Task B`).
4. **Future Rainfall Conditioning:** Current `Precipitation` is historical only (`t-95..t`). Phase 4 must introduce a scientifically valid rainfall-conditioned mechanism rather than perturbing historical inputs or faking chart curves.
5. **Urgency String Minor Mismatch:** Backend emits `urgency="immediate"` for `CRITICAL_DEFICIT`, whereas frontend offline fallback emits `"emergency"`. Standardize during decision-engine integration.
6. **CPU Training Runtime:** No GPU is available (`torch 2.14.1+cpu`). Training multiple horizons (7 horizons × LSTM/GRU) on 130k windows will require disciplined `stride` subsampling and experiment budgeting.
