# SoilCast — Master Development Plan

**Project:** SoilCast — Deep Learning-Based Soil Moisture Prediction for Smart Irrigation  
**Branch:** `feat/research-evolution`  
**Target Variable:** Root-zone soil moisture at 50 cm depth (`SM_50cm`, % Volumetric Water Content)  
**Fixed Physical Input Configuration:** 5 features (`SM_50cm`, `SM_5cm`, `Temp_50cm`, `Temp_5cm`, `Precipitation`), 96 historical steps at 15-minute cadence (24 hours)  
**Guiding Principle:** *Research first, implementation second, validation always. Build SoilCast one verified phase at a time.*

---

## 1. Central Research Objective & Module Separation

> *"Can historical soil and environmental observations be used to forecast future root-zone soil moisture and determine whether irrigation is likely to be required within a future time window?"*

All development strictly preserves logical separation between two core modules:
1. **Module 1 — Inference Engine:** Consumes historical `(96, 5)` observations, applies training-only scaling, executes the forecasting model(s), and outputs predicted soil moisture values or trajectories.
2. **Module 2 — Irrigation Decision Engine:** Interprets forecasted soil moisture against agronomic thresholds (`10.0%` PWP, `18.0%` MAD, `35.0%` FC), detects threshold crossings, compares conditional rainfall scenarios, and generates human-readable explanations.

---

## 2. Preservation & Scientific Integrity Rules

1. **Preserve Baseline Assets:** `models/best_model.pt`, `models/lstm_univariate.pt`, `models/feature_scaler.pkl`, `models/target_scaler.pkl`, `models/scaler_metadata.json`, and `data/raw/` remain untouched as the verified reference baseline.
2. **Chronological Discipline:** Train (`2016–2022` excl. `2021`), Validation (`2023`), Test (`2024–2025`). Never shuffle across time before splitting; never fit scalers on validation/test splits.
3. **Zero Lookahead Leakage:** Future target observations and future rainfall are never leaked into historical model inputs unless explicitly modeled as known future covariates in Phase 4 under identical train/eval definitions.
4. **Honest Empirical Selection:** No model (LSTM, GRU, XGBoost) and no horizon (1h–48h) is assumed optimal in advance; every selection must be justified by both forecasting accuracy and irrigation decision utility.
5. **Phase-Gate Protocol:** Each phase is implemented, tested, documented, committed on `feat/research-evolution`, and approved before starting the next phase.

---

## 3. Phased Roadmap & Deliverables

| Phase | Title | Core Objective | Primary Deliverables | Gate Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | **Baseline Audit & Experiment Design** | Verify existing codebase, splits, artifacts, tests, and risks before new experiments. | `docs/SOILCAST_MASTER_DEVELOPMENT_PLAN.md`, `docs/BASELINE_IMPLEMENTATION_REPORT.md` | All 42 baseline tests pass; zero unrelated code changes; Git checkpoint created. |
| **Phase 1** | **Model Comparison Experiment** | Fairly compare Multivariate **LSTM**, **GRU**, **XGBoost** (lagged/tabular), and **Persistence** on 24h (`t+96`) forecasting and irrigation decision metrics. | `experiments/model_comparison/*`, `docs/MODEL_COMPARISON_REPORT.md` | Identical splits & scalers; regression (MAE, RMSE, R², latency, params) + irrigation decision metrics (Precision, Recall, F1, false/missed alerts) reported. |
| **Phase 2** | **Multi-Horizon Forecasting Experiment** | Evaluate LSTM, GRU, XGBoost, and Persistence across **1h, 4h, 8h, 12h, 15h, 24h, 48h** horizons. | `experiments/multi_horizon/*`, `docs/MULTI_HORIZON_EVALUATION_REPORT.md` | Complete model × horizon matrix; explicit target timestamp definitions; evidence-based operational horizon selection. |
| **Phase 3** | **Forecast-Window Irrigation Requirement** | Compare fixed-time (`t+H`) forecasting vs. forecast-window threshold crossing (`min SM <= threshold` within `[t+1, t+H]`). | `experiments/forecast_window/*`, `docs/IRRIGATION_WINDOW_DECISION_REPORT.md` | Multi-step trajectory generation; ground-truth crossing labels; Precision/Recall/F1/FPR/FNR comparison vs. scalar baseline. |
| **Phase 4** | **Scenario-Based Future Rainfall Forecasting** | Compare **No Rain (0 mm)**, **Light Rain (e.g., 5 mm)**, **Heavy Rain (e.g., 25 mm)**, and custom rainfall assumptions using a scientifically valid conditioned approach. | `experiments/rainfall_scenarios/*`, `docs/RAINFALL_SCENARIO_EVALUATION.md` | Conditioned forecasting or validated water-balance simulation clearly distinguished from unconditional LSTM; conditional disclosure in UI/API. |
| **Phase 5** | **Repeated Inference & Rolling Updates** | Demonstrate rolling 96-step window updates as new observations arrive without model retraining. | `backend/` rolling inference support, `docs/ROLLING_INFERENCE_REPORT.md` | Step-by-step prediction history preservation; zero future leakage; tested on historical & simulated streams. |
| **Phase 6** | **Physical Configuration & Model Compatibility** | Enforce explicit validation of sensor features, depths, units, and 15-min cadence; reject unsupported configs cleanly. | Configuration schema & validator in `backend/`, compatibility UI state | Unsupported configurations return clear explanatory validation errors without invoking model inference. |
| **Phase 7** | **Complete Website Simulation System** | Redesign/evolve Next.js UI to unify Simulation, Historical Replay, Rolling Simulation, Multi-Horizon, Rainfall Scenarios, and Decision Display. | Updated `frontend/` components & API integration | No hardcoded demo outputs; all views backed by live FastAPI inference and decision engine. |
| **Phase 8** | **Final Integration & Validation** | Execute end-to-end Tests A–H across backend, frontend, integration, and browser workflows. | `docs/FINAL_SYSTEM_ARCHITECTURE.md`, test logs, screenshots | All 8 E2E workflows (Tests A–H) verified with empirical evidence. |

---

## 4. Exact Files Involved per Upcoming Phase

| Phase | Existing Files Touched / Referenced | New Files / Directories to Create |
| :--- | :--- | :--- |
| **Phase 1** | `src/preprocessing.py`, `src/model.py`, `src/baseline.py`, `src/metrics.py`, `src/train.py`, `data/processed/*` | `experiments/model_comparison/` (scripts, configs, checkpoints, plots, results JSON/CSV), `docs/MODEL_COMPARISON_REPORT.md` |
| **Phase 2** | `src/preprocessing.py` (horizon parameterization), `src/model.py`, `src/baseline.py`, `data/raw/*` | `experiments/multi_horizon/` (horizon dataset builder, training/eval scripts, matrix CSV/plots), `docs/MULTI_HORIZON_EVALUATION_REPORT.md` |
| **Phase 3** | `backend/app/inference.py` (reference thresholds), `src/metrics.py`, `data/raw/*` | `experiments/forecast_window/` (multi-step / trajectory forecaster, crossing evaluator), `docs/IRRIGATION_WINDOW_DECISION_REPORT.md` |
| **Phase 4** | `src/preprocessing.py`, `backend/app/inference.py`, `data/raw/*` | `experiments/rainfall_scenarios/` (future-rain-conditioned model or water-balance module), `docs/RAINFALL_SCENARIO_EVALUATION.md` |
| **Phase 5** | `backend/app/main.py`, `backend/app/schemas.py`, `backend/app/inference.py`, `data/historical_samples.json` | Rolling inference endpoint & state helper in `backend/app/`, `docs/ROLLING_INFERENCE_REPORT.md`, tests in `tests/` |
| **Phase 6** | `backend/app/schemas.py`, `backend/app/main.py`, `models/model_metadata.json`, `models/scaler_metadata.json` | Physical config registry & validator in `backend/app/`, validation tests in `tests/` |
| **Phase 7** | `frontend/app/page.tsx`, `frontend/lib/api.ts`, `frontend/app/globals.css`, `backend/app/main.py` | Modular `frontend/components/` (as needed for simulation, rolling replay, scenario comparison, decision display) |
| **Phase 8** | `tests/test_backend_api.py`, `tests/test_integration.py`, `tests/test_final_validation.py`, `README.md`, `docs/API_CONTRACT.md` | `docs/FINAL_SYSTEM_ARCHITECTURE.md`, E2E test suite for Tests A–H |
