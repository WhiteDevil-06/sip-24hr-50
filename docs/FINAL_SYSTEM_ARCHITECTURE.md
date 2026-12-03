# SoilCast — Final System Architecture (Phases 0–8)

**Project Title:** Deep Learning-Based Soil Moisture Prediction for Smart Irrigation  
**Repository Branch:** `feat/research-evolution`  
**Physical Contract:** 5 sensors (`SM_50cm`, `SM_5cm`, `Temp_50cm`, `Temp_5cm`, `Precipitation`) · 15-min interval · 96-step window (24h)  
**Target:** Root-zone volumetric water content at 50 cm depth (`SM_50cm`, `% VWC`)

---

## 1. End-to-End Modular Architecture

```mermaid
flowchart TD
    subgraph UI ["Next.js 15 Modular Frontend (:3000)"]
        CFG["Physical Config Selector (Phase 6)"]
        SIM["Mode A: Custom Simulation<br/>(Clearly Labeled Synthetic)"]
        HIST["Mode B: Historical Dataset Replay<br/>(5 Real 2024 Episodes)"]
        ROLL["Mode C: Rolling Simulation<br/>(Step-by-Step FIFO Updates)"]
        SCEN["Scenario Comparison View<br/>(0/5/25mm Rain + 4 Models + 7 Horizons)"]
        RES["Research Evaluation View<br/>(Live Phase 1-4 Benchmarks)"]
    end

    subgraph API ["FastAPI Serving Layer (:8000)"]
        GUARD["Physical Compatibility Guard<br/>(compatibility.py -> HTTP 422 on Mismatch)"]
        M1["Module 1: Forecasting Engine<br/>LSTM | GRU | XGBoost | Persistence<br/>Multi-Horizon (1h..48h) | 24h Trajectory<br/>Rain-Conditioned GRU | Frozen Rolling"]
        M2["Module 2: Irrigation Decision Engine<br/>(inference.py + forecast_window/models.py)<br/>PWP < 10% | MAD < 18% | Optimal 18-35% | FC > 35%"]
    end

    CFG --> GUARD
    SIM --> GUARD
    HIST --> GUARD
    ROLL --> GUARD
    SCEN --> GUARD
    GUARD --> M1 --> M2 --> UI
```

---

## 2. Research-Backed Design Decisions

| Phase | Research Question / Gap | Empirical Finding | Architectural Outcome |
| :---: | :--- | :--- | :--- |
| **Phase 1** | Is LSTM superior to GRU, XGBoost, and Persistence? | **LSTM** wins overall RMSE (`1.2798%`), $R^2$ (`0.8623`), Rain RMSE (`1.5153%`), and F1 (`0.9392`). **GRU** achieves highest Recall (`99.27%`, `89.17%` onset crossing recall). **XGBoost** wins rapid transitions (`2.8102%`) and batch speed (`56 ms`). | Serve all 4 models in `/api/v1/predict/compare-models`; retain LSTM as balanced default and expose GRU/XGBoost for comparison. |
| **Phase 2** | Is 24h the optimal forecast horizon? | **Direct XGBoost** leads `1h–12h` (`0.80%–1.23%` RMSE); **Multi-Output GRU** leads `15h–48h` (`1.19%` at `15h`, `1.27%` at `24h`, `1.59%` at `48h`). | Serve all 7 horizons via `/api/v1/predict/multi-horizon`; recommend `15h–24h` for practical irrigation planning. |
| **Phase 3** | Does trajectory prediction beat scalar `t+24h` decisions? | **`11,213`** test windows dip `<18%` intra-day before recovering at `t+24h`. **Task B Trajectory GRU** raises F1 (`0.8742` $\rightarrow$ `0.9465`), cuts missed events by **55%**, and achieves `1.30h` crossing-time MAE. | Replace UI chart interpolation with real 24h neural trajectory from `/api/v1/predict/trajectory` + crossing-hour display. |
| **Phase 4** | How to model future rainfall assumptions validly? | `SoilMoistureRainConditionedGRU` cuts rain-event RMSE by **23.6%** (`2.2967%` $\rightarrow$ `1.7539%`) when future rain covariates are provided. | Serve conditional `0 / 5 / 25 mm / custom` scenarios via `/api/v1/predict/rainfall-scenarios` with explicit conditional disclaimer. |
| **Phase 5** | How to update forecasts as new readings arrive? | Rolling 96-step FIFO buffer updates predictions continuously with SHA-256 proven weight immutability (`91e7c676...`). | Serve `/api/v1/rolling-episodes` and `/api/v1/predict/rolling-step` + Mode C Rolling Simulation in UI. |
| **Phase 6** | How to prevent silent sensor mismatches? | Explicit depth/unit/feature/cadence validation catches `30 cm / 60 min` and `m3/m3` mismatches before scaling. | Enforce `_assert_ready_and_compatible()` across all inference routes (HTTP `422` rejection). |

---

## 3. Known Scope Limitations & Non-Goals

1. **Physical Configuration Bound:** Models strictly support the 5-feature, 15-minute `SM_50cm` configuration; other sites/depths/units require data alignment, scaler refitting, and retraining.
2. **Conditional Rainfall Disclaimer:** Phase 4 scenario outputs assume hypothetical future rainfall inputs and are not probabilistic meteorological weather forecasts.
3. **Agronomic Threshold Calibration:** Default thresholds (`10%` PWP, `18%` MAD, `35%` FC) are site-specific reference bounds, not universal across soil textures or crops.
4. **No Physical Hardware Actuation:** System is simulation- and historical-replay-based; no automatic pump hardware or microcontroller control is connected.
5. **No Probabilistic Uncertainty Intervals:** Point forecasts and trajectories are provided without formal confidence/prediction intervals in the current scope.

---

## 4. Verification Summary

- **Automated Test Suite (`pytest tests/ -v`):** **64 / 64 tests passing** across Phases 0–8 (including unit tests, numerical parity, security checks, rolling-step compatibility guards, reconciled advisory boundary tests, and End-to-End Workflows A–H).
- **Frontend TypeScript Check (`tsc --noEmit`):** **0 errors**.
- **Live Servers:** FastAPI (`:8000`) and Next.js (`:3000`) verified live via HTTP endpoints. *(Interactive Chrome browser screenshots were blocked in this headless environment due to missing Chrome `DevToolsActivePort`.)*
