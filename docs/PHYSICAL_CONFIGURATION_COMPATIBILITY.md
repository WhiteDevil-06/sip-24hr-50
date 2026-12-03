# SoilCast — Phase 6 Physical Configuration & Model Compatibility

**Date:** 2026-12-03  
**Branch:** `feat/research-evolution`  
**Core Modules:** `backend/app/compatibility.py`, `backend/app/main.py`, `backend/app/schemas.py`

---

## 1. Supported Physical Configuration Contract

All trained SoilCast models (`SoilMoistureLSTM`, `SoilMoistureGRU`, `XGBRegressor`, and multi-horizon / rainfall-conditioned variants) are bound to the **IISc Berambadi 5-Sensor Profile (`iisc-berambadi-5feat-15min`)**:

| Sensor Feature | Agronomic Role | Depth | Unit | Cadence | Window Length |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `SM_50cm` | Root-zone soil moisture (target + input) | `50 cm` | `% VWC` | `15 min` | `96 steps (24h)` |
| `SM_5cm` | Near-surface moisture (infiltration cue) | `5 cm` | `% VWC` | `15 min` | `96 steps (24h)` |
| `Temp_50cm` | Root-zone soil temperature | `50 cm` | `degC` | `15 min` | `96 steps (24h)` |
| `Temp_5cm` | Surface soil temperature (ET driver) | `5 cm` | `degC` | `15 min` | `96 steps (24h)` |
| `Precipitation` | Surface rainfall depth | `0 cm` | `mm/15min` | `15 min` | `96 steps (24h)` |

---

## 2. Explicit Validation & Unsupported Setup Handling

Universal sensor compatibility is **intentionally not claimed** — sensor compatibility in SoilCast applies **exclusively to the single supported five-feature physical profile (`iisc-berambadi-5feat-15min`)**. `validate_physical_configuration()` enforces exact feature names, sensor depths (`50 cm` and `5 cm`), measurement units (`% VWC`, `degC`, `mm/15min`), 15-minute sampling interval, and 96-step sequence length:
- **`GET /api/v1/physical-configs`:** Exposes the supported setup, two illustrative unsupported setups (`shallow-30cm-hourly`, `raw-ratio-units-15min`), and explicit adaptation guidance.
- **`POST /api/v1/physical-configs/validate`:** Inspects any proposed configuration and itemizes exact mismatches (`Depth mismatch`, `Unit mismatch`, `Unsupported sampling interval`, `Missing required sensor features`).
- **Inference Compatibility Guard (`config_id` check):** Enforced across `POST /api/v1/predict`, `POST /api/v1/predict/rolling-step` (preserving `config_id` on `updated_window`), and all Phase 7 research endpoints (`/compare-models`, `/multi-horizon`, `/trajectory`, `/rainfall-scenarios`), rejecting incompatible configurations with **HTTP 422** and an explicit explanation **before** scaling or model execution.

### Why Adaptation & Retraining Are Required for Other Setups
Deploying SoilCast at a site with different depths (e.g., 30 cm instead of 50 cm), fractional units (`m3/m3` instead of `% VWC`), fewer sensors, or hourly cadence requires:
1. Re-aligning historical sensor logs and resampling/interpolating to target cadence.
2. Refitting training-only normalization scalers (`MinMaxScaler`).
3. Retraining or fine-tuning the forecasting model weights on the site-specific dataset.
