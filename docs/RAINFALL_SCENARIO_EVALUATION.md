# SoilCast — Phase 4 Scenario-Based Future Rainfall Evaluation

**Date:** 2026-12-02  
**Branch:** `feat/research-evolution`  
**Experiment Directory:** `experiments/rainfall_scenarios/`  
**Model:** `SoilMoistureRainConditionedGRU` (2-layer GRU `h=64` + 24-hour future rainfall covariate fusion head)  
**Irrigation Threshold:** `SM_50cm < 18.0% VWC`

---

## 1. Scientific Design & Distinction from Unconditional Models

The Phase 1–3 models (`SoilMoistureLSTM`, `SoilMoistureGRU`) only observe **historical** precipitation (`t-95..t`) and cannot accept hypothetical future rainfall assumptions. To evaluate future rainfall scenarios scientifically without faking curves or altering historical inputs:
- We trained `SoilMoistureRainConditionedGRU` (`experiments/rainfall_scenarios/models.py`) on `2016–2022` (`stride=4`, `N=32,594`) with `2023` validation (`Val MSE = 0.000565`, `train_time = 365.69s`).
- The model fuses the 96-step historical GRU representation (`64` dims) with a **24-hour future rainfall covariate vector** (`24` hourly buckets, normalized by `40.0 mm/h`) to output a conditional 24-step `SM_50cm` trajectory.
- **Explicit Scientific Disclosure:** Outputs from this model are **conditional scenario forecasts** (*"given assumed future rainfall X mm"*), **not** guaranteed weather forecasts, and are kept strictly distinct from unconditional historical-only forecasts.

---

## 2. Empirical Ablation on Held-Out Test Set (`2024–2025`, $N = 52,014$)

| Evaluation Subset | Condition | MAE (% VWC) | RMSE (% VWC) | $R^2$ |
| :--- | :--- | :---: | :---: | :---: |
| **All Test Windows ($N=52,014$)** | Actual future rain covariate | 0.7993 | 1.3082 | 0.8561 |
| **Future-Rain Events ($N=12,029$, $>2\text{ mm}$)** | **With future rain covariate** | **1.0021** | **1.7539** | **0.6366** |
| **Future-Rain Events ($N=12,029$, $>2\text{ mm}$)** | Zero-rain assumption baseline | 1.4973 | 2.2967 | 0.3769 |

- Providing future rainfall covariates reduces RMSE during actual rain events by **23.6%** (`2.2967%` $\rightarrow$ `1.7539%`) and nearly doubles $R^2$ (`0.3769` $\rightarrow$ `0.6366`), showing an association under supplied future rainfall. See [corrected complete-case scores](observed_metrics.json).
- **Oracle Experiment vs. Deployable Scenario Distinction:** The held-out test ablation above supplies **observed actual future rainfall (`R_test`)** as model input and is therefore an **oracle upper-bound experiment** (actual future precipitation is unknown when a real-time forecast is issued). In operational use, SoilCast keeps three modes strictly distinct: (1) unconditional historical-only forecasts (`Phase 1–3`), (2) oracle infiltration validation (`Table 2` above), and (3) user-specified **conditional what-if scenarios** (`0 mm`, `5 mm`, `25 mm`, custom) that evaluate soil response *if* an assumed rainfall total occurs rather than predicting weather.

---

## 3. Conditional Scenario Comparison (`HIST-005-WINTER`, Current `SM_50cm = 15.5%`)

| Scenario | Assumed Future Rain | Min Predicted SM | End Predicted SM (+24h) | $\Delta$ vs. No Rain (+24h) | Hours `< 18.0%` | Recommendation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Scenario A: No Rain** | `0.0 mm` | 14.340% | 14.745% | — | 24 / 24 | `IRRIGATION_INDICATED` |
| **Scenario B: Light Rain** | `5.0 mm` | 15.007% | 15.374% | **+0.63 pp** | 24 / 24 | `IRRIGATION_INDICATED` |
| **Scenario C: Heavy Rain** | `25.0 mm` | 17.045% | 17.892% | **+3.15 pp** | **7 / 24** | `IRRIGATION_INDICATED` (brief dips) |

- Under **No Rain (0 mm)**, root-zone moisture remains depressed (`14.34%–14.75%`) for all 24 hours.
- Under **Light Rain (5 mm)**, moisture rises modestly (`+0.63 pp`), insufficient to lift the root zone above `18.0%`.
- Under **Heavy Rain (25 mm)**, moisture increases by **`+3.15 pp`** at `+24h` and climbs above `18.0%` for `17` of the `24` hours (`18.0%–19.3%` peak).
- **Heuristic Rainfall Timing Disclosure:** When constructing hypothetical scenario vectors via `build_rain_scenario_vector()`, total assumed rainfall (`5 mm`, `25 mm`, or custom) is distributed **with weights 5%, 10%, 15%, 25%, 20%, 12%, 8%, 5% across forecast hours `+4h` through `+11h` (`8` hourly buckets)** as a standardized storm-timing heuristic rather than a meteorological numerical weather prediction (NWP) hyetograph.

---

## 4. Generated Artifacts

- `experiments/rainfall_scenarios/models.py` — `SoilMoistureRainConditionedGRU` & `build_rain_scenario_vector()`.
- `experiments/rainfall_scenarios/run_rainfall_scenarios.py` — Training, ablation, and scenario evaluation script.
- `experiments/rainfall_scenarios/results.json` — Complete ablation and 3-scenario trajectories.
- `experiments/rainfall_scenarios/plots/rainfall_scenarios_comparison.png` — Visual comparison of 0 mm, 5 mm, and 25 mm trajectories.
- `tests/test_phase4_rainfall_scenarios.py` — Unit tests (**2/2 passed**).
