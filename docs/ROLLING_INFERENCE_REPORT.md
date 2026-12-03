# SoilCast — Phase 5 Rolling Inference & Repeated Updates Report

**Date:** 2026-12-03  
**Branch:** `feat/research-evolution`  
**Core Modules:** `backend/app/rolling.py`, `backend/app/main.py`, `backend/app/schemas.py`, `data/rolling_episodes.json`  
**Validation Artifacts:** `experiments/rolling_inference/results.json`, `experiments/rolling_inference/plots/rolling_updates.png`

---

## 1. Architecture & Weight Immutability Guarantee

Repeated inference updates forecasts as new environmental observations arrive **without retraining or altering model parameters**:
- **Rolling Buffer (`advance_rolling_window`):** Appends $K$ newly arrived 15-minute observations ($1 \le K \le 96$), enforces exact 15-minute continuity (`900s ± 1s`) after `current_window.timestamps[-1]`, and slices the newest 96 observations (`[-96:]`), strictly preventing any future observations from entering the window.
- **Frozen Model Execution (`execute_frozen_inference`):** Runs `torch.no_grad()` forward passes on the existing `models/best_model.pt` (`SoilMoistureLSTM`), computes `delta_from_previous_prediction`, generates updated irrigation advisories, and appends each result to a preserved `history` array.
- **Cryptographic Proof of Zero Retraining:** SHA-256 hash of all `SoilMoistureLSTM` `state_dict` tensors before and after 30+ rolling inference steps remained identical:
  `91e7c676f94994d0b08a1e6478381a0b1de696f38c687d957a61d17fc1350199`.
- **Scope Disclosure (Historical Replay & Simulated Streams Only):** Phase 5 rolling inference operates strictly on archived historical test-split episodes (`data/rolling_episodes.json` from `2024_V1.csv`) and mathematically synthesized incoming observation batches (`generate_simulated_incoming_observations`). No live field telemetry, physical IoT probes, or hardware pump controllers are connected.

---

## 2. Backend API Additions (`backend/app/main.py`)

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/api/v1/rolling-episodes` | `GET` | Lists curated 48h contiguous historical episodes (`ROLL-001-STORM`, `ROLL-002-DRYDOWN`) |
| `/api/v1/rolling-episodes/{episode_id}` | `GET` | Returns 192 contiguous 15-min steps (initial 96 steps + 96 incoming steps) and retrospective targets |
| `/api/v1/predict/rolling-step` | `POST` | Advances the 96-step rolling buffer, runs frozen inference, and returns updated window + history |

---

## 3. Empirical Rolling Demonstration Results

### 3.1 Historical Episode Replay (`2024_V1.csv`, 2-Hour Updates Over 24 Hours)
1. **`ROLL-001-STORM` (July 14–15, 2024 Monsoon Storm Arrival, +34.0 mm Incoming Rain):**
   - **Step 0 (`t = 0h`, `2024-07-14T23:45`):** Observed `19.3%`, 24h rain in window `6.25 mm`, Forecast `18.75%` (`OPTIMAL_MOISTURE`).
   - **Step 5 (`t = +10h`, `2024-07-15T09:45`):** Incoming storm builds window rain to `16.75 mm`; forecast climbs to `19.43%` (`Δ = +0.23 pp` vs prior step).
   - **Step 11 (`t = +22h`, `2024-07-15T21:45`):** Peak 24h rain accumulation (`33.75 mm`); forecast rises to **`20.85%`** (actual 24h ground truth: `21.20%`).
2. **`ROLL-002-DRYDOWN` (May 5–6, 2024 Summer Heat Dry-Down, 0.0 mm Rain):**
   - **Step 0 (`t = 0h`, `2024-05-05T23:45`):** Observed `15.2%`, Forecast `15.32%` (`DEFICIT_ALERT`, `action_required=True`, actual 24h target `14.3%`).
   - **Step 12 (`t = +24h`, `2024-05-06T23:45`):** Observed drops to `14.3%`; rolling forecast adapts downward to **`14.79%`** (actual 24h target `14.6%`), maintaining `DEFICIT_ALERT`.

### 3.2 Simulated Incoming Stream (`drying` $\rightarrow$ `rain_pulse`)
Starting from a depleted state (`15.2%` VWC, forecast `15.32%`):
- **Steps 1–2 (`drying` incoming):** Observed `SM_50cm` drops to `13.92%`; forecast adjusts down to `14.96%` (`Δ = -0.31 pp`).
- **Steps 3–4 (`rain_pulse` incoming, `+16.0 mm` total):** Observed moisture recovers to `15.84%`; forecast updates upward to `15.46%` (`Δ = +0.50 pp`).

---

## 4. Verification Summary

- `experiments/rolling_inference/run_rolling_eval.py`: Executed cleanly, generated `results.json` and `plots/rolling_updates.png`, and confirmed weight SHA-256 immutability.
- `tests/test_phase5_rolling_inference.py`: Verifies FIFO 96-step rolling buffer behavior, monotonic 15-min spacing validation, FastAPI rolling endpoints, and SHA-256 weight immutability.
