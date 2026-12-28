# Deep Learning-Based Soil Moisture Prediction for Smart Irrigation

## 1. Project Overview & Research Objective
This project develops an LSTM-based time-series model that predicts soil moisture at 50 cm depth (`SM_50cm`) 24 hours into the future (corresponding to 96 time steps at a 15-minute sampling interval).
The dataset is the **IISc Berambadi** soil/environmental dataset ([Zenodo record 22109968](https://zenodo.org/records/22109968)).

The research direction investigates whether selected or reduced environmental input configurations can achieve useful, actionable forecasting performance compared against a Persistence (Naïve) baseline.

The final software application will deliver:
- Historical soil moisture tracking and visualization.
- 24-hour predictive forecast curve.
- Side-by-side comparison of model configurations using actual verified evaluation metrics (MAE, RMSE, R²).
- Threshold-justified irrigation recommendations.
- Explicit communication of model limitations and uncertainty bounds.

> **Scope Boundary:** This is an academic research and software engineering project. Physical irrigation hardware, microcontrollers (ESP32), automatic pump actuations, and reinforcement learning are explicitly out of scope unless separately approved by the Project Lead.

---

## 2. Team Structure & Ownership Boundaries

| Role | Owner | Primary Responsibilities | Assigned Phases |
| :--- | :--- | :--- | :--- |
| **Role A: Project Lead & AI Developer** | You (Me) | Understands ML theory, implements data preprocessing, Persistence baseline, builds & trains PyTorch LSTM, evaluates metrics, creates model handoff package, comprehensive educational study report. | **Phases 0, 1, 2, 3, 4, 5 (COMPLETED)** |
| **Role B: Website Developer** | Ram Charan | Next.js (App Router), TypeScript, Tailwind CSS, Recharts dashboard, metrics display, responsive UI states.  | **Phase 7 (implementation present)** |
| **Role C: Backend & Integration Developer** | Rahul | Python FastAPI serving service, loads saved model artifact, applies exact approved preprocessing, enforces request validation, ensures inference parity, E2E integration, and final demonstration. | **Phases 6, 8, 9 (approval pending)** |

---

## 3. Technology Stack

- **AI & Preprocessing (Project Lead):** Python 3.13, PyTorch 2.16, NumPy, Pandas, scikit-learn, Pytest.
- **Backend Serving (Rahul):** Python 3.13, FastAPI, Pydantic, Uvicorn, Pytest.
- **Frontend Dashboard (Ram Charan):** Next.js (App Router), React, TypeScript (strict), Tailwind CSS, Recharts.
- **Engineering Quality:** Git, isolated virtual environment, strict phase gates, ADR documentation, typed API contracts.

---

## 4. Role Selection for Cloned Repositories

When team members clone this repository, they must select their active role without overwriting other members' git tracking.

### Step 1: Check Current Role
The default role in [.agent/ACTIVE_ROLE](.agent/ACTIVE_ROLE) is `project-lead`.

### Step 2: Set Local Role (Recommended for Team Members)
Create a `.agent/ACTIVE_ROLE.local` file (this file is ignored by Git in `.gitignore`):
```bash
# For Website Developer (Ram Charan):
echo website-developer > .agent/ACTIVE_ROLE.local

# For Backend Developer (Rahul):
echo ai-backend-developer > .agent/ACTIVE_ROLE.local

# For Project Lead:
echo project-lead > .agent/ACTIVE_ROLE.local
```

### Supported Role Identifiers:
- `project-lead`
- `website-developer`
- `ai-backend-developer`

---

## 5. Phased Project Roadmap & Phase Gates

The project advances through 10 strictly gated phases. Advancing to the next phase requires explicit human sign-off from the Project Lead.

- **Phase 0:** Project and Agent-System Initialization *(APPROVED COMPLETE)*
- **Phase 1:** Dataset Audit *(APPROVED COMPLETE)*
- **Phase 2:** Preprocessing Pipeline *(APPROVED COMPLETE)*
- **Phase 3:** Persistence Baseline *(APPROVED COMPLETE)*
- **Phase 4:** LSTM Learning and Implementation *(APPROVED COMPLETE)*
- **Phase 5:** Experiments and Model Evaluation *(APPROVED COMPLETE)*
- **Phase 6:** Backend and Model Serving *(implementation present, confirm gate with Project Lead)*
- **Phase 7:** Website Development *(implementation present, confirm gate with Project Lead)*
- **Phase 8:** Integration *(implementation present, confirm gate with Project Lead)*
- **Phase 9:** Final Validation and Demonstration *(implementation present, confirm gate with Project Lead)*

See [.agent/PHASES.md](.agent/PHASES.md) and [.agent/PROJECT_STATE.md](.agent/PROJECT_STATE.md) for full status.

---

## 6. Directory Structure

```
.
├── .agent/                    # Shared governance & instruction system
│   ├── ACTIVE_ROLE            # Default role definition
│   ├── ACTIVE_ROLE.example    # Local override template
│   ├── GLOBAL_RULES.md        # Binding rules A through M
│   ├── PHASES.md              # Phase definitions & acceptance criteria
│   ├── PROJECT_STATE.md       # Real-time state & verified environment
│   ├── AGENT_REGISTRY.md      # 11 specialist review personas & procedural checklists
│   ├── roles/                 # Role-specific responsibilities & boundaries
│   ├── agents/                # Specialist reviewer instructions
│   ├── workflows/             # Standard operating procedures
│   └── rules/                 # Domain-specific constraints
├── data/                      # Data directories (raw data git-ignored)
│   ├── raw/                   # Raw IISc Berambadi dataset (downloaded separately)
│   └── processed/             # Cleaned, chronologically split splits
├── backend/                   # FastAPI serving application (Phase 6)
├── frontend/                  # Next.js web dashboard (Phase 7)
├── docs/                      # Persistent project documentation
│   ├── ARCHITECTURE.md        # System architecture diagram & design
│   ├── DECISIONS.md           # Architecture Decision Records (ADRs)
│   ├── API_CONTRACT.md        # Frontend-backend inference contract
│   ├── VALIDATION.md          # Validation run log & test records
│   └── EXPERIMENTS.md         # ML baseline & experiment logs
├── tests/                     # Unit, integration, and ML integrity tests
├── AGENTS.md                  # Antigravity primary discovery instructions
├── GEMINI.md                  # Dual tool instructions pointer
└── README.md                  # This file
```

---

## 7. Running the Application

Use Python 3.13, uv and Node 22. From the repository root in PowerShell, run the following commands. Use a second terminal for the dashboard.

~~~powershell
uv venv --python 3.13
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe backend/run.py
~~~

~~~powershell
cd frontend
npm ci
npm run dev
~~~

Open http://localhost:3000 and check http://127.0.0.1:8000/health. For serving alone use backend/requirements.txt. For a repeatable Windows installation use requirements-win-py313.lock. Optional offline plots use requirements-plots.txt in a separate environment. See [current validation](docs/VALIDATION.md) for the plotting advisory and all test commands.

## 8. Model evaluation

### Latest results on complete observations

On December 28, 2026, we evaluated the saved models without retraining. Each of the **51,573 test windows** contains 96 consecutive observations at 15-minute intervals and a measured soil moisture target 24 hours after the last input. Excluding histories with missing rainfall readings removed 441 windows from the original test set.

| Model | MAE (% VWC) | RMSE (% VWC) | R² |
| :--- | ---: | ---: | ---: |
| Persistence baseline | 0.6962 | 1.4245 | 0.8305 |
| Univariate LSTM | 0.6662 | 1.2812 | 0.8629 |
| Multivariate LSTM (deployed) | 0.7288 | 1.2833 | 0.8625 |
| GRU | 0.7172 | 1.3528 | 0.8472 |
| XGBoost | 0.8500 | 1.5006 | 0.8120 |

The univariate LSTM had the lowest MAE and RMSE. The deployed five-feature LSTM improved RMSE over persistence but had higher MAE. Errors are in percentage points of volumetric water content (VWC).

### Rainfall scenarios

Of 51,285 windows with complete future rainfall records, 11,832 had more than 2 mm of rain over the next 24 hours. The rain-conditioned GRU produced these results on that subset only.

| Rainfall input | MAE (% VWC) | RMSE (% VWC) | R² |
| :--- | ---: | ---: | ---: |
| Observed future rainfall | 0.9781 | 1.7213 | 0.6547 |
| Zero rainfall | 1.5030 | 2.3093 | 0.3786 |

Observed future rainfall is available only in hindsight. This comparison measures sensitivity to rainfall assumptions. See the [recorded results](docs/observed_metrics.json) and [verification commands](docs/VALIDATION.md).

### Original benchmark results

The archived scores below use the original rainfall filling policy.

Evaluated on the held-out unseen chronological test set (Jan 1, 2024 – Jun 30, 2025; 52,014 samples) predicting `SM_50cm` 24 hours into the future (96 steps @ 15-min sampling interval):

| Model | MAE (% VWC) | RMSE (% VWC) | R² Score | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Naïve Persistence Baseline** | 0.6949 | 1.4206 | 0.8303 | Benchmark Reference |
| **Univariate LSTM (SM_50cm only)** | 0.6639 | 1.2772 | 0.8628 | Candidate |
| **Multivariate LSTM (5 Features)** | **0.7271** | **1.2798** | **0.8623** | **Champion Model (Deployed)** |

The five-feature model was selected for sensor context. The univariate model has the lowest aggregate MAE and RMSE in this table.

---

## 9. API Reference & Verification Endpoints

With the backend running, open the [interactive API documentation](http://127.0.0.1:8000/docs) to inspect request and response schemas. The [API contract](docs/API_CONTRACT.md) covers input validation and examples.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service information and links |
| `GET` | `/health` | Service status, device and model version |
| `GET` | `/api/health` | Dashboard alias for the health check |
| `GET` | `/api/v1/readiness` | Startup status for each model capability |
| `GET` | `/api/v1/physical-configs` | Sensor configurations and compatibility information |
| `POST` | `/api/v1/physical-configs/validate` | Check sensors, depth, units and sampling interval |
| `POST` | `/api/v1/predict` | Single 24-hour prediction from 96 observations |
| `POST` | `/api/v1/predict/compare-models` | Compare LSTM, GRU, XGBoost and persistence on the same inputs |
| `POST` | `/api/v1/predict/multi-horizon` | Predictions at 1, 4, 8, 12, 15, 24 and 48 hours |
| `POST` | `/api/v1/predict/trajectory` | Hourly predictions over 24 hours and threshold crossings |
| `POST` | `/api/v1/predict/rainfall-scenarios` | Forecasts under different future rainfall assumptions |
| `POST` | `/api/v1/predict/rolling-step` | Update the observation window and forecast the next target |
| `GET` | `/api/v1/historical-samples` | Catalog of historical test episodes and observed targets |
| `GET` | `/api/v1/historical-samples/{sample_id}` | One 96-step, five-feature history for replay |
| `GET` | `/api/v1/rolling-episodes` | Catalog of 48-hour episodes for rolling forecasts |
| `GET` | `/api/v1/rolling-episodes/{episode_id}` | One 192-step episode for rolling replay |
| `GET` | `/api/forecast` | Dashboard forecast using the first historical sample |
| `GET` | `/api/v1/metrics` | Archived model evaluation metrics |
| `GET` | `/api/v1/research-benchmarks` | Archived results from the research experiments |

## 10. Dashboard modes

Simulation runs five real historical episodes. The 24-hour summary and retrospective error use scalar forecasts. The irrigation analysis uses a separate hourly trajectory for LSTM and GRU. Other horizons use horizon-specific predictions. Live Data shows hardware readiness only. Custom inputs and rolling updates are available through the [API](docs/API_CONTRACT.md).

### Numerical Parity Guarantee
Backend API predictions match direct PyTorch offline model inference within float precision:
$$| \hat{y}_{\text{API}} - \hat{y}_{\text{Direct}} | < 10^{-5}$$
Verified by automated regression test `tests/test_backend_api.py::TestNumericalParity`.
