"""
Phase 6 — FastAPI application entry point.

Endpoints (per frozen API_CONTRACT.md):
  GET  /health
  GET  /api/v1/metrics
  POST /api/v1/predict
  GET  /api/forecast          ← Phase 8 frontend-friendly wrapper
  GET  /api/health            ← Phase 8 frontend health alias
"""

import json
import math
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.compatibility import (
    ADAPTATION_GUIDANCE,
    REFERENCE_UNSUPPORTED_CONFIGS,
    SUPPORTED_CONFIG_SPEC,
    validate_physical_configuration,
)
from app.inference import (
    build_irrigation_advisory,
    inverse_scale_target,
    scale_input,
)
from app.model_loader import (
    get_model,
    get_model_meta,
    get_scaler_meta,
    is_loaded,
    load_artifacts,
    load_error,
)
from app.research_loader import (
    get_multi_horizon_model,
    get_multi_horizon_xgb_models,
    get_phase1_gru,
    get_phase1_xgb,
    get_rain_conditioned_gru,
    get_trajectory_model,
    load_research_benchmarks,
)
from app.rolling import (
    advance_rolling_window,
    execute_frozen_inference,
)
from app.schemas import (
    CompareModelsResponse,
    ForecastApiResponse,
    HealthResponse,
    HistoricalSampleDetail,
    HistoricalSampleSummary,
    HorizonPredictionEntry,
    IrrigationAdvisory,
    MetricsResponse,
    ModelComparisonEntry,
    MultiHorizonRequest,
    MultiHorizonResponse,
    Observation,
    PhysicalConfigSpec,
    PhysicalConfigsResponse,
    PredictRequest,
    PredictResponse,
    RainfallScenarioOutput,
    RainfallScenarioRequest,
    RainfallScenariosResponse,
    RollingEpisodeDetail,
    RollingEpisodeSummary,
    RollingStepRecord,
    RollingStepRequest,
    RollingStepResponse,
    TrajectoryPoint,
    TrajectoryRequest,
    TrajectoryResponse,
    ValidateConfigRequest,
    ValidateConfigResponse,
    WindowAnalysisResult,
)

# ---------------------------------------------------------------------------
# App + CORS
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts once at startup."""
    load_artifacts()
    yield


app = FastAPI(
    title="SoilCast — Soil Moisture Forecast API",
    version="1.0.0",
    description="FastAPI inference service for the LSTM-based 24-hour soil moisture forecast.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Phase 8: tighten to frontend origin in production
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/", tags=["root"])
def root() -> dict:
    """Root entry point providing quick links to service endpoints."""
    return {
        "service": "SoilCast — Soil Moisture Forecasting API",
        "status": "online",
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_url": "/health",
        "forecast_url": "/api/forecast",
        "metrics_url": "/api/v1/metrics",
        "predict_url": "/api/v1/predict",
        "historical_samples_url": "/api/v1/historical-samples",
    }




# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["health"])
def health() -> HealthResponse:
    """Service health status and model load confirmation."""
    loaded = is_loaded()
    err = load_error()
    meta = get_model_meta() if loaded else {}
    return HealthResponse(
        status="healthy" if loaded else "degraded",
        model_loaded=loaded,
        model_version=meta.get("model_architecture", "SoilMoistureLSTM") + "-v1",
        features_count=len(meta.get("input_features", [])),
        device="cpu",
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


# Phase 8 alias consumed by frontend lib/api.ts
@app.get("/api/health", response_model=HealthResponse, tags=["health"])
def api_health() -> HealthResponse:
    return health()


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
def _assert_ready_and_compatible(config_id: Optional[str]) -> None:
    if not is_loaded():
        raise HTTPException(
            status_code=503,
            detail=f"Model not initialized. Startup error: {load_error()}",
        )
    if config_id is not None:
        compat = validate_physical_configuration(config_id=config_id)
        if not compat["compatible"]:
            raise HTTPException(
                status_code=422,
                detail=f"{compat['explanation']} {compat['adaptation_guidance']}",
            )


@app.post("/api/v1/predict", response_model=PredictResponse, tags=["predict"])
def predict(body: PredictRequest) -> PredictResponse:
    """
    Accept 96-step input sequence and return 24-hour soil moisture forecast.
    """
    _assert_ready_and_compatible(body.config_id)

    scaler = get_scaler_meta()
    model_meta = get_model_meta()
    model = get_model()

    # Scale inputs → tensor
    scaled = scale_input(body.features, scaler)           # (1, 96, 5)
    x = torch.from_numpy(scaled)                          # float32 tensor

    with torch.no_grad():
        raw_pred = model(x).item()                        # scalar in scaled space

    # Back-transform to physical units
    pred_sm = inverse_scale_target(raw_pred, scaler)

    # Current SM is the last observed SM_50cm
    current_sm = body.features["SM_50cm"][-1]

    # Derive forecast timestamp
    last_ts = body.timestamps[-1]
    last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
    forecast_dt = last_dt + timedelta(hours=24)

    advisory = build_irrigation_advisory(current_sm, pred_sm, model_meta)

    return PredictResponse(
        status="success",
        forecast_horizon_hours=24,
        target_variable="SM_50cm",
        units="% Volumetric Water Content (VWC)",
        input_window_end=last_ts,
        forecast_timestamp=forecast_dt.isoformat(),
        predicted_sm_50cm=round(pred_sm, 6),
        current_sm_50cm=round(current_sm, 6),
        predicted_change_24h=round(pred_sm - current_sm, 6),
        irrigation_advisory=IrrigationAdvisory(**advisory),
    )


# ---------------------------------------------------------------------------
# Historical Dataset Replay Samples (Phase 2)
# ---------------------------------------------------------------------------

HISTORICAL_SAMPLES_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "historical_samples.json"
_historical_samples_cache: List[dict] | None = None


def get_historical_samples() -> List[dict]:
    global _historical_samples_cache
    if _historical_samples_cache is None:
        if HISTORICAL_SAMPLES_FILE.exists():
            with open(HISTORICAL_SAMPLES_FILE, "r", encoding="utf-8") as f:
                _historical_samples_cache = json.load(f)
        else:
            _historical_samples_cache = []
    return _historical_samples_cache


@app.get("/api/v1/historical-samples", response_model=List[HistoricalSampleSummary], tags=["historical"])
def list_historical_samples() -> List[HistoricalSampleSummary]:
    """
    Return available representative historical observation windows from the
    held-out IISc Berambadi test set (2024–2025).
    """
    samples = get_historical_samples()
    return [
        HistoricalSampleSummary(
            id=s["id"],
            title=s["title"],
            badge=s["badge"],
            badgeColor=s["badgeColor"],
            description=s["description"],
            input_start=s["input_start"],
            input_end=s["input_end"],
            target_timestamp=s["target_timestamp"],
            current_sm_50cm=s["current_sm_50cm"],
            actual_future_sm_50cm=s["actual_future_sm_50cm"],
            historical_rain_24h_mm=s["historical_rain_24h_mm"],
        )
        for s in samples
    ]


@app.get("/api/v1/historical-samples/{sample_id}", response_model=HistoricalSampleDetail, tags=["historical"])
def get_historical_sample(sample_id: str) -> HistoricalSampleDetail:
    """
    Retrieve full 96-step time-series for a specific historical sample window.
    Features are returned unscaled for standard submission to POST /api/v1/predict.
    """
    samples = get_historical_samples()
    match = next((s for s in samples if s["id"] == sample_id), None)
    if not match:
        raise HTTPException(
            status_code=404,
            detail=f"Historical sample '{sample_id}' not found. Available IDs: {[s['id'] for s in samples]}",
        )
    return HistoricalSampleDetail(**match)


# ---------------------------------------------------------------------------
# Rolling Inference Endpoints (Phase 5)
# ---------------------------------------------------------------------------

ROLLING_EPISODES_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "rolling_episodes.json"
_rolling_episodes_cache: List[dict] | None = None


def get_rolling_episodes() -> List[dict]:
    global _rolling_episodes_cache
    if _rolling_episodes_cache is None:
        if ROLLING_EPISODES_FILE.exists():
            with open(ROLLING_EPISODES_FILE, "r", encoding="utf-8") as f:
                _rolling_episodes_cache = json.load(f)
        else:
            _rolling_episodes_cache = []
    return _rolling_episodes_cache


@app.get("/api/v1/rolling-episodes", response_model=List[RollingEpisodeSummary], tags=["rolling"])
def list_rolling_episodes() -> List[RollingEpisodeSummary]:
    """List curated 48h contiguous historical episodes for rolling inference replay."""
    eps = get_rolling_episodes()
    return [
        RollingEpisodeSummary(
            id=ep["id"],
            title=ep["title"],
            badge=ep["badge"],
            description=ep["description"],
            start_timestamp=ep["start_timestamp"],
            end_timestamp=ep["end_timestamp"],
            total_observable_steps=ep["total_observable_steps"],
        )
        for ep in eps
    ]


@app.get("/api/v1/rolling-episodes/{episode_id}", response_model=RollingEpisodeDetail, tags=["rolling"])
def get_rolling_episode(episode_id: str) -> RollingEpisodeDetail:
    """Retrieve a 192-step historical episode (initial 96 steps + 96 incoming steps)."""
    eps = get_rolling_episodes()
    match = next((ep for ep in eps if ep["id"] == episode_id), None)
    if not match:
        raise HTTPException(
            status_code=404,
            detail=f"Rolling episode '{episode_id}' not found. Available: {[e['id'] for e in eps]}",
        )
    return RollingEpisodeDetail(**match)


@app.post("/api/v1/predict/rolling-step", response_model=RollingStepResponse, tags=["rolling"])
def predict_rolling_step(body: RollingStepRequest) -> RollingStepResponse:
    """
    Advance a 96-step rolling observation window with newly arrived observations,
    execute frozen PyTorch inference (no retraining), and preserve prediction history.
    """
    _assert_ready_and_compatible(body.current_window.config_id)

    try:
        updated_ts, updated_feats = advance_rolling_window(
            current_timestamps=body.current_window.timestamps,
            current_features=body.current_window.features,
            new_timestamps=body.new_timestamps,
            new_features=body.new_features,
        )
        updated_req = PredictRequest(
            config_id=body.current_window.config_id,
            timestamps=updated_ts,
            features=updated_feats,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    prev_pred = body.previous_history[-1].predicted_sm_50cm if body.previous_history else None
    step_out = execute_frozen_inference(
        model=get_model(),
        timestamps=updated_req.timestamps,
        features=updated_req.features,
        scaler_meta=get_scaler_meta(),
        model_meta=get_model_meta(),
        previous_predicted_sm=prev_pred,
    )
    record = RollingStepRecord(
        step_index=len(body.previous_history) + 1,
        input_window_end=step_out["input_window_end"],
        forecast_timestamp=step_out["forecast_timestamp"],
        current_sm_50cm=step_out["current_sm_50cm"],
        predicted_sm_50cm=step_out["predicted_sm_50cm"],
        predicted_change_24h=step_out["predicted_change_24h"],
        delta_from_previous_prediction=step_out["delta_from_previous_prediction"],
        rain_last_window_mm=step_out["rain_last_window_mm"],
        irrigation_advisory=IrrigationAdvisory(**step_out["irrigation_advisory"]),
    )
    return RollingStepResponse(
        status="success",
        model_weights_unchanged=True,
        updated_window=updated_req,
        latest_prediction=record,
        history=[*body.previous_history, record],
    )


# ---------------------------------------------------------------------------
# Physical Configuration & Compatibility Endpoints (Phase 6)
# ---------------------------------------------------------------------------

@app.get("/api/v1/physical-configs", response_model=PhysicalConfigsResponse, tags=["compatibility"])
def list_physical_configs() -> PhysicalConfigsResponse:
    """
    Return the supported 5-feature physical setup, illustrative unsupported setups,
    and model adaptation guidance.
    """
    return PhysicalConfigsResponse(
        supported=PhysicalConfigSpec(**SUPPORTED_CONFIG_SPEC),
        unsupported_examples=[PhysicalConfigSpec(**c) for c in REFERENCE_UNSUPPORTED_CONFIGS],
        adaptation_guidance=ADAPTATION_GUIDANCE,
    )


@app.post("/api/v1/physical-configs/validate", response_model=ValidateConfigResponse, tags=["compatibility"])
def validate_physical_config(body: ValidateConfigRequest) -> ValidateConfigResponse:
    """
    Explicitly validate whether a sensor configuration matches the trained SoilCast model.
    """
    sensors_dict = [s.model_dump() for s in body.sensors] if body.sensors is not None else None
    result = validate_physical_configuration(
        config_id=body.config_id,
        sampling_interval_minutes=body.sampling_interval_minutes,
        window_steps=body.window_steps,
        sensors=sensors_dict,
    )
    return ValidateConfigResponse(**result)


# ---------------------------------------------------------------------------
# Phase 7 Research Serving Endpoints (Compare Models, Multi-Horizon, Trajectory, Rain Scenarios)
# ---------------------------------------------------------------------------

@app.post("/api/v1/predict/compare-models", response_model=CompareModelsResponse, tags=["research"])
def predict_compare_models(body: PredictRequest) -> CompareModelsResponse:
    """Run LSTM, GRU, XGBoost, and Naive Persistence on the identical 96x5 input."""
    from experiments.model_comparison.features import build_xgboost_features

    _assert_ready_and_compatible(body.config_id)
    scaler = get_scaler_meta()
    model_meta = get_model_meta()

    scaled = scale_input(body.features, scaler)  # (1, 96, 5)
    x_t = torch.from_numpy(scaled)
    current_sm = float(body.features["SM_50cm"][-1])
    last_ts = body.timestamps[-1]
    last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
    forecast_ts = (last_dt + timedelta(hours=24)).isoformat()

    entries: List[ModelComparisonEntry] = []

    # 1. Multivariate LSTM
    t0 = time.perf_counter()
    with torch.no_grad():
        raw_lstm = get_model()(x_t).item()
    lstm_ms = (time.perf_counter() - t0) * 1000.0
    sm_lstm = inverse_scale_target(raw_lstm, scaler)
    entries.append(ModelComparisonEntry(
        model_id="lstm",
        display_name="Multivariate LSTM",
        predicted_sm_50cm=round(sm_lstm, 4),
        predicted_change_24h=round(sm_lstm - current_sm, 4),
        latency_ms=round(lstm_ms, 3),
        irrigation_advisory=IrrigationAdvisory(**build_irrigation_advisory(current_sm, sm_lstm, model_meta)),
    ))

    # 2. Multivariate GRU
    t0 = time.perf_counter()
    with torch.no_grad():
        raw_gru = get_phase1_gru()(x_t).item()
    gru_ms = (time.perf_counter() - t0) * 1000.0
    sm_gru = inverse_scale_target(raw_gru, scaler)
    entries.append(ModelComparisonEntry(
        model_id="gru",
        display_name="Multivariate GRU",
        predicted_sm_50cm=round(sm_gru, 4),
        predicted_change_24h=round(sm_gru - current_sm, 4),
        latency_ms=round(gru_ms, 3),
        irrigation_advisory=IrrigationAdvisory(**build_irrigation_advisory(current_sm, sm_gru, model_meta)),
    ))

    # 3. Multivariate XGBoost
    t0 = time.perf_counter()
    tab = build_xgboost_features(scaled)
    raw_xgb = float(get_phase1_xgb().predict(tab)[0])
    xgb_ms = (time.perf_counter() - t0) * 1000.0
    sm_xgb = inverse_scale_target(raw_xgb, scaler)
    entries.append(ModelComparisonEntry(
        model_id="xgboost",
        display_name="Multivariate XGBoost",
        predicted_sm_50cm=round(sm_xgb, 4),
        predicted_change_24h=round(sm_xgb - current_sm, 4),
        latency_ms=round(xgb_ms, 3),
        irrigation_advisory=IrrigationAdvisory(**build_irrigation_advisory(current_sm, sm_xgb, model_meta)),
    ))

    # 4. Naive Persistence
    entries.append(ModelComparisonEntry(
        model_id="persistence",
        display_name="Naive Persistence",
        predicted_sm_50cm=round(current_sm, 4),
        predicted_change_24h=0.0,
        latency_ms=0.001,
        irrigation_advisory=IrrigationAdvisory(**build_irrigation_advisory(current_sm, current_sm, model_meta)),
    ))

    return CompareModelsResponse(
        status="success",
        input_window_end=last_ts,
        forecast_timestamp=forecast_ts,
        current_sm_50cm=round(current_sm, 4),
        models=entries,
    )


@app.post("/api/v1/predict/multi-horizon", response_model=MultiHorizonResponse, tags=["research"])
def predict_multi_horizon(body: MultiHorizonRequest) -> MultiHorizonResponse:
    """Predict SM_50cm across 1h, 4h, 8h, 12h, 15h, 24h, and 48h horizons."""
    from experiments.multi_horizon.dataset import HORIZONS

    _assert_ready_and_compatible(body.config_id)
    scaler = get_scaler_meta()
    model_meta = get_model_meta()
    scaled = scale_input(body.features, scaler)

    arch = body.arch.lower()
    if arch in ("gru", "lstm"):
        x_t = torch.from_numpy(scaled)
        with torch.no_grad():
            raw_vec = get_multi_horizon_model(arch)(x_t).squeeze(0).numpy().tolist()
        model_arch = f"multi_output_{arch}"
    elif arch == "xgboost":
        from experiments.model_comparison.features import build_xgboost_features

        tab = build_xgboost_features(scaled)
        xgb_models = get_multi_horizon_xgb_models()
        raw_vec = [float(xgb_models[lbl].predict(tab)[0]) for lbl, _ in HORIZONS]
        model_arch = "direct_xgboost_7models"
    else:
        raise HTTPException(status_code=422, detail="arch must be 'gru', 'lstm', or 'xgboost'")

    current_sm = float(body.features["SM_50cm"][-1])
    last_ts = body.timestamps[-1]
    last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))

    horizon_entries: List[HorizonPredictionEntry] = []
    for (lbl, steps), raw_v in zip(HORIZONS, raw_vec):
        pred_sm = inverse_scale_target(float(raw_v), scaler)
        hrs = int(steps * 15 // 60)
        f_ts = (last_dt + timedelta(hours=hrs)).isoformat()
        horizon_entries.append(HorizonPredictionEntry(
            horizon_label=lbl,
            steps=steps,
            horizon_hours=hrs,
            forecast_timestamp=f_ts,
            predicted_sm_50cm=round(pred_sm, 4),
            predicted_change=round(pred_sm - current_sm, 4),
            irrigation_advisory=IrrigationAdvisory(**build_irrigation_advisory(current_sm, pred_sm, model_meta)),
        ))

    return MultiHorizonResponse(
        status="success",
        model_arch=model_arch,
        input_window_end=last_ts,
        current_sm_50cm=round(current_sm, 4),
        horizons=horizon_entries,
    )


@app.post("/api/v1/predict/trajectory", response_model=TrajectoryResponse, tags=["research"])
def predict_trajectory(body: TrajectoryRequest) -> TrajectoryResponse:
    """Generate genuine 24-hour hourly trajectory (+1h..+24h) and detect forecast-window threshold crossing."""
    from experiments.forecast_window.models import analyze_trajectory_window

    _assert_ready_and_compatible(body.config_id)
    scaler = get_scaler_meta()
    model_meta = get_model_meta()
    scaled = scale_input(body.features, scaler)
    x_t = torch.from_numpy(scaled)

    arch = body.arch.lower()
    if arch not in ("gru", "lstm"):
        raise HTTPException(status_code=422, detail="arch must be 'gru' or 'lstm'")

    with torch.no_grad():
        raw_vec = get_trajectory_model(arch)(x_t).squeeze(0).numpy().tolist()

    current_sm = float(body.features["SM_50cm"][-1])
    last_ts = body.timestamps[-1]
    last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))

    traj_vwc = [round(inverse_scale_target(float(v), scaler), 4) for v in raw_vec]
    points = [
        TrajectoryPoint(
            hour_offset=h + 1,
            timestamp=(last_dt + timedelta(hours=h + 1)).isoformat(),
            predicted_sm_50cm=val,
        )
        for h, val in enumerate(traj_vwc)
    ]

    win_info = analyze_trajectory_window(traj_vwc, threshold_vwc=18.0)
    advisory = build_irrigation_advisory(current_sm, win_info["min_predicted_sm"], model_meta)
    if win_info["threshold_crossed"] and win_info["estimated_crossing_hour"] is not None:
        advisory["explanation"] = (
            f"24h trajectory reaches a minimum of {win_info['min_predicted_sm']:.2f}% VWC "
            f"(crossing below 18.0% at hour +{int(win_info['estimated_crossing_hour'])}h, "
            f"{win_info['hours_below_threshold']}/24 hours below threshold). Irrigation recommended."
        )

    return TrajectoryResponse(
        status="success",
        model_arch=f"trajectory_{arch}",
        input_window_end=last_ts,
        current_sm_50cm=round(current_sm, 4),
        trajectory=points,
        window_analysis=WindowAnalysisResult(**win_info),
        irrigation_advisory=IrrigationAdvisory(**advisory),
    )


@app.post("/api/v1/predict/rainfall-scenarios", response_model=RainfallScenariosResponse, tags=["research"])
def predict_rainfall_scenarios(body: RainfallScenarioRequest) -> RainfallScenariosResponse:
    """Evaluate conditional future rainfall scenarios (0mm, 5mm, 25mm, optional custom) via Rain-Conditioned GRU."""
    from experiments.forecast_window.models import analyze_trajectory_window
    from experiments.rainfall_scenarios.models import build_rain_scenario_vector

    _assert_ready_and_compatible(body.config_id)
    scaler = get_scaler_meta()
    model_meta = get_model_meta()
    scaled = scale_input(body.features, scaler)
    x_t = torch.from_numpy(scaled)

    current_sm = float(body.features["SM_50cm"][-1])
    last_ts = body.timestamps[-1]
    last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
    disclaimer = "Conditional scenario forecast assuming hypothetical future rainfall — NOT a guaranteed weather forecast."

    rain_model = get_rain_conditioned_gru()
    defs = [
        ("no_rain", "No Future Rainfall (0 mm)", 0.0),
        ("light_rain", "Light Future Rainfall (5 mm)", 5.0),
        ("heavy_rain", "Heavy Future Rainfall (25 mm)", 25.0),
    ]
    if body.custom_rain_mm is not None and body.custom_rain_mm >= 0.0:
        defs.append(("custom_rain", f"Custom Rainfall ({body.custom_rain_mm:.1f} mm)", float(body.custom_rain_mm)))

    outputs: List[RainfallScenarioOutput] = []
    no_rain_end: Optional[float] = None

    for sid, lbl, mm in defs:
        r_vec = torch.from_numpy(build_rain_scenario_vector(mm)).unsqueeze(0)
        with torch.no_grad():
            raw_vec = rain_model(x_t, r_vec).squeeze(0).numpy().tolist()
        traj_vwc = [round(inverse_scale_target(float(v), scaler), 4) for v in raw_vec]
        if no_rain_end is None:
            no_rain_end = traj_vwc[-1]
        points = [
            TrajectoryPoint(
                hour_offset=h + 1,
                timestamp=(last_dt + timedelta(hours=h + 1)).isoformat(),
                predicted_sm_50cm=val,
            )
            for h, val in enumerate(traj_vwc)
        ]
        win_info = analyze_trajectory_window(traj_vwc, threshold_vwc=18.0)
        adv = build_irrigation_advisory(current_sm, win_info["min_predicted_sm"], model_meta)
        outputs.append(RainfallScenarioOutput(
            scenario_id=sid,
            label=lbl,
            assumed_rain_mm=round(mm, 2),
            disclaimer=disclaimer,
            trajectory=points,
            window_analysis=WindowAnalysisResult(**win_info),
            delta_end_vs_no_rain=round(traj_vwc[-1] - no_rain_end, 4),
            irrigation_advisory=IrrigationAdvisory(**adv),
        ))

    return RainfallScenariosResponse(
        status="success",
        model_arch="rain_conditioned_gru",
        input_window_end=last_ts,
        current_sm_50cm=round(current_sm, 4),
        disclaimer=disclaimer,
        scenarios=outputs,
    )


@app.get("/api/v1/research-benchmarks", tags=["research"])
def research_benchmarks() -> dict:
    """Serve verified empirical benchmark JSON outputs from Phases 1-4."""
    return load_research_benchmarks()



# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@app.get("/api/v1/metrics", response_model=MetricsResponse, tags=["metrics"])
def metrics() -> MetricsResponse:
    """Return verified empirical benchmark metrics from Phase 5 evaluation."""
    return MetricsResponse(
        test_dataset="Held-Out Unseen Test Split (Jan 1, 2024 – Jun 30, 2025)",
        total_test_samples=52014,
        models={
            "persistence_baseline": {"mae": 0.6949, "rmse": 1.4206, "r2": 0.8303},
            "univariate_lstm": {"mae": 0.6639, "rmse": 1.2772, "r2": 0.8628},
            "multivariate_lstm_champion": {"mae": 0.7271, "rmse": 1.2798, "r2": 0.8623},
        },
    )


# ---------------------------------------------------------------------------
# Phase 8: /api/forecast — frontend-friendly endpoint consumed by lib/api.ts
# ---------------------------------------------------------------------------
@app.get("/api/forecast", response_model=ForecastApiResponse, tags=["forecast"])
def forecast() -> ForecastApiResponse:
    """
    Returns a ready-to-render payload for the Next.js dashboard.
    Uses the last 96 15-min slots ending at 'now' as synthetic observed data,
    then runs the model to produce a 24-hour single-step prediction.
    The observed sequence is synthesised from a realistic steady value so the
    endpoint works without live sensor data being posted; in real deployment
    this should be replaced with a database or data-stream lookup.
    """
    if not is_loaded():
        raise HTTPException(status_code=503, detail="Model not ready")

    scaler = get_scaler_meta()
    model_meta = get_model_meta()
    model_metrics = get_model_meta().get("test_metrics", {})
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)

    # Build 96-step synthetic observed sequence ending at 'now'
    # Use a realistic mid-range SM_50cm value as a stable demo signal
    SM_DEMO = 22.5
    SM5_DEMO = 24.0
    T50_DEMO = 26.0
    T5_DEMO = 25.5
    PREC_DEMO = 0.0

    observed_timestamps = [
        (now - timedelta(minutes=15 * (95 - i))).isoformat() for i in range(96)
    ]
    raw_features = {
        "SM_50cm": [SM_DEMO] * 96,
        "SM_5cm": [SM5_DEMO] * 96,
        "Temp_50cm": [T50_DEMO] * 96,
        "Temp_5cm": [T5_DEMO] * 96,
        "Precipitation": [PREC_DEMO] * 96,
    }

    model = get_model()
    scaled = scale_input(raw_features, scaler)
    x = torch.from_numpy(scaled)
    with torch.no_grad():
        raw_pred = model(x).item()

    pred_sm = inverse_scale_target(raw_pred, scaler)
    forecast_ts = now + timedelta(hours=24)

    observed = [
        Observation(timestamp=ts, value=SM_DEMO)
        for ts in observed_timestamps
    ]
    predictions = [
        Observation(timestamp=forecast_ts.isoformat(), value=round(pred_sm, 4))
    ]

    return ForecastApiResponse(
        target="SM_50cm",
        horizon_hours=24,
        interval_minutes=15,
        generated_at=now.isoformat(),
        observed=observed,
        predictions=predictions,
        metrics={
            "mae": model_metrics.get("mae"),
            "rmse": model_metrics.get("rmse"),
            "r2": model_metrics.get("r2"),
        },
        baseline={
            "name": "Persistence baseline",
            "mae": 0.6949,
            "rmse": 1.4206,
            "r2": 0.8303,
        },
    )
