"""
Phase 6 — FastAPI application entry point.

Endpoints (per frozen API_CONTRACT.md):
  GET  /health
  GET  /api/v1/metrics
  POST /api/v1/predict
  GET  /api/forecast          ← Phase 8 frontend-friendly wrapper
  GET  /api/health            ← Phase 8 frontend health alias
"""

from collections import defaultdict, deque
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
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
)
from app.research_loader import (
    get_multi_horizon_model,
    get_multi_horizon_xgb_models,
    get_phase1_gru,
    get_phase1_xgb,
    get_rain_conditioned_gru,
    get_trajectory_model,
    load_research_benchmarks,
    preload_research,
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
# App + Security Middleware + CORS
# ---------------------------------------------------------------------------

_ENABLE_DOCS = os.getenv("SOILCAST_ENABLE_DOCS", "true").strip().lower() not in ("0", "false", "no")
_rate_lock = threading.Lock()
_rate_hits: dict[str, deque[float]] = defaultdict(deque)


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit counters (useful for isolated tests)."""
    with _rate_lock:
        _rate_hits.clear()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts once at startup."""
    load_artifacts()
    app.state.capabilities = preload_research()
    yield


app = FastAPI(
    title="SoilCast — Soil Moisture Forecast API",
    version="1.0.0",
    description="FastAPI inference service for the LSTM-based 24-hour soil moisture forecast.",
    lifespan=lifespan,
    docs_url="/docs" if _ENABLE_DOCS else None,
    redoc_url="/redoc" if _ENABLE_DOCS else None,
    openapi_url="/openapi.json" if _ENABLE_DOCS else None,
)


@app.middleware("http")
async def security_and_limits_middleware(request: Request, call_next):
    # 1. Request body size limit (env-configurable, default 2 MiB)
    max_body = int(os.getenv("SOILCAST_MAX_BODY_BYTES", "2097152"))
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_body:
                return JSONResponse(status_code=413, content={"detail": "Request payload too large."})
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
    elif request.method in ("POST", "PUT", "PATCH"):
        body = await request.body()
        if len(body) > max_body:
            return JSONResponse(status_code=413, content={"detail": "Request payload too large."})

    # 2. Sliding-window per-IP rate limit for inference POST endpoints
    limit_per_min = int(os.getenv("SOILCAST_RATE_LIMIT_PER_MIN", "120"))
    if limit_per_min > 0 and request.method == "POST" and request.url.path.startswith("/api/v1/predict"):
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        cutoff = now - 60.0
        with _rate_lock:
            bucket = _rate_hits[client_ip]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit_per_min:
                retry_after = max(1, int(60 - (now - bucket[0])))
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                    content={"detail": "Rate limit exceeded. Please retry shortly."},
                )
            bucket.append(now)

    response = await call_next(request)

    # 3. Defensive HTTP security headers
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.url.path not in ("/docs", "/redoc", "/docs/oauth2-redirect"):
        response.headers.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
    if request.url.scheme == "https":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip() for origin in os.getenv(
            "SOILCAST_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
        ).split(",") if origin.strip() and origin.strip() != "*"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    expose_headers=["X-SoilCast-Source"],
)


@app.exception_handler(FloatingPointError)
async def invalid_output(request: Request, exc: FloatingPointError) -> JSONResponse:
    """Never emit advisories based on a non-finite forecast."""
    return JSONResponse(status_code=503, content={"detail": "Forecast unavailable"})


@app.exception_handler(RequestValidationError)
async def invalid_payload(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Keep timestamp errors distinct and never echo NaN or raw sensor arrays."""
    errors = exc.errors()
    status = 422
    if request.url.path.startswith("/api/v1/predict") and any(
        error["type"] != "timestamp_sequence" for error in errors
    ):
        status = 400
    if not errors:
        return JSONResponse(status_code=status, content={"detail": "Invalid request payload"})
    error = errors[0]
    location = ".".join(map(str, error["loc"]))
    return JSONResponse(status_code=status, content={"detail": f"{location}: {error['msg']}"})


def require_capability(key: str) -> None:
    """Do not retry failed model loads on requests."""
    if not getattr(app.state, "capabilities", {}).get(key):
        raise HTTPException(503, "Requested model unavailable")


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
    capabilities = getattr(app.state, "capabilities", {})
    meta = get_model_meta() if loaded else {}
    return HealthResponse(
        status="healthy" if loaded and capabilities and all(capabilities.values()) else "degraded",
        model_loaded=loaded,
        model_version=meta.get("model_architecture", "SoilMoistureLSTM") + "-v1",
        features_count=len(meta.get("input_features", [])),
        device="cpu",
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


# Phase 8 alias consumed by frontend lib/api.ts
@app.get("/api/v1/readiness", tags=["health"])
def readiness() -> dict[str, bool]:
    """Expose per-model startup state without disclosing paths or tracebacks."""
    return {"primary": is_loaded(), **getattr(app.state, "capabilities", {})}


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
            detail="Model not initialized.",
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
            detail="Historical sample not found.",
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
            detail="Rolling episode not found.",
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

    require_capability("compare")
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
    t0 = time.perf_counter()
    persistence = float(body.features["SM_50cm"][-1])
    persistence_ms = (time.perf_counter() - t0) * 1000
    entries.append(ModelComparisonEntry(
        model_id="persistence",
        display_name="Naive Persistence",
        predicted_sm_50cm=round(persistence, 4),
        predicted_change_24h=0.0,
        latency_ms=round(persistence_ms, 6),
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
    if arch in ("gru", "lstm", "xgboost"):
        require_capability(f"multi_{arch}")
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

    require_capability(f"trajectory_{arch}")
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

    require_capability("rain")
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
    try:
        results = load_research_benchmarks()
    except (OSError, ValueError):
        raise HTTPException(503, "Benchmark files unreadable")
    if not all(results.values()):
        raise HTTPException(503, "Benchmark suite incomplete")
    return results



# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@app.get("/api/v1/metrics", response_model=MetricsResponse, tags=["metrics"])
def metrics() -> MetricsResponse:
    """Return verified empirical benchmark metrics from Phase 5 evaluation."""
    records = research_benchmarks()["phase1_model_comparison"]
    return MetricsResponse(
        test_dataset="Held-Out Unseen Test Split (Jan 1, 2024 – Jun 30, 2025)",
        total_test_samples=records["dataset"]["test_windows"],
        models={
            "persistence_baseline": records["models"]["persistence"]["test_metrics"],
            "univariate_lstm": records["univariate_reference"]["test_metrics"],
            "multivariate_lstm_champion": records["models"]["lstm"]["test_metrics"],
        },
    )


# ---------------------------------------------------------------------------
# Phase 8: /api/forecast — frontend-friendly endpoint consumed by lib/api.ts
# ---------------------------------------------------------------------------
@app.get("/api/forecast", response_model=ForecastApiResponse, tags=["forecast"])
def forecast(response: Response) -> ForecastApiResponse:
    """Replay a named historical episode when a client supplies no observations."""
    episodes = get_historical_samples()
    if not episodes:
        raise HTTPException(503, "Historical observations unavailable")
    episode = episodes[0]
    body = PredictRequest(timestamps=episode["timestamps"], features=episode["features"])
    result = predict(body)
    baseline = metrics().models["persistence_baseline"]
    response.headers["X-SoilCast-Source"] = f"historical/{episode['id']}"
    return ForecastApiResponse(
        target="SM_50cm", horizon_hours=24, interval_minutes=15,
        generated_at=datetime.now(timezone.utc).isoformat(),
        observed=[Observation(timestamp=t, value=v)
                  for t, v in zip(body.timestamps, body.features["SM_50cm"])],
        predictions=[Observation(timestamp=result.forecast_timestamp, value=result.predicted_sm_50cm)],
        metrics=get_model_meta()["test_metrics"],
        baseline={"name": "Persistence baseline", **baseline.model_dump()},
    )
