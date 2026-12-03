"""
Phase 6 — Pydantic schemas for /api/v1/predict request and response.
All validation matches the frozen API_CONTRACT.md specification exactly.
"""

from datetime import datetime, timezone
from typing import List

from pydantic import BaseModel, field_validator, model_validator

FEATURE_COLS = ["SM_50cm", "SM_5cm", "Temp_50cm", "Temp_5cm", "Precipitation"]
WINDOW_SIZE = 96
STEP_MINUTES = 15


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    config_id: str | None = None
    timestamps: List[str]
    features: dict[str, List[float]]

    @field_validator("timestamps")
    @classmethod
    def validate_timestamps(cls, v: List[str]) -> List[str]:
        if len(v) != WINDOW_SIZE:
            raise ValueError(
                f"timestamps must have exactly {WINDOW_SIZE} entries, got {len(v)}"
            )
        # Parse and check monotonic 15-min spacing
        parsed: List[datetime] = []
        for ts in v:
            try:
                parsed.append(datetime.fromisoformat(ts.replace("Z", "+00:00")))
            except ValueError:
                raise ValueError(f"Invalid ISO-8601 timestamp: {ts!r}")
        for i in range(1, len(parsed)):
            diff = (parsed[i] - parsed[i - 1]).total_seconds()
            if abs(diff - STEP_MINUTES * 60) > 1:  # 1-second tolerance
                raise ValueError(
                    f"Timestamps must be monotonically increasing by {STEP_MINUTES} minutes. "
                    f"Gap between index {i-1} and {i} is {diff:.0f} seconds."
                )
        return v

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: dict) -> dict:
        missing = [c for c in FEATURE_COLS if c not in v]
        if missing:
            raise ValueError(f"Missing feature arrays: {missing}")
        for col in FEATURE_COLS:
            arr = v[col]
            if len(arr) != WINDOW_SIZE:
                raise ValueError(
                    f"Feature '{col}' must have {WINDOW_SIZE} values, got {len(arr)}"
                )
            import math
            for idx, val in enumerate(arr):
                if not math.isfinite(val):
                    raise ValueError(
                        f"Feature '{col}' contains non-finite value at index {idx}: {val}"
                    )
        return v


# ---------------------------------------------------------------------------
# Response sub-models
# ---------------------------------------------------------------------------

class IrrigationAdvisory(BaseModel):
    recommendation: str
    action_required: bool
    urgency: str
    current_value: float
    predicted_value: float
    optimal_range_min: float
    optimal_range_max: float
    wilting_point: float
    field_capacity: float
    explanation: str


class PredictResponse(BaseModel):
    status: str
    forecast_horizon_hours: int
    target_variable: str
    units: str
    input_window_end: str
    forecast_timestamp: str
    predicted_sm_50cm: float
    current_sm_50cm: float
    predicted_change_24h: float
    irrigation_advisory: IrrigationAdvisory


# ---------------------------------------------------------------------------
# Metrics response
# ---------------------------------------------------------------------------

class ModelMetrics(BaseModel):
    mae: float
    rmse: float
    r2: float


class MetricsResponse(BaseModel):
    test_dataset: str
    total_test_samples: int
    models: dict[str, ModelMetrics]


# ---------------------------------------------------------------------------
# Health response
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    features_count: int
    device: str
    timestamp: str


# ---------------------------------------------------------------------------
# Frontend-friendly forecast endpoint response (Phase 8 integration)
# ---------------------------------------------------------------------------

class Observation(BaseModel):
    timestamp: str
    value: float


class ForecastApiResponse(BaseModel):
    target: str
    horizon_hours: int
    interval_minutes: int
    generated_at: str
    observed: List[Observation]
    predictions: List[Observation]
    metrics: dict | None = None
    baseline: dict | None = None


# ---------------------------------------------------------------------------
# Historical Sample Schemas (Phase 2 Replay Mode)
# ---------------------------------------------------------------------------

class HistoricalSampleSummary(BaseModel):
    id: str
    title: str
    badge: str
    badgeColor: str
    description: str
    input_start: str
    input_end: str
    target_timestamp: str
    current_sm_50cm: float
    actual_future_sm_50cm: float
    historical_rain_24h_mm: float


class HistoricalSampleDetail(HistoricalSampleSummary):
    timestamps: List[str]
    features: dict[str, List[float]]


# ---------------------------------------------------------------------------
# Rolling Inference Schemas (Phase 5)
# ---------------------------------------------------------------------------

class RollingEpisodeSummary(BaseModel):
    id: str
    title: str
    badge: str
    description: str
    start_timestamp: str
    end_timestamp: str
    total_observable_steps: int


class RollingEpisodeDetail(RollingEpisodeSummary):
    timestamps: List[str]
    features: dict[str, List[float]]
    ground_truth_future_24h_sm50: List[float]


class RollingStepRecord(BaseModel):
    step_index: int
    input_window_end: str
    forecast_timestamp: str
    current_sm_50cm: float
    predicted_sm_50cm: float
    predicted_change_24h: float
    delta_from_previous_prediction: float | None = None
    rain_last_window_mm: float
    irrigation_advisory: IrrigationAdvisory


class RollingStepRequest(BaseModel):
    current_window: PredictRequest
    new_timestamps: List[str]
    new_features: dict[str, List[float]]
    previous_history: List[RollingStepRecord] = []


class RollingStepResponse(BaseModel):
    status: str
    model_weights_unchanged: bool
    updated_window: PredictRequest
    latest_prediction: RollingStepRecord
    history: List[RollingStepRecord]


# ---------------------------------------------------------------------------
# Physical Configuration & Compatibility Schemas (Phase 6)
# ---------------------------------------------------------------------------

class SensorSpec(BaseModel):
    feature: str
    role: str = ""
    depth_cm: int
    unit: str


class PhysicalConfigSpec(BaseModel):
    config_id: str
    name: str
    compatible: bool
    sampling_interval_minutes: int
    window_steps: int
    sensors: List[SensorSpec]
    notes: str


class PhysicalConfigsResponse(BaseModel):
    supported: PhysicalConfigSpec
    unsupported_examples: List[PhysicalConfigSpec]
    adaptation_guidance: str


class ValidateConfigRequest(BaseModel):
    config_id: str | None = None
    sampling_interval_minutes: int | None = None
    window_steps: int | None = None
    sensors: List[SensorSpec] | None = None


class ValidateConfigResponse(BaseModel):
    compatible: bool
    config_id: str
    issues: List[str]
    explanation: str
    adaptation_guidance: str


# ---------------------------------------------------------------------------
# Phase 7 Unified Research Serving Schemas
# ---------------------------------------------------------------------------

class ModelComparisonEntry(BaseModel):
    model_id: str
    display_name: str
    predicted_sm_50cm: float
    predicted_change_24h: float
    latency_ms: float
    irrigation_advisory: IrrigationAdvisory


class CompareModelsResponse(BaseModel):
    status: str
    input_window_end: str
    forecast_timestamp: str
    current_sm_50cm: float
    models: List[ModelComparisonEntry]


class MultiHorizonRequest(PredictRequest):
    arch: str = "gru"


class HorizonPredictionEntry(BaseModel):
    horizon_label: str
    steps: int
    horizon_hours: int
    forecast_timestamp: str
    predicted_sm_50cm: float
    predicted_change: float
    irrigation_advisory: IrrigationAdvisory


class MultiHorizonResponse(BaseModel):
    status: str
    model_arch: str
    input_window_end: str
    current_sm_50cm: float
    horizons: List[HorizonPredictionEntry]


class TrajectoryRequest(PredictRequest):
    arch: str = "gru"


class TrajectoryPoint(BaseModel):
    hour_offset: int
    timestamp: str
    predicted_sm_50cm: float


class WindowAnalysisResult(BaseModel):
    min_predicted_sm: float
    end_predicted_sm: float
    threshold_crossed: bool
    estimated_crossing_hour: float | None = None
    hours_below_threshold: int


class TrajectoryResponse(BaseModel):
    status: str
    model_arch: str
    input_window_end: str
    current_sm_50cm: float
    trajectory: List[TrajectoryPoint]
    window_analysis: WindowAnalysisResult
    irrigation_advisory: IrrigationAdvisory


class RainfallScenarioRequest(PredictRequest):
    custom_rain_mm: float | None = None


class RainfallScenarioOutput(BaseModel):
    scenario_id: str
    label: str
    assumed_rain_mm: float
    disclaimer: str
    trajectory: List[TrajectoryPoint]
    window_analysis: WindowAnalysisResult
    delta_end_vs_no_rain: float
    irrigation_advisory: IrrigationAdvisory


class RainfallScenariosResponse(BaseModel):
    status: str
    model_arch: str
    input_window_end: str
    current_sm_50cm: float
    disclaimer: str
    scenarios: List[RainfallScenarioOutput]




