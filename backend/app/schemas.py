"""
Phase 6 — Pydantic schemas for /api/v1/predict request and response.
All validation matches the frozen API_CONTRACT.md specification exactly.
"""

from datetime import datetime, timedelta
from typing import Annotated, List

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

FEATURE_COLS = ["SM_50cm", "SM_5cm", "Temp_50cm", "Temp_5cm", "Precipitation"]
WINDOW_SIZE = 96
STEP_MINUTES = 15


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

Reading = Annotated[float, Field(strict=True, allow_inf_nan=False)]


def validate_features(values: dict[str, list[float]], size: int) -> None:
    """Check physical units and exact channels before conversion to float32."""
    if set(values) != set(FEATURE_COLS):
        raise ValueError(f"Expected exactly these channels: {FEATURE_COLS}")
    for key, column in values.items():
        if len(column) != size:
            raise ValueError(f"{key} must contain {size} values")
        for value in column:
            if key.startswith("SM_") and not 0 <= value <= 100:
                raise ValueError(f"{key} must be between 0 and 100 percent VWC")
            if key == "Precipitation" and value < 0:
                raise ValueError("Rainfall cannot be negative")
            if key == "Precipitation" and value > 500:
                raise ValueError("Rainfall exceeds plausible 15-minute sensor range (max 500 mm)")
            if key.startswith("Temp_") and value < -273.15:
                raise ValueError("Temperature below absolute zero")
            if key.startswith("Temp_") and not -50 <= value <= 80:
                raise ValueError(f"{key} must be between -50 and 80 degC")
            if abs(value) > 3.4e38:
                raise ValueError("Reading exceeds the model numeric range")


class PredictRequest(BaseModel):
    """Require exactly 96 complete observations at quarter-hour intervals."""
    model_config = ConfigDict(extra="forbid")
    config_id: str | None = Field(default=None, max_length=128)
    timestamps: List[str] = Field(min_length=WINDOW_SIZE, max_length=WINDOW_SIZE)
    features: dict[str, List[Reading]]

    @field_validator("timestamps")
    @classmethod
    def validate_timestamps(cls, values: List[str]) -> List[str]:
        try:
            parsed = [datetime.fromisoformat(ts) for ts in values]
            if any(len(ts) < 16 for ts in values):
                raise ValueError("Missing time of day")
            offsets = {dt.utcoffset() for dt in parsed}
            if len(offsets) > 1:
                raise ValueError("Inconsistent timezone offsets")
            if any(b - a != timedelta(minutes=STEP_MINUTES)
                   for a, b in zip(parsed, parsed[1:])):
                raise ValueError("Incorrect cadence")
            # All supported horizons, including the 48-hour endpoint, must fit.
            _ = parsed[-1] + timedelta(hours=48)
        except (TypeError, ValueError, OverflowError) as exc:
            raise PydanticCustomError(
                "timestamp_sequence",
                "Use consistently zoned ISO timestamps exactly 15 minutes apart",
            ) from exc
        return values

    @field_validator("features")
    @classmethod
    def check_features(cls, values: dict) -> dict:
        validate_features(values, WINDOW_SIZE)
        return values


class IrrigationAdvisory(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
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
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    step_index: int = Field(ge=0)
    input_window_end: str = Field(max_length=64)
    forecast_timestamp: str = Field(max_length=64)
    current_sm_50cm: float = Field(ge=0.0, le=100.0)
    predicted_sm_50cm: float = Field(ge=-100.0, le=200.0)
    predicted_change_24h: float = Field(ge=-200.0, le=200.0)
    delta_from_previous_prediction: float | None = Field(default=None, ge=-300.0, le=300.0)
    rain_last_window_mm: float = Field(ge=0.0, le=48000.0)
    irrigation_advisory: IrrigationAdvisory


class RollingStepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_window: PredictRequest
    new_timestamps: List[str] = Field(min_length=1, max_length=WINDOW_SIZE)
    new_features: dict[str, List[Reading]]
    previous_history: List[RollingStepRecord] = Field(default_factory=list, max_length=WINDOW_SIZE)

    @model_validator(mode="after")
    def validate_incoming(self):
        """Reject malformed incoming observations before merging the window."""
        validate_features(self.new_features, len(self.new_timestamps))
        return self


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
    model_config = ConfigDict(strict=True)
    feature: str = Field(max_length=128)
    role: str = Field(default="", max_length=256)
    depth_cm: int
    unit: str = Field(max_length=64)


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
    model_config = ConfigDict(extra="forbid", strict=True)
    config_id: str | None = Field(default=None, max_length=128)
    sampling_interval_minutes: int | None = None
    window_steps: int | None = None
    sensors: List[SensorSpec] | None = Field(default=None, max_length=32)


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
    # The peak bucket holds 25% of the total. Training clips at 80 mm/hour.
    custom_rain_mm: Annotated[Reading, Field(ge=0, le=320)] | None = None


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




