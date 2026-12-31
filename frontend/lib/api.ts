export type Observation = {
  timestamp: string;
  value: number;
};

export type MetricSet = {
  mae?: number | null;
  rmse?: number | null;
  r2?: number | null;
};

export type ForecastResponse = {
  target: string;
  horizon_hours: number;
  interval_minutes: number;
  generated_at?: string;
  observed: Observation[];
  predictions: Observation[];
  metrics?: MetricSet | null;
  baseline?: ({ name?: string } & MetricSet) | null;
};

export type PredictPayload = {
  config_id?: string | null;
  timestamps: string[];
  features: {
    SM_50cm: number[];
    SM_5cm: number[];
    Temp_50cm: number[];
    Temp_5cm: number[];
    Precipitation: number[];
  };
};

export type IrrigationAdvisory = {
  recommendation: string;
  action_required: boolean;
  urgency: string;
  current_value: number;
  predicted_value: number;
  optimal_range_min: number;
  optimal_range_max: number;
  wilting_point: number;
  field_capacity: number;
  explanation: string;
};

export type PredictResponse = {
  status: string;
  forecast_horizon_hours: number;
  target_variable: string;
  units: string;
  input_window_end: string;
  forecast_timestamp: string;
  predicted_sm_50cm: number;
  current_sm_50cm: number;
  predicted_change_24h: number;
  irrigation_advisory: IrrigationAdvisory;
};

export type HistoricalSampleSummary = {
  id: string;
  title: string;
  badge: string;
  badgeColor: string;
  description: string;
  input_start: string;
  input_end: string;
  target_timestamp: string;
  current_sm_50cm: number;
  actual_future_sm_50cm: number;
  historical_rain_24h_mm: number;
};

export type HistoricalSampleDetail = HistoricalSampleSummary & {
  timestamps: string[];
  features: PredictPayload["features"];
};

// Phase 5 Rolling Types
export type RollingEpisodeSummary = {
  id: string;
  title: string;
  badge: string;
  description: string;
  start_timestamp: string;
  end_timestamp: string;
  total_observable_steps: number;
};

export type RollingEpisodeDetail = RollingEpisodeSummary & {
  timestamps: string[];
  features: PredictPayload["features"];
  ground_truth_future_24h_sm50: number[];
};

export type RollingStepRecord = {
  step_index: number;
  input_window_end: string;
  forecast_timestamp: string;
  current_sm_50cm: number;
  predicted_sm_50cm: number;
  predicted_change_24h: number;
  delta_from_previous_prediction: number | null;
  rain_last_window_mm: number;
  irrigation_advisory: IrrigationAdvisory;
};

export type RollingStepResponse = {
  status: string;
  model_weights_unchanged: boolean;
  updated_window: PredictPayload;
  latest_prediction: RollingStepRecord;
  history: RollingStepRecord[];
};

// Phase 6 Physical Configuration Types
export type SensorSpec = {
  feature: string;
  role: string;
  depth_cm: number;
  unit: string;
};

export type PhysicalConfigSpec = {
  config_id: string;
  name: string;
  compatible: boolean;
  sampling_interval_minutes: number;
  window_steps: number;
  sensors: SensorSpec[];
  notes: string;
};

export type PhysicalConfigsResponse = {
  supported: PhysicalConfigSpec;
  unsupported_examples: PhysicalConfigSpec[];
  adaptation_guidance: string;
};

export type ValidateConfigResponse = {
  compatible: boolean;
  config_id: string;
  issues: string[];
  explanation: string;
  adaptation_guidance: string;
};

// Phase 7 Research Serving Types
export type ModelComparisonEntry = {
  model_id: string;
  display_name: string;
  predicted_sm_50cm: number;
  predicted_change_24h: number;
  latency_ms: number;
  irrigation_advisory: IrrigationAdvisory;
};

export type CompareModelsResponse = {
  status: string;
  input_window_end: string;
  forecast_timestamp: string;
  current_sm_50cm: number;
  models: ModelComparisonEntry[];
};

export type HorizonPredictionEntry = {
  horizon_label: string;
  steps: number;
  horizon_hours: number;
  forecast_timestamp: string;
  predicted_sm_50cm: number;
  predicted_change: number;
  irrigation_advisory: IrrigationAdvisory;
};

export type MultiHorizonResponse = {
  status: string;
  model_arch: string;
  input_window_end: string;
  current_sm_50cm: number;
  horizons: HorizonPredictionEntry[];
};

export type TrajectoryPoint = {
  hour_offset: number;
  timestamp: string;
  predicted_sm_50cm: number;
};

export type WindowAnalysisResult = {
  min_predicted_sm: number;
  end_predicted_sm: number;
  threshold_crossed: boolean;
  estimated_crossing_hour: number | null;
  hours_below_threshold: number;
};

export type TrajectoryResponse = {
  status: string;
  model_arch: string;
  input_window_end: string;
  current_sm_50cm: number;
  trajectory: TrajectoryPoint[];
  window_analysis: WindowAnalysisResult;
  irrigation_advisory: IrrigationAdvisory;
};

export type RainfallScenarioOutput = {
  scenario_id: string;
  label: string;
  assumed_rain_mm: number;
  disclaimer: string;
  trajectory: TrajectoryPoint[];
  window_analysis: WindowAnalysisResult;
  delta_end_vs_no_rain: number;
  irrigation_advisory: IrrigationAdvisory;
};

export type RainfallScenariosResponse = {
  status: string;
  model_arch: string;
  input_window_end: string;
  current_sm_50cm: number;
  disclaimer: string;
  scenarios: RainfallScenarioOutput[];
};

const base = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000"
).replace(/\/+$/, "");

function request(url: string, options: RequestInit) {
  return fetch(url, { ...options, signal: AbortSignal.timeout(30000) });
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const response = await request(`${base}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    cache: "no-store",
  });
  if (!response.ok) {
    let msg = `${path} returned ${response.status}`;
    try {
      const err = await response.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(msg);
  }
  return response.json();
}

export async function checkApiHealth(): Promise<boolean> {
  if (!base) return false;
  try {
    const response = await request(`${base}/api/health`, { cache: "no-store" });
    if (!response.ok) return false;
    const health = await response.json();
    return health.status === "healthy" && health.model_loaded === true;
  } catch {
    return false;
  }
}

export async function fetchForecast(): Promise<ForecastResponse | null> {
  if (!base) return null;
  const response = await request(`${base}/api/forecast`, { cache: "no-store" });
  if (!response.ok) throw new Error(`Forecast API returned ${response.status}`);
  return response.json();
}

export async function runPrediction(payload: PredictPayload): Promise<PredictResponse | null> {
  if (!base) return null;
  return postJson<PredictResponse>("/api/v1/predict", payload);
}

export async function compareModels(payload: PredictPayload): Promise<CompareModelsResponse | null> {
  if (!base) return null;
  return postJson<CompareModelsResponse>("/api/v1/predict/compare-models", payload);
}

export async function predictMultiHorizon(
  payload: PredictPayload,
  arch: "gru" | "lstm" | "xgboost" = "gru"
): Promise<MultiHorizonResponse | null> {
  if (!base) return null;
  return postJson<MultiHorizonResponse>("/api/v1/predict/multi-horizon", { ...payload, arch });
}

export async function predictTrajectory(
  payload: PredictPayload,
  arch: "gru" | "lstm" = "gru"
): Promise<TrajectoryResponse | null> {
  if (!base) return null;
  return postJson<TrajectoryResponse>("/api/v1/predict/trajectory", { ...payload, arch });
}

export async function predictRainfallScenarios(
  payload: PredictPayload,
  customRainMm?: number | null
): Promise<RainfallScenariosResponse | null> {
  if (!base) return null;
  return postJson<RainfallScenariosResponse>("/api/v1/predict/rainfall-scenarios", {
    ...payload,
    custom_rain_mm: customRainMm ?? null,
  });
}

export async function fetchHistoricalSamples(): Promise<HistoricalSampleSummary[]> {
  if (!base) return [];
  const response = await request(`${base}/api/v1/historical-samples`, { cache: "no-store" });
  if (!response.ok) throw new Error(`Historical samples API returned ${response.status}`);
  return response.json();
}

export async function fetchHistoricalSample(sampleId: string): Promise<HistoricalSampleDetail | null> {
  if (!base) return null;
  const response = await request(`${base}/api/v1/historical-samples/${encodeURIComponent(sampleId)}`, {
    cache: "no-store",
  });
  if (!response.ok) throw new Error(`Historical sample '${sampleId}' returned ${response.status}`);
  return response.json();
}

export async function fetchRollingEpisodes(): Promise<RollingEpisodeSummary[]> {
  if (!base) return [];
  const response = await request(`${base}/api/v1/rolling-episodes`, { cache: "no-store" });
  if (!response.ok) throw new Error(`Rolling episodes API returned ${response.status}`);
  return response.json();
}

export async function fetchRollingEpisode(episodeId: string): Promise<RollingEpisodeDetail | null> {
  if (!base) return null;
  const response = await request(`${base}/api/v1/rolling-episodes/${encodeURIComponent(episodeId)}`, {
    cache: "no-store",
  });
  if (!response.ok) throw new Error(`Rolling episode '${episodeId}' returned ${response.status}`);
  return response.json();
}

export async function stepRollingInference(
  currentWindow: PredictPayload,
  newTimestamps: string[],
  newFeatures: PredictPayload["features"],
  previousHistory: RollingStepRecord[]
): Promise<RollingStepResponse> {
  return postJson<RollingStepResponse>("/api/v1/predict/rolling-step", {
    current_window: currentWindow,
    new_timestamps: newTimestamps,
    new_features: newFeatures,
    previous_history: previousHistory,
  });
}

export async function fetchPhysicalConfigs(): Promise<PhysicalConfigsResponse | null> {
  if (!base) return null;
  const response = await request(`${base}/api/v1/physical-configs`, { cache: "no-store" });
  if (!response.ok) throw new Error(`Physical configs API returned ${response.status}`);
  return response.json();
}

export async function validatePhysicalConfig(configId: string): Promise<ValidateConfigResponse> {
  return postJson<ValidateConfigResponse>("/api/v1/physical-configs/validate", { config_id: configId });
}

export interface DecisionMetrics {
  tp: number;
  tn: number;
  precision: number;
  recall: number;
  fp_false_alerts: number;
  fn_missed_events?: number;
  fn_missed_irrigation?: number;
  f1_score: number;
  onset_crossings_total?: number;
  onset_crossing_recall: number;
}

type Scores = { mae: number; rmse: number; r2: number };
export interface ResearchBenchmarks {
  phase1_model_comparison: {
    dataset: { test_windows: number };
    models: Record<string, {
      display_name: string;
      param_count?: number;
      test_metrics: Scores;
      decision_metrics: DecisionMetrics & { fn_missed_irrigation: number };
      regime_metrics: Record<string, Scores>;
    }>;
  };
  phase2_multi_horizon: {
    dataset: { test_windows: number };
    horizons: { label: string }[];
    models: Record<string, { display_name: string; horizons: Record<string, Scores> }>;
  };
  phase3_forecast_window: {
    test_windows: number;
    true_window_crossings: number;
    approaches: Record<string, {
      window_decision_metrics: DecisionMetrics & { fn_missed_events: number };
    }>;
  };
}

export async function fetchResearchBenchmarks(): Promise<ResearchBenchmarks | null> {
  if (!base) return null;
  const response = await request(`${base}/api/v1/research-benchmarks`, { cache: "no-store" });
  if (!response.ok) throw new Error(`Research benchmarks API returned ${response.status}`);
  return response.json();
}

export function getApiConfigured(): boolean {
  return Boolean(base);
}
