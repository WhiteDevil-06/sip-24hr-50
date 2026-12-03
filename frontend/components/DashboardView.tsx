"use client";

import { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  ChevronUp,
  CircleCheck,
  CloudRain,
  Info,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  CompareModelsResponse,
  HistoricalSampleDetail,
  HistoricalSampleSummary,
  MultiHorizonResponse,
  PredictPayload,
  RainfallScenariosResponse,
  RollingEpisodeDetail,
  RollingEpisodeSummary,
  RollingStepRecord,
  TrajectoryResponse,
  ValidateConfigResponse,
} from "../lib/api";
import {
  DEFAULT_HISTORICAL_SUMMARIES,
  HORIZON_OPTIONS,
  PRESET_SCENARIOS,
  type DashboardMode,
  type DecisionModeChoice,
  type HorizonChoice,
  type ModelChoice,
  type ScenarioKey,
  type SimulationSource,
} from "./types";

interface Props {
  busy: boolean;
  isCompatible: boolean;
  configValidation: ValidateConfigResponse | null;
  onNavigateDataConfig: () => void;

  // Mode & Pending Selection State
  dashboardMode: DashboardMode;
  onChangeDashboardMode: (mode: DashboardMode) => void;
  simSource: SimulationSource;
  onChangeSimSource: (src: SimulationSource) => void;

  // Historical & Synthetic Controls
  historicalSamples: HistoricalSampleSummary[];
  selectedHistoricalId: string;
  onChangeHistoricalId: (id: string) => void;
  activeHistoricalDetail: HistoricalSampleDetail | null;
  selectedScenario: ScenarioKey;
  onChangeScenario: (sc: ScenarioKey) => void;
  customParams: { sm50: number; sm5: number; t50: number; rain: number };

  // Model, Horizon, Decision, Conditional Rainfall
  selectedModel: ModelChoice;
  onChangeSelectedModel: (m: ModelChoice) => void;
  selectedHorizon: HorizonChoice;
  onChangeSelectedHorizon: (h: HorizonChoice) => void;
  decisionMode: DecisionModeChoice;
  onChangeDecisionMode: (d: DecisionModeChoice) => void;
  showRainfallPanel: boolean;
  onToggleRainfallPanel: (v: boolean) => void;
  customFutureRain: number;
  onChangeCustomFutureRain: (v: number) => void;

  // Explicit Run Prediction & Pending Indicator
  hasPendingChanges: boolean;
  onRunPrediction: () => void;
  onRunCustomRain: () => void;

  // Live Data (Integration-Ready + Phase 5 Rolling Replay)
  rollingSource: "historical" | "simulated";
  onChangeRollingSource: (src: "historical" | "simulated") => void;
  rollingEpisodes: RollingEpisodeSummary[];
  selectedRollingId: string;
  onSelectRollingEpisode: (id: string) => void;
  activeRollingDetail: RollingEpisodeDetail | null;
  rollingCursor: number;
  rollingSimStreamMode: "drying" | "rain_pulse" | "equilibrium";
  onChangeRollingSimStreamMode: (m: "drying" | "rain_pulse" | "equilibrium") => void;
  rollingHistory: RollingStepRecord[];
  onStepRolling: () => void;
  onResetRolling: () => void;

  // Active Executed Results (never misattributed to pending controls)
  executedModel: ModelChoice;
  executedHorizon: HorizonChoice;
  currentInput: PredictPayload | null;
  modelComparison: CompareModelsResponse | null;
  multiHorizon: MultiHorizonResponse | null;
  trajectory: TrajectoryResponse | null;
  rainfallScenarios: RainfallScenariosResponse | null;
}

const MODEL_OPTIONS: { id: ModelChoice; label: string }[] = [
  { id: "lstm", label: "LSTM" },
  { id: "gru", label: "GRU" },
  { id: "xgboost", label: "XGBoost" },
  { id: "persistence", label: "Persistence" },
];

function modelLabel(m: ModelChoice): string {
  if (m === "lstm") return "LSTM";
  if (m === "gru") return "GRU";
  if (m === "xgboost") return "XGBoost";
  return "Naïve Persistence";
}

function advisoryBadgeText(rec: string): string {
  if (rec === "CRITICAL_DEFICIT") return "Critical Deficit";
  if (rec === "DEFICIT_ALERT") return "Irrigation Recommended";
  if (rec === "EXCESS_MOISTURE") return "Excess Moisture";
  return "Optimal Moisture";
}

export default function DashboardView(props: Props) {
  const {
    busy,
    isCompatible,
    configValidation,
    onNavigateDataConfig,
    dashboardMode,
    onChangeDashboardMode,
    simSource,
    onChangeSimSource,
    historicalSamples,
    selectedHistoricalId,
    onChangeHistoricalId,
    activeHistoricalDetail,
    selectedScenario,
    onChangeScenario,
    customParams,
    selectedModel,
    onChangeSelectedModel,
    selectedHorizon,
    onChangeSelectedHorizon,
    decisionMode,
    onChangeDecisionMode,
    showRainfallPanel,
    onToggleRainfallPanel,
    customFutureRain,
    onChangeCustomFutureRain,
    hasPendingChanges,
    onRunPrediction,
    onRunCustomRain,
    rollingSource,
    onChangeRollingSource,
    rollingEpisodes,
    selectedRollingId,
    onSelectRollingEpisode,
    activeRollingDetail,
    rollingCursor,
    rollingSimStreamMode,
    onChangeRollingSimStreamMode,
    rollingHistory,
    onStepRolling,
    onResetRolling,
    executedModel,
    executedHorizon,
    currentInput,
    modelComparison,
    multiHorizon,
    trajectory,
    rainfallScenarios,
  } = props;

  const [thresholdsOpen, setThresholdsOpen] = useState(false);

  const selectedSupportsMultiHorizon = selectedModel === "lstm" || selectedModel === "gru";
  const executedSupportsSequence = executedModel === "lstm" || executedModel === "gru";

  const matchedMultiHorizon = useMemo(() => {
    if (!executedSupportsSequence || !multiHorizon) return null;
    return multiHorizon.model_arch === `multi_output_${executedModel}` ? multiHorizon : null;
  }, [executedSupportsSequence, multiHorizon, executedModel]);

  const matchedTrajectory = useMemo(() => {
    if (!executedSupportsSequence || !trajectory) return null;
    return trajectory.model_arch === `trajectory_${executedModel}` ? trajectory : null;
  }, [executedSupportsSequence, trajectory, executedModel]);

  const activeModelEntry = useMemo(() => {
    if (!modelComparison) return null;
    return modelComparison.models.find((m) => m.model_id === executedModel) || null;
  }, [modelComparison, executedModel]);

  const activeHorizonEntry = useMemo(() => {
    if (!matchedMultiHorizon) return null;
    return (
      matchedMultiHorizon.horizons.find((h) => h.horizon_label === executedHorizon) ||
      matchedMultiHorizon.horizons.find((h) => h.horizon_label === "24h") ||
      matchedMultiHorizon.horizons[0]
    );
  }, [matchedMultiHorizon, executedHorizon]);

  const currentSM = currentInput ? currentInput.features.SM_50cm.at(-1) ?? null : null;

  const predictedSM = useMemo(() => {
    if (executedHorizon !== "24h") {
      return activeHorizonEntry ? activeHorizonEntry.predicted_sm_50cm : null;
    }
    if (activeModelEntry) return activeModelEntry.predicted_sm_50cm;
    return matchedTrajectory ? matchedTrajectory.window_analysis.end_predicted_sm : null;
  }, [executedHorizon, activeHorizonEntry, activeModelEntry, matchedTrajectory]);

  const displayedAdvisory = useMemo(() => {
    if (decisionMode === "window" && executedHorizon === "24h" && executedSupportsSequence) {
      return matchedTrajectory?.irrigation_advisory ?? null;
    }
    if (executedHorizon !== "24h") {
      return activeHorizonEntry?.irrigation_advisory ?? null;
    }
    return activeModelEntry?.irrigation_advisory || matchedTrajectory?.irrigation_advisory || null;
  }, [decisionMode, executedHorizon, executedSupportsSequence, matchedTrajectory, activeHorizonEntry, activeModelEntry]);

  const chartData = useMemo(() => {
    if (!currentInput) return [];
    const points: Record<string, any>[] = [];
    const sm50Arr = currentInput.features.SM_50cm;
    const lastSM50 = sm50Arr.at(-1) ?? 20.0;
    const actualTarget =
      dashboardMode === "simulation" &&
      simSource === "historical" &&
      executedHorizon === "24h" &&
      activeHistoricalDetail
        ? activeHistoricalDetail.actual_future_sm_50cm
        : null;

    for (let i = 0; i < 96; i += 4) {
      const hoursAgo = Math.round(((96 - i) * 15) / 60);
      points.push({
        label: `-${hoursAgo}h`,
        observed50: sm50Arr[i],
        trajectoryPred: null,
        scalarEndpoint: null,
        persistence: null,
        actualGroundTruth: null,
      });
    }

    points.push({
      label: "Now",
      observed50: lastSM50,
      trajectoryPred: matchedTrajectory ? lastSM50 : null,
      scalarEndpoint: null,
      persistence: lastSM50,
      actualGroundTruth: null,
    });

    if (matchedTrajectory && matchedTrajectory.trajectory.length > 0) {
      for (const pt of matchedTrajectory.trajectory) {
        points.push({
          label: `+${pt.hour_offset}h`,
          observed50: null,
          trajectoryPred: pt.predicted_sm_50cm,
          scalarEndpoint: null,
          persistence: Number(lastSM50.toFixed(2)),
          actualGroundTruth: pt.hour_offset === 24 ? actualTarget : null,
        });
      }
      if (executedHorizon === "48h" && activeHorizonEntry) {
        points.push({
          label: "+48h",
          observed50: null,
          trajectoryPred: null,
          scalarEndpoint: activeHorizonEntry.predicted_sm_50cm,
          persistence: Number(lastSM50.toFixed(2)),
          actualGroundTruth: null,
        });
      }
    } else if (!executedSupportsSequence) {
      for (let h = 1; h <= 24; h++) {
        points.push({
          label: `+${h}h`,
          observed50: null,
          trajectoryPred: null,
          scalarEndpoint: h === 24 && activeModelEntry ? activeModelEntry.predicted_sm_50cm : null,
          persistence: Number(lastSM50.toFixed(2)),
          actualGroundTruth: h === 24 ? actualTarget : null,
        });
      }
    }

    return points;
  }, [
    currentInput,
    matchedTrajectory,
    executedSupportsSequence,
    executedHorizon,
    activeHorizonEntry,
    activeModelEntry,
    dashboardMode,
    simSource,
    activeHistoricalDetail,
  ]);

  // Padded Y-axis domain so the 18% MAD threshold line is never clipped when data sits below/near 18%
  const yDomain = useMemo<[number, number]>(() => {
    const vals: number[] = [];
    for (const p of chartData) {
      for (const k of ["observed50", "trajectoryPred", "scalarEndpoint", "persistence", "actualGroundTruth"]) {
        if (typeof p[k] === "number" && Number.isFinite(p[k])) {
          vals.push(p[k]);
        }
      }
    }
    if (vals.length === 0) return [10, 30];
    let minV = Math.min(...vals);
    let maxV = Math.max(...vals);
    if (minV <= 24 && maxV >= 10) {
      minV = Math.min(minV, 18.0);
      maxV = Math.max(maxV, 18.0);
    }
    return [Math.floor(minV - 1.5), Math.ceil(maxV + 1.5)];
  }, [chartData]);

  const rainChartData = useMemo(() => {
    if (!rainfallScenarios || rainfallScenarios.scenarios.length === 0) return [];
    const len = rainfallScenarios.scenarios[0].trajectory.length;
    const rows: Record<string, any>[] = [];
    for (let i = 0; i < len; i++) {
      const row: Record<string, any> = {
        label: `+${rainfallScenarios.scenarios[0].trajectory[i].hour_offset}h`,
      };
      for (const sc of rainfallScenarios.scenarios) {
        row[sc.scenario_id] = sc.trajectory[i]?.predicted_sm_50cm;
      }
      rows.push(row);
    }
    return rows;
  }, [rainfallScenarios]);

  const rollingRemainingSteps = activeRollingDetail
    ? activeRollingDetail.total_observable_steps - rollingCursor
    : 0;

  const samplesList = historicalSamples.length > 0 ? historicalSamples : DEFAULT_HISTORICAL_SUMMARIES;

  return (
    <>
      {/* Incompatible Physical Config Guard */}
      {!isCompatible && configValidation && (
        <div className="notice warn" role="alert" style={{ justifyContent: "space-between", alignItems: "center" }}>
          <div style={{ display: "flex", gap: "8px", alignItems: "flex-start" }}>
            <ShieldAlert size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
            <div>
              <b>Incompatible Physical Sensor Profile — Inference Blocked:</b> {configValidation.explanation}
            </div>
          </div>
          <button className="btn-secondary" onClick={onNavigateDataConfig}>
            Fix in Data &amp; Config <ArrowRight size={13} />
          </button>
        </div>
      )}

      {/* A. CONTROL BAR */}
      <section className="card control-bar">
        <div className="control-row" style={{ alignItems: "center", borderBottom: "1px solid #f1f5f9", paddingBottom: "10px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "12px", flexWrap: "wrap" }}>
            <span className="control-label" style={{ margin: 0 }}>Input Mode</span>
            <div className="segmented" role="tablist" aria-label="Input mode">
              <button
                role="tab"
                aria-selected={dashboardMode === "simulation"}
                className={`seg-btn ${dashboardMode === "simulation" ? "active" : ""}`}
                onClick={() => onChangeDashboardMode("simulation")}
              >
                Simulation
              </button>
              <button
                role="tab"
                aria-selected={dashboardMode === "live"}
                className={`seg-btn ${dashboardMode === "live" ? "active" : ""}`}
                onClick={() => onChangeDashboardMode("live")}
              >
                Live Data
              </button>
            </div>

            {dashboardMode === "simulation" && (
              <div className="segmented" aria-label="Simulation input source">
                <button
                  className={`seg-btn ${simSource === "historical" ? "active" : ""}`}
                  onClick={() => onChangeSimSource("historical")}
                >
                  Historical Replay
                </button>
                <button
                  className={`seg-btn ${simSource === "synthetic" ? "active" : ""}`}
                  onClick={() => onChangeSimSource("synthetic")}
                >
                  Synthetic Profile
                </button>
              </div>
            )}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
            {dashboardMode === "simulation" ? (
              <>
                <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "12px", color: "#475569", cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={showRainfallPanel}
                    onChange={(e) => onToggleRainfallPanel(e.target.checked)}
                  />
                  Conditional Rainfall (0 / 5 / 25 mm)
                </label>
                <button
                  className="btn-primary"
                  onClick={onRunPrediction}
                  disabled={busy || !isCompatible}
                >
                  <RefreshCw size={13} className={busy ? "spin" : ""} />
                  {busy ? "Running..." : "RUN PREDICTION"}
                </button>
              </>
            ) : (
              <span className="status-pill" style={{ fontSize: "11px" }}>
                <i className="dot" /> Frozen Weights (Zero Retraining)
              </span>
            )}
          </div>
        </div>

        {/* Simulation Input + Model + Horizon + Decision Row */}
        {dashboardMode === "simulation" ? (
          <div className="control-row">
            <div className="control-group" style={{ minWidth: "230px", flex: "1 1 240px" }}>
              <label className="control-label">
                {simSource === "historical" ? "2024 IISc Historical Window" : "Synthetic Scenario"}
              </label>
              <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
                {simSource === "historical" ? (
                  <select
                    aria-label="Select historical sample"
                    className="select-input"
                    style={{ width: "100%" }}
                    value={selectedHistoricalId}
                    onChange={(e) => onChangeHistoricalId(e.target.value)}
                  >
                    {samplesList.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.id} — {s.title}
                      </option>
                    ))}
                  </select>
                ) : (
                  <>
                    <select
                      aria-label="Select synthetic scenario"
                      className="select-input"
                      style={{ width: "100%" }}
                      value={selectedScenario}
                      onChange={(e) => onChangeScenario(e.target.value as ScenarioKey)}
                    >
                      {PRESET_SCENARIOS.map((sc) => (
                        <option key={sc.id} value={sc.id}>
                          {sc.title} (Synthetic)
                        </option>
                      ))}
                    </select>
                    <button
                      className="btn-secondary"
                      onClick={onNavigateDataConfig}
                      title="Edit synthetic sliders in Data & Configuration"
                    >
                      Tune
                    </button>
                  </>
                )}
              </div>
            </div>

            <div className="control-group">
              <span className="control-label">Model</span>
              <div className="segmented">
                {MODEL_OPTIONS.map((m) => (
                  <button
                    key={m.id}
                    className={`seg-btn ${selectedModel === m.id ? "active" : ""}`}
                    onClick={() => onChangeSelectedModel(m.id)}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="control-group">
              <span className="control-label">
                Horizon {!selectedSupportsMultiHorizon && "(+24h only)"}
              </span>
              <div className="segmented">
                {HORIZON_OPTIONS.map((h) => {
                  const disabled = !selectedSupportsMultiHorizon && h !== "24h";
                  return (
                    <button
                      key={h}
                      className={`seg-btn ${selectedHorizon === h ? "active" : ""}`}
                      disabled={disabled}
                      title={disabled ? `${modelLabel(selectedModel)} supports +24h scalar endpoint only in live serving` : undefined}
                      onClick={() => onChangeSelectedHorizon(h)}
                    >
                      {h}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="control-group">
              <span className="control-label">Decision Mode</span>
              <div className="segmented">
                <button
                  className={`seg-btn ${decisionMode === "window" && selectedSupportsMultiHorizon && selectedHorizon === "24h" ? "active" : ""}`}
                  disabled={!selectedSupportsMultiHorizon || selectedHorizon !== "24h"}
                  title={!selectedSupportsMultiHorizon || selectedHorizon !== "24h" ? "24h Window Crossing is available for LSTM/GRU at 24h horizon" : undefined}
                  onClick={() => onChangeDecisionMode("window")}
                >
                  24h Window
                </button>
                <button
                  className={`seg-btn ${decisionMode === "endpoint" || !selectedSupportsMultiHorizon || selectedHorizon !== "24h" ? "active" : ""}`}
                  onClick={() => onChangeDecisionMode("endpoint")}
                >
                  Endpoint
                </button>
              </div>
            </div>
          </div>
        ) : (
          /* Live Data Mode: Honest Integration-Ready State + Phase 5 Rolling Window Replay */
          <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
            <div className="notice info">
              <Info size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
              <div>
                <b>Live Telemetry Status — Integration-Ready (No Physical Probes Connected):</b> Physical field sensors are not integrated in this deployment. To validate incoming 15-minute observations and the frozen 96-step FIFO rolling window (<code className="inline-code">POST /api/v1/predict/rolling-step</code>), use the <b>Rolling Window Replay</b> below (archived 2024 episodes or simulated stream).
              </div>
            </div>

            <div className="control-row" style={{ alignItems: "center" }}>
              <div style={{ display: "flex", gap: "8px", alignItems: "center", flexWrap: "wrap" }}>
                <div className="segmented">
                  <button
                    className={`seg-btn ${rollingSource === "historical" ? "active" : ""}`}
                    onClick={() => onChangeRollingSource("historical")}
                  >
                    Archived 2024 Episodes
                  </button>
                  <button
                    className={`seg-btn ${rollingSource === "simulated" ? "active" : ""}`}
                    onClick={() => onChangeRollingSource("simulated")}
                  >
                    Simulated Incoming Stream
                  </button>
                </div>

                {rollingSource === "historical" ? (
                  <select
                    aria-label="Rolling episode"
                    className="select-input"
                    value={selectedRollingId}
                    onChange={(e) => onSelectRollingEpisode(e.target.value)}
                  >
                    {rollingEpisodes.map((ep) => (
                      <option key={ep.id} value={ep.id}>
                        {ep.id}: {ep.title}
                      </option>
                    ))}
                  </select>
                ) : (
                  <select
                    aria-label="Simulated incoming condition"
                    className="select-input"
                    value={rollingSimStreamMode}
                    onChange={(e) => onChangeRollingSimStreamMode(e.target.value as "drying" | "rain_pulse" | "equilibrium")}
                  >
                    <option value="drying">Simulated: Dry Heat Depletion</option>
                    <option value="rain_pulse">Simulated: Rainfall Pulse (+1.8 mm/15m)</option>
                    <option value="equilibrium">Simulated: Steady Equilibrium</option>
                  </select>
                )}
              </div>

              <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
                <button
                  className="btn-primary"
                  onClick={onStepRolling}
                  disabled={busy || !isCompatible || (rollingSource === "historical" && rollingRemainingSteps < 8)}
                >
                  <Play size={13} /> +2h Step Forward
                </button>
                <button className="btn-secondary" onClick={onResetRolling} disabled={busy || !isCompatible}>
                  <RotateCcw size={13} /> Reset
                </button>
              </div>
            </div>
          </div>
        )}

        {dashboardMode === "simulation" && simSource === "synthetic" && selectedScenario === "custom" && (
          <div className="notice info tabular" style={{ padding: "7px 12px", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap" }}>
            <span>
              <b>Custom Synthetic Inputs:</b> SM_50cm <b>{customParams.sm50.toFixed(1)}%</b> · SM_5cm <b>{customParams.sm5.toFixed(1)}%</b> · Temp_50cm <b>{customParams.t50.toFixed(1)}°C</b> · Past 24h Rain <b>{customParams.rain} mm</b>
            </span>
            <button className="btn-secondary" style={{ padding: "4px 10px", fontSize: "11.5px" }} onClick={onNavigateDataConfig}>
              Edit Sliders <ArrowRight size={12} />
            </button>
          </div>
        )}

        {hasPendingChanges && dashboardMode === "simulation" && (
          <div className="notice warn" style={{ padding: "7px 12px" }}>
            <Info size={14} style={{ flexShrink: 0, marginTop: "2px" }} />
            <span>
              Pending selection: <b>{modelLabel(selectedModel)}</b> · <b>+{selectedHorizon}</b>. Click <b>RUN PREDICTION</b> to update results below.
            </span>
          </div>
        )}
      </section>

      {/* B. COMPACT KPI STRIP */}
      <section className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Current Observed SM_50cm</span>
          <div className="kpi-value">
            {currentSM !== null ? currentSM.toFixed(2) : "—"}
            <small>% VWC</small>
          </div>
          <span className="kpi-meta">
            {dashboardMode === "simulation"
              ? simSource === "historical"
                ? `Archived 2024 (${selectedHistoricalId})`
                : "Synthetic 96-step input"
              : "Latest 96-step rolling window end"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Predicted SM_50cm (+{executedHorizon})</span>
          <div className="kpi-value" style={{ color: "var(--primary-hover)" }}>
            {isCompatible && predictedSM !== null ? predictedSM.toFixed(2) : "—"}
            <small>% VWC</small>
          </div>
          <span className="kpi-meta tabular">
            {isCompatible && predictedSM !== null && currentSM !== null
              ? `${predictedSM - currentSM >= 0 ? "+" : ""}${(predictedSM - currentSM).toFixed(2)} pp vs current`
              : "Awaiting prediction"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Active Model &amp; Horizon</span>
          <div className="kpi-value" style={{ fontSize: "18px" }}>
            {modelLabel(executedModel)} · +{executedHorizon}
          </div>
          <span className="kpi-meta">
            {decisionMode === "window" && executedSupportsSequence && executedHorizon === "24h"
              ? "24h Trajectory Window (Task B)"
              : "Scalar Endpoint (Task A)"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Irrigation Recommendation</span>
          <div
            className="kpi-value"
            style={{
              fontSize: "17px",
              color: displayedAdvisory?.action_required ? "#b45309" : "var(--primary-hover)",
            }}
          >
            {isCompatible && displayedAdvisory ? advisoryBadgeText(displayedAdvisory.recommendation) : "—"}
          </div>
          <span className="kpi-meta">
            {isCompatible && displayedAdvisory
              ? `Threshold: 18.0% MAD · ${displayedAdvisory.action_required ? "Action Required" : "No Action"}`
              : "No active advisory"}
          </span>
        </div>
      </section>

      {/* C. PRIMARY WORKSPACE: FORECAST CHART + DECISION CARD */}
      <section className="workspace-grid">
        <article className="card">
          <div className="card-head">
            <div>
              <h2 className="card-title">Soil Moisture Forecast (SM_50cm)</h2>
              <p className="card-sub">
                {executedSupportsSequence
                  ? `Observed 24h history + genuine 24-hour ${modelLabel(executedModel)} trajectory vs Naïve Persistence`
                  : `Observed 24h history + scalar +24h ${modelLabel(executedModel)} endpoint vs Naïve Persistence`}
              </p>
            </div>
            <span className="status-pill" style={{ fontSize: "11px" }}>
              {executedSupportsSequence ? `${modelLabel(executedModel)} Trajectory` : "Scalar Endpoint Only"}
            </span>
          </div>

          {!executedSupportsSequence && (
            <div className="notice warn" role="status" style={{ marginBottom: "12px" }}>
              <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: "2px" }} />
              <span>
                <b>Trajectory Forecasting Unavailable for {modelLabel(executedModel)}:</b> Only neural sequence decoders (<b>LSTM</b> and <b>GRU</b>) generate hourly 24-step trajectories. {modelLabel(executedModel)} displays its scalar <b>+24h</b> endpoint without synthetic interpolation.
              </span>
            </div>
          )}

          <div className="chart-legend">
            <span className="legend-item">
              <i className="legend-swatch" style={{ background: "#64748b" }} /> Observed (50 cm)
            </span>
            <span className="legend-item">
              <i className="legend-swatch" style={{ background: "#24817a" }} />
              {executedSupportsSequence
                ? `24h Trajectory (${modelLabel(executedModel)})`
                : `+24h Endpoint (${modelLabel(executedModel)})`}
            </span>
            <span className="legend-item">
              <i className="legend-swatch" style={{ background: "#d97706" }} /> Naïve Persistence
            </span>
            {dashboardMode === "simulation" && simSource === "historical" && executedHorizon === "24h" && (
              <span className="legend-item">
                <i className="legend-swatch" style={{ background: "#16a34a" }} /> Actual Ground Truth (+24h)
              </span>
            )}
          </div>

          <div style={{ width: "100%", height: "340px" }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 4" vertical={false} />
                <XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fill: "#64748b", fontSize: 11 }} />
                <YAxis
                  domain={yDomain}
                  width={46}
                  tickFormatter={(v) => `${Number(v).toFixed(0)}%`}
                  axisLine={false}
                  tickLine={false}
                  tick={{ fill: "#64748b", fontSize: 11 }}
                />
                <Tooltip
                  content={({ active, payload, label }) => {
                    if (!active || !payload?.length) return null;
                    return (
                      <div className="chart-tooltip">
                        <div className="chart-tooltip-title">{label}</div>
                        {payload.map((p: any) => (
                          <div key={p.dataKey} className="chart-tooltip-row">
                            <i className="legend-swatch" style={{ background: p.color, width: "7px", height: "7px" }} />
                            <span>{p.name}:</span>
                            <b>{Number(p.value).toFixed(2)}% VWC</b>
                          </div>
                        ))}
                      </div>
                    );
                  }}
                />
                <ReferenceLine
                  y={18.0}
                  stroke="#dc2626"
                  strokeDasharray="4 4"
                  label={{ value: "18% MAD", position: "insideTopRight", fill: "#dc2626", fontSize: 10 }}
                />
                {executedSupportsSequence && executedHorizon !== "24h" && executedHorizon !== "48h" && (
                  <ReferenceLine
                    x={`+${executedHorizon}`}
                    stroke="#24817a"
                    strokeDasharray="3 3"
                    label={{ value: `+${executedHorizon}`, position: "top", fill: "#1b635e", fontSize: 10 }}
                  />
                )}
                <Line dataKey="observed50" name="Observed (50 cm)" stroke="#64748b" strokeWidth={2.2} dot={false} connectNulls={false} />
                {executedSupportsSequence ? (
                  <>
                    <Line
                      dataKey="trajectoryPred"
                      name={`24h Trajectory (${modelLabel(executedModel)})`}
                      stroke="#24817a"
                      strokeWidth={2.8}
                      dot={false}
                      connectNulls={false}
                    />
                    {executedHorizon === "48h" && (
                      <Line
                        dataKey="scalarEndpoint"
                        name={`+48h Forecast (${modelLabel(executedModel)})`}
                        stroke="#24817a"
                        strokeWidth={0}
                        dot={{ r: 6, fill: "#24817a", stroke: "#ffffff", strokeWidth: 2 }}
                        connectNulls={false}
                      />
                    )}
                  </>
                ) : (
                  <Line
                    dataKey="scalarEndpoint"
                    name={`+24h Endpoint (${modelLabel(executedModel)})`}
                    stroke="#24817a"
                    strokeWidth={0}
                    dot={{ r: 6, fill: "#24817a", stroke: "#ffffff", strokeWidth: 2 }}
                    connectNulls={false}
                  />
                )}
                <Line dataKey="persistence" name="Naïve Persistence" stroke="#d97706" strokeWidth={1.8} strokeDasharray="4 4" dot={false} connectNulls={false} />
                {dashboardMode === "simulation" && simSource === "historical" && executedHorizon === "24h" && (
                  <Line
                    dataKey="actualGroundTruth"
                    name="Actual Ground Truth"
                    stroke="#16a34a"
                    strokeWidth={0}
                    dot={{ r: 6, fill: "#16a34a", stroke: "#ffffff", strokeWidth: 2 }}
                    connectNulls={false}
                  />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>

          {/* Slim Retrospective Ground-Truth Error Strip in Historical Mode (+24h only) */}
          {dashboardMode === "simulation" && simSource === "historical" && activeHistoricalDetail && predictedSM !== null && isCompatible && (
            executedHorizon === "24h" ? (
              <div
                className="notice success tabular"
                style={{ marginTop: "12px", justifyContent: "space-between", flexWrap: "wrap", alignItems: "center" }}
              >
                <span>
                  <b>Retrospective Ground Truth ({activeHistoricalDetail.id}):</b> Target at {activeHistoricalDetail.target_timestamp.replace("T", " ").slice(0, 16)}
                </span>
                <span style={{ display: "flex", gap: "16px" }}>
                  <span>Actual: <b>{activeHistoricalDetail.actual_future_sm_50cm.toFixed(2)}%</b></span>
                  <span>Predicted: <b>{predictedSM.toFixed(2)}%</b></span>
                  <span>|Error|: <b>{Math.abs(activeHistoricalDetail.actual_future_sm_50cm - predictedSM).toFixed(2)} pp</b></span>
                </span>
              </div>
            ) : (
              <div className="notice info" style={{ marginTop: "12px" }}>
                <span>
                  Retrospective ground truth for <b>{activeHistoricalDetail.id}</b> is recorded at <b>+24h</b>. Switch Horizon to <b>24h</b> to compare against actual field moisture.
                </span>
              </div>
            )
          )}
        </article>

        {/* Decision Explanation Card */}
        <article className="card">
          <div className="card-head">
            <div>
              <h2 className="card-title">Irrigation Decision</h2>
              <p className="card-sub">
                {decisionMode === "window" && executedSupportsSequence && executedHorizon === "24h"
                  ? `Evaluated on 24h ${modelLabel(executedModel)} trajectory minimum`
                  : `Evaluated on +${executedHorizon} ${modelLabel(executedModel)} endpoint`}
              </p>
            </div>
          </div>

          {isCompatible && displayedAdvisory ? (
            <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
              <div className={`notice ${displayedAdvisory.action_required ? "warn" : "success"}`}>
                {displayedAdvisory.action_required ? (
                  <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
                ) : (
                  <CircleCheck size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
                )}
                <div>
                  <div style={{ fontWeight: 700, fontSize: "13.5px", marginBottom: "3px" }}>
                    {advisoryBadgeText(displayedAdvisory.recommendation)}
                  </div>
                  <div>{displayedAdvisory.explanation}</div>
                </div>
              </div>

              {matchedTrajectory && (
                <div
                  className="tabular"
                  style={{
                    display: "grid",
                    gridTemplateColumns: "1fr 1fr",
                    gap: "8px",
                    padding: "10px 12px",
                    borderRadius: "8px",
                    background: "#f8fafc",
                    border: "1px solid var(--border)",
                    fontSize: "12px",
                  }}
                >
                  <div>24h Min: <b>{matchedTrajectory.window_analysis.min_predicted_sm.toFixed(2)}%</b></div>
                  <div>Crosses &lt;18%: <b>{matchedTrajectory.window_analysis.threshold_crossed ? "Yes" : "No"}</b></div>
                  <div>
                    Crossing Hour:{" "}
                    <b>
                      {matchedTrajectory.window_analysis.estimated_crossing_hour
                        ? `+${matchedTrajectory.window_analysis.estimated_crossing_hour}h`
                        : "None"}
                    </b>
                  </div>
                  <div>Hours &lt;18%: <b>{matchedTrajectory.window_analysis.hours_below_threshold} / 24h</b></div>
                </div>
              )}
            </div>
          ) : (
            <div className="notice info">
              <span>Run a prediction with a compatible 5-sensor profile to compute an irrigation advisory.</span>
            </div>
          )}

          {/* Collapsible Threshold Reference (Replaces Standalone Irrigation Guidance Page) */}
          <div style={{ marginTop: "14px", borderTop: "1px solid #f1f5f9", paddingTop: "10px" }}>
            <button
              type="button"
              onClick={() => setThresholdsOpen((v) => !v)}
              style={{
                width: "100%",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                border: 0,
                background: "transparent",
                padding: "4px 0",
                fontSize: "12px",
                fontWeight: 700,
                color: "#475569",
              }}
            >
              <span>Configured Threshold Reference (10 / 18 / 35% VWC)</span>
              {thresholdsOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
            </button>

            {thresholdsOpen && (
              <div style={{ marginTop: "8px", fontSize: "11.5px", color: "#475569", display: "grid", gap: "6px" }}>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span><b style={{ color: "#dc2626" }}>&lt; 10.0%</b> Permanent Wilting Point</span>
                  <span>Critical Deficit</span>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span><b style={{ color: "#d97706" }}>10.0% – 18.0%</b> MAD Refill Zone</span>
                  <span>Deficit Alert</span>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span><b style={{ color: "#24817a" }}>18.0% – 35.0%</b> Optimal Operating Band</span>
                  <span>No Irrigation</span>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span><b style={{ color: "#2563eb" }}>&gt; 35.0%</b> Field Capacity</span>
                  <span>Excess Moisture</span>
                </div>
                <p style={{ margin: "4px 0 0", fontSize: "11px", color: "var(--muted)" }}>
                  Configured site-specific reference bounds for the 50 cm Berambadi profile; not universally calibrated across all soil textures or crops.
                </p>
              </div>
            )}
          </div>
        </article>
      </section>

      {/* D1. CONDITIONAL RAINFALL SCENARIOS (Optional inside Simulation) */}
      {dashboardMode === "simulation" && showRainfallPanel && isCompatible && (
        <section className="card">
          <div className="card-head">
            <div>
              <h2 className="card-title" style={{ display: "flex", alignItems: "center", gap: "7px" }}>
                <CloudRain size={16} color="#2563eb" /> Conditional Future Rainfall Scenarios
              </h2>
              <p className="card-sub">
                What-if 24h trajectories under assumed future rainfall (0 mm, 5 mm, 25 mm, custom) via Rain-Conditioned GRU — not a weather forecast.
              </p>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
              <label style={{ fontSize: "12px", fontWeight: 600, color: "#334155" }}>
                Custom: <b className="tabular">{customFutureRain} mm</b>
              </label>
              <input
                type="range"
                min="0"
                max="60"
                step="1"
                value={customFutureRain}
                onChange={(e) => onChangeCustomFutureRain(Number(e.target.value))}
                style={{ width: "120px", accentColor: "var(--primary)" }}
              />
              <button className="btn-secondary" onClick={onRunCustomRain} disabled={busy}>
                Evaluate Custom
              </button>
            </div>
          </div>

          {rainfallScenarios && (
            <div className="two-col-grid" style={{ alignItems: "center" }}>
              <div style={{ width: "100%", height: "240px" }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={rainChartData} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 4" vertical={false} />
                    <XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fill: "#64748b", fontSize: 11 }} />
                    <YAxis
                      domain={["auto", "auto"]}
                      width={46}
                      tickFormatter={(v) => `${Number(v).toFixed(0)}%`}
                      axisLine={false}
                      tickLine={false}
                      tick={{ fill: "#64748b", fontSize: 11 }}
                    />
                    <Tooltip
                      content={({ active, payload, label }) => {
                        if (!active || !payload?.length) return null;
                        return (
                          <div className="chart-tooltip">
                            <div className="chart-tooltip-title">{label}</div>
                            {payload.map((p: any) => (
                              <div key={p.dataKey} className="chart-tooltip-row">
                                <i className="legend-swatch" style={{ background: p.color, width: "7px", height: "7px" }} />
                                <span>{p.name}:</span>
                                <b>{Number(p.value).toFixed(2)}% VWC</b>
                              </div>
                            ))}
                          </div>
                        );
                      }}
                    />
                    <ReferenceLine y={18.0} stroke="#dc2626" strokeDasharray="4 4" />
                    <Line dataKey="no_rain" name="0 mm" stroke="#d97706" strokeWidth={2} dot={false} />
                    <Line dataKey="light_rain" name="5 mm" stroke="#2563eb" strokeWidth={2} dot={false} />
                    <Line dataKey="heavy_rain" name="25 mm" stroke="#24817a" strokeWidth={2.5} dot={false} />
                    <Line dataKey="custom_rain" name={`Custom (${customFutureRain} mm)`} stroke="#7c3aed" strokeWidth={2} strokeDasharray="4 3" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Scenario</th>
                      <th>24h Min</th>
                      <th>+24h End</th>
                      <th>Δ vs 0 mm</th>
                      <th>Decision</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rainfallScenarios.scenarios.map((sc) => (
                      <tr key={sc.scenario_id}>
                        <td><b>{sc.label}</b></td>
                        <td>{sc.window_analysis.min_predicted_sm.toFixed(2)}%</td>
                        <td style={{ fontWeight: 700, color: "var(--primary-hover)" }}>{sc.window_analysis.end_predicted_sm.toFixed(2)}%</td>
                        <td>{sc.delta_end_vs_no_rain >= 0 ? "+" : ""}{sc.delta_end_vs_no_rain.toFixed(2)} pp</td>
                        <td>{advisoryBadgeText(sc.irrigation_advisory.recommendation)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}

      {/* D2. ROLLING WINDOW HISTORY TABLE (Only in Live Data Rolling Replay) */}
      {dashboardMode === "live" && rollingHistory.length > 0 && (
        <section className="card">
          <div className="card-head">
            <div>
              <h2 className="card-title">Rolling Window Update History (Frozen LSTM Weights)</h2>
              <p className="card-sub">Step-by-step FIFO 96-step inference record without retraining</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Step</th>
                  <th>Window End</th>
                  <th>Observed SM</th>
                  <th>+24h Forecast</th>
                  <th>Δ vs Prior</th>
                  <th>24h Rain</th>
                  <th>Advisory</th>
                </tr>
              </thead>
              <tbody>
                {rollingHistory.map((h) => (
                  <tr key={h.step_index}>
                    <td><b>#{h.step_index}</b></td>
                    <td>{h.input_window_end.replace("T", " ").slice(0, 16)}</td>
                    <td>{h.current_sm_50cm.toFixed(2)}%</td>
                    <td style={{ fontWeight: 700, color: "var(--primary-hover)" }}>{h.predicted_sm_50cm.toFixed(2)}%</td>
                    <td>
                      {h.delta_from_previous_prediction === null
                        ? "Initial"
                        : `${h.delta_from_previous_prediction >= 0 ? "+" : ""}${h.delta_from_previous_prediction.toFixed(2)} pp`}
                    </td>
                    <td>{h.rain_last_window_mm.toFixed(2)} mm</td>
                    <td>{advisoryBadgeText(h.irrigation_advisory.recommendation)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}
