"use client";

import { ArrowRight, ChevronDown, ChevronUp, CloudRain, Info, Play, RefreshCw, RotateCcw } from "lucide-react";
import {
  HORIZON_OPTIONS,
  PRESET_SCENARIOS,
  type DashboardMode,
  type DecisionModeChoice,
  type HorizonChoice,
  type ModelChoice,
  type ScenarioKey,
  type SimulationSource,
} from "../types";
import type {
  HistoricalSampleSummary,
  PredictPayload,
  RollingEpisodeDetail,
  RollingEpisodeSummary,
} from "../../lib/api";

interface Props {
  busy: boolean;
  isCompatible: boolean;
  onNavigateDataConfig: () => void;
  dashboardMode: DashboardMode;
  onChangeDashboardMode: (mode: DashboardMode) => void;
  simSource: SimulationSource;
  onChangeSimSource: (src: SimulationSource) => void;
  samplesList: HistoricalSampleSummary[];
  selectedHistoricalId: string;
  onChangeHistoricalId: (id: string) => void;
  selectedScenario: ScenarioKey;
  onChangeScenario: (sc: ScenarioKey) => void;
  customParams: { sm50: number; sm5: number; t50: number; rain: number };
  selectedModel: ModelChoice;
  onChangeSelectedModel: (m: ModelChoice) => void;
  selectedHorizon: HorizonChoice;
  onChangeSelectedHorizon: (h: HorizonChoice) => void;
  decisionMode: DecisionModeChoice;
  onChangeDecisionMode: (d: DecisionModeChoice) => void;
  showRainfallPanel: boolean;
  onToggleRainfallPanel: (v: boolean) => void;
  hasPendingChanges: boolean;
  executedModel: ModelChoice;
  executedHorizon: HorizonChoice;
  onRunPrediction: () => void;
  rollingSource: "historical" | "simulated";
  onChangeRollingSource: (src: "historical" | "simulated") => void;
  rollingEpisodes: RollingEpisodeSummary[];
  selectedRollingId: string;
  onSelectRollingEpisode: (id: string) => void;
  activeRollingDetail: RollingEpisodeDetail | null;
  rollingCursor: number;
  rollingSimStreamMode: "drying" | "rain_pulse" | "equilibrium";
  onChangeRollingSimStreamMode: (m: "drying" | "rain_pulse" | "equilibrium") => void;
  onStepRolling: () => void;
  onResetRolling: () => void;
  currentInput: PredictPayload | null;
}

const MODEL_OPTIONS: { id: ModelChoice; label: string }[] = [
  { id: "lstm", label: "LSTM" },
  { id: "gru", label: "GRU" },
  { id: "xgboost", label: "XGBoost" },
  { id: "persistence", label: "Persistence" },
];

export function modelLabel(m: ModelChoice): string {
  if (m === "lstm") return "LSTM";
  if (m === "gru") return "GRU";
  if (m === "xgboost") return "XGBoost";
  return "Naïve Persistence";
}

export default function DashboardControlBar(props: Props) {
  const {
    busy,
    isCompatible,
    onNavigateDataConfig,
    dashboardMode,
    onChangeDashboardMode,
    simSource,
    onChangeSimSource,
    samplesList,
    selectedHistoricalId,
    onChangeHistoricalId,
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
    hasPendingChanges,
    executedModel,
    executedHorizon,
    onRunPrediction,
    rollingSource,
    onChangeRollingSource,
    rollingEpisodes,
    selectedRollingId,
    onSelectRollingEpisode,
    activeRollingDetail,
    rollingCursor,
    rollingSimStreamMode,
    onChangeRollingSimStreamMode,
    onStepRolling,
    onResetRolling,
    currentInput,
  } = props;

  const selectedSupportsMultiHorizon = selectedModel === "lstm" || selectedModel === "gru";
  const rollingRemainingSteps = activeRollingDetail
    ? activeRollingDetail.total_observable_steps - rollingCursor
    : 0;

  const inputStart = currentInput?.timestamps[0]?.replace("T", " ").slice(0, 16) ?? "—";
  const inputEnd = currentInput?.timestamps.at(-1)?.replace("T", " ").slice(0, 16) ?? "—";
  const totalRain24h = currentInput
    ? currentInput.features.Precipitation.reduce((a, b) => a + b, 0)
    : 0;

  return (
    <section className="card control-bar" aria-label="Prediction configuration">
      {/* Row 1: Primary Input Mode + Primary CTA */}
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
                aria-pressed={simSource === "historical"}
                className={`seg-btn ${simSource === "historical" ? "active" : ""}`}
                onClick={() => onChangeSimSource("historical")}
              >
                Historical Replay
              </button>
              <button
                aria-pressed={simSource === "synthetic"}
                className={`seg-btn ${simSource === "synthetic" ? "active" : ""}`}
                onClick={() => onChangeSimSource("synthetic")}
              >
                Synthetic Simulation
              </button>
            </div>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
          {dashboardMode === "simulation" ? (
            <button
              className="btn-primary"
              onClick={onRunPrediction}
              disabled={busy || !isCompatible}
            >
              <RefreshCw size={13} className={busy ? "spin" : ""} />
              {busy ? "Running..." : hasPendingChanges ? "RUN PREDICTION •" : "RUN PREDICTION"}
            </button>
          ) : (
            <span className="status-pill" style={{ fontSize: "11px" }}>
              <i className="dot" /> Frozen LSTM (models/best_model.pt · +24h)
            </span>
          )}
        </div>
      </div>

      {/* Row 2: Configuration Controls */}
      {dashboardMode === "simulation" ? (
        <>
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
              <div className="segmented" role="group" aria-label="Forecasting model">
                {MODEL_OPTIONS.map((m) => (
                  <button
                    key={m.id}
                    aria-pressed={selectedModel === m.id}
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
              <div className="segmented" role="group" aria-label="Forecast horizon">
                {HORIZON_OPTIONS.map((h) => {
                  const disabled = !selectedSupportsMultiHorizon && h !== "24h";
                  return (
                    <button
                      key={h}
                      aria-pressed={selectedHorizon === h}
                      className={`seg-btn ${selectedHorizon === h ? "active" : ""}`}
                      disabled={disabled}
                      title={disabled ? `${modelLabel(selectedModel)} supports +24h scalar endpoint only` : undefined}
                      onClick={() => onChangeSelectedHorizon(h)}
                    >
                      {h}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="control-group">
              <span className="control-label">Decision Objective</span>
              <div className="segmented" role="group" aria-label="Decision objective">
                <button
                  aria-pressed={decisionMode === "window" && selectedSupportsMultiHorizon && selectedHorizon === "24h"}
                  className={`seg-btn ${decisionMode === "window" && selectedSupportsMultiHorizon && selectedHorizon === "24h" ? "active" : ""}`}
                  disabled={!selectedSupportsMultiHorizon || selectedHorizon !== "24h"}
                  title={!selectedSupportsMultiHorizon || selectedHorizon !== "24h" ? "24h Window Crossing requires LSTM/GRU at 24h horizon" : undefined}
                  onClick={() => onChangeDecisionMode("window")}
                >
                  24h Window
                </button>
                <button
                  aria-pressed={decisionMode === "endpoint" || !selectedSupportsMultiHorizon || selectedHorizon !== "24h"}
                  className={`seg-btn ${decisionMode === "endpoint" || !selectedSupportsMultiHorizon || selectedHorizon !== "24h" ? "active" : ""}`}
                  onClick={() => onChangeDecisionMode("endpoint")}
                >
                  Endpoint
                </button>
              </div>
            </div>
          </div>

          {/* Row 3: Slim Active Input Context + Collapsible Conditional Rainfall Trigger */}
          <div className="input-strip tabular">
            <span>
              <b>Active Input:</b>{" "}
              {simSource === "historical" ? `${selectedHistoricalId} (Archived 2024)` : `${selectedScenario.toUpperCase()} (Synthetic)`}
              {" · "}
              {inputStart} → {inputEnd}
              {" · "}
              96 steps (15m) · Past 24h Rain: <b>{totalRain24h.toFixed(1)} mm</b>
            </span>
            <button
              type="button"
              className="btn-secondary"
              style={{ padding: "4px 10px", fontSize: "11.5px" }}
              aria-expanded={showRainfallPanel}
              onClick={() => onToggleRainfallPanel(!showRainfallPanel)}
            >
              <CloudRain size={13} color="#2563eb" />
              Conditional Rainfall (Optional)
              {showRainfallPanel ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            </button>
          </div>
        </>
      ) : (
        /* Live Data Mode: Honest Integration-Ready State + Phase 5 Rolling Replay */
        <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
          <div className="notice info">
            <Info size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
            <div>
              <b>Physical Probes Not Connected (Integration-Ready):</b> No live field telemetry is connected. Use the <b>Rolling Window Replay</b> below (archived 2024 episodes or simulated stream) to test frozen-weight 96-step FIFO updates via <code className="inline-code">POST /api/v1/predict/rolling-step</code> using Multivariate <b>LSTM</b> (+24h).
            </div>
          </div>

          <div className="control-row" style={{ alignItems: "center" }}>
            <div style={{ display: "flex", gap: "8px", alignItems: "center", flexWrap: "wrap" }}>
              <div className="segmented">
                <button
                  aria-pressed={rollingSource === "historical"}
                  className={`seg-btn ${rollingSource === "historical" ? "active" : ""}`}
                  onClick={() => onChangeRollingSource("historical")}
                >
                  Archived 2024 Episodes
                </button>
                <button
                  aria-pressed={rollingSource === "simulated"}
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
            Currently showing <b>{modelLabel(executedModel)} · +{executedHorizon}</b>. Pending selection: <b>{modelLabel(selectedModel)} · +{selectedHorizon}</b> — click <b>RUN PREDICTION</b> to update results.
          </span>
        </div>
      )}
    </section>
  );
}
