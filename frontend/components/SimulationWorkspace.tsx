"use client";

import { useMemo } from "react";
import {
  AlertTriangle,
  ChartNoAxesCombined,
  CircleCheck,
  Clock3,
  CloudRain,
  Cpu,
  Droplets,
  FlaskConical,
  Gauge,
  History,
  Layers,
  Play,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Sprout,
  Sun,
  Waves,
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
  PhysicalConfigsResponse,
  PredictPayload,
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
  type DecisionModeChoice,
  type HorizonChoice,
  type InputMode,
  type ModelChoice,
  type ScenarioKey,
} from "./types";

interface Props {
  busy: boolean;
  // Physical Config (Phase 6)
  physicalConfigs: PhysicalConfigsResponse | null;
  selectedConfigId: string;
  configValidation: ValidateConfigResponse | null;
  onSelectConfig: (configId: string) => void;
  // Input Mode & Inputs
  inputMode: InputMode;
  onModeChange: (mode: InputMode) => void;
  selectedScenario: ScenarioKey;
  onSelectScenario: (sc: ScenarioKey) => void;
  customSM50: number;
  setCustomSM50: (v: number) => void;
  customSM5: number;
  setCustomSM5: (v: number) => void;
  customT50: number;
  setCustomT50: (v: number) => void;
  customRain: number;
  setCustomRain: (v: number) => void;
  onRunCustom: () => void;
  // Historical Replay
  historicalSamples: HistoricalSampleSummary[];
  selectedHistoricalId: string;
  activeHistoricalDetail: HistoricalSampleDetail | null;
  onSelectHistorical: (id: string) => void;
  // Rolling Simulation (Phase 5)
  rollingSource: "historical" | "simulated";
  onChangeRollingSource: (src: "historical" | "simulated") => void;
  rollingEpisodes: RollingEpisodeSummary[];
  selectedRollingId: string;
  activeRollingDetail: RollingEpisodeDetail | null;
  rollingCursor: number;
  rollingSimStreamMode: "drying" | "rain_pulse" | "equilibrium";
  setRollingSimStreamMode: (m: "drying" | "rain_pulse" | "equilibrium") => void;
  rollingHistory: RollingStepRecord[];
  onSelectRollingEpisode: (id: string) => void;
  onStepRolling: () => void;
  onResetRolling: () => void;
  // Forecasting Options (Phases 1-3)
  modelChoice: ModelChoice;
  setModelChoice: (m: ModelChoice) => void;
  horizonChoice: HorizonChoice;
  setHorizonChoice: (h: HorizonChoice) => void;
  decisionMode: DecisionModeChoice;
  setDecisionMode: (d: DecisionModeChoice) => void;
  // Active Inference Outputs
  currentInput: PredictPayload | null;
  modelComparison: CompareModelsResponse | null;
  multiHorizon: MultiHorizonResponse | null;
  trajectory: TrajectoryResponse | null;
}

export default function SimulationWorkspace(props: Props) {
  const {
    busy,
    physicalConfigs,
    selectedConfigId,
    configValidation,
    onSelectConfig,
    inputMode,
    onModeChange,
    selectedScenario,
    onSelectScenario,
    customSM50,
    setCustomSM50,
    customSM5,
    setCustomSM5,
    customT50,
    setCustomT50,
    customRain,
    setCustomRain,
    onRunCustom,
    historicalSamples,
    selectedHistoricalId,
    activeHistoricalDetail,
    onSelectHistorical,
    rollingSource,
    onChangeRollingSource,
    rollingEpisodes,
    selectedRollingId,
    activeRollingDetail,
    rollingCursor,
    rollingSimStreamMode,
    setRollingSimStreamMode,
    rollingHistory,
    onSelectRollingEpisode,
    onStepRolling,
    onResetRolling,
    modelChoice,
    setModelChoice,
    horizonChoice,
    setHorizonChoice,
    decisionMode,
    setDecisionMode,
    currentInput,
    modelComparison,
    multiHorizon,
    trajectory,
  } = props;

  const isCompatible = configValidation ? configValidation.compatible : true;

  // Derive active model & horizon values cleanly from real API outputs
  const activeModelEntry = useMemo(() => {
    if (!modelComparison) return null;
    return modelComparison.models.find((m) => m.model_id === modelChoice) || modelComparison.models[0];
  }, [modelComparison, modelChoice]);

  const activeHorizonEntry = useMemo(() => {
    if (!multiHorizon) return null;
    return multiHorizon.horizons.find((h) => h.horizon_label === horizonChoice) || multiHorizon.horizons.find((h) => h.horizon_label === "24h") || multiHorizon.horizons[0];
  }, [multiHorizon, horizonChoice]);

  const displayedForecastVal = useMemo(() => {
    if (horizonChoice !== "24h" && activeHorizonEntry) {
      return activeHorizonEntry.predicted_sm_50cm;
    }
    if (activeModelEntry) {
      return activeModelEntry.predicted_sm_50cm;
    }
    return trajectory ? trajectory.window_analysis.end_predicted_sm : null;
  }, [horizonChoice, activeHorizonEntry, activeModelEntry, trajectory]);

  const displayedAdvisory = useMemo(() => {
    if (decisionMode === "window" && trajectory && horizonChoice === "24h") {
      return trajectory.irrigation_advisory;
    }
    if (horizonChoice !== "24h" && activeHorizonEntry) {
      return activeHorizonEntry.irrigation_advisory;
    }
    return activeModelEntry?.irrigation_advisory || trajectory?.irrigation_advisory || null;
  }, [decisionMode, trajectory, horizonChoice, activeHorizonEntry, activeModelEntry]);

  // Build trajectory chart data from REAL observed inputs + REAL 24h neural trajectory (no fake interpolation!)
  const chartData = useMemo(() => {
    if (!currentInput) return [];
    const points: any[] = [];
    const sm50Arr = currentInput.features.SM_50cm;
    const lastSM50 = sm50Arr.at(-1) ?? 20.0;
    const actualTarget =
      inputMode === "historical" && activeHistoricalDetail
        ? activeHistoricalDetail.actual_future_sm_50cm
        : null;

    // Past 24h at hourly sample points
    for (let i = 0; i < 96; i += 4) {
      const hoursAgo = Math.round(((96 - i) * 15) / 60);
      points.push({
        label: `-${hoursAgo}h`,
        observed50: sm50Arr[i],
        trajectoryPred: null,
        persistence: null,
        actualGroundTruth: null,
      });
    }

    points.push({
      label: "Now",
      observed50: lastSM50,
      trajectoryPred: lastSM50,
      persistence: lastSM50,
      actualGroundTruth: null,
    });

    if (trajectory && trajectory.trajectory.length > 0) {
      for (const pt of trajectory.trajectory) {
        points.push({
          label: `+${pt.hour_offset}h`,
          observed50: null,
          trajectoryPred: pt.predicted_sm_50cm,
          persistence: Number(lastSM50.toFixed(2)),
          actualGroundTruth: pt.hour_offset === 24 ? actualTarget : null,
        });
      }
    }

    return points;
  }, [currentInput, trajectory, inputMode, activeHistoricalDetail]);

  const rollingRemainingSteps = activeRollingDetail
    ? activeRollingDetail.total_observable_steps - rollingCursor
    : 0;

  return (
    <>
      {/* 01. PHYSICAL SENSOR CONFIGURATION (PHASE 6) */}
      <div className="section">
        <span>01</span>
        <h2>PHYSICAL SENSOR CONFIGURATION & MODEL COMPATIBILITY</h2>
        <i />
        <small>SUPPORTED SETUP VALIDATION</small>
      </div>

      <div className="panel" style={{ padding: "14px 18px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "14px", flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
            <span className={`panel-icon ${isCompatible ? "mint" : "amber"}`}>
              {isCompatible ? <ShieldCheck size={17} /> : <ShieldAlert size={17} />}
            </span>
            <div>
              <strong style={{ fontSize: "13px", color: "#1f2c44" }}>
                Physical Station Configuration
              </strong>
              <p style={{ margin: "2px 0 0", fontSize: "11px", color: "#6e809c" }}>
                Model trained strictly for 5 sensors (`SM_50cm`, `SM_5cm`, `Temp_50cm`, `Temp_5cm`, `Precipitation`) at 15-min cadence.
              </p>
            </div>
          </div>

          <select
            aria-label="Physical sensor configuration"
            value={selectedConfigId}
            onChange={(e) => onSelectConfig(e.target.value)}
            style={{
              padding: "8px 12px",
              borderRadius: "8px",
              border: "1.5px solid #dce4ef",
              fontSize: "12px",
              fontWeight: 600,
              color: "#1f2c44",
              background: "#fff",
            }}
          >
            {physicalConfigs ? (
              <>
                <option value={physicalConfigs.supported.config_id}>
                  ✓ {physicalConfigs.supported.name}
                </option>
                {physicalConfigs.unsupported_examples.map((u) => (
                  <option key={u.config_id} value={u.config_id}>
                    ✗ {u.name}
                  </option>
                ))}
              </>
            ) : (
              <>
                <option value="iisc-berambadi-5feat-15min">✓ IISc Berambadi 5-Sensor Profile (50 cm, 15-min)</option>
                <option value="shallow-30cm-hourly">✗ Unsupported: Shallow 30 cm Station (Hourly)</option>
                <option value="raw-ratio-units-15min">✗ Unsupported: Volumetric Fraction Units (m3/m3)</option>
              </>
            )}
          </select>
        </div>

        {/* Supported Sensor Spec Strip */}
        {isCompatible && physicalConfigs && (
          <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", marginTop: "10px" }}>
            {physicalConfigs.supported.sensors.map((s) => (
              <span
                key={s.feature}
                style={{
                  fontSize: "10.5px",
                  padding: "4px 9px",
                  borderRadius: "6px",
                  background: "#f3fbf8",
                  border: "1px solid #d5e8e3",
                  color: "#1e5a52",
                }}
              >
                <b>{s.feature}</b> · {s.depth_cm} cm · {s.unit}
              </span>
            ))}
          </div>
        )}

        {/* Incompatible Setup Rejection Alert */}
        {!isCompatible && configValidation && (
          <div
            role="alert"
            style={{
              marginTop: "12px",
              padding: "12px 14px",
              borderRadius: "10px",
              border: "1.5px solid #f59e0b",
              background: "#fffbeb",
              color: "#92400e",
              fontSize: "12px",
            }}
          >
            <strong style={{ display: "flex", alignItems: "center", gap: "6px" }}>
              <AlertTriangle size={15} /> Incompatible Physical Setup — Model Inference Blocked
            </strong>
            <p style={{ margin: "6px 0 4px" }}>{configValidation.explanation}</p>
            <small style={{ color: "#78350f" }}>{configValidation.adaptation_guidance}</small>
          </div>
        )}
      </div>

      {/* 02. INPUT MODE & SCENARIO SELECTION */}
      <div className="section">
        <span>02</span>
        <h2>INPUT SOURCE & SIMULATION MODE</h2>
        <i />
        <small>NO HARDWARE REQUIRED</small>
      </div>

      <div className="mode-switcher three-col">
        <button
          className={`mode-btn ${inputMode === "simulation" ? "active" : ""}`}
          onClick={() => onModeChange("simulation")}
        >
          <span className="mode-btn-icon">
            <SlidersHorizontal size={18} />
          </span>
          <div className="mode-btn-content">
            <strong>Mode A: Custom Simulation</strong>
            <small>Synthetic 96-step profiles &amp; sliders (clearly labeled non-field inputs)</small>
          </div>
        </button>

        <button
          className={`mode-btn ${inputMode === "historical" ? "active" : ""}`}
          onClick={() => onModeChange("historical")}
        >
          <span className="mode-btn-icon">
            <History size={18} />
          </span>
          <div className="mode-btn-content">
            <strong>Mode B: Historical Dataset Replay</strong>
            <small>Real 2024 IISc test windows with ground-truth comparison</small>
          </div>
        </button>

        <button
          className={`mode-btn ${inputMode === "rolling" ? "active" : ""}`}
          onClick={() => onModeChange("rolling")}
        >
          <span className="mode-btn-icon">
            <Play size={18} />
          </span>
          <div className="mode-btn-content">
            <strong>Mode C: Rolling Simulation</strong>
            <small>Repeated inference as new 15-min observations arrive (weights frozen)</small>
          </div>
        </button>
      </div>

      {/* Mode A Controls */}
      {inputMode === "simulation" && (
        <>
          <div
            style={{
              marginTop: "10px",
              padding: "8px 12px",
              borderRadius: "8px",
              background: "#f5f3ff",
              border: "1px solid #ddd6fe",
              color: "#5b21b6",
              fontSize: "11px",
            }}
          >
            <b>Synthetic Input Notice:</b> Preset scenarios and sliders generate mathematically synthesized 96-step sequences to explore model behavior; they are <b>not</b> actual field probe measurements.
          </div>

          <div className="scenario-grid">
            {PRESET_SCENARIOS.map((sc) => {
              const isActive = selectedScenario === sc.id;
              return (
                <button
                  key={sc.id}
                  className={`scenario-card ${isActive ? "active" : ""}`}
                  onClick={() => onSelectScenario(sc.id)}
                  disabled={!isCompatible || busy}
                >
                  <div className="scenario-card-head">
                    <span
                      className={`scenario-icon ${
                        sc.id === "drought"
                          ? "bg-amber-100 text-amber-700"
                          : sc.id === "storm"
                          ? "bg-blue-100 text-blue-700"
                          : sc.id === "drying"
                          ? "bg-emerald-100 text-emerald-700"
                          : "bg-purple-100 text-purple-700"
                      }`}
                    >
                      {sc.id === "drought" ? (
                        <Sun size={17} />
                      ) : sc.id === "storm" ? (
                        <CloudRain size={17} />
                      ) : sc.id === "drying" ? (
                        <Sprout size={17} />
                      ) : (
                        <SlidersHorizontal size={17} />
                      )}
                    </span>
                    <span className={`scenario-badge border ${sc.badgeColor}`}>{sc.badge}</span>
                  </div>
                  <strong>{sc.title}</strong>
                  <p>{sc.description}</p>
                </button>
              );
            })}
          </div>

          {selectedScenario === "custom" && (
            <div className="tuner-grid">
              <div className="tuner-control">
                <label>
                  <span>Root Moisture (50 cm)</span>
                  <b>{customSM50}%</b>
                </label>
                <input type="range" min="8" max="40" step="0.5" value={customSM50} onChange={(e) => setCustomSM50(Number(e.target.value))} />
              </div>
              <div className="tuner-control">
                <label>
                  <span>Surface Moisture (5 cm)</span>
                  <b>{customSM5} %</b>
                </label>
                <input type="range" min="5" max="45" step="0.5" value={customSM5} onChange={(e) => setCustomSM5(Number(e.target.value))} />
              </div>
              <div className="tuner-control">
                <label>
                  <span>Soil Temperature (50 cm)</span>
                  <b>{customT50} °C</b>
                </label>
                <input type="range" min="18" max="35" step="0.5" value={customT50} onChange={(e) => setCustomT50(Number(e.target.value))} />
              </div>
              <div className="tuner-control">
                <label>
                  <span>Historical Rainfall (past 24h)</span>
                  <b>{customRain} mm</b>
                </label>
                <input type="range" min="0" max="40" step="1" value={customRain} onChange={(e) => setCustomRain(Number(e.target.value))} />
              </div>
              <div style={{ gridColumn: "1 / -1", textAlign: "right", marginTop: "4px" }}>
                <button className="primary-btn" onClick={onRunCustom} disabled={busy || !isCompatible}>
                  <Sparkles size={14} /> Run Inference on Custom Synthetic State
                </button>
              </div>
            </div>
          )}
        </>
      )}

      {/* Mode B Controls: Historical Dataset Replay */}
      {inputMode === "historical" && (
        <div className="scenario-grid five-col">
          {(historicalSamples.length > 0 ? historicalSamples : DEFAULT_HISTORICAL_SUMMARIES).map((sample) => {
            const isActive = selectedHistoricalId === sample.id;
            return (
              <button
                key={sample.id}
                className={`scenario-card ${isActive ? "active" : ""}`}
                onClick={() => onSelectHistorical(sample.id)}
                disabled={!isCompatible || busy}
              >
                <div className="scenario-card-head">
                  <span className="scenario-icon bg-teal-100 text-teal-700">
                    <History size={17} />
                  </span>
                  <span className={`scenario-badge border ${sample.badgeColor}`}>{sample.badge}</span>
                </div>
                <strong>{sample.title}</strong>
                <p>{sample.description}</p>
                <div style={{ marginTop: "8px", fontSize: "10px", color: "#6e809c", display: "flex", justifyContent: "space-between", borderTop: "1px dashed #e2e8f1", paddingTop: "6px" }}>
                  <span>Start: <b>{sample.current_sm_50cm.toFixed(1)}%</b></span>
                  <span>Target: <b>{sample.actual_future_sm_50cm.toFixed(1)}%</b></span>
                  <span>Rain: <b>{sample.historical_rain_24h_mm.toFixed(1)}mm</b></span>
                </div>
              </button>
            );
          })}
        </div>
      )}

      {/* Mode C Controls: Rolling Simulation Replay */}
      {inputMode === "rolling" && (
        <div className="panel" style={{ marginTop: "12px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "12px", flexWrap: "wrap" }}>
            <div style={{ display: "flex", gap: "8px", alignItems: "center", flexWrap: "wrap" }}>
              <button
                className={`outline-btn ${rollingSource === "historical" ? "primary-btn" : ""}`}
                onClick={() => onChangeRollingSource("historical")}
              >
                Historical 48h Episodes
              </button>
              <button
                className={`outline-btn ${rollingSource === "simulated" ? "primary-btn" : ""}`}
                onClick={() => onChangeRollingSource("simulated")}
              >
                Simulated Incoming Stream
              </button>

              {rollingSource === "historical" ? (
                <select
                  aria-label="Rolling episode"
                  value={selectedRollingId}
                  onChange={(e) => onSelectRollingEpisode(e.target.value)}
                  style={{ padding: "7px 10px", borderRadius: "8px", border: "1px solid #dce3ed", fontSize: "12px" }}
                >
                  {rollingEpisodes.map((ep) => (
                    <option key={ep.id} value={ep.id}>
                      {ep.id}: {ep.title}
                    </option>
                  ))}
                </select>
              ) : (
                <select
                  aria-label="Simulated incoming stream condition"
                  value={rollingSimStreamMode}
                  onChange={(e) => setRollingSimStreamMode(e.target.value as "drying" | "rain_pulse" | "equilibrium")}
                  style={{ padding: "7px 10px", borderRadius: "8px", border: "1px solid #dce3ed", fontSize: "12px" }}
                >
                  <option value="drying">Incoming: Dry Heat Depletion</option>
                  <option value="rain_pulse">Incoming: Rainfall Pulse (+1.8 mm/15m)</option>
                  <option value="equilibrium">Incoming: Steady Equilibrium</option>
                </select>
              )}
            </div>

            <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
              <span style={{ fontSize: "11px", color: "#24817a", fontWeight: 700, background: "#eefaf6", padding: "5px 10px", borderRadius: "6px", border: "1px solid #c7e5df" }}>
                Model Weights Frozen (Zero Retraining)
              </span>
              <button
                className="primary-btn"
                onClick={onStepRolling}
                disabled={busy || !isCompatible || (rollingSource === "historical" && rollingRemainingSteps < 8)}
              >
                <Play size={13} /> +2h Step Forward
              </button>
              <button className="outline-btn" onClick={onResetRolling} disabled={busy || !isCompatible}>
                <RotateCcw size={13} /> Reset
              </button>
            </div>
          </div>

          {rollingHistory.length > 0 && (
            <div style={{ marginTop: "14px", overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "11px", textAlign: "left" }}>
                <thead>
                  <tr style={{ background: "#f7f9fc", borderBottom: "1px solid #edf1f7", color: "#77879e" }}>
                    <th style={{ padding: "8px 10px" }}>Update #</th>
                    <th style={{ padding: "8px 10px" }}>Window End</th>
                    <th style={{ padding: "8px 10px" }}>Observed SM</th>
                    <th style={{ padding: "8px 10px" }}>24h Forecast (ŷ)</th>
                    <th style={{ padding: "8px 10px" }}>Δ vs Prior Forecast</th>
                    <th style={{ padding: "8px 10px" }}>24h Window Rain</th>
                    <th style={{ padding: "8px 10px" }}>Decision</th>
                  </tr>
                </thead>
                <tbody>
                  {rollingHistory.map((h) => (
                    <tr key={h.step_index} style={{ borderBottom: "1px solid #edf1f7" }}>
                      <td style={{ padding: "7px 10px", fontWeight: 700 }}>Step {h.step_index}</td>
                      <td style={{ padding: "7px 10px" }}>{h.input_window_end.replace("T", " ").slice(0, 16)}</td>
                      <td style={{ padding: "7px 10px" }}>{h.current_sm_50cm.toFixed(2)}%</td>
                      <td style={{ padding: "7px 10px", fontWeight: 700, color: "#1e685c" }}>{h.predicted_sm_50cm.toFixed(2)}%</td>
                      <td style={{ padding: "7px 10px" }}>
                        {h.delta_from_previous_prediction === null
                          ? "Initial"
                          : `${h.delta_from_previous_prediction >= 0 ? "+" : ""}${h.delta_from_previous_prediction.toFixed(2)} pp`}
                      </td>
                      <td style={{ padding: "7px 10px" }}>{h.rain_last_window_mm.toFixed(2)} mm</td>
                      <td style={{ padding: "7px 10px", fontWeight: 600 }}>{h.irrigation_advisory.recommendation}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* 03. FORECASTING OPTIONS BAR */}
      <div className="section">
        <span>03</span>
        <h2>FORECASTING MODEL, HORIZON &amp; DECISION ENGINE</h2>
        <i />
        <small>MODULE 1 (FORECAST) + MODULE 2 (DECISION)</small>
      </div>

      <div className="panel" style={{ padding: "14px 18px", display: "flex", gap: "18px", flexWrap: "wrap", alignItems: "center" }}>
        <div>
          <small style={{ display: "block", fontSize: "9.5px", fontWeight: 800, color: "#7f90a8", marginBottom: "5px" }}>
            FORECASTING MODEL (PHASE 1)
          </small>
          <div style={{ display: "flex", gap: "6px", flexWrap: "wrap" }}>
            {(
              [
                ["lstm", "LSTM (24h Ref)"],
                ["gru", "GRU"],
                ["xgboost", "XGBoost"],
                ["persistence", "Persistence"],
              ] as [ModelChoice, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                className={`outline-btn ${modelChoice === id ? "primary-btn" : ""}`}
                onClick={() => setModelChoice(id)}
                style={{ padding: "6px 10px", fontSize: "11px" }}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div>
          <small style={{ display: "block", fontSize: "9.5px", fontWeight: 800, color: "#7f90a8", marginBottom: "5px" }}>
            FORECAST HORIZON (PHASE 2)
          </small>
          <div style={{ display: "flex", gap: "5px", flexWrap: "wrap" }}>
            {HORIZON_OPTIONS.map((h) => (
              <button
                key={h}
                className={`outline-btn ${horizonChoice === h ? "primary-btn" : ""}`}
                onClick={() => setHorizonChoice(h)}
                style={{ padding: "6px 9px", fontSize: "11px" }}
              >
                {h}
              </button>
            ))}
          </div>
        </div>

        <div>
          <small style={{ display: "block", fontSize: "9.5px", fontWeight: 800, color: "#7f90a8", marginBottom: "5px" }}>
            DECISION OBJECTIVE (PHASE 3)
          </small>
          <div style={{ display: "flex", gap: "6px" }}>
            <button
              className={`outline-btn ${decisionMode === "window" ? "primary-btn" : ""}`}
              onClick={() => setDecisionMode("window")}
              style={{ padding: "6px 10px", fontSize: "11px" }}
            >
              24h Window Crossing (Task B)
            </button>
            <button
              className={`outline-btn ${decisionMode === "endpoint" ? "primary-btn" : ""}`}
              onClick={() => setDecisionMode("endpoint")}
              style={{ padding: "6px 10px", fontSize: "11px" }}
            >
              Fixed Horizon Endpoint (Task A)
            </button>
          </div>
        </div>
      </div>

      {/* KPI Metrics Strip */}
      <div className="metrics" style={{ marginTop: "14px" }}>
        <div className="metric">
          <div className="metric-top">
            <span className="metric-icon mint"><Droplets size={19} /></span>
            <small>Current SM_50cm</small>
          </div>
          <p>Latest Observed Moisture</p>
          <strong>
            {currentInput ? currentInput.features.SM_50cm.at(-1)!.toFixed(2) : "—"}
            <i>% VWC</i>
          </strong>
        </div>

        <div className="metric">
          <div className="metric-top">
            <span className="metric-icon blue"><Waves size={19} /></span>
            <small>Target +{horizonChoice}</small>
          </div>
          <p>{horizonChoice === "24h" ? `Model Forecast (${modelChoice.toUpperCase()})` : `Multi-Horizon GRU (+${horizonChoice})`}</p>
          <strong>
            {isCompatible && displayedForecastVal !== null ? displayedForecastVal.toFixed(2) : "—"}
            <i>% VWC</i>
          </strong>
        </div>

        <div className="metric">
          <div className="metric-top">
            <span className="metric-icon amber"><Gauge size={19} /></span>
            <small>24h Min Trajectory</small>
          </div>
          <p>Lowest Projected SM in 24h</p>
          <strong>
            {isCompatible && trajectory ? trajectory.window_analysis.min_predicted_sm.toFixed(2) : "—"}
            <i>% VWC</i>
          </strong>
        </div>

        <div className="metric">
          <div className="metric-top">
            <span className="metric-icon violet"><Clock3 size={19} /></span>
            <small>Crossing Time</small>
          </div>
          <p>First Hour &lt; 18.0% VWC</p>
          <strong>
            {isCompatible && trajectory
              ? trajectory.window_analysis.threshold_crossed && trajectory.window_analysis.estimated_crossing_hour
                ? `+${trajectory.window_analysis.estimated_crossing_hour}h`
                : "No Cross"
              : "—"}
            <i>{isCompatible && trajectory?.window_analysis.threshold_crossed ? ` (${trajectory.window_analysis.hours_below_threshold}h below)` : ""}</i>
          </strong>
        </div>
      </div>

      {/* Retrospective Ground Truth Banner for Mode B */}
      {inputMode === "historical" && activeHistoricalDetail && displayedForecastVal !== null && isCompatible && (
        <div className="retrospective-banner">
          <div className="retrospective-left">
            <span className="panel-icon mint" style={{ width: "36px", height: "36px" }}>
              <FlaskConical size={18} />
            </span>
            <div>
              <strong>Ground-Truth Retrospective Evaluation ({activeHistoricalDetail.id})</strong>
              <p>
                Window: {activeHistoricalDetail.input_start} to {activeHistoricalDetail.input_end} · Target at {activeHistoricalDetail.target_timestamp}
              </p>
            </div>
          </div>
          <div className="retrospective-stats">
            <div className="retrospective-stat">
              <b>{activeHistoricalDetail.actual_future_sm_50cm.toFixed(2)}%</b>
              <small>Actual Ground Truth (y)</small>
            </div>
            <div className="retrospective-stat">
              <b>{displayedForecastVal.toFixed(2)}%</b>
              <small>Model Forecast (ŷ)</small>
            </div>
            <div className="retrospective-stat">
              <b>{Math.abs(activeHistoricalDetail.actual_future_sm_50cm - displayedForecastVal).toFixed(2)} pp</b>
              <small>Absolute Error |y - ŷ|</small>
            </div>
          </div>
        </div>
      )}

      {/* Main Trajectory Chart + Separate Irrigation Decision Card */}
      <div className="primary-grid">
        <article className="panel">
          <div className="panel-head">
            <div>
              <div className="panel-title">
                <span className="panel-icon mint"><ChartNoAxesCombined size={17} /></span>
                <h2>Module 1: 24-Hour Moisture Trajectory Forecast</h2>
              </div>
              <p>Observed 96-step history + genuine 24-hour neural trajectory (no interpolation) vs Persistence</p>
            </div>
            <span className="chart-label"><i /> GENUINE TRAJECTORY</span>
          </div>

          <div className="legend">
            <span><i className="observed-dot" /> Past Observed (50 cm)</span>
            <span><i className="predicted-dot" /> 24h Trajectory Forecast (GRU)</span>
            <span><i className="persistence-dot" /> Naïve Persistence</span>
            {inputMode === "historical" && (
              <span><i style={{ width: "8px", height: "8px", borderRadius: "50%", background: "#16a34a", display: "inline-block" }} /> Actual Ground Truth</span>
            )}
          </div>

          <div className="chart h250">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 12, right: 12, left: -16, bottom: 0 }}>
                <CartesianGrid stroke="#e8edf5" strokeDasharray="3 5" vertical={false} />
                <XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fill: "#8292ab", fontSize: 10 }} dy={8} />
                <YAxis domain={["auto", "auto"]} axisLine={false} tickLine={false} tick={{ fill: "#8292ab", fontSize: 10 }} />
                <Tooltip
                  content={({ active, payload, label }) => {
                    if (!active || !payload?.length) return null;
                    return (
                      <div className="tooltip">
                        <b>{label}</b>
                        {payload.map((p: any) => (
                          <p key={p.dataKey}>
                            <i style={{ background: p.color }} />
                            {p.name}: <strong>{Number(p.value).toFixed(2)}%</strong>
                          </p>
                        ))}
                      </div>
                    );
                  }}
                />
                <ReferenceLine y={18.0} stroke="#dc2626" strokeDasharray="4 4" />
                <Line dataKey="observed50" name="Observed (50cm)" stroke="#77889e" strokeWidth={2.5} dot={false} connectNulls={false} />
                <Line dataKey="trajectoryPred" name="24h Neural Trajectory" stroke="#24817a" strokeWidth={3} dot={false} connectNulls={false} />
                <Line dataKey="persistence" name="Naive Persistence" stroke="#d97736" strokeWidth={2} dot={false} strokeDasharray="3 3" connectNulls={false} />
                {inputMode === "historical" && (
                  <Line dataKey="actualGroundTruth" name="Actual Target (24h)" stroke="#16a34a" strokeWidth={0} dot={{ r: 6, fill: "#16a34a", stroke: "#fff", strokeWidth: 2 }} connectNulls={false} />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>

          {activeHorizonEntry && (
            <div className="panel-foot">
              <span>Selected Horizon: <b>+{horizonChoice}</b></span>
              <span>Target Timestamp: <b>{activeHorizonEntry.forecast_timestamp.replace("T", " ").slice(0, 16)}</b></span>
              <span>Threshold: <b>18.0% VWC (dashed red)</b></span>
            </div>
          )}
        </article>

        {/* Module 2: Irrigation Decision Card */}
        <article className="panel">
          <div className="panel-title">
            <span className="panel-icon amber"><Sprout size={17} /></span>
            <h2>Module 2: Irrigation Decision Engine</h2>
          </div>
          <p className="sub">
            Derived by interpreting {decisionMode === "window" ? "24h trajectory minimum (Task B)" : `fixed +${horizonChoice} scalar forecast (Task A)`} against 18.0% VWC threshold
          </p>

          {isCompatible && displayedAdvisory ? (
            <>
              <div className={`advisory-card ${displayedAdvisory.action_required ? "warn" : ""}`} style={{ marginTop: "14px" }}>
                <span className="advisory-icon">
                  {displayedAdvisory.action_required ? <AlertTriangle size={22} /> : <CircleCheck size={22} />}
                </span>
                <div className="advisory-body">
                  <small>{displayedAdvisory.urgency.toUpperCase()} PRIORITY · {decisionMode === "window" ? "WINDOW CROSSING" : "FIXED HORIZON"}</small>
                  <h2>
                    {displayedAdvisory.recommendation === "DEFICIT_ALERT"
                      ? "Irrigation Recommended"
                      : displayedAdvisory.recommendation === "CRITICAL_DEFICIT"
                      ? "Critical Water Deficit Alert"
                      : displayedAdvisory.recommendation === "EXCESS_MOISTURE"
                      ? "Excess Moisture / Drainage Safe"
                      : "Optimal Moisture Maintained"}
                  </h2>
                  <p>{displayedAdvisory.explanation}</p>
                </div>
              </div>

              {trajectory && (
                <div style={{ marginTop: "12px", padding: "10px 12px", borderRadius: "10px", background: "#f8fafc", border: "1px solid #e2e8f0", fontSize: "11px", color: "#334155", display: "grid", gridTemplateColumns: "1fr 1fr", gap: "8px" }}>
                  <div>Threshold Crossed (&lt;18%): <b>{trajectory.window_analysis.threshold_crossed ? "YES" : "NO"}</b></div>
                  <div>Est. Crossing Hour: <b>{trajectory.window_analysis.estimated_crossing_hour ? `+${trajectory.window_analysis.estimated_crossing_hour}h` : "None"}</b></div>
                  <div>24h Min Moisture: <b>{trajectory.window_analysis.min_predicted_sm.toFixed(2)}% VWC</b></div>
                  <div>Hours Below 18%: <b>{trajectory.window_analysis.hours_below_threshold} / 24h</b></div>
                </div>
              )}
            </>
          ) : (
            <div style={{ marginTop: "16px", padding: "16px", borderRadius: "10px", background: "#fffbeb", border: "1px solid #fcd34d", color: "#92400e", fontSize: "12px" }}>
              Select a compatible physical configuration (`iisc-berambadi-5feat-15min`) to compute neural forecasts and irrigation advisories.
            </div>
          )}

          <div style={{ marginTop: "14px", display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "6px", fontSize: "10px", color: "#8291a7", textAlign: "center", borderTop: "1px solid #edf1f7", paddingTop: "10px" }}>
            <div><span style={{ display: "block", color: "#d9534f", fontWeight: 700 }}>&lt; 10.0%</span><span>Wilting Point</span></div>
            <div><span style={{ display: "block", color: "#d97736", fontWeight: 700 }}>10.0% – 18.0%</span><span>Deficit Alert</span></div>
            <div><span style={{ display: "block", color: "#24817a", fontWeight: 700 }}>18.0% – 35.0%</span><span>Optimal Zone</span></div>
            <div><span style={{ display: "block", color: "#3d97e8", fontWeight: 700 }}>&gt; 35.0%</span><span>Field Capacity</span></div>
          </div>
        </article>
      </div>
    </>
  );
}
