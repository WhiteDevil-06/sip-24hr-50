"use client";

import { useMemo } from "react";
import { ArrowRight, FlaskConical, Radio, ShieldAlert } from "lucide-react";
import type {
  CompareModelsResponse,
  HistoricalSampleDetail,
  HistoricalSampleSummary,
  HorizonPredictionEntry,
  MultiHorizonResponse,
  PredictPayload,
  RainfallScenariosResponse,
  TrajectoryResponse,
  ValidateConfigResponse,
} from "../lib/api";
import {
  HORIZON_DISPLAY_LABEL,
  HORIZON_OPTIONS,
  type DashboardSubView,
  type HorizonChoice,
  type ModelChoice,
} from "./types";
import DashboardControlBar, { modelLabel } from "./dashboard/DashboardControlBar";
import ForecastChartCard from "./dashboard/ForecastChartCard";
import IrrigationDecisionCard from "./dashboard/IrrigationDecisionCard";
import RainfallScenarioCard from "./dashboard/RainfallScenarioCard";
import LiveDataReadinessView from "./dashboard/LiveDataReadinessView";

interface Props {
  busy: boolean;
  apiError: string | null;
  isCompatible: boolean;
  configValidation: ValidateConfigResponse | null;
  onNavigateDataConfig: () => void;
  subView: DashboardSubView;
  onChangeSubView: (view: DashboardSubView) => void;
  historicalSamples: HistoricalSampleSummary[];
  selectedHistoricalId: string;
  onChangeHistoricalId: (id: string) => void;
  activeHistoricalDetail: HistoricalSampleDetail | null;
  selectedModel: ModelChoice;
  onChangeSelectedModel: (m: ModelChoice) => void;
  selectedHorizon: HorizonChoice;
  onChangeSelectedHorizon: (h: HorizonChoice) => void;
  hasResults: boolean;
  onRunPrediction: () => void;
  executedModel: ModelChoice;
  currentInput: PredictPayload | null;
  modelComparison: CompareModelsResponse | null;
  multiHorizon: MultiHorizonResponse | null;
  trajectory: TrajectoryResponse | null;
  rainfallScenarios: RainfallScenariosResponse | null;
}

export default function DashboardView(props: Props) {
  const {
    busy,
    apiError,
    isCompatible,
    configValidation,
    onNavigateDataConfig,
    subView,
    onChangeSubView,
    historicalSamples,
    selectedHistoricalId,
    onChangeHistoricalId,
    activeHistoricalDetail,
    selectedModel,
    onChangeSelectedModel,
    selectedHorizon,
    onChangeSelectedHorizon,
    hasResults,
    onRunPrediction,
    executedModel,
    currentInput,
    modelComparison,
    multiHorizon,
    trajectory,
    rainfallScenarios,
  } = props;

  const samplesList =
    historicalSamples;
  const executedSupportsTrajectory =
    executedModel === "lstm" || executedModel === "gru";

  const matchedMultiHorizon = useMemo(() => {
    if (!multiHorizon) return null;
    if (executedModel === "lstm" && multiHorizon.model_arch === "multi_output_lstm") return multiHorizon;
    if (executedModel === "gru" && multiHorizon.model_arch === "multi_output_gru") return multiHorizon;
    if (executedModel === "xgboost" && multiHorizon.model_arch === "direct_xgboost_7models") return multiHorizon;
    return null;
  }, [multiHorizon, executedModel]);

  const matchedTrajectory = useMemo(() => {
    if (!executedSupportsTrajectory || !trajectory) return null;
    return trajectory.model_arch === `trajectory_${executedModel}` ? trajectory : null;
  }, [executedSupportsTrajectory, trajectory, executedModel]);

  const activeModelEntry24h = useMemo(() => {
    if (!modelComparison) return null;
    return modelComparison.models.find((m) => m.model_id === executedModel) || null;
  }, [modelComparison, executedModel]);

  const currentSM = currentInput ? currentInput.features.SM_50cm.at(-1) ?? null : null;

  const horizonValueMap = useMemo(() => {
    const map = new Map<HorizonChoice, { sm: number; entry: HorizonPredictionEntry | null }>();
    if (!hasResults || currentSM === null) return map;

    if (executedModel === "persistence") {
      for (const h of HORIZON_OPTIONS) {
        map.set(h, { sm: currentSM, entry: null });
      }
      return map;
    }

    if (matchedMultiHorizon) {
      for (const entry of matchedMultiHorizon.horizons) {
        const h = entry.horizon_label as HorizonChoice;
        if (h === "24h" && activeModelEntry24h) {
          map.set(h, { sm: activeModelEntry24h.predicted_sm_50cm, entry });
        } else {
          map.set(h, { sm: entry.predicted_sm_50cm, entry });
        }
      }
    } else if (activeModelEntry24h) {
      map.set("24h", { sm: activeModelEntry24h.predicted_sm_50cm, entry: null });
    }

    return map;
  }, [hasResults, currentSM, executedModel, matchedMultiHorizon, activeModelEntry24h]);

  const activeHorizonData = horizonValueMap.get(selectedHorizon) ?? null;
  const predictedSM = activeHorizonData?.sm ?? null;
  const moistureDelta =
    predictedSM !== null && currentSM !== null ? predictedSM - currentSM : null;

  const endpointAdvisory = useMemo(() => {
    if (!hasResults) return null;
    if (selectedHorizon === "24h" && activeModelEntry24h) {
      return activeModelEntry24h.irrigation_advisory;
    }
    return activeHorizonData?.entry?.irrigation_advisory ?? null;
  }, [hasResults, selectedHorizon, activeModelEntry24h, activeHorizonData]);

  const chartData = useMemo(() => {
    if (!hasResults || !currentInput) return [];
    const points: Record<string, number | null>[] = [];
    const sm50Arr = currentInput.features.SM_50cm;
    const lastSM50 = sm50Arr.at(-1) ?? 20.0;
    const actualTarget =
      selectedHorizon === "24h" && activeHistoricalDetail
        ? activeHistoricalDetail.actual_future_sm_50cm
        : null;

    const lastRaw = currentInput.timestamps.at(-1);
    const end = lastRaw ? Date.parse(lastRaw) : NaN;
    const histCount = Math.min(sm50Arr.length, currentInput.timestamps.length);
    if (Number.isFinite(end)) {
      for (let i = 0; i < histCount - 1; i++) {
        const tsMs = Date.parse(currentInput.timestamps[i]);
        if (!Number.isFinite(tsMs)) continue;
        points.push({
          hour: (tsMs - end) / 3600000,
          observed50: sm50Arr[i],
          trajectoryPred: null,
          scalarEndpoint: null,
          persistence: null,
          actualGroundTruth: null,
        });
      }
    }

    points.push({
      hour: 0,
      observed50: lastSM50,
      trajectoryPred: matchedTrajectory ? lastSM50 : null,
      scalarEndpoint: null,
      persistence: lastSM50,
      actualGroundTruth: null,
    });

    if (matchedTrajectory && matchedTrajectory.trajectory.length > 0) {
      for (const pt of matchedTrajectory.trajectory) {
        const hLbl = `${pt.hour_offset}h` as HorizonChoice;
        const isSelectedDot = selectedHorizon === hLbl;
        const mhVal = horizonValueMap.get(hLbl)?.sm ?? null;
        points.push({
          hour: pt.hour_offset,
          observed50: null,
          trajectoryPred: pt.predicted_sm_50cm,
          scalarEndpoint: isSelectedDot && mhVal !== null ? mhVal : null,
          persistence: lastSM50,
          actualGroundTruth: pt.hour_offset === 24 ? actualTarget : null,
        });
      }
      if (selectedHorizon === "48h") {
        const v48 = horizonValueMap.get("48h")?.sm ?? null;
        if (v48 !== null) {
          points.push({
            hour: 48,
            observed50: null,
            trajectoryPred: null,
            scalarEndpoint: v48,
            persistence: lastSM50,
            actualGroundTruth: null,
          });
        }
      }
    } else {
      for (let h = 1; h <= 24; h++) {
        const hLbl = `${h}h` as HorizonChoice;
        const mhVal =
          executedModel === "xgboost" ? horizonValueMap.get(hLbl)?.sm ?? null : null;
        points.push({
          hour: h,
          observed50: null,
          trajectoryPred: null,
          scalarEndpoint: mhVal,
          persistence: lastSM50,
          actualGroundTruth: h === 24 ? actualTarget : null,
        });
      }
      if (selectedHorizon === "48h") {
        const v48 = horizonValueMap.get("48h")?.sm ?? null;
        if (v48 !== null) {
          points.push({
            hour: 48,
            observed50: null,
            trajectoryPred: null,
            scalarEndpoint: executedModel === "persistence" ? null : v48,
            persistence: lastSM50,
            actualGroundTruth: null,
          });
        }
      }
    }

    return points;
  }, [
    hasResults,
    currentInput,
    matchedTrajectory,
    executedModel,
    selectedHorizon,
    horizonValueMap,
    activeHistoricalDetail,
  ]);

  const yDomain = useMemo<[number, number]>(() => {
    const vals: number[] = [];
    for (const p of chartData) {
      for (const k of [
        "observed50",
        "trajectoryPred",
        "scalarEndpoint",
        "persistence",
        "actualGroundTruth",
      ]) {
        if (typeof p[k] === "number" && Number.isFinite(p[k])) vals.push(p[k]);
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

  // PHASE 2: Initial Dashboard Entry Page (ONLY two choices: Simulation & Live Data)
  if (subView === "entry") {
    return (
      <div className="entry-wrapper">
        <div className="entry-header">
          <h2 className="entry-title">Welcome to SoilCast</h2>
          <p className="entry-subtitle">
            Soil-moisture prediction and irrigation decision-support platform trained on the IISc Berambadi 50 cm sensor dataset. Choose a workspace to begin.
          </p>
        </div>

        <div className="entry-grid" role="region" aria-label="Dashboard entry choices">
          <button
            type="button"
            className="entry-card"
            onClick={() => onChangeSubView("simulation")}
          >
            <span className="entry-card-icon">
              <FlaskConical size={22} />
            </span>
            <h3 className="entry-card-title">Simulation</h3>
            <p className="entry-card-desc">
              Select a recorded 2024 IISc Berambadi episode and benchmark model (LSTM, GRU, XGBoost, or Persistence) to forecast soil moisture across +1h to +48h and inspect irrigation decisions.
            </p>
            <span className="entry-card-cta">
              Open Simulation <ArrowRight size={15} />
            </span>
          </button>

          <button
            type="button"
            className="entry-card"
            onClick={() => onChangeSubView("live")}
          >
            <span className="entry-card-icon">
              <Radio size={22} />
            </span>
            <h3 className="entry-card-title">Live Data</h3>
            <p className="entry-card-desc">
              Review hardware integration readiness, the required five-feature physical sensor configuration, observation cadence, and deployment compatibility requirements.
            </p>
            <span className="entry-card-cta">
              View Integration Readiness <ArrowRight size={15} />
            </span>
          </button>
        </div>
      </div>
    );
  }

  // PHASE 6: Dedicated Live Data Integration-Readiness Page
  if (subView === "live") {
    return (
      <LiveDataReadinessView
        onBack={() => onChangeSubView("entry")}
        onOpenSimulation={() => onChangeSubView("simulation")}
      />
    );
  }

  // PHASE 3 & 4: Unified Simulation Workspace
  return (
    <>
      {!isCompatible && configValidation && (
        <div
          className="notice warn"
          role="alert"
          style={{ justifyContent: "space-between", alignItems: "center", flexWrap: "wrap" }}
        >
          <div style={{ display: "flex", gap: "8px", alignItems: "flex-start" }}>
            <ShieldAlert size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
            <span>
              <b>Inference Blocked (Incompatible Sensor Profile):</b> {configValidation.explanation}
            </span>
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={onNavigateDataConfig}
            style={{ flexShrink: 0 }}
          >
            Fix in Data &amp; Configuration <ArrowRight size={13} />
          </button>
        </div>
      )}

      <DashboardControlBar
        busy={busy}
        isCompatible={isCompatible}
        samplesList={samplesList}
        selectedHistoricalId={selectedHistoricalId}
        onChangeHistoricalId={onChangeHistoricalId}
        selectedModel={selectedModel}
        onChangeSelectedModel={onChangeSelectedModel}
        onRunPrediction={onRunPrediction}
        onBackToEntry={() => onChangeSubView("entry")}
      />

      {apiError && (
        <div className="notice danger" role="alert">
          <ShieldAlert size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
          <span>
            <b>Prediction Error:</b> {apiError}
          </span>
        </div>
      )}

      {!hasResults ? (
        <section className="card" role="region" aria-label="Prediction results placeholder">
          <div style={{ padding: "18px 8px", textAlign: "center" }}>
            <h3 className="card-title" style={{ marginBottom: "6px" }}>
              {busy
                ? "Running Soil Moisture Prediction..."
                : !isCompatible
                ? "Simulation Blocked"
                : "Ready to Run Simulation"}
            </h3>
            <p className="card-sub" style={{ maxWidth: "560px", margin: "0 auto" }}>
              {busy
                ? "Evaluating all seven forecast horizons and Rain-Conditioned GRU scenarios on the backend."
                : !isCompatible
                ? "Select a compatible 5-feature, 15-minute sensor profile in Data & Configuration to enable prediction."
                : "Choose a historical IISc Berambadi episode and benchmark model above, then click RUN PREDICTION to generate forecasts across all seven horizons (+1 hour to +48 hours)."}
            </p>
          </div>
        </section>
      ) : (
        <section
          className="card"
          role="region"
          aria-label="Prediction results"
          style={{ display: "flex", flexDirection: "column", gap: "16px" }}
        >
          <div className="card-head" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="card-title">
                Prediction Results — {modelLabel(executedModel)}
              </h2>
              <p className="card-sub">
                Select any forecast horizon below to inspect predicted soil moisture, irrigation decision status, forecast trajectory, and rainfall scenario analysis.
              </p>
            </div>
            <b>{activeHistoricalDetail?.id}</b>
          </div>

          {/* A. Selected Forecast Horizon */}
          <div className="result-section">
            <p className="result-section-label">A. Forecast Horizon</p>
            <div className="horizon-pills" role="tablist" aria-label="Forecast horizons">
              {HORIZON_OPTIONS.map((h) => {
                const val = horizonValueMap.get(h)?.sm ?? null;
                const isActive = selectedHorizon === h;
                return (
                  <button
                    key={h}
                    type="button"
                    role="tab"
                    aria-selected={isActive}
                    className={`horizon-pill ${isActive ? "active" : ""}`}
                    onClick={() => onChangeSelectedHorizon(h)}
                  >
                    <span>{HORIZON_DISPLAY_LABEL[h]}</span>
                    <span className="horizon-pill-val">
                      {val !== null ? `${val.toFixed(1)}% VWC` : "—"}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* B. Main Prediction Summary */}
          <div className="result-section">
            <p className="result-section-label">
              B. Prediction Summary ({HORIZON_DISPLAY_LABEL[selectedHorizon]})
            </p>
            <div className="summary-kpi-band">
              <div className="summary-kpi-tile primary">
                <div className="summary-kpi-title">
                  Predicted Soil Moisture ({HORIZON_DISPLAY_LABEL[selectedHorizon]})
                </div>
                <div className="summary-kpi-val">
                  {predictedSM !== null ? `${predictedSM.toFixed(2)}% VWC` : "—"}
                </div>
                <div className="summary-kpi-sub">
                  {modelLabel(executedModel)} · {executedModel === "persistence" ? "Current observation" :
                    selectedHorizon === "24h" ? "24h scalar model" : "Horizon model"}
                </div>
              </div>

              <div className="summary-kpi-tile">
                <div className="summary-kpi-title">Current Observed Soil Moisture</div>
                <div className="summary-kpi-val">
                  {currentSM !== null ? `${currentSM.toFixed(2)}% VWC` : "—"}
                </div>
                <div className="summary-kpi-sub">Latest 50 cm observation (t = 0)</div>
              </div>

              <div className="summary-kpi-tile">
                <div className="summary-kpi-title">Change vs. Current Observed</div>
                <div className="summary-kpi-val">
                  {moistureDelta !== null
                    ? `${moistureDelta >= 0 ? "+" : ""}${moistureDelta.toFixed(2)} pp`
                    : "—"}
                </div>
                <div className="summary-kpi-sub">
                  {moistureDelta === null
                    ? "—"
                    : moistureDelta > 0.05
                    ? "Projected moisture increase"
                    : moistureDelta < -0.05
                    ? "Projected moisture depletion"
                    : "Near steady-state"}
                </div>
              </div>
            </div>
          </div>

          {/* C. Irrigation Decision */}
          <div className="result-section">
            <p className="result-section-label">C. Irrigation Decision</p>
            <IrrigationDecisionCard
              isCompatible={isCompatible}
              predictedSM={predictedSM}
              currentSM={currentSM}
              endpointAdvisory={endpointAdvisory}
              executedModel={executedModel}
              selectedHorizon={selectedHorizon}
              matchedTrajectory={matchedTrajectory}
            />
          </div>

          {/* D. Soil Moisture Forecast Chart */}
          <div className="result-section">
            <p className="result-section-label">D. Soil Moisture Forecast Chart</p>
            <ForecastChartCard
              chartData={chartData}
              yDomain={yDomain}
              executedModel={executedModel}
              selectedHorizon={selectedHorizon}
              executedSupportsTrajectory={executedSupportsTrajectory}
              activeHistoricalDetail={activeHistoricalDetail}
              predictedSM={predictedSM}
              isCompatible={isCompatible}
            />
          </div>

          {/* E. Additional Analysis — Rain-Conditioned GRU */}
          <div className="result-section">
            <p className="result-section-label">
              E. Additional Analysis — Rain-Conditioned GRU
            </p>
            <RainfallScenarioCard
              selectedHorizon={selectedHorizon}
              rainfallScenarios={rainfallScenarios}
            />
          </div>
        </section>
      )}
    </>
  );
}
