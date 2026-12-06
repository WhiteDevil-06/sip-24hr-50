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
  DEFAULT_HISTORICAL_SUMMARIES,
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
  hasPendingChanges: boolean;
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
    hasPendingChanges,
    onRunPrediction,
    executedModel,
    currentInput,
    modelComparison,
    multiHorizon,
    trajectory,
    rainfallScenarios,
  } = props;

  const samplesList =
    historicalSamples.length > 0 ? historicalSamples : DEFAULT_HISTORICAL_SUMMARIES;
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

  const endpointAdvisory = useMemo(() => {
    if (!hasResults) return null;
    if (selectedHorizon === "24h" && activeModelEntry24h) {
      return activeModelEntry24h.irrigation_advisory;
    }
    return activeHorizonData?.entry?.irrigation_advisory ?? null;
  }, [hasResults, selectedHorizon, activeModelEntry24h, activeHorizonData]);

  const chartData = useMemo(() => {
    if (!hasResults || !currentInput) return [];
    const points: Record<string, any>[] = [];
    const sm50Arr = currentInput.features.SM_50cm;
    const lastSM50 = sm50Arr.at(-1) ?? 20.0;
    const actualTarget =
      selectedHorizon === "24h" && activeHistoricalDetail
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
        const hLbl = `${pt.hour_offset}h` as HorizonChoice;
        const isSelectedDot = selectedHorizon === hLbl;
        const mhVal = horizonValueMap.get(hLbl)?.sm ?? null;
        points.push({
          label: `+${pt.hour_offset}h`,
          observed50: null,
          trajectoryPred: pt.predicted_sm_50cm,
          scalarEndpoint: isSelectedDot && mhVal !== null ? mhVal : null,
          persistence: Number(lastSM50.toFixed(2)),
          actualGroundTruth: pt.hour_offset === 24 ? actualTarget : null,
        });
      }
      if (selectedHorizon === "48h") {
        const v48 = horizonValueMap.get("48h")?.sm ?? null;
        if (v48 !== null) {
          points.push({
            label: "+48h",
            observed50: null,
            trajectoryPred: null,
            scalarEndpoint: v48,
            persistence: Number(lastSM50.toFixed(2)),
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
          label: `+${h}h`,
          observed50: null,
          trajectoryPred: null,
          scalarEndpoint: mhVal,
          persistence: Number(lastSM50.toFixed(2)),
          actualGroundTruth: h === 24 ? actualTarget : null,
        });
      }
      if (selectedHorizon === "48h") {
        const v48 = horizonValueMap.get("48h")?.sm ?? null;
        if (v48 !== null) {
          points.push({
            label: "+48h",
            observed50: null,
            trajectoryPred: null,
            scalarEndpoint: executedModel === "persistence" ? null : v48,
            persistence: Number(lastSM50.toFixed(2)),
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

  // PART 1: Initial Dashboard Entry Page (ONLY two choices: Simulation & Live Data)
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

  // PART 3: Dedicated Live Data Integration-Readiness Page
  if (subView === "live") {
    return (
      <LiveDataReadinessView
        onBack={() => onChangeSubView("entry")}
        onOpenSimulation={() => onChangeSubView("simulation")}
      />
    );
  }

  // PART 1A, 1B & PART 2: Simulation Workspace
  return (
    <>
      {!isCompatible && configValidation && (
        <div
          className="notice warn"
          role="alert"
          style={{ justifyContent: "space-between", alignItems: "center" }}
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
        hasResults={hasResults}
        hasPendingChanges={hasPendingChanges}
        onRunPrediction={onRunPrediction}
        onBackToEntry={() => onChangeSubView("entry")}
        currentInput={currentInput}
      />

      {!hasResults ? (
        <section className="card" role="region" aria-label="Prediction results placeholder">
          <div style={{ padding: "18px 8px", textAlign: "center" }}>
            <h3 className="card-title" style={{ marginBottom: "6px" }}>
              Ready to Run Simulation
            </h3>
            <p className="card-sub" style={{ maxWidth: "560px", margin: "0 auto" }}>
              Choose a historical IISc Berambadi episode and benchmark model above, then click <b>RUN PREDICTION</b> to generate soil-moisture predictions across all seven horizons (+1h to +48h).
            </p>
          </div>
        </section>
      ) : (
        <section className="card" role="region" aria-label="Prediction results">
          <div className="card-head">
            <div>
              <h2 className="card-title">
                Prediction Results — {modelLabel(executedModel)}
              </h2>
              <p className="card-sub">
                Select any forecast horizon pill below to inspect predicted soil moisture, irrigation threshold status, and rainfall scenario analysis.
              </p>
            </div>
            {hasPendingChanges && (
              <span className="status-pill warn">
                <i className="dot" /> Inputs modified — click RUN PREDICTION to update
              </span>
            )}
          </div>

          <div
            className="horizon-pills"
            role="tablist"
            aria-label="Forecast horizons"
            style={{ marginBottom: "16px" }}
          >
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
                    {val !== null ? `${val.toFixed(1)}%` : "Ready"}
                  </span>
                </button>
              );
            })}
          </div>

          <div className="workspace-grid">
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

            <div style={{ display: "flex", flexDirection: "column" }}>
              <IrrigationDecisionCard
                isCompatible={isCompatible}
                predictedSM={predictedSM}
                currentSM={currentSM}
                endpointAdvisory={endpointAdvisory}
                executedModel={executedModel}
                selectedHorizon={selectedHorizon}
                matchedTrajectory={matchedTrajectory}
              />

              <RainfallScenarioCard
                selectedHorizon={selectedHorizon}
                rainfallScenarios={rainfallScenarios}
              />
            </div>
          </div>
        </section>
      )}
    </>
  );
}
