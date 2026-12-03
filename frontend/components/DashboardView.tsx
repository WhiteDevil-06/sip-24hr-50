"use client";

import { useMemo } from "react";
import { ArrowRight, ShieldAlert } from "lucide-react";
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
  type DashboardMode,
  type DecisionModeChoice,
  type HorizonChoice,
  type ModelChoice,
  type ScenarioKey,
  type SimulationSource,
} from "./types";
import DashboardControlBar, { modelLabel } from "./dashboard/DashboardControlBar";
import ForecastChartCard from "./dashboard/ForecastChartCard";
import IrrigationDecisionCard, { advisoryBadgeText } from "./dashboard/IrrigationDecisionCard";
import RainfallScenarioCard from "./dashboard/RainfallScenarioCard";
import RollingHistoryCard from "./dashboard/RollingHistoryCard";

interface Props {
  busy: boolean;
  isCompatible: boolean;
  configValidation: ValidateConfigResponse | null;
  onNavigateDataConfig: () => void;
  dashboardMode: DashboardMode;
  onChangeDashboardMode: (mode: DashboardMode) => void;
  simSource: SimulationSource;
  onChangeSimSource: (src: SimulationSource) => void;
  historicalSamples: HistoricalSampleSummary[];
  selectedHistoricalId: string;
  onChangeHistoricalId: (id: string) => void;
  activeHistoricalDetail: HistoricalSampleDetail | null;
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
  customFutureRain: number;
  onChangeCustomFutureRain: (v: number) => void;
  hasPendingChanges: boolean;
  onRunPrediction: () => void;
  onRunCustomRain: () => void;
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
  executedModel: ModelChoice;
  executedHorizon: HorizonChoice;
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

  const executedSupportsSequence = executedModel === "lstm" || executedModel === "gru";
  const samplesList = historicalSamples.length > 0 ? historicalSamples : DEFAULT_HISTORICAL_SUMMARIES;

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
          label: "+48h (2d)",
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

  const yDomain = useMemo<[number, number]>(() => {
    const vals: number[] = [];
    for (const p of chartData) {
      for (const k of ["observed50", "trajectoryPred", "scalarEndpoint", "persistence", "actualGroundTruth"]) {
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

  return (
    <>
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

      <DashboardControlBar
        busy={busy}
        isCompatible={isCompatible}
        onNavigateDataConfig={onNavigateDataConfig}
        dashboardMode={dashboardMode}
        onChangeDashboardMode={onChangeDashboardMode}
        simSource={simSource}
        onChangeSimSource={onChangeSimSource}
        samplesList={samplesList}
        selectedHistoricalId={selectedHistoricalId}
        onChangeHistoricalId={onChangeHistoricalId}
        selectedScenario={selectedScenario}
        onChangeScenario={onChangeScenario}
        customParams={customParams}
        selectedModel={selectedModel}
        onChangeSelectedModel={onChangeSelectedModel}
        selectedHorizon={selectedHorizon}
        onChangeSelectedHorizon={onChangeSelectedHorizon}
        decisionMode={decisionMode}
        onChangeDecisionMode={onChangeDecisionMode}
        showRainfallPanel={showRainfallPanel}
        onToggleRainfallPanel={onToggleRainfallPanel}
        hasPendingChanges={hasPendingChanges}
        executedModel={executedModel}
        executedHorizon={executedHorizon}
        onRunPrediction={onRunPrediction}
        rollingSource={rollingSource}
        onChangeRollingSource={onChangeRollingSource}
        rollingEpisodes={rollingEpisodes}
        selectedRollingId={selectedRollingId}
        onSelectRollingEpisode={onSelectRollingEpisode}
        activeRollingDetail={activeRollingDetail}
        rollingCursor={rollingCursor}
        rollingSimStreamMode={rollingSimStreamMode}
        onChangeRollingSimStreamMode={onChangeRollingSimStreamMode}
        onStepRolling={onStepRolling}
        onResetRolling={onResetRolling}
        currentInput={currentInput}
      />

      {/* Compact 4-Cell KPI Hierarchy */}
      <section className="kpi-grid" aria-label="Prediction summary metrics">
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

      <section className="workspace-grid">
        <ForecastChartCard
          chartData={chartData}
          yDomain={yDomain}
          executedModel={executedModel}
          executedHorizon={executedHorizon}
          executedSupportsSequence={executedSupportsSequence}
          dashboardMode={dashboardMode}
          simSource={simSource}
          activeHistoricalDetail={activeHistoricalDetail}
          predictedSM={predictedSM}
          isCompatible={isCompatible}
        />

        <IrrigationDecisionCard
          isCompatible={isCompatible}
          displayedAdvisory={displayedAdvisory}
          decisionMode={decisionMode}
          executedModel={executedModel}
          executedHorizon={executedHorizon}
          executedSupportsSequence={executedSupportsSequence}
          matchedTrajectory={matchedTrajectory}
        />
      </section>

      {dashboardMode === "simulation" && showRainfallPanel && isCompatible && (
        <RainfallScenarioCard
          busy={busy}
          customFutureRain={customFutureRain}
          onChangeCustomFutureRain={onChangeCustomFutureRain}
          onRunCustomRain={onRunCustomRain}
          rainfallScenarios={rainfallScenarios}
          rainChartData={rainChartData}
        />
      )}

      {dashboardMode === "live" && <RollingHistoryCard rollingHistory={rollingHistory} />}
    </>
  );
}
