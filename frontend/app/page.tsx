"use client";

import { useEffect, useRef, useState } from "react";
import {
  BarChart3,
  Database,
  Droplets,
  LayoutDashboard,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
} from "lucide-react";
import {
  checkApiHealth,
  compareModels,
  fetchHistoricalSample,
  fetchHistoricalSamples,
  fetchPhysicalConfigs,
  fetchResearchBenchmarks,
  fetchRollingEpisode,
  fetchRollingEpisodes,
  predictMultiHorizon,
  predictRainfallScenarios,
  predictTrajectory,
  stepRollingInference,
  validatePhysicalConfig,
  type CompareModelsResponse,
  type HistoricalSampleDetail,
  type HistoricalSampleSummary,
  type MultiHorizonResponse,
  type PhysicalConfigsResponse,
  type PredictPayload,
  type RainfallScenariosResponse,
  type RollingEpisodeDetail,
  type RollingEpisodeSummary,
  type RollingStepRecord,
  type TrajectoryResponse,
  type ValidateConfigResponse,
} from "../lib/api";
import DashboardView from "../components/DashboardView";
import ModelComparisonView from "../components/ModelComparisonView";
import DataConfigView from "../components/DataConfigView";
import {
  DEFAULT_HISTORICAL_SUMMARIES,
  PRESET_SCENARIOS,
  generateSimulatedIncomingBatch,
  synthesizeTimeSeries,
  type DashboardMode,
  type DecisionModeChoice,
  type HorizonChoice,
  type ModelChoice,
  type NavPage,
  type ScenarioKey,
  type SimulationSource,
} from "../components/types";

const NAV_ITEMS: { label: NavPage; icon: any }[] = [
  { label: "Dashboard", icon: LayoutDashboard },
  { label: "Model Comparison", icon: BarChart3 },
  { label: "Data & Configuration", icon: Database },
];

export default function Home() {
  const [page, setPage] = useState<NavPage>("Dashboard");
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [apiConnected, setApiConnected] = useState(true);
  const [busy, setBusy] = useState(false);

  // Physical Configuration (Phase 6)
  const [physicalConfigs, setPhysicalConfigs] = useState<PhysicalConfigsResponse | null>(null);
  const [selectedConfigId, setSelectedConfigId] = useState("iisc-berambadi-5feat-15min");
  const [configValidation, setConfigValidation] = useState<ValidateConfigResponse | null>(null);

  // Dashboard Mode & Simulation Controls
  const [dashboardMode, setDashboardMode] = useState<DashboardMode>("simulation");
  const [simSource, setSimSource] = useState<SimulationSource>("historical");
  const [selectedScenario, setSelectedScenario] = useState<ScenarioKey>("drought");
  const [customSM50, setCustomSM50] = useState(18.5);
  const [customSM5, setCustomSM5] = useState(20.0);
  const [customT50, setCustomT50] = useState(26.0);
  const [customT5, setCustomT5] = useState(28.0);
  const [customRain, setCustomRain] = useState(10.0);

  // Historical Samples
  const [historicalSamples, setHistoricalSamples] = useState<HistoricalSampleSummary[]>(DEFAULT_HISTORICAL_SUMMARIES);
  const [selectedHistoricalId, setSelectedHistoricalId] = useState("HIST-001-DROUGHT");
  const [activeHistoricalDetail, setActiveHistoricalDetail] = useState<HistoricalSampleDetail | null>(null);

  // Live Data — Phase 5 Rolling Replay
  const [rollingSource, setRollingSource] = useState<"historical" | "simulated">("historical");
  const [rollingEpisodes, setRollingEpisodes] = useState<RollingEpisodeSummary[]>([]);
  const [selectedRollingId, setSelectedRollingId] = useState("ROLL-001-STORM");
  const [activeRollingDetail, setActiveRollingDetail] = useState<RollingEpisodeDetail | null>(null);
  const [rollingCursor, setRollingCursor] = useState(96);
  const [rollingSimStreamMode, setRollingSimStreamMode] = useState<"drying" | "rain_pulse" | "equilibrium">("drying");
  const [rollingHistory, setRollingHistory] = useState<RollingStepRecord[]>([]);

  // Model, Horizon, Decision & Conditional Rainfall Controls
  const [selectedModel, setSelectedModel] = useState<ModelChoice>("lstm");
  const [selectedHorizon, setSelectedHorizon] = useState<HorizonChoice>("24h");
  const [decisionMode, setDecisionMode] = useState<DecisionModeChoice>("window");
  const [showRainfallPanel, setShowRainfallPanel] = useState(false);
  const [customFutureRain, setCustomFutureRain] = useState(15);

  // Executed State (tracks what is currently rendered vs pending edits)
  const [executedModel, setExecutedModel] = useState<ModelChoice>("lstm");
  const [executedHorizon, setExecutedHorizon] = useState<HorizonChoice>("24h");
  const [hasPendingChanges, setHasPendingChanges] = useState(false);

  // Active Inference Results
  const [currentInput, setCurrentInput] = useState<PredictPayload | null>(null);
  const [modelComparison, setModelComparison] = useState<CompareModelsResponse | null>(null);
  const [multiHorizon, setMultiHorizon] = useState<MultiHorizonResponse | null>(null);
  const [trajectory, setTrajectory] = useState<TrajectoryResponse | null>(null);
  const [rainfallScenarios, setRainfallScenarios] = useState<RainfallScenariosResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<Record<string, any> | null>(null);

  const reqSeqRef = useRef(0);
  const isCompatible = configValidation ? configValidation.compatible : true;

  async function executeInferenceForPayload(
    payload: PredictPayload,
    modelToRun: ModelChoice,
    horizonToRun: HorizonChoice,
    includeRainfall: boolean,
    rainCustomVal: number = customFutureRain,
    cfgOverride?: string
  ) {
    const reqId = ++reqSeqRef.current;
    const activeCfg = cfgOverride ?? selectedConfigId;
    const cleanPayload: PredictPayload = {
      config_id: activeCfg,
      timestamps: payload.timestamps,
      features: payload.features,
    };
    setCurrentInput(cleanPayload);

    if (configValidation && !configValidation.compatible && !cfgOverride) {
      return null;
    }

    const sequenceArch = modelToRun === "lstm" || modelToRun === "gru" ? modelToRun : null;
    if (!sequenceArch) {
      setMultiHorizon(null);
      setTrajectory(null);
    }

    setBusy(true);
    try {
      const [cmpRes, mhRes, trajRes, rainRes] = await Promise.all([
        compareModels(cleanPayload),
        sequenceArch ? predictMultiHorizon(cleanPayload, sequenceArch) : Promise.resolve(null),
        sequenceArch ? predictTrajectory(cleanPayload, sequenceArch) : Promise.resolve(null),
        includeRainfall ? predictRainfallScenarios(cleanPayload, rainCustomVal) : Promise.resolve(null),
      ]);

      if (reqId !== reqSeqRef.current) return null;

      setModelComparison(cmpRes);
      setMultiHorizon(mhRes);
      setTrajectory(trajRes);
      if (includeRainfall) {
        setRainfallScenarios(rainRes);
      }
      setExecutedModel(modelToRun);
      setExecutedHorizon(sequenceArch ? horizonToRun : "24h");
      setHasPendingChanges(false);
      setApiConnected(true);
      return { cmpRes, trajRes };
    } catch {
      if (reqId === reqSeqRef.current) {
        setApiConnected(false);
      }
      return null;
    } finally {
      if (reqId === reqSeqRef.current) {
        setBusy(false);
      }
    }
  }

  function buildSyntheticPayload(scId: ScenarioKey): PredictPayload {
    if (scId === "custom") {
      return synthesizeTimeSeries(customSM50, customSM5, customT50, customT5, customRain);
    }
    const sc = PRESET_SCENARIOS.find((s) => s.id === scId) ?? PRESET_SCENARIOS[0];
    return synthesizeTimeSeries(sc.sm50, sc.sm5, sc.t50, sc.t5, sc.rain);
  }

  async function runSimulationPrediction(opts?: {
    source?: SimulationSource;
    histId?: string;
    scId?: ScenarioKey;
    model?: ModelChoice;
    horizon?: HorizonChoice;
    includeRain?: boolean;
  }) {
    const src = opts?.source ?? simSource;
    const hId = opts?.histId ?? selectedHistoricalId;
    const scId = opts?.scId ?? selectedScenario;
    const mdl = opts?.model ?? selectedModel;
    const hrz = mdl === "lstm" || mdl === "gru" ? (opts?.horizon ?? selectedHorizon) : "24h";
    const incRain = opts?.includeRain ?? showRainfallPanel;

    if (src === "historical") {
      setBusy(true);
      try {
        const detail = await fetchHistoricalSample(hId);
        if (!detail) return;
        setActiveHistoricalDetail(detail);
        await executeInferenceForPayload(
          { config_id: selectedConfigId, timestamps: detail.timestamps, features: detail.features },
          mdl,
          hrz,
          incRain
        );
      } catch {
        setApiConnected(false);
        setBusy(false);
      }
    } else {
      setActiveHistoricalDetail(null);
      const payload = buildSyntheticPayload(scId);
      await executeInferenceForPayload(payload, mdl, hrz, incRain);
    }
  }

  async function initializeRolling(epId: string, source: "historical" | "simulated" = rollingSource) {
    setSelectedRollingId(epId);
    setBusy(true);
    try {
      let initWindow: PredictPayload;
      if (source === "historical") {
        const detail = await fetchRollingEpisode(epId);
        if (!detail) return;
        setActiveRollingDetail(detail);
        setRollingCursor(96);
        initWindow = {
          config_id: selectedConfigId,
          timestamps: detail.timestamps.slice(0, 96),
          features: {
            SM_50cm: detail.features.SM_50cm.slice(0, 96),
            SM_5cm: detail.features.SM_5cm.slice(0, 96),
            Temp_50cm: detail.features.Temp_50cm.slice(0, 96),
            Temp_5cm: detail.features.Temp_5cm.slice(0, 96),
            Precipitation: detail.features.Precipitation.slice(0, 96),
          },
        };
      } else {
        setActiveRollingDetail(null);
        initWindow = synthesizeTimeSeries(15.5, 16.0, 27.5, 29.5, 0.0);
      }

      const out = await executeInferenceForPayload(initWindow, "lstm", "24h", false);
      const lstmRes = out?.cmpRes?.models.find((m) => m.model_id === "lstm") || out?.cmpRes?.models[0];
      if (lstmRes && out?.cmpRes) {
        setRollingHistory([
          {
            step_index: 0,
            input_window_end: out.cmpRes.input_window_end,
            forecast_timestamp: out.cmpRes.forecast_timestamp,
            current_sm_50cm: out.cmpRes.current_sm_50cm,
            predicted_sm_50cm: lstmRes.predicted_sm_50cm,
            predicted_change_24h: lstmRes.predicted_change_24h,
            delta_from_previous_prediction: null,
            rain_last_window_mm: Number(initWindow.features.Precipitation.reduce((a, b) => a + b, 0).toFixed(2)),
            irrigation_advisory: lstmRes.irrigation_advisory,
          },
        ]);
      }
    } catch {
      setApiConnected(false);
      setBusy(false);
    }
  }

  async function handleStepRolling() {
    if (!currentInput) return;
    setBusy(true);
    try {
      const STEP_BATCH = 8;
      let newTs: string[];
      let newFeats: PredictPayload["features"];

      if (rollingSource === "historical" && activeRollingDetail) {
        const nextEnd = Math.min(rollingCursor + STEP_BATCH, activeRollingDetail.total_observable_steps);
        if (nextEnd <= rollingCursor) return;
        newTs = activeRollingDetail.timestamps.slice(rollingCursor, nextEnd);
        newFeats = {
          SM_50cm: activeRollingDetail.features.SM_50cm.slice(rollingCursor, nextEnd),
          SM_5cm: activeRollingDetail.features.SM_5cm.slice(rollingCursor, nextEnd),
          Temp_50cm: activeRollingDetail.features.Temp_50cm.slice(rollingCursor, nextEnd),
          Temp_5cm: activeRollingDetail.features.Temp_5cm.slice(rollingCursor, nextEnd),
          Precipitation: activeRollingDetail.features.Precipitation.slice(rollingCursor, nextEnd),
        };
        setRollingCursor(nextEnd);
      } else {
        const simBatch = generateSimulatedIncomingBatch(
          currentInput.timestamps.at(-1)!,
          currentInput.features,
          STEP_BATCH,
          rollingSimStreamMode
        );
        newTs = simBatch.timestamps;
        newFeats = simBatch.features;
      }

      const stepRes = await stepRollingInference(currentInput, newTs, newFeats, rollingHistory);
      setRollingHistory(stepRes.history);
      await executeInferenceForPayload(stepRes.updated_window, "lstm", "24h", false);
    } catch {
      setApiConnected(false);
      setBusy(false);
    }
  }

  async function handleSelectConfig(cfgId: string) {
    setSelectedConfigId(cfgId);
    try {
      const valRes = await validatePhysicalConfig(cfgId);
      setConfigValidation(valRes);
      if (valRes.compatible && currentInput) {
        await executeInferenceForPayload(
          { ...currentInput, config_id: cfgId },
          executedModel,
          executedHorizon,
          showRainfallPanel,
          customFutureRain,
          cfgId
        );
      }
    } catch {
      setApiConnected(false);
    }
  }

  function handleChangeSelectedModel(next: ModelChoice) {
    setSelectedModel(next);
    if (next !== "lstm" && next !== "gru") {
      setSelectedHorizon("24h");
    }
    setHasPendingChanges(true);
  }

  function handleToggleRainfallPanel(enabled: boolean) {
    setShowRainfallPanel(enabled);
    if (enabled && currentInput && isCompatible) {
      setBusy(true);
      void predictRainfallScenarios(currentInput, customFutureRain)
        .then(setRainfallScenarios)
        .catch(() => setApiConnected(false))
        .finally(() => setBusy(false));
    }
  }

  function handleUseModelFromComparison(model: ModelChoice) {
    const nextHorizon: HorizonChoice = model === "lstm" || model === "gru" ? selectedHorizon : "24h";
    setSelectedModel(model);
    setSelectedHorizon(nextHorizon);
    setDashboardMode("simulation");
    setPage("Dashboard");
    if (currentInput && isCompatible) {
      void executeInferenceForPayload(currentInput, model, nextHorizon, showRainfallPanel);
    } else {
      void runSimulationPrediction({ model, horizon: nextHorizon });
    }
  }

  useEffect(() => {
    void checkApiHealth().then(setApiConnected);
    void fetchPhysicalConfigs().then((cfg) => {
      if (cfg) setPhysicalConfigs(cfg);
    });
    void validatePhysicalConfig("iisc-berambadi-5feat-15min").then(setConfigValidation);
    void fetchHistoricalSamples().then((s) => {
      if (s?.length) setHistoricalSamples(s);
    });
    void fetchRollingEpisodes().then((eps) => {
      if (eps?.length) {
        setRollingEpisodes(eps);
        setSelectedRollingId(eps[0].id);
      }
    });
    void fetchResearchBenchmarks().then(setBenchmarks);
    void runSimulationPrediction({
      source: "historical",
      histId: "HIST-001-DROUGHT",
      model: "lstm",
      horizon: "24h",
      includeRain: false,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const activeInputLabel =
    dashboardMode === "live"
      ? `rolling-${selectedRollingId}`
      : simSource === "historical"
      ? selectedHistoricalId
      : `synthetic-${selectedScenario}`;

  return (
    <main className="app">
      <aside className={`sidebar ${collapsed ? "collapsed" : ""} ${mobileOpen ? "open" : ""}`}>
        <div className="brand">
          <span className="brand-icon" title="SoilCast — Smart Irrigation ML">
            <Droplets size={19} />
          </span>
          {!collapsed && (
            <div className="brand-text">
              <b>
                Soil<span>Cast</span>
              </b>
              <small>Smart Irrigation ML</small>
            </div>
          )}
        </div>

        <nav aria-label="Primary navigation">
          {NAV_ITEMS.map(({ label, icon: Icon }) => (
            <button
              key={label}
              className={`nav-item ${page === label ? "active" : ""}`}
              onClick={() => {
                setPage(label);
                setMobileOpen(false);
              }}
              title={collapsed ? label : undefined}
              aria-label={label}
            >
              <Icon size={18} style={{ flexShrink: 0 }} />
              {!collapsed && <span>{label}</span>}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          {!collapsed && (
            <div className="sidebar-meta">
              Target: <b>SM_50cm (% VWC)</b>
              <br />
              15-min · 96-step window
            </div>
          )}
          <button
            className="collapse-btn"
            onClick={() => setCollapsed((c) => !c)}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {collapsed ? (
              <PanelLeftOpen size={17} />
            ) : (
              <>
                <PanelLeftClose size={16} />
                <span>Collapse Sidebar</span>
              </>
            )}
          </button>
        </div>
      </aside>

      {mobileOpen && (
        <button className="scrim" onClick={() => setMobileOpen(false)} aria-label="Close navigation menu" />
      )}

      <section className={`main ${collapsed ? "sidebar-collapsed" : ""}`}>
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="open-mobile"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
            >
              <Menu size={17} />
            </button>
            <h1 className="topbar-title">{page}</h1>
          </div>

          <div className="topbar-right">
            <button
              type="button"
              className={`status-pill ${isCompatible ? "" : "warn"}`}
              onClick={() => setPage("Data & Configuration")}
              title="Inspect or change physical sensor profile"
              style={{ cursor: "pointer" }}
            >
              <i className="dot" />
              {isCompatible ? "50 cm · 15-min Profile" : "Incompatible Profile"}
            </button>
            <span className={`status-pill ${apiConnected ? "" : "error"}`}>
              <i className="dot" />
              {apiConnected ? "API Connected" : "API Offline"}
            </span>
          </div>
        </header>

        <div className="content">
          {page === "Dashboard" && (
            <DashboardView
              busy={busy}
              isCompatible={isCompatible}
              configValidation={configValidation}
              onNavigateDataConfig={() => setPage("Data & Configuration")}
              dashboardMode={dashboardMode}
              onChangeDashboardMode={(mode) => {
                setDashboardMode(mode);
                if (mode === "live") {
                  void initializeRolling(selectedRollingId, rollingSource);
                } else {
                  void runSimulationPrediction();
                }
              }}
              simSource={simSource}
              onChangeSimSource={(src) => {
                setSimSource(src);
                setHasPendingChanges(true);
              }}
              historicalSamples={historicalSamples}
              selectedHistoricalId={selectedHistoricalId}
              onChangeHistoricalId={(id) => {
                setSelectedHistoricalId(id);
                setHasPendingChanges(true);
              }}
              activeHistoricalDetail={activeHistoricalDetail}
              selectedScenario={selectedScenario}
              onChangeScenario={(sc) => {
                setSelectedScenario(sc);
                setHasPendingChanges(true);
              }}
              customParams={{ sm50: customSM50, sm5: customSM5, t50: customT50, rain: customRain }}
              selectedModel={selectedModel}
              onChangeSelectedModel={handleChangeSelectedModel}
              selectedHorizon={selectedHorizon}
              onChangeSelectedHorizon={(h) => {
                setSelectedHorizon(h);
                setHasPendingChanges(true);
              }}
              decisionMode={decisionMode}
              onChangeDecisionMode={setDecisionMode}
              showRainfallPanel={showRainfallPanel}
              onToggleRainfallPanel={handleToggleRainfallPanel}
              customFutureRain={customFutureRain}
              onChangeCustomFutureRain={setCustomFutureRain}
              hasPendingChanges={hasPendingChanges}
              onRunPrediction={() => {
                if (dashboardMode === "live") {
                  void initializeRolling(selectedRollingId, rollingSource);
                } else {
                  void runSimulationPrediction();
                }
              }}
              onRunCustomRain={() => {
                if (!currentInput || !isCompatible) return;
                setBusy(true);
                void predictRainfallScenarios(currentInput, customFutureRain)
                  .then(setRainfallScenarios)
                  .catch(() => setApiConnected(false))
                  .finally(() => setBusy(false));
              }}
              rollingSource={rollingSource}
              onChangeRollingSource={(src) => {
                setRollingSource(src);
                void initializeRolling(selectedRollingId, src);
              }}
              rollingEpisodes={rollingEpisodes}
              selectedRollingId={selectedRollingId}
              onSelectRollingEpisode={(id) => void initializeRolling(id, "historical")}
              activeRollingDetail={activeRollingDetail}
              rollingCursor={rollingCursor}
              rollingSimStreamMode={rollingSimStreamMode}
              onChangeRollingSimStreamMode={setRollingSimStreamMode}
              rollingHistory={rollingHistory}
              onStepRolling={() => void handleStepRolling()}
              onResetRolling={() => void initializeRolling(selectedRollingId, rollingSource)}
              executedModel={executedModel}
              executedHorizon={executedHorizon}
              currentInput={currentInput}
              modelComparison={modelComparison}
              multiHorizon={multiHorizon}
              trajectory={trajectory}
              rainfallScenarios={rainfallScenarios}
            />
          )}

          {page === "Model Comparison" && (
            <ModelComparisonView
              benchmarks={benchmarks}
              activeModel={executedModel}
              onUseModelOnDashboard={handleUseModelFromComparison}
              liveModelComparison={modelComparison}
              liveMultiHorizon={multiHorizon}
            />
          )}

          {page === "Data & Configuration" && (
            <DataConfigView
              busy={busy}
              physicalConfigs={physicalConfigs}
              selectedConfigId={selectedConfigId}
              configValidation={configValidation}
              onSelectConfig={(cfg) => void handleSelectConfig(cfg)}
              historicalSamples={historicalSamples}
              selectedHistoricalId={selectedHistoricalId}
              isHistoricalActive={dashboardMode === "simulation" && simSource === "historical"}
              onLoadHistoricalToDashboard={(id) => {
                setSelectedHistoricalId(id);
                setSimSource("historical");
                setDashboardMode("simulation");
                setPage("Dashboard");
                void runSimulationPrediction({ source: "historical", histId: id });
              }}
              customSM50={customSM50}
              setCustomSM50={setCustomSM50}
              customSM5={customSM5}
              setCustomSM5={setCustomSM5}
              customT50={customT50}
              setCustomT50={setCustomT50}
              customT5={customT5}
              setCustomT5={setCustomT5}
              customRain={customRain}
              setCustomRain={setCustomRain}
              onApplyPresetToSliders={(scId) => {
                const sc = PRESET_SCENARIOS.find((s) => s.id === scId);
                if (!sc) return;
                setCustomSM50(sc.sm50);
                setCustomSM5(sc.sm5);
                setCustomT50(sc.t50);
                setCustomT5(sc.t5);
                setCustomRain(sc.rain);
              }}
              onApplySyntheticToDashboard={() => {
                setSelectedScenario("custom");
                setSimSource("synthetic");
                setDashboardMode("simulation");
                setPage("Dashboard");
                void runSimulationPrediction({ source: "synthetic", scId: "custom" });
              }}
              currentInput={currentInput}
              activeInputLabel={activeInputLabel}
            />
          )}
        </div>

        <footer className="app-footer">
          <span>SoilCast — Deep Learning Soil Moisture Prediction (SM_50cm, IISc Berambadi)</span>
          <span>Research &amp; Simulation Platform · No Physical Hardware Connected</span>
        </footer>
      </section>
    </main>
  );
}
