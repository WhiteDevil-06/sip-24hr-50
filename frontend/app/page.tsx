"use client";

import { useEffect, useState } from "react";
import {
  Clock3,
  Cpu,
  Database,
  Droplets,
  FlaskConical,
  GitCompareArrows,
  Layers,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  ShieldCheck,
  Sprout,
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
import SimulationWorkspace from "../components/SimulationWorkspace";
import ScenarioComparisonView from "../components/ScenarioComparisonView";
import ResearchEvaluationView from "../components/ResearchEvaluationView";
import { IrrigationGuidanceView, ScenarioDataView } from "../components/GuidanceAndDataViews";
import {
  DEFAULT_HISTORICAL_SUMMARIES,
  PRESET_SCENARIOS,
  generateSimulatedIncomingBatch,
  synthesizeTimeSeries,
  type DecisionModeChoice,
  type HorizonChoice,
  type InputMode,
  type ModelChoice,
  type NavPage,
  type ScenarioKey,
} from "../components/types";

const NAV_ITEMS: { label: NavPage; icon: any; hint: string }[] = [
  {
    label: "Simulation & Inference",
    icon: Cpu,
    hint: "Configure physical sensors, input modes (Custom, Historical, Rolling), model & horizon, and inspect moisture forecast + irrigation decision.",
  },
  {
    label: "Scenario Comparison",
    icon: GitCompareArrows,
    hint: "Compare conditional future rainfall assumptions (0 mm, 5 mm, 25 mm, custom) alongside live 4-model & multi-horizon forecasts.",
  },
  {
    label: "Research Evaluation",
    icon: FlaskConical,
    hint: "Empirical benchmarks from Phases 1–4 across 52,000+ held-out test windows (2024–2025).",
  },
  {
    label: "Irrigation Guidance",
    icon: Sprout,
    hint: "Configured agronomic volumetric water content (VWC) decision thresholds and scope disclosures.",
  },
  {
    label: "Scenario Data",
    icon: Database,
    hint: "Inspect, paginate, filter, and export the active 96-step 15-minute observation sequence.",
  },
];

export default function Home() {
  const [page, setPage] = useState<NavPage>("Simulation & Inference");
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [apiConnected, setApiConnected] = useState(true);
  const [busy, setBusy] = useState(false);

  // Phase 6: Physical Config Compatibility
  const [physicalConfigs, setPhysicalConfigs] = useState<PhysicalConfigsResponse | null>(null);
  const [selectedConfigId, setSelectedConfigId] = useState("iisc-berambadi-5feat-15min");
  const [configValidation, setConfigValidation] = useState<ValidateConfigResponse | null>(null);

  // Input Mode & Inputs
  const [inputMode, setInputMode] = useState<InputMode>("simulation");
  const [selectedScenario, setSelectedScenario] = useState<ScenarioKey>("drought");
  const [customSM50, setCustomSM50] = useState(18.5);
  const [customSM5, setCustomSM5] = useState(20.0);
  const [customT50, setCustomT50] = useState(26.0);
  const [customT5, setCustomT5] = useState(28.0);
  const [customRain, setCustomRain] = useState(10.0);

  // Mode B: Historical Replay
  const [historicalSamples, setHistoricalSamples] = useState<HistoricalSampleSummary[]>(DEFAULT_HISTORICAL_SUMMARIES);
  const [selectedHistoricalId, setSelectedHistoricalId] = useState("HIST-001-DROUGHT");
  const [activeHistoricalDetail, setActiveHistoricalDetail] = useState<HistoricalSampleDetail | null>(null);

  // Mode C: Rolling Simulation
  const [rollingSource, setRollingSource] = useState<"historical" | "simulated">("historical");
  const [rollingEpisodes, setRollingEpisodes] = useState<RollingEpisodeSummary[]>([]);
  const [selectedRollingId, setSelectedRollingId] = useState("ROLL-001-STORM");
  const [activeRollingDetail, setActiveRollingDetail] = useState<RollingEpisodeDetail | null>(null);
  const [rollingCursor, setRollingCursor] = useState(96);
  const [rollingSimStreamMode, setRollingSimStreamMode] = useState<"drying" | "rain_pulse" | "equilibrium">("drying");
  const [rollingHistory, setRollingHistory] = useState<RollingStepRecord[]>([]);

  // Forecasting Options (Phases 1-4)
  const [modelChoice, setModelChoice] = useState<ModelChoice>("lstm");
  const [horizonChoice, setHorizonChoice] = useState<HorizonChoice>("24h");
  const [decisionMode, setDecisionMode] = useState<DecisionModeChoice>("window");
  const [customFutureRain, setCustomFutureRain] = useState(15);

  // Active Inference Results
  const [currentInput, setCurrentInput] = useState<PredictPayload | null>(null);
  const [modelComparison, setModelComparison] = useState<CompareModelsResponse | null>(null);
  const [multiHorizon, setMultiHorizon] = useState<MultiHorizonResponse | null>(null);
  const [trajectory, setTrajectory] = useState<TrajectoryResponse | null>(null);
  const [rainfallScenarios, setRainfallScenarios] = useState<RainfallScenariosResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<Record<string, any> | null>(null);

  async function runAllInferenceForWindow(payload: PredictPayload, rainCustomVal: number = customFutureRain) {
    const cleanPayload: PredictPayload = {
      config_id: selectedConfigId,
      timestamps: payload.timestamps,
      features: payload.features,
    };
    setCurrentInput(cleanPayload);

    if (configValidation && !configValidation.compatible) {
      return;
    }

    const [cmpRes, mhRes, trajRes, rainRes] = await Promise.all([
      compareModels(cleanPayload),
      predictMultiHorizon(cleanPayload, modelChoice === "lstm" ? "lstm" : "gru"),
      predictTrajectory(cleanPayload, modelChoice === "lstm" ? "lstm" : "gru"),
      predictRainfallScenarios(cleanPayload, rainCustomVal),
    ]);

    setModelComparison(cmpRes);
    setMultiHorizon(mhRes);
    setTrajectory(trajRes);
    setRainfallScenarios(rainRes);
    setApiConnected(true);
    return { cmpRes, trajRes };
  }

  async function triggerSimulation(scId: ScenarioKey) {
    setBusy(true);
    setActiveHistoricalDetail(null);
    try {
      const payload =
        scId === "custom"
          ? synthesizeTimeSeries(customSM50, customSM5, customT50, customT5, customRain)
          : (() => {
              const sc = PRESET_SCENARIOS.find((s) => s.id === scId)!;
              return synthesizeTimeSeries(sc.sm50, sc.sm5, sc.t50, sc.t5, sc.rain);
            })();
      await runAllInferenceForWindow(payload);
    } catch {
      setApiConnected(false);
    } finally {
      setBusy(false);
    }
  }

  async function triggerHistoricalReplay(sampleId: string) {
    setBusy(true);
    setSelectedHistoricalId(sampleId);
    try {
      const detail = await fetchHistoricalSample(sampleId);
      if (detail) {
        setActiveHistoricalDetail(detail);
        await runAllInferenceForWindow({
          config_id: selectedConfigId,
          timestamps: detail.timestamps,
          features: detail.features,
        });
      }
    } catch {
      setApiConnected(false);
    } finally {
      setBusy(false);
    }
  }

  async function initializeRolling(epId: string, source: "historical" | "simulated" = rollingSource) {
    setBusy(true);
    setSelectedRollingId(epId);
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

      const out = await runAllInferenceForWindow(initWindow);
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
    } finally {
      setBusy(false);
    }
  }

  async function handleStepRolling() {
    if (!currentInput) return;
    setBusy(true);
    try {
      const STEP_BATCH = 8; // +2 hours per click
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
      await runAllInferenceForWindow(stepRes.updated_window);
    } catch {
      setApiConnected(false);
    } finally {
      setBusy(false);
    }
  }

  async function handleSelectConfig(cfgId: string) {
    setSelectedConfigId(cfgId);
    try {
      const valRes = await validatePhysicalConfig(cfgId);
      setConfigValidation(valRes);
      if (valRes.compatible && currentInput) {
        setBusy(true);
        await runAllInferenceForWindow({ ...currentInput, config_id: cfgId });
        setBusy(false);
      }
    } catch {
      setApiConnected(false);
    }
  }

  function handleModeChange(mode: InputMode) {
    setInputMode(mode);
    if (mode === "simulation") {
      void triggerSimulation(selectedScenario);
    } else if (mode === "historical") {
      void triggerHistoricalReplay(selectedHistoricalId);
    } else {
      void initializeRolling(selectedRollingId, rollingSource);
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
    void triggerSimulation("drought");
  }, []);

  const activeNav = NAV_ITEMS.find((n) => n.label === page)!;

  return (
    <main className="app">
      <aside className={`sidebar ${collapsed ? "collapsed" : ""} ${mobileOpen ? "open" : ""}`}>
        <div className="brand">
          <span className="brand-icon"><Droplets size={22} /></span>
          {!collapsed && (
            <div className="brand-text">
              <b>Soil<span>Cast</span></b>
              <small>RESEARCH &amp; DECISION PLATFORM</small>
            </div>
          )}
          <button
            className="collapse-btn"
            onClick={() => setCollapsed(!collapsed)}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            aria-label="Toggle sidebar collapse"
          >
            {collapsed ? <PanelLeftOpen size={15} /> : <PanelLeftClose size={15} />}
          </button>
        </div>

        {!collapsed && <div className="nav-label">SIMULATION &amp; RESEARCH</div>}

        <nav>
          {NAV_ITEMS.map(({ label, icon: Icon }) => (
            <button
              key={label}
              className={`nav-item ${page === label ? "active" : ""}`}
              onClick={() => {
                setPage(label);
                setMobileOpen(false);
              }}
              title={collapsed ? label : undefined}
            >
              <Icon size={18} />
              {!collapsed && <span>{label}</span>}
              {!collapsed && page === label && <i />}
            </button>
          ))}
        </nav>

        {!collapsed && (
          <div className="sidebar-bottom">
            <div className="side-note">
              <ShieldCheck size={18} />
              <b>Module Separation</b>
              <p>Forecasting engine predicts SM_50cm; agronomic decision layer interprets thresholds independently.</p>
            </div>
          </div>
        )}
      </aside>

      {mobileOpen && <button className="scrim" onClick={() => setMobileOpen(false)} aria-label="Close menu" />}

      <section className={`main ${collapsed ? "sidebar-collapsed" : ""}`}>
        <header className="topbar">
          <div className="crumb">
            <button className="open-mobile" onClick={() => setMobileOpen(true)}><Menu size={18} /></button>
            <span>SoilCast</span>
            <i>/</i>
            <b>{page}</b>
          </div>

          <div className="top-actions">
            <span className={`api-pill ${apiConnected ? "connected" : "error"}`}>
              <i />
              {apiConnected ? "FastAPI Inference Connected" : "API Offline"}
            </span>
            <button
              className="refresh"
              disabled={busy}
              onClick={() => {
                if (inputMode === "simulation") void triggerSimulation(selectedScenario);
                else if (inputMode === "historical") void triggerHistoricalReplay(selectedHistoricalId);
                else void initializeRolling(selectedRollingId, rollingSource);
              }}
            >
              <RefreshCw size={13} className={busy ? "spin" : ""} />
              <span>Run Inference</span>
            </button>
          </div>
        </header>

        <div className="content">
          <div className="page-title">
            <div>
              <div className="eyebrow"><i /> DEEP LEARNING SMART IRRIGATION</div>
              <h1>
                {page === "Simulation & Inference" ? (
                  <>Simulate &amp; Forecast.<br /><em>Root-Zone Precision.</em></>
                ) : (
                  page
                )}
              </h1>
              <p>{activeNav.hint}</p>
            </div>
            <div className="tags">
              <span><Droplets size={13} /> Target: <b>SM_50cm (% VWC)</b></span>
              <span><Clock3 size={13} /> Cadence: <b>15 min (96 steps)</b></span>
              <span><Layers size={13} /> Active Horizon: <b>{horizonChoice}</b></span>
            </div>
          </div>

          {page === "Simulation & Inference" && (
            <SimulationWorkspace
              busy={busy}
              physicalConfigs={physicalConfigs}
              selectedConfigId={selectedConfigId}
              configValidation={configValidation}
              onSelectConfig={handleSelectConfig}
              inputMode={inputMode}
              onModeChange={handleModeChange}
              selectedScenario={selectedScenario}
              onSelectScenario={(sc) => {
                setSelectedScenario(sc);
                void triggerSimulation(sc);
              }}
              customSM50={customSM50}
              setCustomSM50={setCustomSM50}
              customSM5={customSM5}
              setCustomSM5={setCustomSM5}
              customT50={customT50}
              setCustomT50={setCustomT50}
              customRain={customRain}
              setCustomRain={setCustomRain}
              onRunCustom={() => void triggerSimulation("custom")}
              historicalSamples={historicalSamples}
              selectedHistoricalId={selectedHistoricalId}
              activeHistoricalDetail={activeHistoricalDetail}
              onSelectHistorical={(id) => void triggerHistoricalReplay(id)}
              rollingSource={rollingSource}
              onChangeRollingSource={(src) => {
                setRollingSource(src);
                void initializeRolling(selectedRollingId, src);
              }}
              rollingEpisodes={rollingEpisodes}
              selectedRollingId={selectedRollingId}
              activeRollingDetail={activeRollingDetail}
              rollingCursor={rollingCursor}
              rollingSimStreamMode={rollingSimStreamMode}
              setRollingSimStreamMode={setRollingSimStreamMode}
              rollingHistory={rollingHistory}
              onSelectRollingEpisode={(id) => void initializeRolling(id, "historical")}
              onStepRolling={() => void handleStepRolling()}
              onResetRolling={() => void initializeRolling(selectedRollingId, rollingSource)}
              modelChoice={modelChoice}
              setModelChoice={setModelChoice}
              horizonChoice={horizonChoice}
              setHorizonChoice={setHorizonChoice}
              decisionMode={decisionMode}
              setDecisionMode={setDecisionMode}
              currentInput={currentInput}
              modelComparison={modelComparison}
              multiHorizon={multiHorizon}
              trajectory={trajectory}
            />
          )}

          {page === "Scenario Comparison" && (
            <ScenarioComparisonView
              isCompatible={configValidation ? configValidation.compatible : true}
              busy={busy}
              customFutureRain={customFutureRain}
              setCustomFutureRain={setCustomFutureRain}
              onRunCustomRain={() => {
                if (currentInput) {
                  setBusy(true);
                  void predictRainfallScenarios(currentInput, customFutureRain)
                    .then(setRainfallScenarios)
                    .finally(() => setBusy(false));
                }
              }}
              rainfallScenarios={rainfallScenarios}
              modelComparison={modelComparison}
              multiHorizon={multiHorizon}
            />
          )}

          {page === "Research Evaluation" && <ResearchEvaluationView benchmarks={benchmarks} />}

          {page === "Irrigation Guidance" && <IrrigationGuidanceView />}

          {page === "Scenario Data" && (
            <ScenarioDataView
              currentInput={currentInput}
              label={
                inputMode === "historical"
                  ? selectedHistoricalId
                  : inputMode === "rolling"
                  ? `rolling-${selectedRollingId}`
                  : selectedScenario
              }
            />
          )}

          <footer>
            <span><i><Droplets size={13} /></i> SOILCAST <b>/</b> SMART IRRIGATION RESEARCH &amp; DECISION SYSTEM</span>
            <span>
              <i style={{ width: "6px", height: "6px", borderRadius: "50%", background: "#38b58a", display: "inline-block" }} />
              MODULES SEPARATED · ZERO HARDWARE REQUIRED
            </span>
          </footer>
        </div>
      </section>
    </main>
  );
}
