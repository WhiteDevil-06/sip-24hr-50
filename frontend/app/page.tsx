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
  predictMultiHorizon,
  predictRainfallScenarios,
  predictTrajectory,
  validatePhysicalConfig,
  type CompareModelsResponse,
  type HistoricalSampleDetail,
  type HistoricalSampleSummary,
  type MultiHorizonResponse,
  type PhysicalConfigsResponse,
  type PredictPayload,
  type RainfallScenariosResponse,
  type TrajectoryResponse,
  type ValidateConfigResponse,
} from "../lib/api";
import DashboardView from "../components/DashboardView";
import ModelComparisonView from "../components/ModelComparisonView";
import DataConfigView from "../components/DataConfigView";
import {
  DEFAULT_HISTORICAL_SUMMARIES,
  type DashboardSubView,
  type HorizonChoice,
  type ModelChoice,
  type NavPage,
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
  const [apiError, setApiError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Dashboard Entry / Sub-view (starts on clean two-card entry screen)
  const [dashboardSubView, setDashboardSubView] = useState<DashboardSubView>("entry");

  // Physical Configuration & Compatibility
  const [physicalConfigs, setPhysicalConfigs] = useState<PhysicalConfigsResponse | null>(null);
  const [selectedConfigId, setSelectedConfigId] = useState("iisc-berambadi-5feat-15min");
  const [configValidation, setConfigValidation] = useState<ValidateConfigResponse | null>(null);

  // Historical IISc Berambadi Samples
  const [historicalSamples, setHistoricalSamples] = useState<HistoricalSampleSummary[]>(
    DEFAULT_HISTORICAL_SUMMARIES
  );
  const [selectedHistoricalId, setSelectedHistoricalId] = useState("HIST-001-DROUGHT");
  const [executedHistoricalId, setExecutedHistoricalId] = useState("HIST-001-DROUGHT");
  const [activeHistoricalDetail, setActiveHistoricalDetail] =
    useState<HistoricalSampleDetail | null>(null);

  // Simulation Selection & Horizon Pill State
  const [selectedModel, setSelectedModel] = useState<ModelChoice>("lstm");
  const [selectedHorizon, setSelectedHorizon] = useState<HorizonChoice>("24h");
  const [executedModel, setExecutedModel] = useState<ModelChoice>("lstm");
  const [hasResults, setHasResults] = useState(false);
  const [hasPendingChanges, setHasPendingChanges] = useState(false);

  // Inference Outputs
  const [currentInput, setCurrentInput] = useState<PredictPayload | null>(null);
  const [modelComparison, setModelComparison] = useState<CompareModelsResponse | null>(null);
  const [multiHorizon, setMultiHorizon] = useState<MultiHorizonResponse | null>(null);
  const [trajectory, setTrajectory] = useState<TrajectoryResponse | null>(null);
  const [rainfallScenarios, setRainfallScenarios] =
    useState<RainfallScenariosResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<Record<string, any> | null>(null);

  const reqSeqRef = useRef(0);
  const isCompatible = configValidation ? configValidation.compatible : true;

  async function executeInferenceForPayload(
    payload: PredictPayload,
    modelToRun: ModelChoice,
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

    const multiHorizonArch =
      modelToRun === "lstm" || modelToRun === "gru" || modelToRun === "xgboost"
        ? modelToRun
        : null;
    const trajectoryArch =
      modelToRun === "lstm" || modelToRun === "gru" ? modelToRun : null;

    setBusy(true);
    setApiError(null);
    try {
      const [cmpRes, mhRes, trajRes, rainRes] = await Promise.all([
        compareModels(cleanPayload),
        multiHorizonArch
          ? predictMultiHorizon(cleanPayload, multiHorizonArch)
          : Promise.resolve(null),
        trajectoryArch
          ? predictTrajectory(cleanPayload, trajectoryArch)
          : Promise.resolve(null),
        predictRainfallScenarios(cleanPayload),
      ]);

      if (reqId !== reqSeqRef.current) return null;

      setModelComparison(cmpRes);
      setMultiHorizon(mhRes);
      setTrajectory(trajRes);
      setRainfallScenarios(rainRes);
      setExecutedModel(modelToRun);
      setHasResults(true);
      setHasPendingChanges(false);
      setApiConnected(true);
      setApiError(null);
      return { cmpRes, mhRes, trajRes, rainRes };
    } catch (err) {
      if (reqId === reqSeqRef.current) {
        setApiConnected(false);
        setApiError(
          err instanceof Error
            ? err.message
            : "Unable to reach the SoilCast prediction backend."
        );
      }
      return null;
    } finally {
      if (reqId === reqSeqRef.current) {
        setBusy(false);
      }
    }
  }

  async function runSimulationPrediction(opts?: {
    histId?: string;
    model?: ModelChoice;
  }) {
    const hId = opts?.histId ?? selectedHistoricalId;
    const mdl = opts?.model ?? selectedModel;

    setBusy(true);
    setApiError(null);
    try {
      const detail = await fetchHistoricalSample(hId);
      if (!detail) {
        setBusy(false);
        return;
      }
      setActiveHistoricalDetail(detail);
      setExecutedHistoricalId(hId);
      await executeInferenceForPayload(
        {
          config_id: selectedConfigId,
          timestamps: detail.timestamps,
          features: detail.features,
        },
        mdl
      );
    } catch (err) {
      setApiConnected(false);
      setApiError(
        err instanceof Error
          ? err.message
          : "Unable to load historical episode from backend."
      );
      setBusy(false);
    }
  }

  async function handleSelectConfig(cfgId: string) {
    setSelectedConfigId(cfgId);
    try {
      const valRes = await validatePhysicalConfig(cfgId);
      setConfigValidation(valRes);
      if (valRes.compatible && hasResults && currentInput) {
        await executeInferenceForPayload(
          { ...currentInput, config_id: cfgId },
          executedModel,
          cfgId
        );
      }
    } catch {
      setApiConnected(false);
    }
  }

  function handleUseModelFromComparison(model: ModelChoice) {
    setSelectedModel(model);
    setDashboardSubView("simulation");
    setPage("Dashboard");
    void runSimulationPrediction({ histId: selectedHistoricalId, model });
  }

  function handleLoadHistoricalToSimulation(sampleId: string) {
    setSelectedHistoricalId(sampleId);
    setDashboardSubView("simulation");
    setPage("Dashboard");
    void runSimulationPrediction({ histId: sampleId, model: selectedModel });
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
    void fetchResearchBenchmarks().then(setBenchmarks);
    // Load default 96-step historical window for Data & Configuration preview without auto-opening simulation results
    void fetchHistoricalSample("HIST-001-DROUGHT")
      .then((detail) => {
        if (!detail) return;
        setActiveHistoricalDetail(detail);
        setCurrentInput({
          config_id: "iisc-berambadi-5feat-15min",
          timestamps: detail.timestamps,
          features: detail.features,
        });
      })
      .catch(() => {
        // Handled by health status pill
      });
  }, []);

  const topbarTitle =
    page === "Dashboard" && dashboardSubView === "simulation"
      ? "Dashboard — Simulation"
      : page === "Dashboard" && dashboardSubView === "live"
      ? "Dashboard — Live Data"
      : page;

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
              type="button"
              className={`nav-item ${page === label ? "active" : ""}`}
              onClick={() => {
                if (label === "Dashboard") {
                  setDashboardSubView("entry");
                }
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
            type="button"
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
        <button
          type="button"
          className="scrim"
          onClick={() => setMobileOpen(false)}
          aria-label="Close navigation menu"
        />
      )}

      <section className={`main ${collapsed ? "sidebar-collapsed" : ""}`}>
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="open-mobile"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
            >
              <Menu size={17} />
            </button>
            <h1 className="topbar-title">{topbarTitle}</h1>
          </div>

          <div className="topbar-right">
            {!isCompatible && (
              <button
                type="button"
                className="status-pill warn"
                onClick={() => setPage("Data & Configuration")}
                title="Inspect or change physical sensor profile"
                style={{ cursor: "pointer" }}
              >
                <i className="dot" />
                Incompatible Profile
              </button>
            )}
            <button
              type="button"
              className="status-pill warn"
              onClick={() => {
                setPage("Dashboard");
                setDashboardSubView("live");
              }}
              title="View live sensor integration readiness"
              style={{ cursor: "pointer" }}
            >
              <i className="dot" />
              Physical Sensors: Not Connected
            </button>
            <span className={`status-pill ${apiConnected ? "" : "error"}`}>
              <i className="dot" />
              {apiConnected ? "Backend API: Connected" : "Backend API: Disconnected"}
            </span>
          </div>
        </header>

        <div className="content">
          {page === "Dashboard" && (
            <DashboardView
              busy={busy}
              apiError={apiError}
              isCompatible={isCompatible}
              configValidation={configValidation}
              onNavigateDataConfig={() => setPage("Data & Configuration")}
              subView={dashboardSubView}
              onChangeSubView={setDashboardSubView}
              historicalSamples={historicalSamples}
              selectedHistoricalId={selectedHistoricalId}
              onChangeHistoricalId={(id) => {
                setSelectedHistoricalId(id);
                if (hasResults) setHasPendingChanges(true);
              }}
              activeHistoricalDetail={activeHistoricalDetail}
              selectedModel={selectedModel}
              onChangeSelectedModel={(m) => {
                setSelectedModel(m);
                if (hasResults) setHasPendingChanges(true);
              }}
              selectedHorizon={selectedHorizon}
              onChangeSelectedHorizon={setSelectedHorizon}
              hasResults={hasResults}
              hasPendingChanges={hasPendingChanges}
              onRunPrediction={() => void runSimulationPrediction()}
              executedModel={executedModel}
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
              onLoadHistoricalToSimulation={handleLoadHistoricalToSimulation}
              currentInput={currentInput}
              activeInputLabel={executedHistoricalId}
            />
          )}
        </div>

        <footer className="app-footer">
          <span>SoilCast — Deep Learning Soil Moisture Prediction (SM_50cm, IISc Berambadi)</span>
          <span>Research &amp; Decision-Support Platform · Physical Hardware Not Connected</span>
        </footer>
      </section>
    </main>
  );
}
