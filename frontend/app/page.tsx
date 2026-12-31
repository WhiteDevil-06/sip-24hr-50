"use client";

import { useEffect, useRef, useState } from "react";
import {
  BarChart3,
  Database,
  Droplets,
  LayoutDashboard,
  Menu,
  type LucideIcon,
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
  type ResearchBenchmarks,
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
  type DashboardSubView,
  type HorizonChoice,
  type ModelChoice,
  type NavPage,
} from "../components/types";

const NAV_ITEMS: { label: NavPage; icon: LucideIcon }[] = [
  { label: "Dashboard", icon: LayoutDashboard },
  { label: "Model Comparison", icon: BarChart3 },
  { label: "Data & Configuration", icon: Database },
];

export default function Home() {
  const [page, setPage] = useState<NavPage>("Dashboard");
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [apiConnected, setApiConnected] = useState(false);
  const [reload, setReload] = useState(0);
  const [startupError, setStartupError] = useState<string | null>(null);
  const [initializing, setInitializing] = useState(true);
  const [apiError, setApiError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Dashboard Entry / Sub-view (starts on clean two-card entry screen)
  const [dashboardSubView, setDashboardSubView] = useState<DashboardSubView>("entry");

  // Physical Configuration & Compatibility
  const [physicalConfigs, setPhysicalConfigs] = useState<PhysicalConfigsResponse | null>(null);
  const [selectedConfigId, setSelectedConfigId] = useState("iisc-berambadi-5feat-15min");
  const [configValidation, setConfigValidation] = useState<ValidateConfigResponse | null>(null);

  // Historical IISc Berambadi Samples
  const [historicalSamples, setHistoricalSamples] = useState<HistoricalSampleSummary[]>([]);
  const [selectedHistoricalId, setSelectedHistoricalId] = useState("");
  const [selectedModel, setSelectedModel] = useState<ModelChoice>("lstm");
  const [selectedHorizon, setSelectedHorizon] = useState<HorizonChoice>("24h");
  const [benchmarks, setBenchmarks] = useState<ResearchBenchmarks | null>(null);
  const [preview, setPreview] = useState<HistoricalSampleDetail | null>(null);
  const [result, setResult] = useState<{
    episode: HistoricalSampleDetail;
    input: PredictPayload;
    model: ModelChoice;
    comparison: CompareModelsResponse;
    horizons: MultiHorizonResponse | null;
    trajectory: TrajectoryResponse | null;
    rain: RainfallScenariosResponse;
  } | null>(null);

  const request = useRef(0);
  const selectedIdRef = useRef(selectedHistoricalId);
  selectedIdRef.current = selectedHistoricalId;
  const isCompatible = configValidation?.compatible === true &&
    configValidation.config_id === selectedConfigId && !initializing && !startupError;
  const activeHistoricalDetail = result?.episode ?? preview;
  const executedModel = result?.model ?? selectedModel;
  const currentInput = result?.input ?? preview;

  function clearRun() {
    request.current++;
    setResult(null);
    setApiError(null);
    setBusy(false);
  }

  async function runSimulationPrediction(opts?: { histId?: string; model?: ModelChoice }) {
    clearRun();
    const id = request.current;
    const histId = opts?.histId ?? selectedHistoricalId;
    const model = opts?.model ?? selectedModel;
    if (!isCompatible || !histId) {
      setApiError("Choose a compatible sensor profile and an available episode.");
      return;
    }
    setBusy(true);
    try {
      const episode = await fetchHistoricalSample(histId);
      if (request.current !== id) return;
      if (!episode || episode.id !== histId) throw new Error("Episode unavailable.");
      const input = {
        config_id: selectedConfigId,
        timestamps: episode.timestamps,
        features: episode.features,
      };
      const [comparison, horizons, trajectory, rain] = await Promise.all([
        compareModels(input),
        model === "persistence" ? null : predictMultiHorizon(input, model),
        model === "lstm" || model === "gru" ? predictTrajectory(input, model) : null,
        predictRainfallScenarios(input),
      ]);
      if (request.current !== id) return;
      if (!comparison || !rain || (model !== "persistence" && !horizons) ||
          ((model === "lstm" || model === "gru") && !trajectory) ||
          [comparison, horizons, trajectory, rain].some(
            (r) => r && r.input_window_end !== input.timestamps.at(-1)
          )) {
        throw new Error("Incomplete or mismatched forecast. Run the prediction again.");
      }
      setResult({ episode, input, model, comparison, horizons, trajectory, rain });
      setApiConnected(true);
    } catch (err) {
      if (request.current === id) {
        setApiConnected(false);
        setApiError(err instanceof Error ? err.message : "Prediction unavailable.");
      }
    } finally {
      if (request.current === id) setBusy(false);
    }
  }

  function handleSelectConfig(cfgId: string) {
    clearRun();
    setConfigValidation(null);
    setSelectedConfigId(cfgId);
    setReload((value) => value + 1);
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
    let stale = false;
    setInitializing(true);
    setStartupError(null);
    setApiConnected(false);
    setConfigValidation(null);
    setBenchmarks(null);
    setHistoricalSamples([]);
    setPreview(null);
    async function initialize() {
      try {
        const [healthy, cfg, validation, samples, records] = await Promise.all([
          checkApiHealth(), fetchPhysicalConfigs(), validatePhysicalConfig(selectedConfigId),
          fetchHistoricalSamples(), fetchResearchBenchmarks(),
        ]);
        if (stale) return;
        if (!healthy) throw new Error("The forecast service is offline or a model is unavailable.");
        if (!cfg || !records) throw new Error("Configuration or benchmark data unavailable.");
        if (!samples.length) throw new Error("No historical episodes are available.");
        const keepId = samples.some((s) => s.id === selectedIdRef.current)
          ? selectedIdRef.current
          : samples[0].id;
        const selected = await fetchHistoricalSample(keepId);
        if (stale) return;
        if (!selected) throw new Error("Observation preview unavailable.");
        setPreview(selected);
        setSelectedHistoricalId(selected.id);
        setHistoricalSamples(samples);
        setPhysicalConfigs(cfg);
        setConfigValidation(validation);
        setBenchmarks(records);
        setApiConnected(true);
      } catch (err) {
        if (!stale) setStartupError(err instanceof Error ? err.message : "Unable to load dashboard.");
      } finally {
        if (!stale) setInitializing(false);
      }
    }
    void initialize();
    return () => { stale = true; };
  }, [selectedConfigId, reload]);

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
            {configValidation && !configValidation.compatible && (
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
              {initializing ? "Checking API…" : apiConnected ? "Backend API: Connected" : "Backend API: Unavailable"}
            </span>
          </div>
        </header>

        <div className="content">
          {initializing && <p role="status">Loading observations and checking model readiness…</p>}
          {startupError && (
            <div role="alert" className="notice danger">
              {startupError}
              <button className="btn-secondary" onClick={() => setReload((n) => n + 1)}>Retry</button>
            </div>
          )}
          {!initializing && !startupError && page === "Dashboard" && (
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
                clearRun();
              }}
              activeHistoricalDetail={activeHistoricalDetail}
              selectedModel={selectedModel}
              onChangeSelectedModel={(m) => {
                setSelectedModel(m);
                clearRun();
              }}
              selectedHorizon={selectedHorizon}
              onChangeSelectedHorizon={setSelectedHorizon}
              hasResults={result !== null}
              onRunPrediction={() => void runSimulationPrediction()}
              executedModel={executedModel}
              currentInput={currentInput}
              modelComparison={result?.comparison ?? null}
              multiHorizon={result?.horizons ?? null}
              trajectory={result?.trajectory ?? null}
              rainfallScenarios={result?.rain ?? null}
            />
          )}

          {!initializing && !startupError && page === "Model Comparison" && (
            <ModelComparisonView
              benchmarks={benchmarks}
              activeModel={executedModel}
              onUseModelOnDashboard={handleUseModelFromComparison}
            />
          )}

          {!initializing && !startupError && page === "Data & Configuration" && (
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
              activeInputLabel={activeHistoricalDetail?.id ?? ""}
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
