"use client";

import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Download,
  Search,
  ShieldCheck,
} from "lucide-react";
import type {
  HistoricalSampleSummary,
  PhysicalConfigsResponse,
  PredictPayload,
  ValidateConfigResponse,
} from "../lib/api";
import {
  DEFAULT_HISTORICAL_SUMMARIES,
  PRESET_SCENARIOS,
  type ScenarioKey,
} from "./types";

interface Props {
  busy: boolean;
  // Physical Profile & Validation (Phase 6)
  physicalConfigs: PhysicalConfigsResponse | null;
  selectedConfigId: string;
  configValidation: ValidateConfigResponse | null;
  onSelectConfig: (cfgId: string) => void;

  // Historical Dataset Selection
  historicalSamples: HistoricalSampleSummary[];
  selectedHistoricalId: string;
  isHistoricalActive: boolean;
  onLoadHistoricalToDashboard: (sampleId: string) => void;

  // Synthetic Configuration
  customSM50: number;
  setCustomSM50: (v: number) => void;
  customSM5: number;
  setCustomSM5: (v: number) => void;
  customT50: number;
  setCustomT50: (v: number) => void;
  customT5: number;
  setCustomT5: (v: number) => void;
  customRain: number;
  setCustomRain: (v: number) => void;
  onApplyPresetToSliders: (sc: ScenarioKey) => void;
  onApplySyntheticToDashboard: () => void;

  // Active 96-step Input Preview
  currentInput: PredictPayload | null;
  activeInputLabel: string;
}

export default function DataConfigView({
  busy,
  physicalConfigs,
  selectedConfigId,
  configValidation,
  onSelectConfig,
  historicalSamples,
  selectedHistoricalId,
  isHistoricalActive,
  onLoadHistoricalToDashboard,
  customSM50,
  setCustomSM50,
  customSM5,
  setCustomSM5,
  customT50,
  setCustomT50,
  customT5,
  setCustomT5,
  customRain,
  setCustomRain,
  onApplyPresetToSliders,
  onApplySyntheticToDashboard,
  currentInput,
  activeInputLabel,
}: Props) {
  const [builderTab, setBuilderTab] = useState<"historical" | "synthetic">("historical");
  const [searchQuery, setSearchQuery] = useState("");
  const [sortAsc, setSortAsc] = useState(true);
  const [tablePage, setTablePage] = useState(1);
  const PAGE_SIZE = 25;

  const isCompatible = configValidation ? configValidation.compatible : true;
  const samples = historicalSamples.length > 0 ? historicalSamples : DEFAULT_HISTORICAL_SUMMARIES;

  const allRows = useMemo(() => {
    if (!currentInput) return [];
    const rows = [];
    for (let i = 0; i < currentInput.timestamps.length; i++) {
      const rawTs = currentInput.timestamps[i];
      const parsed = new Date(rawTs);
      const timeStr = isNaN(parsed.getTime())
        ? rawTs.slice(11, 16) || rawTs
        : parsed.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
      rows.push({
        step: i + 1,
        time: timeStr,
        fullTs: rawTs,
        sm50: currentInput.features.SM_50cm[i],
        sm5: currentInput.features.SM_5cm[i],
        temp50: currentInput.features.Temp_50cm[i],
        temp5: currentInput.features.Temp_5cm[i],
        rain: currentInput.features.Precipitation[i],
      });
    }
    const filtered = rows.filter((r) => r.time.includes(searchQuery) || r.fullTs.includes(searchQuery));
    return sortAsc ? filtered : filtered.reverse();
  }, [currentInput, searchQuery, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(allRows.length / PAGE_SIZE));
  const paginatedRows = useMemo(() => {
    const start = (tablePage - 1) * PAGE_SIZE;
    return allRows.slice(start, start + PAGE_SIZE);
  }, [allRows, tablePage]);

  const windowStats = useMemo(() => {
    if (!currentInput || currentInput.features.SM_50cm.length === 0) return null;
    const sm50 = currentInput.features.SM_50cm;
    const t50 = currentInput.features.Temp_50cm;
    const prec = currentInput.features.Precipitation;
    return {
      minSm50: Math.min(...sm50),
      maxSm50: Math.max(...sm50),
      meanT50: t50.reduce((a, b) => a + b, 0) / t50.length,
      totalRain: prec.reduce((a, b) => a + b, 0),
    };
  }, [currentInput]);

  useEffect(() => {
    setTablePage(1);
  }, [searchQuery, activeInputLabel]);

  function exportCsv() {
    if (!allRows.length) return;
    const header = "Step,Time,Full_Timestamp,SM_50cm_Percent,SM_5cm_Percent,Temp_50cm_C,Temp_5cm_C,Precipitation_mm\n";
    const body = allRows
      .map((r) => `${r.step},${r.time},${r.fullTs},${r.sm50},${r.sm5},${r.temp50},${r.temp5},${r.rain}`)
      .join("\n");
    const blob = new Blob([header + body], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `soilcast-${activeInputLabel}-96steps.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <>
      {/* A. Physical Sensor Profile & Compatibility Validation */}
      <section className="card" role="region" aria-label="Physical sensor profile">
        <div className="card-head">
          <div>
            <h2 className="card-title">A. Physical Sensor Profile &amp; Compatibility</h2>
            <p className="card-sub">
              SoilCast models are strictly validated against the 5-feature, 15-minute, 96-step (24h) IISc Berambadi profile.
            </p>
          </div>
          <span className={`status-pill ${isCompatible ? "" : "warn"}`}>
            <i className="dot" />
            {isCompatible ? "Compatible Profile" : "Incompatible Profile"}
          </span>
        </div>

        <div className="two-col-grid" style={{ alignItems: "start" }}>
          <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
            <div className="control-group">
              <label className="control-label" htmlFor="cfg-select">Active Sensor Configuration</label>
              <select
                id="cfg-select"
                className="select-input"
                value={selectedConfigId}
                onChange={(e) => onSelectConfig(e.target.value)}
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

            {isCompatible ? (
              <div className="notice success">
                <ShieldCheck size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
                <div>
                  <b>Validated Contract:</b> 15-minute sampling cadence · 96-step rolling window (24h history) · target <code className="inline-code">SM_50cm</code> (% VWC). Compatibility applies exclusively to this 5-feature profile.
                </div>
              </div>
            ) : (
              configValidation && (
                <div className="notice warn" role="alert">
                  <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
                  <div>
                    <div style={{ fontWeight: 700, marginBottom: "4px" }}>
                      Incompatible Configuration — Backend Rejects with HTTP 422
                    </div>
                    <p style={{ margin: "0 0 6px" }}>{configValidation.explanation}</p>
                    <small>{configValidation.adaptation_guidance}</small>
                  </div>
                </div>
              )
            )}
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Depth</th>
                  <th>Unit</th>
                  <th>Cadence / Window</th>
                </tr>
              </thead>
              <tbody>
                {(physicalConfigs?.supported.sensors ?? [
                  { feature: "SM_50cm", depth_cm: 50, unit: "% VWC", role: "Target + input" },
                  { feature: "SM_5cm", depth_cm: 5, unit: "% VWC", role: "Surface moisture" },
                  { feature: "Temp_50cm", depth_cm: 50, unit: "degC", role: "Root temperature" },
                  { feature: "Temp_5cm", depth_cm: 5, unit: "degC", role: "Surface temperature" },
                  { feature: "Precipitation", depth_cm: 0, unit: "mm/15min", role: "Rainfall" },
                ]).map((s) => (
                  <tr key={s.feature}>
                    <td><b>{s.feature}</b></td>
                    <td>{s.depth_cm} cm</td>
                    <td>{s.unit}</td>
                    <td>15 min · 96 steps</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* B. Input Dataset & Synthetic Configuration */}
      <section className="card" role="region" aria-label="Input builder">
        <div className="card-head">
          <div>
            <h2 className="card-title">B. Input Builder (Historical &amp; Synthetic)</h2>
            <p className="card-sub">Select an archived 2024 IISc test episode or configure a custom synthetic 96-step input profile</p>
          </div>
          <div className="segmented">
            <button
              className={`seg-btn ${builderTab === "historical" ? "active" : ""}`}
              onClick={() => setBuilderTab("historical")}
            >
              Historical 2024 Episodes
            </button>
            <button
              className={`seg-btn ${builderTab === "synthetic" ? "active" : ""}`}
              onClick={() => setBuilderTab("synthetic")}
            >
              Synthetic Tuner
            </button>
          </div>
        </div>

        {builderTab === "historical" ? (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Sample ID</th>
                  <th>Episode</th>
                  <th>Input End</th>
                  <th>Start SM</th>
                  <th>Actual +24h SM</th>
                  <th>24h Rain</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {samples.map((s) => {
                  const isActive = isHistoricalActive && selectedHistoricalId === s.id;
                  return (
                    <tr key={s.id} style={isActive ? { background: "var(--primary-soft)" } : undefined}>
                      <td><b>{s.id}</b></td>
                      <td>
                        <div style={{ fontWeight: 600 }}>{s.title}</div>
                        <small style={{ color: "var(--muted)" }}>{s.description}</small>
                      </td>
                      <td>{s.input_end.slice(0, 16)}</td>
                      <td>{s.current_sm_50cm.toFixed(1)}%</td>
                      <td>{s.actual_future_sm_50cm.toFixed(1)}%</td>
                      <td>{s.historical_rain_24h_mm.toFixed(1)} mm</td>
                      <td>
                        <button
                          className="btn-secondary"
                          disabled={busy || !isCompatible}
                          onClick={() => onLoadHistoricalToDashboard(s.id)}
                        >
                          Load <ArrowRight size={12} />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
            <div className="notice info">
              <span>
                <b>Synthetic Input Notice:</b> Sliders generate a mathematically synthesized 96-step profile for controlled testing. They are <b>not</b> live field sensor readings.
              </span>
            </div>

            <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", alignItems: "center" }}>
              <span className="control-label" style={{ marginRight: "4px" }}>Quick Presets:</span>
              {PRESET_SCENARIOS.filter((p) => p.id !== "custom").map((p) => (
                <button
                  key={p.id}
                  className="btn-secondary"
                  onClick={() => onApplyPresetToSliders(p.id)}
                >
                  {p.title}
                </button>
              ))}
            </div>

            <div className="slider-grid">
              <div className="slider-field">
                <label>
                  <span>Root Moisture (50 cm)</span>
                  <b>{customSM50.toFixed(1)}% VWC</b>
                </label>
                <input type="range" min="8" max="40" step="0.5" value={customSM50} onChange={(e) => setCustomSM50(Number(e.target.value))} />
              </div>
              <div className="slider-field">
                <label>
                  <span>Surface Moisture (5 cm)</span>
                  <b>{customSM5.toFixed(1)}% VWC</b>
                </label>
                <input type="range" min="5" max="45" step="0.5" value={customSM5} onChange={(e) => setCustomSM5(Number(e.target.value))} />
              </div>
              <div className="slider-field">
                <label>
                  <span>Soil Temperature (50 cm)</span>
                  <b>{customT50.toFixed(1)} °C</b>
                </label>
                <input type="range" min="18" max="35" step="0.5" value={customT50} onChange={(e) => setCustomT50(Number(e.target.value))} />
              </div>
              <div className="slider-field">
                <label>
                  <span>Surface Temperature (5 cm)</span>
                  <b>{customT5.toFixed(1)} °C</b>
                </label>
                <input type="range" min="15" max="40" step="0.5" value={customT5} onChange={(e) => setCustomT5(Number(e.target.value))} />
              </div>
              <div className="slider-field">
                <label>
                  <span>Past 24h Rainfall</span>
                  <b>{customRain.toFixed(0)} mm</b>
                </label>
                <input type="range" min="0" max="40" step="1" value={customRain} onChange={(e) => setCustomRain(Number(e.target.value))} />
              </div>
            </div>

            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <button
                className="btn-primary"
                disabled={busy || !isCompatible}
                onClick={onApplySyntheticToDashboard}
              >
                Apply &amp; Run on Dashboard <ArrowRight size={13} />
              </button>
            </div>
          </div>
        )}
      </section>

      {/* C. Active 96-Step Input Observation Preview */}
      <section className="card" role="region" aria-label="96-step observation preview">
        <div className="card-head">
          <div>
            <h2 className="card-title">C. Observation Preview — 96 Steps ({activeInputLabel})</h2>
            <p className="card-sub">Inspect, filter, sort, and export the exact 24-hour 15-minute observation sequence passed to the model</p>
          </div>
          <button className="btn-secondary" onClick={exportCsv} disabled={allRows.length === 0}>
            <Download size={13} /> Export CSV ({allRows.length} rows)
          </button>
        </div>

        {windowStats && (
          <div className="summary-strip tabular">
            <span>SM_50cm Range: <b>{windowStats.minSm50.toFixed(2)}% – {windowStats.maxSm50.toFixed(2)}%</b></span>
            <span>Mean Temp_50cm: <b>{windowStats.meanT50.toFixed(1)} °C</b></span>
            <span>Total 24h Rainfall: <b>{windowStats.totalRain.toFixed(1)} mm</b></span>
          </div>
        )}

        <div style={{ display: "flex", gap: "10px", marginBottom: "12px", alignItems: "center", flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "8px", padding: "6px 10px", border: "1px solid var(--border)", borderRadius: "8px", background: "#fff", minWidth: "220px" }}>
            <Search size={14} color="#64748b" />
            <input
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter timestamp..."
              style={{ border: 0, outline: 0, fontSize: "12px", width: "100%" }}
            />
          </div>
          <button className="btn-secondary" onClick={() => setSortAsc((s) => !s)}>
            Sort: {sortAsc ? "Oldest First ↑" : "Newest First ↓"}
          </button>
          <span className="card-sub" style={{ marginLeft: "auto" }}>
            Observations: <b>{allRows.length}</b>
          </span>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Step</th>
                <th>Time (15m)</th>
                <th>SM_50cm (% VWC)</th>
                <th>SM_5cm (% VWC)</th>
                <th>Temp_50cm (°C)</th>
                <th>Temp_5cm (°C)</th>
                <th>Rainfall (mm)</th>
              </tr>
            </thead>
            <tbody>
              {paginatedRows.map((r) => (
                <tr key={r.step}>
                  <td style={{ color: "var(--muted)" }}>#{r.step}</td>
                  <td><b>{r.time}</b></td>
                  <td style={{ fontWeight: 700, color: "var(--primary-hover)" }}>{r.sm50.toFixed(2)}%</td>
                  <td>{r.sm5.toFixed(2)}%</td>
                  <td>{r.temp50.toFixed(1)}°C</td>
                  <td>{r.temp5.toFixed(1)}°C</td>
                  <td style={{ color: r.rain > 0 ? "#2563eb" : "var(--muted)" }}>
                    {r.rain > 0 ? `${r.rain.toFixed(1)} mm` : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: "12px", paddingTop: "10px", borderTop: "1px solid #f1f5f9", fontSize: "12px", color: "var(--muted)" }}>
          <span>
            Showing {allRows.length > 0 ? (tablePage - 1) * PAGE_SIZE + 1 : 0}–{Math.min(tablePage * PAGE_SIZE, allRows.length)} of {allRows.length}
          </span>
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <button
              className="btn-secondary"
              disabled={tablePage === 1}
              onClick={() => setTablePage((p) => Math.max(1, p - 1))}
            >
              <ChevronLeft size={13} /> Prev
            </button>
            <span className="tabular">Page {tablePage} / {totalPages}</span>
            <button
              className="btn-secondary"
              disabled={tablePage >= totalPages}
              onClick={() => setTablePage((p) => Math.min(totalPages, p + 1))}
            >
              Next <ChevronRight size={13} />
            </button>
          </div>
        </div>
      </section>
    </>
  );
}
