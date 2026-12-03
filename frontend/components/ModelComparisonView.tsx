"use client";

import { useMemo, useState } from "react";
import { ArrowRight, ChevronDown, ChevronUp } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { CompareModelsResponse, MultiHorizonResponse } from "../lib/api";
import type { ModelChoice } from "./types";

interface Props {
  benchmarks: Record<string, any> | null;
  activeModel: ModelChoice;
  onUseModelOnDashboard: (model: ModelChoice) => void;
  liveModelComparison: CompareModelsResponse | null;
  liveMultiHorizon: MultiHorizonResponse | null;
}

const MODEL_KEYS: { key: ModelChoice; short: string; color: string }[] = [
  { key: "lstm", short: "LSTM", color: "#24817a" },
  { key: "gru", short: "GRU", color: "#2563eb" },
  { key: "xgboost", short: "XGBoost", color: "#7c3aed" },
  { key: "persistence", short: "Persistence", color: "#d97706" },
];

export default function ModelComparisonView({
  benchmarks,
  activeModel,
  onUseModelOnDashboard,
  liveModelComparison,
  liveMultiHorizon,
}: Props) {
  const [p1ChartMetric, setP1ChartMetric] = useState<"error" | "r2" | "decision">("error");
  const [p2Metric, setP2Metric] = useState<"rmse" | "r2">("rmse");
  const [p2View, setP2View] = useState<"chart" | "table">("chart");
  const [openSection, setOpenSection] = useState<string | null>(null);

  const p1 = benchmarks?.phase1_model_comparison;
  const p2 = benchmarks?.phase2_multi_horizon;
  const p3 = benchmarks?.phase3_forecast_window;
  const p4 = benchmarks?.phase4_rainfall_scenarios;

  const p1BarData = useMemo(() => {
    if (!p1?.models) return [];
    return MODEL_KEYS.map(({ key, short }) => {
      const m = p1.models[key];
      return {
        name: short,
        MAE: m.test_metrics.mae,
        RMSE: m.test_metrics.rmse,
        R2: m.test_metrics.r2,
        Precision: Number((m.decision_metrics.precision * 100).toFixed(2)),
        Recall: Number((m.decision_metrics.recall * 100).toFixed(2)),
        F1: Number((m.decision_metrics.f1_score * 100).toFixed(2)),
        OnsetRecall: Number((m.decision_metrics.onset_crossing_recall * 100).toFixed(2)),
      };
    });
  }, [p1]);

  const p2ChartData = useMemo(() => {
    if (!p2?.horizons || !p2?.models) return [];
    return p2.horizons.map((h: any) => ({
      horizon: h.label,
      LSTM: p2.models.lstm.horizons[h.label]?.[p2Metric],
      GRU: p2.models.gru.horizons[h.label]?.[p2Metric],
      XGBoost: p2.models.xgboost.horizons[h.label]?.[p2Metric],
      Persistence: p2.models.persistence.horizons[h.label]?.[p2Metric],
    }));
  }, [p2, p2Metric]);

  const toggleAccordion = (id: string) => {
    setOpenSection((prev) => (prev === id ? null : id));
  };

  if (!benchmarks) {
    return (
      <div className="card">
        <p className="card-sub">Loading verified held-out research benchmarks (2024–2025, N = 52,014 windows)...</p>
      </div>
    );
  }

  return (
    <>
      {/* 1. Honest Trade-off Summary (No Universal Winner) */}
      <section className="three-col-grid">
        <div className="kpi-card">
          <span className="kpi-label">Best Overall 24h Accuracy</span>
          <div className="kpi-value" style={{ fontSize: "17px", color: "var(--primary-hover)" }}>
            Multivariate LSTM
          </div>
          <span className="kpi-meta tabular">RMSE 1.2798% · R² 0.8623 · F1 0.9392 · Best on rainfall events</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Best Onset Recall &amp; 15–48h</span>
          <div className="kpi-value" style={{ fontSize: "17px", color: "#2563eb" }}>
            Multivariate GRU
          </div>
          <span className="kpi-meta tabular">89.17% onset crossing recall · 1.2689% 24h multi-horizon RMSE</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Best Short Horizon &amp; Rapid Shifts</span>
          <div className="kpi-value" style={{ fontSize: "17px", color: "#7c3aed" }}>
            Direct XGBoost
          </div>
          <span className="kpi-meta tabular">Leads 1h–12h (0.8046% at 1h) · 2.8102% RMSE on rapid transitions</span>
        </div>
      </section>

      {/* 2. Phase 1: 24-Hour Model Comparison (Chart + Table + Use on Dashboard) */}
      {p1 && (
        <section className="card">
          <div className="card-head">
            <div>
              <h2 className="card-title">24-Hour Model Comparison (Held-Out Test Split, N = 52,014)</h2>
              <p className="card-sub">
                Regression accuracy and irrigation decision metrics at threshold SM_50cm &lt; 18.0% VWC. Different models lead under different objectives.
              </p>
            </div>
            <div className="segmented">
              <button className={`seg-btn ${p1ChartMetric === "error" ? "active" : ""}`} onClick={() => setP1ChartMetric("error")}>
                MAE / RMSE
              </button>
              <button className={`seg-btn ${p1ChartMetric === "r2" ? "active" : ""}`} onClick={() => setP1ChartMetric("r2")}>
                R²
              </button>
              <button className={`seg-btn ${p1ChartMetric === "decision" ? "active" : ""}`} onClick={() => setP1ChartMetric("decision")}>
                Decision (%)
              </button>
            </div>
          </div>

          <div style={{ width: "100%", height: "250px", marginBottom: "16px" }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={p1BarData} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 4" vertical={false} />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#475569", fontSize: 12 }} />
                <YAxis
                  width={48}
                  domain={p1ChartMetric === "r2" ? [0.75, 0.90] : p1ChartMetric === "decision" ? [0, 100] : ["auto", "auto"]}
                  tickFormatter={(v) =>
                    p1ChartMetric === "r2"
                      ? Number(v).toFixed(2)
                      : p1ChartMetric === "decision"
                      ? `${Number(v).toFixed(0)}%`
                      : `${Number(v).toFixed(1)}%`
                  }
                  axisLine={false}
                  tickLine={false}
                  tick={{ fill: "#64748b", fontSize: 11 }}
                />
                <Tooltip
                  content={({ active, payload, label }) => {
                    if (!active || !payload?.length) return null;
                    return (
                      <div className="chart-tooltip">
                        <div className="chart-tooltip-title">{label}</div>
                        {payload.map((p: any) => (
                          <div key={p.dataKey} className="chart-tooltip-row">
                            <i className="legend-swatch" style={{ background: p.color, width: "7px", height: "7px" }} />
                            <span>{p.name}:</span>
                            <b>
                              {p1ChartMetric === "r2"
                                ? Number(p.value).toFixed(4)
                                : p1ChartMetric === "decision"
                                ? `${Number(p.value).toFixed(2)}%`
                                : `${Number(p.value).toFixed(4)}% VWC`}
                            </b>
                          </div>
                        ))}
                      </div>
                    );
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                {p1ChartMetric === "error" && (
                  <>
                    <Bar dataKey="MAE" name="MAE (% VWC)" fill="#64748b" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="RMSE" name="RMSE (% VWC)" fill="#24817a" radius={[4, 4, 0, 0]} />
                  </>
                )}
                {p1ChartMetric === "r2" && (
                  <Bar dataKey="R2" name="R² Score" fill="#2563eb" radius={[4, 4, 0, 0]} />
                )}
                {p1ChartMetric === "decision" && (
                  <>
                    <Bar dataKey="Precision" name="Precision (%)" fill="#64748b" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Recall" name="Recall (%)" fill="#24817a" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="F1" name="F1 (%)" fill="#2563eb" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="OnsetRecall" name="Onset Recall (%)" fill="#d97706" radius={[4, 4, 0, 0]} />
                  </>
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>MAE</th>
                  <th>RMSE</th>
                  <th>R²</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1-Score</th>
                  <th>FP</th>
                  <th>FN</th>
                  <th>Onset Recall</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {MODEL_KEYS.map(({ key }) => {
                  const m = p1.models[key];
                  const dm = m.decision_metrics;
                  const isSelected = activeModel === key;
                  return (
                    <tr key={key} style={isSelected ? { background: "var(--primary-soft)" } : undefined}>
                      <td><b>{m.display_name}</b></td>
                      <td>{m.test_metrics.mae}</td>
                      <td style={{ fontWeight: 700, color: "var(--primary-hover)" }}>{m.test_metrics.rmse}</td>
                      <td>{m.test_metrics.r2}</td>
                      <td>{dm.precision}</td>
                      <td>{dm.recall}</td>
                      <td><b>{dm.f1_score}</b></td>
                      <td>{dm.fp_false_alerts.toLocaleString()}</td>
                      <td>{dm.fn_missed_irrigation.toLocaleString()}</td>
                      <td>{(dm.onset_crossing_recall * 100).toFixed(2)}%</td>
                      <td>
                        <button
                          className={isSelected ? "btn-primary" : "btn-secondary"}
                          style={{ padding: "5px 10px", fontSize: "11.5px" }}
                          onClick={() => onUseModelOnDashboard(key)}
                        >
                          {isSelected ? "Active" : "Use"} <ArrowRight size={12} />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* 3. Phase 2: Multi-Horizon Performance (1h to 48h) */}
      {p2 && (
        <section className="card">
          <div className="card-head">
            <div>
              <h2 className="card-title">Multi-Horizon Forecast Performance (1h – 48h, N = 51,822)</h2>
              <p className="card-sub">
                Direct XGBoost uses 7 separate per-horizon models; LSTM and GRU each use a single shared 7-output model.
              </p>
            </div>
            <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
              <div className="segmented">
                <button className={`seg-btn ${p2Metric === "rmse" ? "active" : ""}`} onClick={() => setP2Metric("rmse")}>
                  RMSE (% VWC)
                </button>
                <button className={`seg-btn ${p2Metric === "r2" ? "active" : ""}`} onClick={() => setP2Metric("r2")}>
                  R²
                </button>
              </div>
              <div className="segmented">
                <button className={`seg-btn ${p2View === "chart" ? "active" : ""}`} onClick={() => setP2View("chart")}>
                  Chart
                </button>
                <button className={`seg-btn ${p2View === "table" ? "active" : ""}`} onClick={() => setP2View("table")}>
                  Table
                </button>
              </div>
            </div>
          </div>

          {p2View === "chart" ? (
            <div style={{ width: "100%", height: "300px" }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={p2ChartData} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 4" vertical={false} />
                  <XAxis dataKey="horizon" axisLine={false} tickLine={false} tick={{ fill: "#475569", fontSize: 12 }} />
                  <YAxis
                    width={48}
                    domain={["auto", "auto"]}
                    tickFormatter={(v) => (p2Metric === "r2" ? Number(v).toFixed(2) : `${Number(v).toFixed(1)}%`)}
                    axisLine={false}
                    tickLine={false}
                    tick={{ fill: "#64748b", fontSize: 11 }}
                  />
                  <Tooltip
                    content={({ active, payload, label }) => {
                      if (!active || !payload?.length) return null;
                      return (
                        <div className="chart-tooltip">
                          <div className="chart-tooltip-title">Horizon +{label}</div>
                          {payload.map((p: any) => (
                            <div key={p.dataKey} className="chart-tooltip-row">
                              <i className="legend-swatch" style={{ background: p.color, width: "7px", height: "7px" }} />
                              <span>{p.name}:</span>
                              <b>
                                {p2Metric === "r2"
                                  ? Number(p.value).toFixed(4)
                                  : `${Number(p.value).toFixed(4)}% VWC`}
                              </b>
                            </div>
                          ))}
                        </div>
                      );
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Line dataKey="LSTM" stroke="#24817a" strokeWidth={2.4} dot={{ r: 4 }} />
                  <Line dataKey="GRU" stroke="#2563eb" strokeWidth={2.4} dot={{ r: 4 }} />
                  <Line dataKey="XGBoost" stroke="#7c3aed" strokeWidth={2.2} dot={{ r: 4 }} />
                  <Line dataKey="Persistence" stroke="#d97706" strokeWidth={2} strokeDasharray="4 4" dot={{ r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    {p2.horizons.map((h: any) => (
                      <th key={h.label}>{h.label} ({p2Metric.toUpperCase()})</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {MODEL_KEYS.map(({ key }) => {
                    const m = p2.models[key];
                    return (
                      <tr key={key}>
                        <td><b>{m.display_name}</b></td>
                        {p2.horizons.map((h: any) => (
                          <td key={h.label}>{m.horizons[h.label]?.[p2Metric]}</td>
                        ))}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          <p className="card-sub" style={{ marginTop: "10px" }}>
            Note: The 12h Multi-Output LSTM RMSE spike (1.6663% test, +1.15% bias; 1.8850% val, +1.31% bias) is verified on both splits as under-converged joint 7-output bias rather than an indexing bug.
          </p>
        </section>
      )}

      {/* 4. Expandable Deep Research Details */}
      <div style={{ display: "grid", gap: "10px" }}>
        {/* Phase 3 Accordion */}
        {p3 && (
          <div className="accordion">
            <button className="accordion-trigger" onClick={() => toggleAccordion("p3")}>
              <span>Phase 3: Forecast-Window Decision Evaluation (Task A vs Task B, N = 52,014)</span>
              {openSection === "p3" ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
            </button>
            {openSection === "p3" && (
              <div className="accordion-body">
                <div className="table-wrap" style={{ marginTop: "10px" }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Approach</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1-Score</th>
                        <th>False Alerts (FP)</th>
                        <th>Missed Events (FN)</th>
                        <th>Onset Recall (N=11,152)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {["task_a_persistence", "task_a_lstm_scalar", "task_b_traj_gru", "task_b_traj_lstm"].map((k) => {
                        const a = p3.approaches[k];
                        const dm = a.window_decision_metrics;
                        return (
                          <tr key={k}>
                            <td><b>{a.label}</b></td>
                            <td>{dm.precision}</td>
                            <td>{dm.recall}</td>
                            <td style={{ fontWeight: 700, color: "var(--primary-hover)" }}>{dm.f1_score}</td>
                            <td>{dm.fp_false_alerts}</td>
                            <td>{dm.fn_missed_events.toLocaleString()}</td>
                            <td>{(dm.onset_crossing_recall * 100).toFixed(2)}%</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <p className="card-sub" style={{ marginTop: "10px" }}>
                  Positive window prevalence is <b>95.60%</b> (49,723 / 52,014; 38,571 already &lt; 18% at t=0), which elevates F1 across all models. Transient intra-day dips (11,213, relative to t+24h endpoint) and onset crossings (11,152, relative to t=0) use distinct definitions (overlap: 8,621). Ground truth uses 15-min minima while trajectories predict hourly steps.
                </p>
              </div>
            )}
          </div>
        )}

        {/* Phase 4 Accordion */}
        {p4 && (
          <div className="accordion">
            <button className="accordion-trigger" onClick={() => toggleAccordion("p4")}>
              <span>Phase 4: Oracle Future-Rainfall Conditioning Ablation (N = 12,029 Rain Events &gt; 2 mm)</span>
              {openSection === "p4" ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
            </button>
            {openSection === "p4" && (
              <div className="accordion-body">
                <div className="three-col-grid" style={{ marginTop: "12px" }}>
                  <div className="kpi-card">
                    <span className="kpi-label">All Test Windows (Oracle Rain)</span>
                    <div className="kpi-value" style={{ fontSize: "18px" }}>
                      {p4.test_ablation.overall_24h_with_future_rain.rmse}% <small>RMSE</small>
                    </div>
                    <span className="kpi-meta">R² {p4.test_ablation.overall_24h_with_future_rain.r2}</span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Rain &gt; 2 mm (With Oracle Rain)</span>
                    <div className="kpi-value" style={{ fontSize: "18px", color: "var(--primary-hover)" }}>
                      {p4.test_ablation.future_rain_24h_with_rain_covariate.rmse}% <small>RMSE</small>
                    </div>
                    <span className="kpi-meta">R² {p4.test_ablation.future_rain_24h_with_rain_covariate.r2} (−23.6% RMSE)</span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Rain &gt; 2 mm (Zero-Rain Baseline)</span>
                    <div className="kpi-value" style={{ fontSize: "18px" }}>
                      {p4.test_ablation.future_rain_24h_zero_rain_baseline.rmse}% <small>RMSE</small>
                    </div>
                    <span className="kpi-meta">R² {p4.test_ablation.future_rain_24h_zero_rain_baseline.r2}</span>
                  </div>
                </div>
                <p className="card-sub" style={{ marginTop: "10px" }}>
                  This ablation is an <b>oracle experiment</b> using observed future rainfall covariates unavailable at forecast issuance. Interactive 0 / 5 / 25 mm scenarios on the Dashboard are conditional what-if evaluations using a uniform +4h..+11h rainfall timing heuristic, not weather forecasts.
                </p>
              </div>
            )}
          </div>
        )}

        {/* Live Active Window Comparison Accordion */}
        <div className="accordion">
          <button className="accordion-trigger" onClick={() => toggleAccordion("live")}>
            <span>Live Model &amp; Horizon Outputs on Active Dashboard Input</span>
            {openSection === "live" ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {openSection === "live" && (
            <div className="accordion-body">
              <div className="two-col-grid" style={{ marginTop: "12px" }}>
                <div>
                  <h3 className="card-title" style={{ fontSize: "13px", marginBottom: "8px" }}>
                    Live 4-Model +24h Comparison
                  </h3>
                  {liveModelComparison ? (
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Model</th>
                          <th>+24h SM</th>
                          <th>Δ</th>
                          <th>Decision</th>
                        </tr>
                      </thead>
                      <tbody>
                        {liveModelComparison.models.map((m) => (
                          <tr key={m.model_id}>
                            <td><b>{m.display_name}</b></td>
                            <td>{m.predicted_sm_50cm.toFixed(2)}%</td>
                            <td>{m.predicted_change_24h >= 0 ? "+" : ""}{m.predicted_change_24h.toFixed(2)} pp</td>
                            <td>{m.irrigation_advisory.recommendation}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : (
                    <p className="card-sub">Run a prediction on the Dashboard to populate live comparison outputs.</p>
                  )}
                </div>

                <div>
                  <h3 className="card-title" style={{ fontSize: "13px", marginBottom: "8px" }}>
                    Live 7-Horizon Breakdown ({liveMultiHorizon ? (liveMultiHorizon.model_arch === "multi_output_lstm" ? "LSTM" : "GRU") : "LSTM/GRU only"})
                  </h3>
                  {liveMultiHorizon ? (
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Horizon</th>
                          <th>Predicted SM</th>
                          <th>Shift</th>
                          <th>Decision</th>
                        </tr>
                      </thead>
                      <tbody>
                        {liveMultiHorizon.horizons.map((h) => (
                          <tr key={h.horizon_label}>
                            <td><b>{h.horizon_label}</b></td>
                            <td>{h.predicted_sm_50cm.toFixed(2)}%</td>
                            <td>{h.predicted_change >= 0 ? "+" : ""}{h.predicted_change.toFixed(2)} pp</td>
                            <td>{h.irrigation_advisory.recommendation}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : (
                    <p className="card-sub">Select LSTM or GRU on the Dashboard and run a prediction to inspect live 1h–48h horizons.</p>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Methodological Disclosures Accordion */}
        <div className="accordion">
          <button className="accordion-trigger" onClick={() => toggleAccordion("notes")}>
            <span>Methodological Notes &amp; Audit Disclosures</span>
            {openSection === "notes" ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {openSection === "notes" && (
            <div className="accordion-body">
              <ul style={{ margin: "10px 0 0", paddingLeft: "18px", fontSize: "12px", color: "#475569", display: "grid", gap: "6px" }}>
                <li><b>Phase 1 Regimes:</b> Rainfall events (N=19,281) and rapid transitions (N=8,261) are non-disjoint and overlap on 3,681 test windows.</li>
                <li><b>Phase 1 Timings:</b> Recorded GRU training wall-clock time (27,714.45s) included host sleep/idle duration; single-sample vs batch latency benchmarks use asymmetric feature-extraction and warm-up scopes across RNNs and XGBoost.</li>
                <li><b>Phase 2 Multi-Horizon:</b> Direct XGBoost trains 7 separate models while LSTM and GRU share a single 7-output head.</li>
                <li><b>Scope:</b> All evaluations use chronological IISc Berambadi splits (2016–2022 excl. 2021 train, 2023 val, 2024–2025 test) with training-only scalers and no physical hardware actuation.</li>
              </ul>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
