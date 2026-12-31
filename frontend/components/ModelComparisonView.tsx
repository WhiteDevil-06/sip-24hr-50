"use client";

import { useMemo, useState } from "react";
import { ArrowRight } from "lucide-react";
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
import type { ModelChoice } from "./types";

import type { DecisionMetrics, ResearchBenchmarks } from "../lib/api";

interface Props {
  benchmarks: ResearchBenchmarks | null;
  activeModel: ModelChoice;
  onUseModelOnDashboard: (model: ModelChoice) => void;
}

const MODEL_KEYS: { key: ModelChoice; short: string; color: string }[] = [
  { key: "lstm", short: "LSTM", color: "#24817a" },
  { key: "gru", short: "GRU", color: "#2563eb" },
  { key: "xgboost", short: "XGBoost", color: "#7c3aed" },
  { key: "persistence", short: "Persistence", color: "#d97706" },
];

const METRIC_DEFINITIONS: { term: string; text: string }[] = [
  { term: "MAE", text: "Average absolute prediction error (% VWC)." },
  { term: "RMSE", text: "Error metric that penalises larger mistakes more heavily (% VWC)." },
  { term: "R²", text: "Measures how well predictions explain variation in observed values." },
  { term: "Precision", text: "How often predicted irrigation alerts (< 18% VWC) are correct." },
  { term: "Recall", text: "How many actual deficit events are detected by the model." },
  { term: "F1-score", text: "Balance between precision and recall." },
  { term: "False Positive", text: "An unnecessary irrigation alert when moisture stayed ≥ 18% VWC." },
  { term: "False Negative", text: "A deficit event (< 18% VWC) missed by the model." },
  { term: "Onset Recall", text: "How often newly developing deficit events (starting ≥ 18%, crossing < 18%) are detected." },
  { term: "Balanced Accuracy", text: "Average of the recall for both classes." },
];

function computeBalancedAccuracy(dm: DecisionMetrics): number | null {
  if (!dm) return null;
  const tp = Number(dm.tp);
  const fn = Number(dm.fn_missed_events ?? dm.fn_missed_irrigation);
  const tn = Number(dm.tn);
  const fp = Number(dm.fp_false_alerts);
  if ([tp, fn, tn, fp].some((v) => !Number.isFinite(v))) return null;
  const tpr = tp + fn > 0 ? tp / (tp + fn) : 0;
  const tnr = tn + fp > 0 ? tn / (tn + fp) : 0;
  return (tpr + tnr) / 2;
}

export default function ModelComparisonView({
  benchmarks,
  activeModel,
  onUseModelOnDashboard,
}: Props) {
  const [chartMetric, setChartMetric] = useState<"error" | "r2" | "decision">("error");
  const [mhMetric, setMhMetric] = useState<"rmse" | "r2">("rmse");
  const [mhView, setMhView] = useState<"chart" | "table">("chart");

  const bench24h = benchmarks?.phase1_model_comparison;
  const benchMulti = benchmarks?.phase2_multi_horizon;
  const benchDecision = benchmarks?.phase3_forecast_window;

  const barData = useMemo(() => {
    if (!bench24h?.models) return [];
    return MODEL_KEYS.map(({ key, short }) => {
      const m = bench24h.models[key];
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
  }, [bench24h]);

  const multiHorizonChartData = useMemo(() => {
    if (!benchMulti?.horizons || !benchMulti?.models) return [];
    return benchMulti.horizons.map((h) => ({
      horizon: h.label,
      LSTM: benchMulti.models.lstm.horizons[h.label]?.[mhMetric],
      GRU: benchMulti.models.gru.horizons[h.label]?.[mhMetric],
      XGBoost: benchMulti.models.xgboost.horizons[h.label]?.[mhMetric],
      Persistence: benchMulti.models.persistence.horizons[h.label]?.[mhMetric],
    }));
  }, [benchMulti, mhMetric]);

  if (!bench24h || !benchMulti || !benchDecision) {
    return (
      <div className="card">
        <p className="card-sub">Loading verified held-out benchmark results (IISc Berambadi 2024–2025 test set)...</p>
      </div>
    );
  }

  return (
    <>
      {/* Section A — Model Overview */}
      <section className="card" role="region" aria-label="Model overview">
        <div className="card-head">
          <div>
            <h2 className="card-title">Model Overview</h2>
            <p className="card-sub">
              Archived 2024–2025 evaluation on {bench24h.dataset.test_windows.toLocaleString("en-US")} overlapping windows. The original analysis filled missing rainfall. See the separate complete-observation evaluation in the project validation report.
            </p>
          </div>
        </div>

        <div className="four-col-grid">
          <div className="kpi-card">
            <span className="kpi-label">Multivariate LSTM</span>
            <div className="kpi-value" style={{ fontSize: "15.5px", color: "var(--primary-hover)" }}>
              Overall Accuracy &amp; Rain Events
            </div>
            <p style={{ margin: "6px 0 0", fontSize: "12px", color: "#475569", lineHeight: 1.45 }}>
              <b>Model:</b> 2-layer recurrent sequence network ({bench24h.models.lstm.param_count?.toLocaleString("en-US")} params).
              <br />
              <b>Strength:</b> Lowest 24h overall RMSE ({bench24h.models.lstm.test_metrics.rmse.toFixed(4)}%) and strongest rainfall-event RMSE ({bench24h.models.lstm.regime_metrics.rainfall_events.rmse.toFixed(4)}%).
              <br />
              <b>Trade-off:</b> Higher steady-dry MAE than Persistence and higher error at +12h in the multi-horizon evaluation.
            </p>
          </div>

          <div className="kpi-card">
            <span className="kpi-label">Multivariate GRU</span>
            <div className="kpi-value" style={{ fontSize: "15.5px", color: "#2563eb" }}>
              Onset Detection &amp; Longer Horizons
            </div>
            <p style={{ margin: "6px 0 0", fontSize: "12px", color: "#475569", lineHeight: 1.45 }}>
              <b>Model:</b> Compact 2-layer gated recurrent network.
              <br />
              <b>Strength:</b> Highest 24h onset crossing recall ({(bench24h.models.gru.decision_metrics.onset_crossing_recall * 100).toFixed(2)}%) and leads longer multi-horizon forecasts (15h–48h).
              <br />
              <b>Trade-off:</b> Slightly higher overall 24h RMSE ({bench24h.models.gru.test_metrics.rmse.toFixed(4)}%) and more false alerts than LSTM.
            </p>
          </div>

          <div className="kpi-card">
            <span className="kpi-label">XGBoost</span>
            <div className="kpi-value" style={{ fontSize: "15.5px", color: "#7c3aed" }}>
              Short Horizons &amp; Rapid Shifts
            </div>
            <p style={{ margin: "6px 0 0", fontSize: "12px", color: "#475569", lineHeight: 1.45 }}>
              <b>Model:</b> Gradient-boosted trees on lag and hydrological summary features.
              <br />
              <b>Strength:</b> Leads short horizons (1h–12h) and rapid-transition RMSE ({bench24h.models.xgboost.regime_metrics.rapid_transitions.rmse.toFixed(4)}%).
              <br />
              <b>Trade-off:</b> Requires 7 separate horizon models and lacks a continuous hourly trajectory decoder.
            </p>
          </div>

          <div className="kpi-card">
            <span className="kpi-label">Naïve Persistence</span>
            <div className="kpi-value" style={{ fontSize: "15.5px", color: "#d97706" }}>
              Steady-Dry Reference Baseline
            </div>
            <p style={{ margin: "6px 0 0", fontSize: "12px", color: "#475569", lineHeight: 1.45 }}>
              <b>Model:</b> Zero-parameter baseline assuming future moisture equals current moisture (y_hat = y_t).
              <br />
              <b>Strength:</b> Lowest steady-dry RMSE ({bench24h.models.persistence.regime_metrics.steady_dry.rmse.toFixed(4)}%) when soil moisture changes slowly.
              <br />
              <b>Trade-off:</b> 0.00% onset crossing recall — cannot anticipate newly developing drying events.
            </p>
          </div>
        </div>
      </section>

      {/* Section B — Performance Comparison */}
      {bench24h && (
        <section className="card" role="region" aria-label="Performance comparison">
          <div className="card-head">
            <div>
              <h2 className="card-title">Performance Comparison (24-Hour Forecast, N = {bench24h.dataset.test_windows.toLocaleString("en-US")})</h2>
              <p className="card-sub">
                Held-out forecast accuracy and irrigation-threshold classification (&lt; 18.0% VWC MAD trigger).
              </p>
            </div>
            <div className="segmented" role="group" aria-label="Performance chart metric">
              <button
                type="button"
                aria-pressed={chartMetric === "error"}
                className={`seg-btn ${chartMetric === "error" ? "active" : ""}`}
                onClick={() => setChartMetric("error")}
              >
                MAE / RMSE
              </button>
              <button
                type="button"
                aria-pressed={chartMetric === "r2"}
                className={`seg-btn ${chartMetric === "r2" ? "active" : ""}`}
                onClick={() => setChartMetric("r2")}
              >
                R²
              </button>
              <button
                type="button"
                aria-pressed={chartMetric === "decision"}
                className={`seg-btn ${chartMetric === "decision" ? "active" : ""}`}
                onClick={() => setChartMetric("decision")}
              >
                Decision (%)
              </button>
            </div>
          </div>

          <div style={{ width: "100%", height: "240px", marginBottom: "16px" }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart key={chartMetric} data={barData} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 4" vertical={false} />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: "#475569", fontSize: 12 }} />
                <YAxis
                  width={48}
                  domain={chartMetric === "r2" ? [0.75, 0.9] : chartMetric === "decision" ? [0, 100] : [0, "auto"]}
                  tickFormatter={(v) =>
                    chartMetric === "r2"
                      ? Number(v).toFixed(2)
                      : chartMetric === "decision"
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
                        {payload.map((p) => (
                          <div key={String(p.dataKey)} className="chart-tooltip-row">
                            <i className="legend-swatch" style={{ background: p.color, width: "7px", height: "7px" }} />
                            <span>{p.name}:</span>
                            <b>
                              {chartMetric === "r2"
                                ? Number(p.value).toFixed(4)
                                : chartMetric === "decision"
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
                {chartMetric === "error" && (
                  <Bar dataKey="MAE" name="MAE (% VWC)" fill="#64748b" radius={[4, 4, 0, 0]} />
                )}
                {chartMetric === "error" && (
                  <Bar dataKey="RMSE" name="RMSE (% VWC)" fill="#24817a" radius={[4, 4, 0, 0]} />
                )}
                {chartMetric === "r2" && (
                  <Bar dataKey="R2" name="R² Score" fill="#2563eb" radius={[4, 4, 0, 0]} />
                )}
                {chartMetric === "decision" && (
                  <Bar dataKey="Precision" name="Precision (%)" fill="#64748b" radius={[4, 4, 0, 0]} />
                )}
                {chartMetric === "decision" && (
                  <Bar dataKey="Recall" name="Recall (%)" fill="#24817a" radius={[4, 4, 0, 0]} />
                )}
                {chartMetric === "decision" && (
                  <Bar dataKey="F1" name="F1 (%)" fill="#2563eb" radius={[4, 4, 0, 0]} />
                )}
                {chartMetric === "decision" && (
                  <Bar dataKey="OnsetRecall" name="Onset Recall (%)" fill="#d97706" radius={[4, 4, 0, 0]} />
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="table-wrap">
            <table className="data-table compact">
              <thead>
                <tr>
                  <th rowSpan={2}>Model</th>
                  <th colSpan={3} className="th-group">Forecast Accuracy (% VWC)</th>
                  <th colSpan={6} className="th-group">Irrigation Decision (&lt; 18.0% VWC)</th>
                  <th rowSpan={2}>Run</th>
                </tr>
                <tr>
                  <th>MAE</th>
                  <th>RMSE</th>
                  <th>R²</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1-score</th>
                  <th>FP</th>
                  <th>FN</th>
                  <th>Onset Recall</th>
                </tr>
              </thead>
              <tbody>
                {MODEL_KEYS.map(({ key }) => {
                  const m = bench24h.models[key];
                  const dm = m.decision_metrics;
                  const isSelected = activeModel === key;
                  return (
                    <tr key={key} style={isSelected ? { background: "var(--primary-soft)" } : undefined}>
                      <td><b>{m.display_name}</b></td>
                      <td>{m.test_metrics.mae.toFixed(4)}</td>
                      <td style={{ fontWeight: 700, color: "var(--primary-hover)" }}>{m.test_metrics.rmse.toFixed(4)}</td>
                      <td>{m.test_metrics.r2.toFixed(4)}</td>
                      <td>{dm.precision.toFixed(4)}</td>
                      <td>{dm.recall.toFixed(4)}</td>
                      <td><b>{dm.f1_score.toFixed(4)}</b></td>
                      <td>{dm.fp_false_alerts.toLocaleString()}</td>
                      <td>{dm.fn_missed_irrigation.toLocaleString()}</td>
                      <td>{(dm.onset_crossing_recall * 100).toFixed(2)}%</td>
                      <td>
                        <button
                          type="button"
                          className={isSelected ? "btn-primary" : "btn-secondary"}
                          style={{ padding: "4px 8px", fontSize: "11px", whiteSpace: "nowrap" }}
                          onClick={() => onUseModelOnDashboard(key)}
                        >
                          {isSelected ? "Active" : "Run"} <ArrowRight size={11} />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="metric-glossary" aria-label="Metric definitions">
            {METRIC_DEFINITIONS.map((def) => (
              <div key={def.term} className="metric-def-item">
                <b>{def.term}:</b> {def.text}
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Section C — Multi-Horizon Forecast Performance */}
      {benchMulti && (
        <section className="card" role="region" aria-label="Multi-horizon forecast performance">
          <div className="card-head">
            <div>
              <h2 className="card-title">Multi-Horizon Forecast Performance (1h – 48h, N = {benchMulti.dataset.test_windows.toLocaleString("en-US")})</h2>
              <p className="card-sub">
                <b>Architecture note:</b> Multi-Output LSTM and GRU each train a <b>single shared 7-output model</b>, whereas Direct XGBoost trains <b>7 separate horizon-specific models</b> (one per lead time).
              </p>
            </div>
            <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
              <div className="segmented" role="group" aria-label="Multi-horizon metric">
                <button
                  type="button"
                  aria-pressed={mhMetric === "rmse"}
                  className={`seg-btn ${mhMetric === "rmse" ? "active" : ""}`}
                  onClick={() => setMhMetric("rmse")}
                >
                  RMSE (% VWC)
                </button>
                <button
                  type="button"
                  aria-pressed={mhMetric === "r2"}
                  className={`seg-btn ${mhMetric === "r2" ? "active" : ""}`}
                  onClick={() => setMhMetric("r2")}
                >
                  R²
                </button>
              </div>
              <div className="segmented" role="group" aria-label="Multi-horizon view">
                <button
                  type="button"
                  aria-pressed={mhView === "chart"}
                  className={`seg-btn ${mhView === "chart" ? "active" : ""}`}
                  onClick={() => setMhView("chart")}
                >
                  Chart
                </button>
                <button
                  type="button"
                  aria-pressed={mhView === "table"}
                  className={`seg-btn ${mhView === "table" ? "active" : ""}`}
                  onClick={() => setMhView("table")}
                >
                  Table
                </button>
              </div>
            </div>
          </div>

          {mhView === "chart" ? (
            <div style={{ width: "100%", height: "300px" }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={multiHorizonChartData} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 4" vertical={false} />
                  <XAxis dataKey="horizon" axisLine={false} tickLine={false} tick={{ fill: "#475569", fontSize: 12 }} />
                  <YAxis
                    width={48}
                    domain={["auto", "auto"]}
                    tickFormatter={(v) => (mhMetric === "r2" ? Number(v).toFixed(2) : `${Number(v).toFixed(1)}%`)}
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
                          {payload.map((p) => (
                            <div key={String(p.dataKey)} className="chart-tooltip-row">
                              <i className="legend-swatch" style={{ background: p.color, width: "7px", height: "7px" }} />
                              <span>{p.name}:</span>
                              <b>
                                {mhMetric === "r2"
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
                  <Line dataKey="LSTM" name="Multi-Output LSTM (1 model)" stroke="#24817a" strokeWidth={2.4} dot={{ r: 4 }} />
                  <Line dataKey="GRU" name="Multi-Output GRU (1 model)" stroke="#2563eb" strokeWidth={2.4} dot={{ r: 4 }} />
                  <Line dataKey="XGBoost" name="Direct XGBoost (7 models)" stroke="#7c3aed" strokeWidth={2.2} dot={{ r: 4 }} />
                  <Line dataKey="Persistence" name="Naïve Persistence" stroke="#d97706" strokeWidth={2} strokeDasharray="4 4" dot={{ r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table compact">
                <thead>
                  <tr>
                    <th>Model</th>
                    {benchMulti.horizons.map((h) => (
                      <th key={h.label}>{h.label} ({mhMetric.toUpperCase()})</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {MODEL_KEYS.map(({ key }) => {
                    const m = benchMulti.models[key];
                    return (
                      <tr key={key}>
                        <td><b>{m.display_name}</b></td>
                        {benchMulti.horizons.map((h) => {
                          const v = m.horizons[h.label]?.[mhMetric];
                          return <td key={h.label}>{typeof v === "number" ? v.toFixed(4) : "—"}</td>;
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          <p className="card-sub" style={{ marginTop: "10px" }}>
            Direct XGBoost achieved the lowest RMSE at 1–12 hours. The multi-output GRU led at 15–48 hours. The dashboard uses the separately trained scalar model for the 24-hour summary.
          </p>
        </section>
      )}

      {/* Section D — Irrigation Decision Performance */}
      {benchDecision && (
        <section className="card" role="region" aria-label="Irrigation decision performance">
          <div className="card-head">
            <div>
              <h2 className="card-title">Irrigation Decision Performance: Endpoint vs. Forecast Window</h2>
              <p className="card-sub">
                Compares <b>Scalar Endpoint Prediction</b> (checking only whether moisture at +24h is &lt; 18% VWC) against <b>Forecast-Window Trajectory Prediction</b> (hourly predictions checked against 15-minute observations below 18% VWC, N = {benchDecision.test_windows.toLocaleString("en-US")}).
              </p>
            </div>
          </div>

          <div className="table-wrap">
            <table className="data-table compact">
              <thead>
                <tr>
                  <th>Decision Formulation</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1-score</th>
                  <th>Balanced Acc.</th>
                  <th>FP</th>
                  <th>FN</th>
                  <th>
                    {(() => {
                      const total = Object.values(benchDecision.approaches)
                        .map((a) => a?.window_decision_metrics?.onset_crossings_total)
                        .find((n): n is number => typeof n === "number");
                      return total !== undefined
                        ? `Onset Recall (N=${total.toLocaleString("en-US")})`
                        : "Onset Recall";
                    })()}
                  </th>
                </tr>
              </thead>
              <tbody>
                {[
                  { key: "task_a_persistence", display: "Scalar Endpoint — Persistence (y_t < 18%)" },
                  { key: "task_a_lstm_scalar", display: "Scalar Endpoint — 24h LSTM (y_hat_24h < 18%)" },
                  { key: "task_b_traj_gru", display: "Forecast Window — 24h Trajectory GRU (min < 18%)" },
                  { key: "task_b_traj_lstm", display: "Forecast Window — 24h Trajectory LSTM (min < 18%)" },
                ].map(({ key, display }) => {
                  const a = benchDecision.approaches[key];
                  if (!a) return null;
                  const dm = a.window_decision_metrics;
                  const balAcc = computeBalancedAccuracy(dm);
                  return (
                    <tr key={key}>
                      <td><b>{display}</b></td>
                      <td>{dm.precision.toFixed(4)}</td>
                      <td>{dm.recall.toFixed(4)}</td>
                      <td style={{ fontWeight: 700, color: "var(--primary-hover)" }}>{dm.f1_score.toFixed(4)}</td>
                      <td>{balAcc !== null ? balAcc.toFixed(4) : "—"}</td>
                      <td>{dm.fp_false_alerts.toLocaleString()}</td>
                      <td>{dm.fn_missed_events.toLocaleString()}</td>
                      <td>{(dm.onset_crossing_recall * 100).toFixed(2)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="notice info" style={{ marginTop: "12px" }}>
            <span>
              <b>Interpretation</b> · {(100 * benchDecision.true_window_crossings / benchDecision.test_windows).toFixed(2)}% of windows have a below-threshold observation.
              Always alerting would score {(2 * benchDecision.true_window_crossings / (benchDecision.test_windows + benchDecision.true_window_crossings)).toFixed(4)} F1.
              Compare onset recall and false alarms as well. Hourly predictions can miss dips between hours.
            </span>
          </div>
        </section>
      )}
    </>
  );
}
