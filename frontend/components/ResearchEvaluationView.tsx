"use client";

import { useState } from "react";
import { FlaskConical } from "lucide-react";

interface Props {
  benchmarks: Record<string, any> | null;
}

export default function ResearchEvaluationView({ benchmarks }: Props) {
  const [tab, setTab] = useState<"phase1" | "phase2" | "phase3" | "phase4">("phase1");

  const p1 = benchmarks?.phase1_model_comparison;
  const p2 = benchmarks?.phase2_multi_horizon;
  const p3 = benchmarks?.phase3_forecast_window;
  const p4 = benchmarks?.phase4_rainfall_scenarios;

  return (
    <div style={{ display: "grid", gap: "18px" }}>
      <article className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-title">
              <span className="panel-icon violet"><FlaskConical size={18} /></span>
              <h2>Empirical Research Benchmarks (Phases 1–4)</h2>
            </div>
            <p>Live empirical metrics loaded directly from verified held-out test evaluations (2024–2025, N ≈ 52,000 windows)</p>
          </div>
        </div>

        <div style={{ display: "flex", gap: "8px", marginTop: "14px", flexWrap: "wrap", borderBottom: "1px solid #edf1f7", paddingBottom: "10px" }}>
          <button className={`outline-btn ${tab === "phase1" ? "primary-btn" : ""}`} onClick={() => setTab("phase1")}>
            Phase 1: Model Comparison
          </button>
          <button className={`outline-btn ${tab === "phase2" ? "primary-btn" : ""}`} onClick={() => setTab("phase2")}>
            Phase 2: Multi-Horizon Matrix
          </button>
          <button className={`outline-btn ${tab === "phase3" ? "primary-btn" : ""}`} onClick={() => setTab("phase3")}>
            Phase 3: Window Crossing (Task A vs B)
          </button>
          <button className={`outline-btn ${tab === "phase4" ? "primary-btn" : ""}`} onClick={() => setTab("phase4")}>
            Phase 4: Rainfall Ablation
          </button>
        </div>

        {/* Phase 1 */}
        {tab === "phase1" && p1 && (
          <div style={{ marginTop: "14px", overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "11.5px", textAlign: "left" }}>
              <thead>
                <tr style={{ background: "#f7f9fc", borderBottom: "1px solid #edf1f7", color: "#77879e" }}>
                  <th style={{ padding: "9px" }}>Model</th>
                  <th style={{ padding: "9px" }}>MAE (% VWC)</th>
                  <th style={{ padding: "9px" }}>RMSE (% VWC)</th>
                  <th style={{ padding: "9px" }}>R²</th>
                  <th style={{ padding: "9px" }}>Precision</th>
                  <th style={{ padding: "9px" }}>Recall</th>
                  <th style={{ padding: "9px" }}>F1-Score</th>
                  <th style={{ padding: "9px" }}>Onset Crossing Recall</th>
                  <th style={{ padding: "9px" }}>Single Latency</th>
                </tr>
              </thead>
              <tbody>
                {["persistence", "lstm", "gru", "xgboost"].map((k) => {
                  const m = p1.models[k];
                  return (
                    <tr key={k} style={{ borderBottom: "1px solid #edf1f7" }}>
                      <td style={{ padding: "9px", fontWeight: 700 }}>{m.display_name}</td>
                      <td style={{ padding: "9px" }}>{m.test_metrics.mae}</td>
                      <td style={{ padding: "9px", fontWeight: 700, color: "#1e685c" }}>{m.test_metrics.rmse}</td>
                      <td style={{ padding: "9px" }}>{m.test_metrics.r2}</td>
                      <td style={{ padding: "9px" }}>{m.decision_metrics.precision}</td>
                      <td style={{ padding: "9px" }}>{m.decision_metrics.recall}</td>
                      <td style={{ padding: "9px", fontWeight: 700 }}>{m.decision_metrics.f1_score}</td>
                      <td style={{ padding: "9px" }}>{(m.decision_metrics.onset_crossing_recall * 100).toFixed(2)}%</td>
                      <td style={{ padding: "9px" }}>{m.single_infer_latency_ms} ms</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p style={{ marginTop: "10px", fontSize: "11px", color: "#64748b" }}>
              * Multivariate LSTM leads overall RMSE (1.2798%), R² (0.8623), and F1 (0.9392). Multivariate GRU excels at catching new onset crossings (89.17% recall). Direct XGBoost is fastest for batch scoring (56 ms for 52k samples).
            </p>
          </div>
        )}

        {/* Phase 2 */}
        {tab === "phase2" && p2 && (
          <div style={{ marginTop: "14px", overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "11.5px", textAlign: "left" }}>
              <thead>
                <tr style={{ background: "#f7f9fc", borderBottom: "1px solid #edf1f7", color: "#77879e" }}>
                  <th style={{ padding: "9px" }}>Model</th>
                  {p2.horizons.map((h: any) => (
                    <th key={h.label} style={{ padding: "9px" }}>{h.label} RMSE (R²)</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {["persistence", "lstm", "gru", "xgboost"].map((k) => {
                  const m = p2.models[k];
                  return (
                    <tr key={k} style={{ borderBottom: "1px solid #edf1f7" }}>
                      <td style={{ padding: "9px", fontWeight: 700 }}>{m.display_name}</td>
                      {p2.horizons.map((h: any) => {
                        const hm = m.horizons[h.label];
                        return (
                          <td key={h.label} style={{ padding: "9px" }}>
                            <b>{hm.rmse}</b> <span style={{ color: "#7f90a8" }}>({hm.r2})</span>
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p style={{ marginTop: "10px", fontSize: "11px", color: "#64748b" }}>
              * Direct XGBoost leads short horizons (1h–12h), while Multi-Output GRU leads 15h–48h (1.1873% at 15h, 1.2689% at 24h). 15h–24h balances forecast accuracy with farm irrigation preparation time.
            </p>
          </div>
        )}

        {/* Phase 3 */}
        {tab === "phase3" && p3 && (
          <div style={{ marginTop: "14px", overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "11.5px", textAlign: "left" }}>
              <thead>
                <tr style={{ background: "#f7f9fc", borderBottom: "1px solid #edf1f7", color: "#77879e" }}>
                  <th style={{ padding: "9px" }}>Approach</th>
                  <th style={{ padding: "9px" }}>Precision</th>
                  <th style={{ padding: "9px" }}>Recall</th>
                  <th style={{ padding: "9px" }}>F1-Score</th>
                  <th style={{ padding: "9px" }}>Missed Events (FN)</th>
                  <th style={{ padding: "9px" }}>False Alerts (FP)</th>
                  <th style={{ padding: "9px" }}>Onset Crossing Recall</th>
                </tr>
              </thead>
              <tbody>
                {["task_a_persistence", "task_a_lstm_scalar", "task_b_traj_gru", "task_b_traj_lstm"].map((k) => {
                  const a = p3.approaches[k];
                  const dm = a.window_decision_metrics;
                  return (
                    <tr key={k} style={{ borderBottom: "1px solid #edf1f7" }}>
                      <td style={{ padding: "9px", fontWeight: 700 }}>{a.label}</td>
                      <td style={{ padding: "9px" }}>{dm.precision}</td>
                      <td style={{ padding: "9px" }}>{dm.recall}</td>
                      <td style={{ padding: "9px", fontWeight: 700, color: "#1e685c" }}>{dm.f1_score}</td>
                      <td style={{ padding: "9px" }}>{dm.fn_missed_events}</td>
                      <td style={{ padding: "9px" }}>{dm.fp_false_alerts}</td>
                      <td style={{ padding: "9px" }}>{(dm.onset_crossing_recall * 100).toFixed(2)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p style={{ marginTop: "10px", fontSize: "11px", color: "#64748b" }}>
              * Among {p3.test_windows.toLocaleString()} test windows, {p3.transient_intraday_dips.toLocaleString()} dipped below 18% intra-day before recovering at +24h. Task B trajectory detection cut missed events by 55% (11,092 → 4,978).
            </p>
          </div>
        )}

        {/* Phase 4 */}
        {tab === "phase4" && p4 && (
          <div style={{ marginTop: "14px" }}>
            <div className="metrics three">
              <div className="metric">
                <small>OVERALL (WITH RAIN COVARIATE)</small>
                <p>24h Endpoint RMSE / R²</p>
                <strong>{p4.test_ablation.overall_24h_with_future_rain.rmse}% <i>(R² {p4.test_ablation.overall_24h_with_future_rain.r2})</i></strong>
              </div>
              <div className="metric">
                <small>RAIN EVENTS (N={p4.test_ablation.future_rain_events_count.toLocaleString()})</small>
                <p>With Future Rain Covariate</p>
                <strong>{p4.test_ablation.future_rain_24h_with_rain_covariate.rmse}% <i>(R² {p4.test_ablation.future_rain_24h_with_rain_covariate.r2})</i></strong>
              </div>
              <div className="metric">
                <small>RAIN EVENTS ZERO-RAIN BASELINE</small>
                <p>Without Future Rain Assumption</p>
                <strong>{p4.test_ablation.future_rain_24h_zero_rain_baseline.rmse}% <i>(R² {p4.test_ablation.future_rain_24h_zero_rain_baseline.r2})</i></strong>
              </div>
            </div>
            <p style={{ marginTop: "10px", fontSize: "11px", color: "#64748b" }}>
              * Conditioning on future hourly rainfall reduced rain-event RMSE by 23.6% (2.2967% → 1.7539%), confirming physically consistent infiltration sensitivity.
            </p>
          </div>
        )}
      </article>
    </div>
  );
}
