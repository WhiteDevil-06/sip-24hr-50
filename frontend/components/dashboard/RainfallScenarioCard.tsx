"use client";

import { CloudRain } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { RainfallScenariosResponse } from "../../lib/api";
import { advisoryBadgeText } from "./IrrigationDecisionCard";

interface Props {
  busy: boolean;
  customFutureRain: number;
  onChangeCustomFutureRain: (v: number) => void;
  onRunCustomRain: () => void;
  rainfallScenarios: RainfallScenariosResponse | null;
  rainChartData: Record<string, any>[];
}

export default function RainfallScenarioCard({
  busy,
  customFutureRain,
  onChangeCustomFutureRain,
  onRunCustomRain,
  rainfallScenarios,
  rainChartData,
}: Props) {
  return (
    <section className="card" role="region" aria-label="Conditional future rainfall scenarios">
      <div className="card-head">
        <div>
          <h2 className="card-title" style={{ display: "flex", alignItems: "center", gap: "7px" }}>
            <CloudRain size={16} color="#2563eb" /> Conditional Future Rainfall Scenarios
          </h2>
          <p className="card-sub">
            What-if 24h trajectories under assumed future rainfall (0 mm, 5 mm, 25 mm, custom) via Rain-Conditioned GRU — not a weather forecast.
          </p>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
          <label style={{ fontSize: "12px", fontWeight: 600, color: "#334155" }}>
            Custom: <b className="tabular">{customFutureRain} mm</b>
          </label>
          <input
            type="range"
            aria-label="Custom future rainfall in millimeters"
            min="0"
            max="60"
            step="1"
            value={customFutureRain}
            onChange={(e) => onChangeCustomFutureRain(Number(e.target.value))}
            style={{ width: "120px", accentColor: "var(--primary)" }}
          />
          <button className="btn-secondary" onClick={onRunCustomRain} disabled={busy}>
            Evaluate Custom
          </button>
        </div>
      </div>

      {rainfallScenarios && (
        <div className="two-col-grid" style={{ alignItems: "center" }}>
          <div style={{ width: "100%", height: "240px" }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rainChartData} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 4" vertical={false} />
                <XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fill: "#64748b", fontSize: 11 }} />
                <YAxis
                  domain={["auto", "auto"]}
                  width={46}
                  tickFormatter={(v) => `${Number(v).toFixed(0)}%`}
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
                            <b>{Number(p.value).toFixed(2)}% VWC</b>
                          </div>
                        ))}
                      </div>
                    );
                  }}
                />
                <ReferenceLine y={18.0} stroke="#dc2626" strokeDasharray="4 4" />
                <Line dataKey="no_rain" name="0 mm" stroke="#d97706" strokeWidth={2} dot={false} />
                <Line dataKey="light_rain" name="5 mm" stroke="#2563eb" strokeWidth={2} dot={false} />
                <Line dataKey="heavy_rain" name="25 mm" stroke="#24817a" strokeWidth={2.5} dot={false} />
                <Line dataKey="custom_rain" name={`Custom (${customFutureRain} mm)`} stroke="#7c3aed" strokeWidth={2} strokeDasharray="4 3" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Scenario</th>
                  <th>24h Min</th>
                  <th>+24h End</th>
                  <th>Δ vs 0 mm</th>
                  <th>Decision</th>
                </tr>
              </thead>
              <tbody>
                {rainfallScenarios.scenarios.map((sc) => (
                  <tr key={sc.scenario_id}>
                    <td><b>{sc.label}</b></td>
                    <td>{sc.window_analysis.min_predicted_sm.toFixed(2)}%</td>
                    <td style={{ fontWeight: 700, color: "var(--primary-hover)" }}>{sc.window_analysis.end_predicted_sm.toFixed(2)}%</td>
                    <td>{sc.delta_end_vs_no_rain >= 0 ? "+" : ""}{sc.delta_end_vs_no_rain.toFixed(2)} pp</td>
                    <td>{advisoryBadgeText(sc.irrigation_advisory.recommendation)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
