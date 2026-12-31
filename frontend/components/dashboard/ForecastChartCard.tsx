"use client";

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
import type { HistoricalSampleDetail } from "../../lib/api";
import { HORIZON_DISPLAY_LABEL, type HorizonChoice, type ModelChoice } from "../types";
import { modelLabel } from "./DashboardControlBar";

function timeLabel(hour: number) {
  return hour === 0 ? "Now" : (hour > 0 ? "+" : "") + hour + "h";
}

interface Props {
  chartData: Record<string, number | null>[];
  yDomain: [number, number];
  executedModel: ModelChoice;
  selectedHorizon: HorizonChoice;
  executedSupportsTrajectory: boolean;
  activeHistoricalDetail: HistoricalSampleDetail | null;
  predictedSM: number | null;
  isCompatible: boolean;
}

export default function ForecastChartCard({
  chartData,
  yDomain,
  executedModel,
  selectedHorizon,
  executedSupportsTrajectory,
  activeHistoricalDetail,
  predictedSM,
  isCompatible,
}: Props) {
  const isXgb = executedModel === "xgboost";
  const isPersistence = executedModel === "persistence";

  return (
    <div className="result-subpanel" role="region" aria-label="Soil moisture forecast chart">
      <div className="card-head">
        <div>
          <h3 className="card-title">Soil Moisture Forecast Chart (SM_50cm)</h3>
          <p className="card-sub">
            {executedSupportsTrajectory
              ? `Observed 24h history + 24h ${modelLabel(executedModel)} trajectory${selectedHorizon === "48h" ? " & +48h endpoint" : ""} vs Naïve Persistence`
              : isXgb
              ? `Observed 24h history + discrete direct-horizon XGBoost endpoints (no hourly interpolation) vs Naïve Persistence`
              : `Observed 24h history + Naïve Persistence constant forecast (y_hat = current observed moisture)`}
          </p>
        </div>
        <span className="status-pill" style={{ fontSize: "11px" }}>
          {modelLabel(executedModel)} · {HORIZON_DISPLAY_LABEL[selectedHorizon]}
        </span>
      </div>

      <div className="chart-legend">
        <span className="legend-item">
          <i className="legend-swatch" style={{ background: "#64748b" }} /> Observed (50 cm)
        </span>
        {!isPersistence && (
          <span className="legend-item">
            <i className="legend-swatch" style={{ background: "#24817a" }} />
            {executedSupportsTrajectory
              ? `24h Trajectory (${modelLabel(executedModel)})`
              : `Horizon Endpoints (${modelLabel(executedModel)})`}
          </span>
        )}
        {selectedHorizon === "48h" && !isPersistence && (
          <span className="legend-item">
            <i className="legend-swatch" style={{ background: "#0f766e" }} /> +48h Endpoint
          </span>
        )}
        <span className="legend-item">
          <i className="legend-swatch" style={{ background: "#d97706" }} /> Naïve Persistence
        </span>
        {selectedHorizon === "24h" && activeHistoricalDetail && (
          <span className="legend-item">
            <i className="legend-swatch" style={{ background: "#16a34a" }} /> Actual Ground Truth (+24h)
          </span>
        )}
      </div>

      <div style={{ width: "100%", height: "320px", minWidth: 0 }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 22, right: 24, left: 0, bottom: 4 }}>
            <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 4" vertical={false} />
            <XAxis type="number" dataKey="hour" domain={[-24, selectedHorizon === "48h" ? 48 : 24]}
              ticks={selectedHorizon === "48h" ? [-24, -12, 0, 12, 24, 36, 48] : [-24, -12, 0, 12, 24]}
              tickFormatter={timeLabel} axisLine={false} tickLine={false} tick={{ fill: "#64748b", fontSize: 11 }} />
            <YAxis
              domain={yDomain}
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
                    <div className="chart-tooltip-title">{timeLabel(Number(label))}</div>
                    {payload.map((p) => (
                      <div key={String(p.dataKey)} className="chart-tooltip-row">
                        <i className="legend-swatch" style={{ background: p.color, width: "7px", height: "7px" }} />
                        <span>{p.name}:</span>
                        <b>{Number(p.value).toFixed(2)}% VWC</b>
                      </div>
                    ))}
                  </div>
                );
              }}
            />
            <ReferenceLine
              y={18.0}
              stroke="#dc2626"
              strokeDasharray="4 4"
              label={{ value: "18% MAD", position: "insideTopRight", fill: "#dc2626", fontSize: 10 }}
            />
            {selectedHorizon !== "48h" && (
              <ReferenceLine
                x={parseInt(selectedHorizon, 10)}
                stroke="#24817a"
                strokeDasharray="3 3"
                label={{ value: `+${selectedHorizon}`, position: "top", fill: "#1b635e", fontSize: 10 }}
              />
            )}
            {selectedHorizon === "48h" && (
              <ReferenceLine
                x={48}
                stroke="#94a3b8"
                strokeDasharray="2 3"
                label={{ value: "+48h", position: "top", fill: "#64748b", fontSize: 10 }}
              />
            )}
            <Line
              dataKey="observed50"
              name="Observed (50 cm)"
              stroke="#64748b"
              strokeWidth={2.2}
              dot={false}
              connectNulls={false}
              isAnimationActive={false}
            />
            {executedSupportsTrajectory && (
              <Line
                dataKey="trajectoryPred"
                name={`24h Trajectory (${modelLabel(executedModel)})`}
                stroke="#24817a"
                strokeWidth={2.6}
                dot={false}
                connectNulls={false}
                isAnimationActive={false}
              />
            )}
            {!isPersistence && (
              <Line
                dataKey="scalarEndpoint"
                name={`${modelLabel(executedModel)} Endpoint`}
                stroke="#0f766e"
                strokeWidth={0}
                dot={{ r: 5, fill: "#0f766e", stroke: "#ffffff", strokeWidth: 2 }}
                connectNulls={false}
                isAnimationActive={false}
              />
            )}
            <Line
              dataKey="persistence"
              name="Naïve Persistence"
              stroke="#d97706"
              strokeWidth={1.8}
              strokeDasharray="4 4"
              dot={false}
              connectNulls={false}
              isAnimationActive={false}
            />
            {selectedHorizon === "24h" && activeHistoricalDetail && (
              <Line
                dataKey="actualGroundTruth"
                name="Actual Ground Truth (+24h)"
                stroke="#16a34a"
                strokeWidth={0}
                dot={{ r: 6, fill: "#16a34a", stroke: "#ffffff", strokeWidth: 2 }}
                connectNulls={false}
                isAnimationActive={false}
              />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>

      {activeHistoricalDetail && predictedSM !== null && isCompatible && (
        selectedHorizon === "24h" ? (
          <div
            className="notice success tabular"
            style={{ marginTop: "12px", justifyContent: "space-between", flexWrap: "wrap", alignItems: "center" }}
          >
            <span>
              <b>Retrospective Ground Truth ({activeHistoricalDetail.id}):</b> Target at {activeHistoricalDetail.target_timestamp.replace("T", " ").slice(0, 16)}
            </span>
            <span style={{ display: "flex", gap: "16px", flexWrap: "wrap" }}>
              <span>Actual: <b>{activeHistoricalDetail.actual_future_sm_50cm.toFixed(2)}%</b></span>
              <span>24h scalar forecast: <b>{predictedSM.toFixed(2)}%</b></span>
              <span>|Error|: <b>{Math.abs(activeHistoricalDetail.actual_future_sm_50cm - predictedSM).toFixed(2)} pp</b></span>
            </span>
          </div>
        ) : (
          <div className="notice info" style={{ marginTop: "12px" }}>
            <span>
              Retrospective ground truth for <b>{activeHistoricalDetail.id}</b> is archived at <b>+24 hours</b>. Select <b>+24 hours</b> above to compare against actual field moisture.
            </span>
          </div>
        )
      )}
    </div>
  );
}
