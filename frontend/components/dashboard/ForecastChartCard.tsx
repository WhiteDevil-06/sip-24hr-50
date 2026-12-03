"use client";

import { AlertTriangle } from "lucide-react";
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
import type { DashboardMode, HorizonChoice, ModelChoice, SimulationSource } from "../types";
import { modelLabel } from "./DashboardControlBar";

interface Props {
  chartData: Record<string, any>[];
  yDomain: [number, number];
  executedModel: ModelChoice;
  executedHorizon: HorizonChoice;
  executedSupportsSequence: boolean;
  dashboardMode: DashboardMode;
  simSource: SimulationSource;
  activeHistoricalDetail: HistoricalSampleDetail | null;
  predictedSM: number | null;
  isCompatible: boolean;
}

export default function ForecastChartCard({
  chartData,
  yDomain,
  executedModel,
  executedHorizon,
  executedSupportsSequence,
  dashboardMode,
  simSource,
  activeHistoricalDetail,
  predictedSM,
  isCompatible,
}: Props) {
  return (
    <article className="card" role="region" aria-label="Soil moisture forecast chart">
      <div className="card-head">
        <div>
          <h2 className="card-title">Soil Moisture Forecast (SM_50cm)</h2>
          <p className="card-sub">
            {executedSupportsSequence
              ? `Observed 24h history + genuine 24-hour ${modelLabel(executedModel)} trajectory${executedHorizon === "48h" ? " & +48h outlook" : ""} vs Naïve Persistence`
              : `Observed 24h history + scalar +24h ${modelLabel(executedModel)} endpoint vs Naïve Persistence`}
          </p>
        </div>
        <span className="status-pill" style={{ fontSize: "11px" }}>
          {executedSupportsSequence ? `${modelLabel(executedModel)} · +${executedHorizon}` : `${modelLabel(executedModel)} Scalar (+24h)`}
        </span>
      </div>

      {!executedSupportsSequence && (
        <div className="notice warn" role="status" style={{ marginBottom: "12px" }}>
          <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: "2px" }} />
          <span>
            <b>Trajectory Forecasting Unavailable for {modelLabel(executedModel)}:</b> Only neural sequence decoders (<b>LSTM</b> and <b>GRU</b>) generate hourly 24-step trajectories. {modelLabel(executedModel)} displays its scalar <b>+24h</b> endpoint without synthetic interpolation.
          </span>
        </div>
      )}

      <div className="chart-legend">
        <span className="legend-item">
          <i className="legend-swatch" style={{ background: "#64748b" }} /> Observed (50 cm)
        </span>
        <span className="legend-item">
          <i className="legend-swatch" style={{ background: "#24817a" }} />
          {executedSupportsSequence
            ? `24h Trajectory (${modelLabel(executedModel)})`
            : `+24h Endpoint (${modelLabel(executedModel)})`}
        </span>
        {executedSupportsSequence && executedHorizon === "48h" && (
          <span className="legend-item">
            <i className="legend-swatch" style={{ background: "#0f766e" }} /> +48h (2d Outlook)
          </span>
        )}
        <span className="legend-item">
          <i className="legend-swatch" style={{ background: "#d97706" }} /> Naïve Persistence
        </span>
        {dashboardMode === "simulation" && simSource === "historical" && executedHorizon === "24h" && (
          <span className="legend-item">
            <i className="legend-swatch" style={{ background: "#16a34a" }} /> Actual Ground Truth (+24h)
          </span>
        )}
      </div>

      <div style={{ width: "100%", height: "340px" }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 10, right: 18, left: 0, bottom: 4 }}>
            <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 4" vertical={false} />
            <XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fill: "#64748b", fontSize: 11 }} />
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
            <ReferenceLine
              y={18.0}
              stroke="#dc2626"
              strokeDasharray="4 4"
              label={{ value: "18% MAD", position: "insideTopRight", fill: "#dc2626", fontSize: 10 }}
            />
            {executedSupportsSequence && executedHorizon !== "24h" && executedHorizon !== "48h" && (
              <ReferenceLine
                x={`+${executedHorizon}`}
                stroke="#24817a"
                strokeDasharray="3 3"
                label={{ value: `+${executedHorizon}`, position: "top", fill: "#1b635e", fontSize: 10 }}
              />
            )}
            {executedSupportsSequence && executedHorizon === "48h" && (
              <ReferenceLine
                x="+24h"
                stroke="#94a3b8"
                strokeDasharray="2 3"
                label={{ value: "24h | 2d jump", position: "top", fill: "#64748b", fontSize: 10 }}
              />
            )}
            <Line dataKey="observed50" name="Observed (50 cm)" stroke="#64748b" strokeWidth={2.2} dot={false} connectNulls={false} />
            {executedSupportsSequence ? (
              <>
                <Line
                  dataKey="trajectoryPred"
                  name={`24h Trajectory (${modelLabel(executedModel)})`}
                  stroke="#24817a"
                  strokeWidth={2.8}
                  dot={false}
                  connectNulls={false}
                />
                {executedHorizon === "48h" && (
                  <Line
                    dataKey="scalarEndpoint"
                    name={`+48h Outlook (${modelLabel(executedModel)})`}
                    stroke="#0f766e"
                    strokeWidth={0}
                    dot={{ r: 6, fill: "#0f766e", stroke: "#ffffff", strokeWidth: 2 }}
                    connectNulls={false}
                  />
                )}
              </>
            ) : (
              <Line
                dataKey="scalarEndpoint"
                name={`+24h Endpoint (${modelLabel(executedModel)})`}
                stroke="#24817a"
                strokeWidth={0}
                dot={{ r: 6, fill: "#24817a", stroke: "#ffffff", strokeWidth: 2 }}
                connectNulls={false}
              />
            )}
            <Line dataKey="persistence" name="Naïve Persistence" stroke="#d97706" strokeWidth={1.8} strokeDasharray="4 4" dot={false} connectNulls={false} />
            {dashboardMode === "simulation" && simSource === "historical" && executedHorizon === "24h" && (
              <Line
                dataKey="actualGroundTruth"
                name="Actual Ground Truth"
                stroke="#16a34a"
                strokeWidth={0}
                dot={{ r: 6, fill: "#16a34a", stroke: "#ffffff", strokeWidth: 2 }}
                connectNulls={false}
              />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>

      {dashboardMode === "simulation" && simSource === "historical" && activeHistoricalDetail && predictedSM !== null && isCompatible && (
        executedHorizon === "24h" ? (
          <div
            className="notice success tabular"
            style={{ marginTop: "12px", justifyContent: "space-between", flexWrap: "wrap", alignItems: "center" }}
          >
            <span>
              <b>Retrospective Ground Truth ({activeHistoricalDetail.id}):</b> Target at {activeHistoricalDetail.target_timestamp.replace("T", " ").slice(0, 16)}
            </span>
            <span style={{ display: "flex", gap: "16px" }}>
              <span>Actual: <b>{activeHistoricalDetail.actual_future_sm_50cm.toFixed(2)}%</b></span>
              <span>Predicted: <b>{predictedSM.toFixed(2)}%</b></span>
              <span>|Error|: <b>{Math.abs(activeHistoricalDetail.actual_future_sm_50cm - predictedSM).toFixed(2)} pp</b></span>
            </span>
          </div>
        ) : (
          <div className="notice info" style={{ marginTop: "12px" }}>
            <span>
              Retrospective ground truth for <b>{activeHistoricalDetail.id}</b> is recorded at <b>+24h</b>. Switch Horizon to <b>24h</b> to compare against actual field moisture.
            </span>
          </div>
        )
      )}
    </article>
  );
}
