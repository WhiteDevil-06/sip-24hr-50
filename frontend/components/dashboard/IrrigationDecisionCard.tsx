"use client";

import { useState } from "react";
import { AlertTriangle, ChevronDown, ChevronUp, CircleCheck } from "lucide-react";
import type { IrrigationAdvisory, TrajectoryResponse } from "../../lib/api";
import {
  HORIZON_DISPLAY_LABEL,
  classifySoilMoisture,
  type HorizonChoice,
  type ModelChoice,
} from "../types";
import { modelLabel } from "./DashboardControlBar";

interface Props {
  isCompatible: boolean;
  predictedSM: number | null;
  currentSM: number | null;
  endpointAdvisory: IrrigationAdvisory | null;
  executedModel: ModelChoice;
  selectedHorizon: HorizonChoice;
  matchedTrajectory: TrajectoryResponse | null;
}

export function advisoryBadgeText(rec: string): string {
  if (rec === "CRITICAL_DEFICIT") return "Critical Deficit";
  if (rec === "DEFICIT_ALERT") return "Irrigation Recommended";
  if (rec === "EXCESS_MOISTURE") return "Excess Moisture";
  return "Optimal Moisture";
}

export default function IrrigationDecisionCard({
  isCompatible,
  predictedSM,
  currentSM,
  endpointAdvisory,
  executedModel,
  selectedHorizon,
  matchedTrajectory,
}: Props) {
  const [thresholdsOpen, setThresholdsOpen] = useState(false);

  const supportsWindowTrajectory =
    (executedModel === "lstm" || executedModel === "gru") &&
    selectedHorizon === "24h" &&
    matchedTrajectory !== null;

  // At +24h for LSTM/GRU, preserve explicit distinction between 24h trajectory minimum and +24h endpoint
  const activeAdvisory = supportsWindowTrajectory
    ? matchedTrajectory.irrigation_advisory
    : endpointAdvisory;

  const fallbackClassification =
    predictedSM !== null ? classifySoilMoisture(predictedSM) : null;

  const statusLabel = activeAdvisory
    ? advisoryBadgeText(activeAdvisory.recommendation)
    : fallbackClassification?.label ?? "—";

  const actionRequired = activeAdvisory
    ? activeAdvisory.action_required
    : fallbackClassification?.actionRequired ?? false;

  const thresholdCrossed = supportsWindowTrajectory
    ? matchedTrajectory.window_analysis.threshold_crossed
    : predictedSM !== null
    ? predictedSM < 18.0
    : false;

  const decisionExplanation = (() => {
    if (supportsWindowTrajectory && matchedTrajectory) {
      const wa = matchedTrajectory.window_analysis;
      if (wa.threshold_crossed) {
        return `24h forecast-window trajectory reaches a minimum of ${wa.min_predicted_sm.toFixed(2)}% VWC${
          wa.estimated_crossing_hour ? ` (crossing below 18% MAD around +${wa.estimated_crossing_hour}h)` : ""
        }, with +24h endpoint at ${predictedSM !== null ? predictedSM.toFixed(2) : wa.end_predicted_sm.toFixed(2)}% VWC. ${activeAdvisory?.explanation ?? ""}`;
      }
      return `24h forecast-window trajectory stays above the 18% MAD trigger (minimum ${wa.min_predicted_sm.toFixed(2)}% VWC; +24h endpoint ${
        predictedSM !== null ? predictedSM.toFixed(2) : wa.end_predicted_sm.toFixed(2)
      }% VWC). No irrigation needed.`;
    }
    if (activeAdvisory?.explanation) return activeAdvisory.explanation;
    return fallbackClassification?.shortExplanation ?? "";
  })();

  return (
    <article className="card" role="region" aria-label="Selected horizon irrigation decision">
      <div className="card-head">
        <div>
          <h2 className="card-title">
            Horizon Decision ({HORIZON_DISPLAY_LABEL[selectedHorizon]})
          </h2>
          <p className="card-sub">
            {supportsWindowTrajectory
              ? `${modelLabel(executedModel)} — 24h Forecast-Window Trajectory Minimum & +24h Endpoint`
              : `${modelLabel(executedModel)} — ${HORIZON_DISPLAY_LABEL[selectedHorizon]} Endpoint Prediction`}
          </p>
        </div>
      </div>

      {isCompatible && predictedSM !== null && currentSM !== null ? (
        <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
          <div className="two-col-grid" style={{ gap: "10px" }}>
            <div
              className="tabular"
              style={{
                padding: "11px 13px",
                borderRadius: "9px",
                border: "1px solid var(--primary-border)",
                background: "var(--primary-soft)",
              }}
            >
              <div style={{ fontSize: "11px", fontWeight: 700, color: "var(--muted)", textTransform: "uppercase" }}>
                Predicted Soil Moisture ({HORIZON_DISPLAY_LABEL[selectedHorizon]})
              </div>
              <div style={{ fontSize: "22px", fontWeight: 800, color: "var(--primary-hover)", fontFamily: "'Manrope', sans-serif" }}>
                {predictedSM.toFixed(2)}% <span style={{ fontSize: "12px", fontWeight: 600 }}>VWC</span>
              </div>
              <div style={{ fontSize: "11.5px", color: "#475569" }}>
                Change from current: {predictedSM - currentSM >= 0 ? "+" : ""}
                {(predictedSM - currentSM).toFixed(2)} pp
              </div>
            </div>

            <div
              className="tabular"
              style={{
                padding: "11px 13px",
                borderRadius: "9px",
                border: "1px solid var(--border)",
                background: "#f8fafc",
              }}
            >
              <div style={{ fontSize: "11px", fontWeight: 700, color: "var(--muted)", textTransform: "uppercase" }}>
                Current Observed Soil Moisture
              </div>
              <div style={{ fontSize: "22px", fontWeight: 800, color: "var(--ink)", fontFamily: "'Manrope', sans-serif" }}>
                {currentSM.toFixed(2)}% <span style={{ fontSize: "12px", fontWeight: 600 }}>VWC</span>
              </div>
              <div style={{ fontSize: "11.5px", color: "#475569" }}>
                18% MAD Threshold Crossed:{" "}
                <b style={{ color: thresholdCrossed ? "#b45309" : "#15803d" }}>
                  {thresholdCrossed ? "Yes" : "No"}
                </b>
              </div>
            </div>
          </div>

          <div className={`notice ${actionRequired ? "warn" : "success"}`}>
            {actionRequired ? (
              <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
            ) : (
              <CircleCheck size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
            )}
            <div>
              <div style={{ fontWeight: 700, fontSize: "13.5px", marginBottom: "3px" }}>
                {statusLabel}
              </div>
              <div>{decisionExplanation}</div>
            </div>
          </div>

          {supportsWindowTrajectory && matchedTrajectory ? (
            <div
              className="tabular"
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 1fr",
                gap: "8px",
                padding: "10px 12px",
                borderRadius: "8px",
                background: "#f8fafc",
                border: "1px solid var(--border)",
                fontSize: "12px",
              }}
            >
              <div>
                24h Trajectory Min: <b>{matchedTrajectory.window_analysis.min_predicted_sm.toFixed(2)}%</b>
              </div>
              <div>
                +24h Endpoint: <b>{predictedSM.toFixed(2)}%</b>
              </div>
              <div>
                Crossing Hour:{" "}
                <b>
                  {matchedTrajectory.window_analysis.estimated_crossing_hour
                    ? `+${matchedTrajectory.window_analysis.estimated_crossing_hour}h`
                    : "None"}
                </b>
              </div>
              <div>
                Hours &lt; 18% MAD: <b>{matchedTrajectory.window_analysis.hours_below_threshold} / 24h</b>
              </div>
            </div>
          ) : (
            <div style={{ fontSize: "11.5px", color: "var(--muted)" }}>
              Decision basis: <b>{HORIZON_DISPLAY_LABEL[selectedHorizon]} endpoint prediction</b> (not a 24h trajectory minimum).
            </div>
          )}
        </div>
      ) : (
        <div className="notice info">
          <span>Click RUN PREDICTION to generate soil-moisture forecasts and irrigation status.</span>
        </div>
      )}

      <div style={{ marginTop: "14px", borderTop: "1px solid #f1f5f9", paddingTop: "10px" }}>
        <button
          type="button"
          aria-expanded={thresholdsOpen}
          aria-controls="threshold-reference-drawer"
          onClick={() => setThresholdsOpen((v) => !v)}
          style={{
            width: "100%",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            border: 0,
            background: "transparent",
            padding: "4px 0",
            fontSize: "12px",
            fontWeight: 700,
            color: "#475569",
          }}
        >
          <span>Configured Threshold Definitions (10 / 18 / 35% VWC)</span>
          {thresholdsOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </button>

        {thresholdsOpen && (
          <div
            id="threshold-reference-drawer"
            style={{ marginTop: "8px", fontSize: "11.5px", color: "#475569", display: "grid", gap: "6px" }}
          >
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span><b style={{ color: "#dc2626" }}>&lt; 10.0%</b> Permanent Wilting Point (PWP)</span>
              <span>Critical Deficit</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span><b style={{ color: "#d97706" }}>10.0% – 18.0%</b> Irrigation Trigger (MAD)</span>
              <span>Irrigation Recommended</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span><b style={{ color: "#24817a" }}>18.0% – 35.0%</b> Optimal Root-Zone Band</span>
              <span>Optimal Moisture</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span><b style={{ color: "#2563eb" }}>&gt; 35.0%</b> Field Capacity</span>
              <span>Excess Moisture</span>
            </div>
          </div>
        )}
      </div>
    </article>
  );
}
