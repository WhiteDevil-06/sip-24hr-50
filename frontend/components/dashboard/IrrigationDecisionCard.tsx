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

  const evaluatedBasisValue = supportsWindowTrajectory && matchedTrajectory
    ? matchedTrajectory.window_analysis.min_predicted_sm
    : predictedSM;

  const relevantThreshold = (() => {
    if (evaluatedBasisValue === null) return "18% MAD irrigation trigger";
    if (evaluatedBasisValue < 10.0) return "10% Permanent Wilting Point (PWP)";
    if (evaluatedBasisValue < 18.0) return "18% Management Allowed Depletion (MAD)";
    if (evaluatedBasisValue <= 35.0) return "18%–35% Optimal Band (MAD to Field Capacity)";
    return "35% Field Capacity";
  })();

  const decisionExplanation = (() => {
    if (supportsWindowTrajectory && matchedTrajectory) {
      const wa = matchedTrajectory.window_analysis;
      if (wa.threshold_crossed) {
        return `Across the 24-hour forecast-window trajectory, soil moisture reaches a minimum of ${wa.min_predicted_sm.toFixed(2)}% VWC${
          wa.estimated_crossing_hour ? ` (crossing below the 18% MAD trigger near +${wa.estimated_crossing_hour}h)` : ""
        }, with a +24h endpoint of ${predictedSM !== null ? predictedSM.toFixed(2) : wa.end_predicted_sm.toFixed(2)}% VWC. ${activeAdvisory?.explanation ?? ""}`;
      }
      return `The 24-hour forecast-window trajectory remains above the 18% MAD trigger (minimum ${wa.min_predicted_sm.toFixed(2)}% VWC; +24h endpoint ${
        predictedSM !== null ? predictedSM.toFixed(2) : wa.end_predicted_sm.toFixed(2)
      }% VWC). No irrigation needed.`;
    }
    if (activeAdvisory?.explanation) return activeAdvisory.explanation;
    return fallbackClassification?.shortExplanation ?? "";
  })();

  return (
    <div className="result-subpanel" role="region" aria-label="Irrigation decision">
      <div className="card-head" style={{ marginBottom: "10px" }}>
        <div>
          <h3 className="card-title">
            Irrigation Decision ({HORIZON_DISPLAY_LABEL[selectedHorizon]})
          </h3>
          <p className="card-sub">
            {supportsWindowTrajectory
              ? `${modelLabel(executedModel)} · Forecast-window trajectory crossing analysis (+1h to +24h)`
              : `${modelLabel(executedModel)} · Scalar endpoint prediction at ${HORIZON_DISPLAY_LABEL[selectedHorizon]}`}
          </p>
        </div>
        <span className={`status-pill ${thresholdCrossed ? "warn" : ""}`}>
          <i className="dot" />
          {supportsWindowTrajectory ? "Trajectory Window Analysis" : "Scalar Endpoint Analysis"}
        </span>
      </div>

      {isCompatible && predictedSM !== null && currentSM !== null ? (
        <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
          <div className={`notice ${actionRequired ? "warn" : "success"}`}>
            {actionRequired ? (
              <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
            ) : (
              <CircleCheck size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
            )}
            <div style={{ minWidth: 0 }}>
              <div style={{ fontWeight: 700, fontSize: "13.5px", marginBottom: "3px" }}>
                {statusLabel}
              </div>
              <div>{decisionExplanation}</div>
            </div>
          </div>

          <div
            className="tabular"
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
              gap: "8px",
              padding: "10px 12px",
              borderRadius: "8px",
              background: "#f8fafc",
              border: "1px solid var(--border)",
              fontSize: "12px",
            }}
          >
            <div>
              Relevant Threshold: <b>{relevantThreshold}</b>
            </div>
            <div>
              18% MAD Crossed:{" "}
              <b style={{ color: thresholdCrossed ? "#b45309" : "#15803d" }}>
                {thresholdCrossed ? "Yes" : "No"}
              </b>
            </div>
            {supportsWindowTrajectory && matchedTrajectory ? (
              <>
                <div>
                  24h Trajectory Min: <b>{matchedTrajectory.window_analysis.min_predicted_sm.toFixed(2)}%</b>
                </div>
                <div>
                  Crossing Hour:{" "}
                  <b>
                    {matchedTrajectory.window_analysis.estimated_crossing_hour
                      ? `+${matchedTrajectory.window_analysis.estimated_crossing_hour}h`
                      : "None"}
                  </b>{" "}
                  ({matchedTrajectory.window_analysis.hours_below_threshold}/24h &lt; 18%)
                </div>
              </>
            ) : (
              <div>
                Decision Basis: <b>{HORIZON_DISPLAY_LABEL[selectedHorizon]} endpoint</b>
              </div>
            )}
          </div>

          <p style={{ margin: 0, fontSize: "11.5px", color: "var(--muted)" }}>
            Decision-support advisory only — no automated or physical irrigation actuation is performed.
          </p>
        </div>
      ) : (
        <div className="notice info">
          <span>Click RUN PREDICTION to generate soil-moisture forecasts and irrigation status.</span>
        </div>
      )}

      <div style={{ marginTop: "12px", borderTop: "1px solid #f1f5f9", paddingTop: "8px" }}>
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
          <span>Configured Threshold Definitions (10% PWP / 18% MAD / 35% Field Capacity)</span>
          {thresholdsOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </button>

        {thresholdsOpen && (
          <div
            id="threshold-reference-drawer"
            style={{ marginTop: "8px", fontSize: "11.5px", color: "#475569", display: "grid", gap: "6px" }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", gap: "8px" }}>
              <span><b style={{ color: "#dc2626" }}>&lt; 10.0% VWC</b> Permanent Wilting Point (PWP)</span>
              <span>Critical Deficit</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", gap: "8px" }}>
              <span><b style={{ color: "#d97706" }}>10.0% – 18.0% VWC</b> Irrigation Trigger (MAD)</span>
              <span>Irrigation Recommended</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", gap: "8px" }}>
              <span><b style={{ color: "#24817a" }}>18.0% – 35.0% VWC</b> Optimal Root-Zone Band</span>
              <span>Optimal Moisture</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", gap: "8px" }}>
              <span><b style={{ color: "#2563eb" }}>&gt; 35.0% VWC</b> Field Capacity</span>
              <span>Excess Moisture</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
