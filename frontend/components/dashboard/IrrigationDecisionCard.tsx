"use client";

import { useState } from "react";
import { AlertTriangle, ChevronDown, ChevronUp, CircleCheck } from "lucide-react";
import type { IrrigationAdvisory, TrajectoryResponse } from "../../lib/api";
import type { DecisionModeChoice, HorizonChoice, ModelChoice } from "../types";
import { modelLabel } from "./DashboardControlBar";

interface Props {
  isCompatible: boolean;
  displayedAdvisory: IrrigationAdvisory | null;
  decisionMode: DecisionModeChoice;
  executedModel: ModelChoice;
  executedHorizon: HorizonChoice;
  executedSupportsSequence: boolean;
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
  displayedAdvisory,
  decisionMode,
  executedModel,
  executedHorizon,
  executedSupportsSequence,
  matchedTrajectory,
}: Props) {
  const [thresholdsOpen, setThresholdsOpen] = useState(false);

  return (
    <article className="card" role="region" aria-label="Irrigation decision">
      <div className="card-head">
        <div>
          <h2 className="card-title">Irrigation Decision</h2>
          <p className="card-sub">
            {decisionMode === "window" && executedSupportsSequence && executedHorizon === "24h"
              ? `Evaluated on 24h ${modelLabel(executedModel)} trajectory minimum`
              : `Evaluated on +${executedHorizon} ${modelLabel(executedModel)} endpoint`}
          </p>
        </div>
      </div>

      {isCompatible && displayedAdvisory ? (
        <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
          <div className={`notice ${displayedAdvisory.action_required ? "warn" : "success"}`}>
            {displayedAdvisory.action_required ? (
              <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
            ) : (
              <CircleCheck size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
            )}
            <div>
              <div style={{ fontWeight: 700, fontSize: "13.5px", marginBottom: "3px" }}>
                {advisoryBadgeText(displayedAdvisory.recommendation)}
              </div>
              <div>{displayedAdvisory.explanation}</div>
            </div>
          </div>

          {matchedTrajectory && (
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
              <div>24h Min: <b>{matchedTrajectory.window_analysis.min_predicted_sm.toFixed(2)}%</b></div>
              <div>Crosses &lt;18%: <b>{matchedTrajectory.window_analysis.threshold_crossed ? "Yes" : "No"}</b></div>
              <div>
                Crossing Hour:{" "}
                <b>
                  {matchedTrajectory.window_analysis.estimated_crossing_hour
                    ? `+${matchedTrajectory.window_analysis.estimated_crossing_hour}h`
                    : "None"}
                </b>
              </div>
              <div>Hours &lt;18%: <b>{matchedTrajectory.window_analysis.hours_below_threshold} / 24h</b></div>
            </div>
          )}
        </div>
      ) : (
        <div className="notice info">
          <span>Run a prediction with a compatible 5-sensor profile to compute an irrigation advisory.</span>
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
          <span>Configured Threshold Reference (10 / 18 / 35% VWC)</span>
          {thresholdsOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </button>

        {thresholdsOpen && (
          <div
            id="threshold-reference-drawer"
            style={{ marginTop: "8px", fontSize: "11.5px", color: "#475569", display: "grid", gap: "6px" }}
          >
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span><b style={{ color: "#dc2626" }}>&lt; 10.0%</b> Permanent Wilting Point</span>
              <span>Critical Deficit</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span><b style={{ color: "#d97706" }}>10.0% – 18.0%</b> MAD Refill Zone</span>
              <span>Deficit Alert</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span><b style={{ color: "#24817a" }}>18.0% – 35.0%</b> Optimal Zone</span>
              <span>No Irrigation</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span><b style={{ color: "#2563eb" }}>&gt; 35.0%</b> Field Capacity</span>
              <span>Excess Moisture</span>
            </div>
            <p style={{ margin: "4px 0 0", fontSize: "11px", color: "var(--muted)" }}>
              Project-configured, site-specific reference thresholds for the 50 cm Berambadi profile; not universally calibrated across all soil textures or crops.
            </p>
          </div>
        )}
      </div>
    </article>
  );
}
