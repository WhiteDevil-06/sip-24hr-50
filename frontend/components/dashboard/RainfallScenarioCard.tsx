"use client";

import { useState } from "react";
import { ChevronDown, ChevronUp, CloudRain, Info } from "lucide-react";
import type { RainfallScenarioOutput, RainfallScenariosResponse } from "../../lib/api";
import {
  HORIZON_DISPLAY_LABEL,
  HORIZON_HOURS_MAP,
  RAIN_SUPPORTED_HORIZONS,
  classifySoilMoisture,
  type HorizonChoice,
} from "../types";

interface Props {
  selectedHorizon: HorizonChoice;
  rainfallScenarios: RainfallScenariosResponse | null;
}

const PRESERVED_SCENARIOS: {
  id: string;
  title: string;
  mmLabel: string;
}[] = [
  { id: "no_rain", title: "No Rain", mmLabel: "0 mm" },
  { id: "light_rain", title: "Mild Rainfall", mmLabel: "5 mm" },
  { id: "heavy_rain", title: "Heavy Rainfall", mmLabel: "25 mm" },
];

export default function RainfallScenarioCard({
  selectedHorizon,
  rainfallScenarios,
}: Props) {
  const [expanded, setExpanded] = useState(true);
  const [activeScenarioId, setActiveScenarioId] = useState<string>("light_rain");

  const isSupported = RAIN_SUPPORTED_HORIZONS.includes(selectedHorizon);

  if (!isSupported) {
    return (
      <div className="notice info" role="status" style={{ marginTop: "14px" }}>
        <Info size={15} style={{ flexShrink: 0, marginTop: "2px" }} />
        <span>Rainfall scenario analysis is not available for this horizon.</span>
      </div>
    );
  }

  if (!rainfallScenarios || rainfallScenarios.scenarios.length === 0) {
    return null;
  }

  const hourOffset = HORIZON_HOURS_MAP[selectedHorizon];
  const scenarioMap = new Map<string, RainfallScenarioOutput>();
  for (const sc of rainfallScenarios.scenarios) {
    scenarioMap.set(sc.scenario_id, sc);
  }

  const noRainScenario = scenarioMap.get("no_rain");
  const selectedScenario =
    scenarioMap.get(activeScenarioId) ??
    noRainScenario ??
    rainfallScenarios.scenarios[0];

  const getValueAtHorizon = (sc: RainfallScenarioOutput | undefined): number | null => {
    if (!sc) return null;
    const pt =
      sc.trajectory.find((p) => p.hour_offset === hourOffset) ??
      sc.trajectory[hourOffset - 1];
    return pt ? pt.predicted_sm_50cm : null;
  };

  const noRainVal = getValueAtHorizon(noRainScenario);
  const selectedVal = getValueAtHorizon(selectedScenario);

  if (selectedVal === null) {
    return (
      <div className="notice info" role="status" style={{ marginTop: "14px" }}>
        <Info size={15} style={{ flexShrink: 0, marginTop: "2px" }} />
        <span>Rainfall scenario analysis is not available for this horizon.</span>
      </div>
    );
  }

  const horizonStatus = classifySoilMoisture(selectedVal);
  const deltaVsNoRain = noRainVal !== null ? selectedVal - noRainVal : 0;
  const noRainStatus = noRainVal !== null ? classifySoilMoisture(noRainVal) : null;

  const impactExplanation = (() => {
    if (selectedScenario.scenario_id === "no_rain") {
      return `Baseline zero-rainfall assumption (0 mm over 24h) yields ${selectedVal.toFixed(2)}% VWC at ${HORIZON_DISPLAY_LABEL[selectedHorizon]}.`;
    }
    const sign = deltaVsNoRain >= 0 ? "+" : "";
    const shiftText =
      noRainStatus && noRainStatus.label !== horizonStatus.label
        ? ` This shifts the irrigation status from ${noRainStatus.label} to ${horizonStatus.label}.`
        : ` The irrigation status remains ${horizonStatus.label}.`;
    return `Under an assumed ${selectedScenario.assumed_rain_mm.toFixed(0)} mm future rainfall scenario, predicted soil moisture at ${HORIZON_DISPLAY_LABEL[selectedHorizon]} changes by ${sign}${deltaVsNoRain.toFixed(2)} percentage points relative to the 0 mm scenario (${noRainVal?.toFixed(2)}% → ${selectedVal.toFixed(2)}% VWC).${shiftText}`;
  })();

  const crossingSummary = (() => {
    const wa = selectedScenario.window_analysis;
    if (selectedHorizon === "24h") {
      return wa.threshold_crossed
        ? `24h trajectory crosses < 18% MAD (min ${wa.min_predicted_sm.toFixed(2)}%${wa.estimated_crossing_hour !== null ? ` at +${wa.estimated_crossing_hour}h` : ""}; ${wa.hours_below_threshold}/24h below threshold).`
        : `24h trajectory remains ≥ 18% MAD (min ${wa.min_predicted_sm.toFixed(2)}%).`;
    }
    return horizonStatus.thresholdCrossed
      ? `At ${HORIZON_DISPLAY_LABEL[selectedHorizon]}, predicted moisture (${selectedVal.toFixed(2)}%) crosses below the 18% MAD threshold.`
      : `At ${HORIZON_DISPLAY_LABEL[selectedHorizon]}, predicted moisture (${selectedVal.toFixed(2)}%) stays above the 18% MAD threshold.`;
  })();

  return (
    <div className="rain-analysis-box" role="region" aria-label="Rainfall scenario analysis">
      <button
        type="button"
        className="rain-analysis-toggle"
        aria-expanded={expanded}
        onClick={() => setExpanded((v) => !v)}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
          <CloudRain size={16} color="#2563eb" />
          <span style={{ fontWeight: 700, fontSize: "13px", fontFamily: "'Manrope', sans-serif" }}>
            Rainfall Scenario Analysis
          </span>
          <span
            style={{
              fontSize: "11px",
              fontWeight: 600,
              padding: "2px 8px",
              borderRadius: "999px",
              background: "#dbeafe",
              color: "#1e40af",
            }}
          >
            Additional Analysis — Rain-Conditioned GRU
          </span>
        </div>
        {expanded ? <ChevronUp size={15} color="#475569" /> : <ChevronDown size={15} color="#475569" />}
      </button>

      {expanded && (
        <div className="rain-analysis-body">
          <div className="scenario-pills" role="group" aria-label="Assumed future rainfall scenarios">
            {PRESERVED_SCENARIOS.map((item) => {
              const sc = scenarioMap.get(item.id);
              const val = getValueAtHorizon(sc);
              const isActive = selectedScenario.scenario_id === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-pressed={isActive}
                  className={`scenario-pill ${isActive ? "active" : ""}`}
                  onClick={() => setActiveScenarioId(item.id)}
                >
                  <span className="scenario-pill-title">
                    {item.title} — {item.mmLabel}
                  </span>
                  <span className="scenario-pill-meta">
                    {val !== null ? `${val.toFixed(2)}% VWC at +${selectedHorizon}` : "—"}
                  </span>
                </button>
              );
            })}
          </div>

          <div
            className="tabular"
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
              gap: "8px",
              padding: "10px 12px",
              borderRadius: "8px",
              background: "#ffffff",
              border: "1px solid #dbeafe",
              fontSize: "12px",
            }}
          >
            <div>
              <div style={{ color: "var(--muted)", fontSize: "11px" }}>
                Predicted SM ({HORIZON_DISPLAY_LABEL[selectedHorizon]})
              </div>
              <b style={{ fontSize: "14px", color: "#1e40af" }}>{selectedVal.toFixed(2)}% VWC</b>
            </div>
            <div>
              <div style={{ color: "var(--muted)", fontSize: "11px" }}>Irrigation Status</div>
              <b style={{ fontSize: "13px" }}>{horizonStatus.label}</b>
            </div>
            <div>
              <div style={{ color: "var(--muted)", fontSize: "11px" }}>Change vs 0 mm</div>
              <b style={{ fontSize: "13px" }}>
                {deltaVsNoRain >= 0 ? "+" : ""}
                {deltaVsNoRain.toFixed(2)} pp
              </b>
            </div>
          </div>

          <div style={{ fontSize: "12.5px", color: "#334155", lineHeight: 1.5 }}>
            <div>{impactExplanation}</div>
            <div style={{ marginTop: "4px", color: "#475569" }}>{crossingSummary}</div>
          </div>

          <p style={{ margin: 0, fontSize: "11.5px", color: "#64748b", lineHeight: 1.45 }}>
            Rainfall scenarios represent hypothetical future rainfall assumptions, not actual weather forecasts. Predictions are conditional on the selected rainfall scenario.
          </p>
        </div>
      )}
    </div>
  );
}
