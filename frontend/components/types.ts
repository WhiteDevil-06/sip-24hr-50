import type { HistoricalSampleSummary } from "../lib/api";

export type NavPage =
  | "Dashboard"
  | "Model Comparison"
  | "Data & Configuration";

export type DashboardSubView = "entry" | "simulation" | "live";
export type ModelChoice = "lstm" | "gru" | "xgboost" | "persistence";
export type HorizonChoice = "1h" | "4h" | "8h" | "12h" | "15h" | "24h" | "48h";

export const HORIZON_OPTIONS: HorizonChoice[] = [
  "1h",
  "4h",
  "8h",
  "12h",
  "15h",
  "24h",
  "48h",
];

export const HORIZON_HOURS_MAP: Record<HorizonChoice, number> = {
  "1h": 1,
  "4h": 4,
  "8h": 8,
  "12h": 12,
  "15h": 15,
  "24h": 24,
  "48h": 48,
};

export const HORIZON_DISPLAY_LABEL: Record<HorizonChoice, string> = {
  "1h": "+1 hour",
  "4h": "+4 hours",
  "8h": "+8 hours",
  "12h": "+12 hours",
  "15h": "+15 hours",
  "24h": "+24 hours",
  "48h": "+48 hours",
};

/**
 * Rain-Conditioned GRU produces a genuine 24-step hourly trajectory (+1h..+24h).
 * +48h is genuinely unsupported and must never be extrapolated.
 */
export const RAIN_SUPPORTED_HORIZONS: readonly HorizonChoice[] = [
  "1h",
  "4h",
  "8h",
  "12h",
  "15h",
  "24h",
];

export const THRESHOLDS = {
  wiltingPoint: 10.0,
  madTrigger: 18.0,
  fieldCapacity: 35.0,
} as const;

export interface ThresholdStatusInfo {
  recommendation:
    | "CRITICAL_DEFICIT"
    | "DEFICIT_ALERT"
    | "OPTIMAL_MOISTURE"
    | "EXCESS_MOISTURE";
  label: string;
  actionRequired: boolean;
  thresholdCrossed: boolean;
  tone: "danger" | "warn" | "success" | "info";
  shortExplanation: string;
}

/**
 * Mirrors backend/app/inference.py::build_irrigation_advisory using the exact
 * project-configured IISc Berambadi thresholds (10% PWP, 18% MAD, 35% FC).
 */
export function classifySoilMoisture(predictedSm: number): ThresholdStatusInfo {
  if (predictedSm < THRESHOLDS.wiltingPoint) {
    return {
      recommendation: "CRITICAL_DEFICIT",
      label: "Critical Deficit",
      actionRequired: true,
      thresholdCrossed: true,
      tone: "danger",
      shortExplanation: `Predicted soil moisture (${predictedSm.toFixed(2)}% VWC) falls below the 10% Permanent Wilting Point (PWP). Immediate irrigation is required.`,
    };
  }
  if (predictedSm < THRESHOLDS.madTrigger) {
    return {
      recommendation: "DEFICIT_ALERT",
      label: "Irrigation Recommended",
      actionRequired: true,
      thresholdCrossed: true,
      tone: "warn",
      shortExplanation: `Predicted soil moisture (${predictedSm.toFixed(2)}% VWC) crosses below the 18% MAD irrigation trigger (between 10% PWP and 18% MAD). Schedule irrigation.`,
    };
  }
  if (predictedSm <= THRESHOLDS.fieldCapacity) {
    return {
      recommendation: "OPTIMAL_MOISTURE",
      label: "Optimal Moisture",
      actionRequired: false,
      thresholdCrossed: false,
      tone: "success",
      shortExplanation: `Predicted soil moisture (${predictedSm.toFixed(2)}% VWC) stays within the 18%–35% optimal root-zone band. No irrigation needed.`,
    };
  }
  return {
    recommendation: "EXCESS_MOISTURE",
    label: "Excess Moisture",
    actionRequired: false,
    thresholdCrossed: false,
    tone: "info",
    shortExplanation: `Predicted soil moisture (${predictedSm.toFixed(2)}% VWC) exceeds the 35% Field Capacity threshold. Suspend irrigation and monitor drainage.`,
  };
}

export const DEFAULT_HISTORICAL_SUMMARIES: HistoricalSampleSummary[] = [
  {
    id: "HIST-001-DROUGHT",
    title: "Summer Drought Water Stress (May 2024)",
    badge: "Water Stress",
    badgeColor: "bg-amber-100 text-amber-800 border-amber-300",
    description:
      "Pre-monsoon summer dry period with high thermal load (33°C). Root moisture is depleted (12.1%).",
    input_start: "2024-05-06 16:30:00",
    input_end: "2024-05-07 16:15:00",
    target_timestamp: "2024-05-08T16:15:00",
    current_sm_50cm: 12.1,
    actual_future_sm_50cm: 13.5,
    historical_rain_24h_mm: 0.0,
  },
  {
    id: "HIST-002-MONSOON",
    title: "Monsoon Infiltration Wavefront (July 2024)",
    badge: "Infiltration Surge",
    badgeColor: "bg-blue-100 text-blue-800 border-blue-300",
    description:
      "Major monsoon precipitation event (26.3 mm). Deep infiltration wavefront recharges 50 cm root zone.",
    input_start: "2024-07-15 03:00:00",
    input_end: "2024-07-16 02:45:00",
    target_timestamp: "2024-07-17T02:45:00",
    current_sm_50cm: 20.3,
    actual_future_sm_50cm: 21.7,
    historical_rain_24h_mm: 26.3,
  },
  {
    id: "HIST-003-STABLE",
    title: "Post-Monsoon Soil Equilibrium (Oct 2024)",
    badge: "Optimal Dynamic",
    badgeColor: "bg-emerald-100 text-emerald-800 border-emerald-300",
    description:
      "Stable moisture in the 18–20% optimal zone under moderate autumn temperatures (22–24°C).",
    input_start: "2024-10-25 15:45:00",
    input_end: "2024-10-26 15:30:00",
    target_timestamp: "2024-10-27T15:30:00",
    current_sm_50cm: 19.2,
    actual_future_sm_50cm: 18.9,
    historical_rain_24h_mm: 0.0,
  },
  {
    id: "HIST-004-WETTING",
    title: "Early Monsoon Soil Rehydration (July 2024)",
    badge: "Moisture Recovery",
    badgeColor: "bg-cyan-100 text-cyan-800 border-cyan-300",
    description:
      "First arrival of monsoon infiltration wetting front after dry spell. Root moisture rises.",
    input_start: "2024-07-04 12:45:00",
    input_end: "2024-07-05 12:30:00",
    target_timestamp: "2024-07-06T12:30:00",
    current_sm_50cm: 13.2,
    actual_future_sm_50cm: 16.4,
    historical_rain_24h_mm: 0.5,
  },
  {
    id: "HIST-005-WINTER",
    title: "Dry Winter Depletion Cycle (Feb 2024)",
    badge: "Slow Depletion",
    badgeColor: "bg-indigo-100 text-indigo-800 border-indigo-300",
    description:
      "Cool, dry post-harvest period. Gradual moisture drain from 15.5% toward deficit threshold.",
    input_start: "2024-02-12 08:30:00",
    input_end: "2024-02-13 08:15:00",
    target_timestamp: "2024-02-14T08:15:00",
    current_sm_50cm: 15.5,
    actual_future_sm_50cm: 14.6,
    historical_rain_24h_mm: 0.0,
  },
];
