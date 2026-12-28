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
