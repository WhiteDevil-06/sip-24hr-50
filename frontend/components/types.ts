import type {
  HistoricalSampleSummary,
  PredictPayload,
} from "../lib/api";

export type NavPage =
  | "Simulation & Inference"
  | "Scenario Comparison"
  | "Research Evaluation"
  | "Irrigation Guidance"
  | "Scenario Data";

export type InputMode = "simulation" | "historical" | "rolling";
export type ScenarioKey = "drought" | "storm" | "drying" | "custom";
export type ModelChoice = "lstm" | "gru" | "xgboost" | "persistence";
export type HorizonChoice = "1h" | "4h" | "8h" | "12h" | "15h" | "24h" | "48h";
export type DecisionModeChoice = "window" | "endpoint";

export interface ScenarioConfig {
  id: ScenarioKey;
  title: string;
  badge: string;
  badgeColor: string;
  description: string;
  sm50: number;
  sm5: number;
  t50: number;
  t5: number;
  rain: number;
}

export const PRESET_SCENARIOS: ScenarioConfig[] = [
  {
    id: "drought",
    title: "Summer Drought (Deficit Alert)",
    badge: "Water Stress",
    badgeColor: "bg-amber-100 text-amber-800 border-amber-300",
    description: "Extended dry spell, high surface evaporation (33°C), root moisture approaching wilting point.",
    sm50: 12.8,
    sm5: 8.4,
    t50: 29.5,
    t5: 33.2,
    rain: 0.0,
  },
  {
    id: "storm",
    title: "Monsoon Infiltration Front",
    badge: "Infiltration",
    badgeColor: "bg-blue-100 text-blue-800 border-blue-300",
    description: "Recent 24 mm storm event. Surface is saturated while water percolates downward into 50 cm root zone.",
    sm50: 19.5,
    sm5: 37.8,
    t50: 24.2,
    t5: 23.5,
    rain: 24.0,
  },
  {
    id: "drying",
    title: "Post-Irrigation Drying Cycle",
    badge: "Optimal Band",
    badgeColor: "bg-emerald-100 text-emerald-800 border-emerald-300",
    description: "Balanced root moisture following structured irrigation. Moderate solar desaturation.",
    sm50: 24.2,
    sm5: 26.0,
    t50: 25.5,
    t5: 26.8,
    rain: 0.0,
  },
  {
    id: "custom",
    title: "Interactive Parameter Tuner",
    badge: "Synthetic Tuner",
    badgeColor: "bg-purple-100 text-purple-800 border-purple-300",
    description: "Configure synthetic root/surface moisture, temperatures, and rainfall sliders to test inference.",
    sm50: 21.0,
    sm5: 22.5,
    t50: 26.0,
    t5: 27.0,
    rain: 5.0,
  },
];

export const DEFAULT_HISTORICAL_SUMMARIES: HistoricalSampleSummary[] = [
  {
    id: "HIST-001-DROUGHT",
    title: "Summer Drought Water Stress (May 2024)",
    badge: "Water Stress",
    badgeColor: "bg-amber-100 text-amber-800 border-amber-300",
    description: "Pre-monsoon summer dry period with high thermal load (33°C). Root moisture is depleted (12.1%).",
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
    description: "Major monsoon precipitation event (26.3 mm). Deep infiltration wavefront recharges 50 cm root zone.",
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
    description: "Stable moisture in the 18–20% optimal zone under moderate autumn temperatures (22–24°C).",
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
    description: "First arrival of monsoon infiltration wetting front after dry spell. Root moisture rises.",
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
    description: "Cool, dry post-harvest period. Gradual moisture drain from 15.5% toward deficit threshold.",
    input_start: "2024-02-12 08:30:00",
    input_end: "2024-02-13 08:15:00",
    target_timestamp: "2024-02-14T08:15:00",
    current_sm_50cm: 15.5,
    actual_future_sm_50cm: 14.6,
    historical_rain_24h_mm: 0.0,
  },
];

export const HORIZON_OPTIONS: HorizonChoice[] = ["1h", "4h", "8h", "12h", "15h", "24h", "48h"];

export function generateTimestamps(now: Date = new Date(), count: number = 96, stepMin: number = 15): string[] {
  const result: string[] = [];
  const start = new Date(now.getTime() - count * stepMin * 60 * 1000);
  for (let i = 0; i < count; i++) {
    result.push(new Date(start.getTime() + i * stepMin * 60 * 1000).toISOString());
  }
  return result;
}

export function synthesizeTimeSeries(
  sm50Base: number,
  sm5Base: number,
  t50Base: number,
  t5Base: number,
  rainEvent: number
): PredictPayload {
  const count = 96;
  const timestamps = generateTimestamps(new Date(), count, 15);
  const sm50: number[] = [];
  const sm5: number[] = [];
  const t50: number[] = [];
  const t5: number[] = [];
  const prec: number[] = [];

  for (let i = 0; i < count; i++) {
    const fraction = i / count;
    const diurnal = Math.sin(fraction * Math.PI * 2 - 1.2);
    t50.push(Number((t50Base + diurnal * 1.5).toFixed(2)));
    t5.push(Number((t5Base + diurnal * 4.2).toFixed(2)));

    const isRainStep = rainEvent > 0 && i >= 55 && i <= 62;
    const rainVal = isRainStep ? Number((rainEvent / 8 + (i % 2 === 0 ? 0.3 : -0.2)).toFixed(2)) : 0.0;
    prec.push(Math.max(0, rainVal));

    let sm5Val = sm5Base - (1 - fraction) * 0.4 + diurnal * 0.8;
    if (rainEvent > 0 && i >= 58) {
      sm5Val += rainEvent * 0.45 * Math.exp(-(count - i) * 0.04);
    }
    sm5.push(Number(Math.max(4.0, Math.min(50.0, sm5Val)).toFixed(2)));

    let sm50Val = sm50Base - (count - i) * 0.015;
    if (rainEvent > 0 && i >= 75) {
      sm50Val += rainEvent * 0.12 * ((i - 75) / 21);
    }
    sm50.push(Number(Math.max(6.0, Math.min(48.0, sm50Val)).toFixed(2)));
  }

  return {
    config_id: "iisc-berambadi-5feat-15min",
    timestamps,
    features: {
      SM_50cm: sm50,
      SM_5cm: sm5,
      Temp_50cm: t50,
      Temp_5cm: t5,
      Precipitation: prec,
    },
  };
}

export function generateSimulatedIncomingBatch(
  lastTimestamp: string,
  lastFeatures: PredictPayload["features"],
  steps: number = 8,
  mode: "drying" | "rain_pulse" | "equilibrium" = "drying"
): { timestamps: string[]; features: PredictPayload["features"] } {
  const baseMs = new Date(lastTimestamp).getTime();
  const timestamps: string[] = [];
  const sm50Arr: number[] = [];
  const sm5Arr: number[] = [];
  const t50Arr: number[] = [];
  const t5Arr: number[] = [];
  const rainArr: number[] = [];

  let sm50 = lastFeatures.SM_50cm.at(-1) ?? 18.0;
  let sm5 = lastFeatures.SM_5cm.at(-1) ?? 20.0;
  const t50 = lastFeatures.Temp_50cm.at(-1) ?? 25.0;
  let t5 = lastFeatures.Temp_5cm.at(-1) ?? 27.0;

  for (let s = 1; s <= steps; s++) {
    timestamps.push(new Date(baseMs + s * 15 * 60 * 1000).toISOString());
    let rain = 0.0;
    if (mode === "rain_pulse") {
      rain = s <= Math.max(2, Math.floor(steps / 2)) ? 1.8 : 0.2;
      sm5 = Math.min(50.0, sm5 + 1.4);
      sm50 = Math.min(48.0, sm50 + 0.12);
      t5 = Math.max(18.0, t5 - 0.3);
    } else if (mode === "drying") {
      sm5 = Math.max(4.0, sm5 - 0.25);
      sm50 = Math.max(6.0, sm50 - 0.08);
      t5 = Math.min(38.0, t5 + 0.15);
    } else {
      sm5 = Math.max(5.0, sm5 - 0.02);
      sm50 = Math.max(6.0, sm50 - 0.01);
    }
    sm50Arr.push(Number(sm50.toFixed(3)));
    sm5Arr.push(Number(sm5.toFixed(3)));
    t50Arr.push(Number(t50.toFixed(3)));
    t5Arr.push(Number(t5.toFixed(3)));
    rainArr.push(Number(rain.toFixed(3)));
  }

  return {
    timestamps,
    features: {
      SM_50cm: sm50Arr,
      SM_5cm: sm5Arr,
      Temp_50cm: t50Arr,
      Temp_5cm: t5Arr,
      Precipitation: rainArr,
    },
  };
}
