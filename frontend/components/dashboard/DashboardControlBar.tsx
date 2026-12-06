"use client";

import { ArrowLeft, RefreshCw } from "lucide-react";
import type { HistoricalSampleSummary, PredictPayload } from "../../lib/api";
import type { ModelChoice } from "../types";

interface Props {
  busy: boolean;
  isCompatible: boolean;
  samplesList: HistoricalSampleSummary[];
  selectedHistoricalId: string;
  onChangeHistoricalId: (id: string) => void;
  selectedModel: ModelChoice;
  onChangeSelectedModel: (m: ModelChoice) => void;
  hasResults: boolean;
  hasPendingChanges: boolean;
  onRunPrediction: () => void;
  onBackToEntry: () => void;
  currentInput: PredictPayload | null;
}

const MODEL_OPTIONS: { id: ModelChoice; label: string }[] = [
  { id: "lstm", label: "LSTM" },
  { id: "gru", label: "GRU" },
  { id: "xgboost", label: "XGBoost" },
  { id: "persistence", label: "Persistence" },
];

export function modelLabel(m: ModelChoice): string {
  if (m === "lstm") return "LSTM";
  if (m === "gru") return "GRU";
  if (m === "xgboost") return "XGBoost";
  return "Naïve Persistence";
}

export default function DashboardControlBar({
  busy,
  isCompatible,
  samplesList,
  selectedHistoricalId,
  onChangeHistoricalId,
  selectedModel,
  onChangeSelectedModel,
  hasResults,
  hasPendingChanges,
  onRunPrediction,
  onBackToEntry,
  currentInput,
}: Props) {
  const selectedSample = samplesList.find((s) => s.id === selectedHistoricalId);
  const inputStart =
    currentInput?.timestamps[0]?.replace("T", " ").slice(0, 16) ??
    selectedSample?.input_start?.slice(0, 16) ??
    "—";
  const inputEnd =
    currentInput?.timestamps.at(-1)?.replace("T", " ").slice(0, 16) ??
    selectedSample?.input_end?.slice(0, 16) ??
    "—";

  return (
    <section className="card control-bar" aria-label="Simulation input selection">
      <div
        className="control-row"
        style={{
          alignItems: "center",
          justifyContent: "space-between",
          borderBottom: "1px solid #f1f5f9",
          paddingBottom: "10px",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "12px", flexWrap: "wrap" }}>
          <button type="button" className="back-btn" onClick={onBackToEntry}>
            <ArrowLeft size={14} /> Back to Dashboard
          </button>
          <div>
            <h2 className="card-title" style={{ margin: 0 }}>Historical Simulation</h2>
            <p className="card-sub" style={{ margin: 0 }}>
              Select an IISc Berambadi historical episode and benchmark model to forecast all seven horizons.
            </p>
          </div>
        </div>
      </div>

      <div className="control-row" style={{ alignItems: "flex-end" }}>
        <div className="control-group" style={{ minWidth: "260px", flex: "1 1 300px" }}>
          <label className="control-label" htmlFor="sim-episode-select">
            Historical Episode (IISc Berambadi 2024)
          </label>
          <select
            id="sim-episode-select"
            aria-label="Select historical episode"
            className="select-input"
            style={{ width: "100%" }}
            value={selectedHistoricalId}
            onChange={(e) => onChangeHistoricalId(e.target.value)}
          >
            {samplesList.map((s) => (
              <option key={s.id} value={s.id}>
                {s.id} — {s.title}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <span className="control-label">Benchmark Model</span>
          <div className="segmented" role="group" aria-label="Benchmark forecasting model">
            {MODEL_OPTIONS.map((m) => (
              <button
                key={m.id}
                type="button"
                aria-pressed={selectedModel === m.id}
                className={`seg-btn ${selectedModel === m.id ? "active" : ""}`}
                onClick={() => onChangeSelectedModel(m.id)}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        <div className="control-group">
          <button
            type="button"
            className="btn-primary"
            style={{ minHeight: "36px", padding: "0 18px" }}
            onClick={onRunPrediction}
            disabled={busy || !isCompatible}
          >
            <RefreshCw size={14} className={busy ? "spin" : ""} />
            {busy
              ? "Running..."
              : hasResults && hasPendingChanges
              ? "RUN PREDICTION •"
              : "RUN PREDICTION"}
          </button>
        </div>
      </div>

      {selectedSample && (
        <div className="context-strip tabular">
          <span>
            Episode: <b>{selectedSample.id}</b>
          </span>
          <span>
            24h Input Window: <b>{inputStart} → {inputEnd}</b>
          </span>
          <span>
            Observed SM_50cm: <b>{selectedSample.current_sm_50cm.toFixed(1)}% VWC</b>
          </span>
          <span>
            Past 24h Rainfall: <b>{selectedSample.historical_rain_24h_mm.toFixed(1)} mm</b>
          </span>
        </div>
      )}
    </section>
  );
}
