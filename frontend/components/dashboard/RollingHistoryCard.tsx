"use client";

import type { RollingStepRecord } from "../../lib/api";
import { advisoryBadgeText } from "./IrrigationDecisionCard";

export default function RollingHistoryCard({ rollingHistory }: { rollingHistory: RollingStepRecord[] }) {
  if (rollingHistory.length === 0) return null;

  return (
    <section className="card" role="region" aria-label="Rolling window update history">
      <div className="card-head">
        <div>
          <h2 className="card-title">Rolling Window Update History (Frozen LSTM Weights)</h2>
          <p className="card-sub">Step-by-step FIFO 96-step inference record without retraining</p>
        </div>
      </div>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Step</th>
              <th>Window End</th>
              <th>Observed SM</th>
              <th>+24h Forecast</th>
              <th>Δ vs Prior</th>
              <th>24h Rain</th>
              <th>Advisory</th>
            </tr>
          </thead>
          <tbody>
            {rollingHistory.map((h) => (
              <tr key={h.step_index}>
                <td><b>#{h.step_index}</b></td>
                <td>{h.input_window_end.replace("T", " ").slice(0, 16)}</td>
                <td>{h.current_sm_50cm.toFixed(2)}%</td>
                <td style={{ fontWeight: 700, color: "var(--primary-hover)" }}>{h.predicted_sm_50cm.toFixed(2)}%</td>
                <td>
                  {h.delta_from_previous_prediction === null
                    ? "Initial"
                    : `${h.delta_from_previous_prediction >= 0 ? "+" : ""}${h.delta_from_previous_prediction.toFixed(2)} pp`}
                </td>
                <td>{h.rain_last_window_mm.toFixed(2)} mm</td>
                <td>{advisoryBadgeText(h.irrigation_advisory.recommendation)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
