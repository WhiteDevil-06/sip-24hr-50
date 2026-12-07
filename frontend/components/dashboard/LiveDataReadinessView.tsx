"use client";

import { ArrowLeft, Cable, Cpu, Radio, ShieldAlert } from "lucide-react";

interface Props {
  onBack: () => void;
  onOpenSimulation: () => void;
}

const SUPPORTED_SENSORS = [
  { sensor: "Soil Moisture", depth: "5 cm", unit: "% VWC" },
  { sensor: "Soil Moisture", depth: "50 cm", unit: "% VWC" },
  { sensor: "Temperature", depth: "5 cm", unit: "°C" },
  { sensor: "Temperature", depth: "50 cm", unit: "°C" },
  { sensor: "Precipitation", depth: "Surface", unit: "mm / 15 min" },
];

export default function LiveDataReadinessView({ onBack, onOpenSimulation }: Props) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "10px" }}>
        <button type="button" className="back-btn" onClick={onBack}>
          <ArrowLeft size={14} /> Back to Dashboard
        </button>
        <button type="button" className="btn-secondary" onClick={onOpenSimulation}>
          Open Historical Simulation
        </button>
      </div>

      <section className="card" role="region" aria-label="Live data integration readiness">
        <div className="card-head" style={{ alignItems: "center" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
            <span className="entry-card-icon" style={{ width: "42px", height: "42px", marginBottom: 0 }}>
              <Radio size={20} />
            </span>
            <div>
              <h2 className="card-title" style={{ fontSize: "18px" }}>Live Data Integration</h2>
              <p className="card-sub">Hardware connectivity status and physical sensor contract</p>
            </div>
          </div>
          <span className="status-pill warn">
            <i className="dot" />
            Integration Ready — Physical Hardware Not Connected
          </span>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "10px", fontSize: "13.5px", color: "#334155", lineHeight: 1.65 }}>
          <p style={{ margin: 0 }}>
            SoilCast has been developed and evaluated using the IISc Berambadi dataset and its specified sensor configuration. Physical field sensors and telemetry hardware are not currently connected. Other sensor configurations require compatibility validation and potentially model adaptation and retraining.
          </p>
          <p style={{ margin: 0 }}>
            The backend includes prepared interfaces for future sensor-data integration, while current prediction workflows operate strictly on recorded historical episodes in Simulation.
          </p>
        </div>
      </section>

      <section className="card" role="region" aria-label="Supported sensor configuration">
        <div className="card-head">
          <div>
            <h2 className="card-title" style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <Cpu size={16} color="var(--primary)" /> Supported Sensor Configuration
            </h2>
            <p className="card-sub">Required five-feature physical sensor profile for inference compatibility</p>
          </div>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Sensor / Feature</th>
                <th>Depth</th>
                <th>Unit</th>
              </tr>
            </thead>
            <tbody>
              {SUPPORTED_SENSORS.map((row) => (
                <tr key={`${row.sensor}-${row.depth}`}>
                  <td><b>{row.sensor}</b></td>
                  <td>{row.depth}</td>
                  <td>{row.unit}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="summary-strip" style={{ marginTop: "14px", marginBottom: 0 }}>
          <span>Sampling interval: <b>15 minutes</b></span>
          <span>Input window: <b>96 observations (24 hours)</b></span>
          <span>Prediction target: <b>Soil Moisture at 50 cm (% VWC)</b></span>
        </div>

        <div className="notice warn" role="note" style={{ marginTop: "14px" }}>
          <ShieldAlert size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
          <div>
            <b>Important Disclaimer:</b> The currently trained models are specific to the IISc Berambadi dataset, its five-feature input profile and its observation cadence. Other sensor configurations require appropriate compatibility checks, data preparation and model adaptation or retraining.
          </div>
        </div>
      </section>

      <section className="card" role="region" aria-label="Future integration roadmap">
        <div className="card-head" style={{ marginBottom: "8px" }}>
          <div>
            <h2 className="card-title" style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <Cable size={16} color="var(--primary)" /> Future Integration Scope
            </h2>
          </div>
        </div>
        <p style={{ margin: 0, fontSize: "13px", color: "#475569", lineHeight: 1.65 }}>
          Connecting physical soil-moisture and temperature probes, automated rain-gauge telemetry ingestion, calibration validation, and closed-loop field deployment are planned future integration phases. API interface availability does not indicate an active hardware deployment.
        </p>
      </section>
    </div>
  );
}
