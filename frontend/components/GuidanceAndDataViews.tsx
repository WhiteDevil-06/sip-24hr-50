"use client";

import { useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, Database, Download, HelpCircle, Search, Sprout } from "lucide-react";
import type { PredictPayload } from "../lib/api";

export function IrrigationGuidanceView() {
  return (
    <div style={{ display: "grid", gap: "16px" }}>
      <article className="panel">
        <div className="panel-title">
          <span className="panel-icon mint"><Sprout size={18} /></span>
          <h2>Agronomic Soil Water Management Thresholds</h2>
        </div>
        <p className="sub">Configured root-zone volumetric water content (VWC) decision bounds for 50 cm depth (site-specific reference)</p>

        <div className="compare-matrix" style={{ marginTop: "14px" }}>
          <div className="compare-row header">
            <span>Moisture Zone</span>
            <span>Range (% VWC)</span>
            <span>Agronomic Meaning &amp; Recommended Action</span>
          </div>
          <div className="compare-row">
            <span><b>Field Capacity (Saturation)</b></span>
            <span>&gt; 35.0%</span>
            <span>Soil pore space is saturated. Gravitational drainage occurs; no irrigation needed.</span>
          </div>
          <div className="compare-row">
            <span><b>Optimal Root Zone</b></span>
            <span>18.0% – 35.0%</span>
            <span>Healthy water availability for transpiration and nutrient uptake. No irrigation required.</span>
          </div>
          <div className="compare-row">
            <span><b>Management Allowed Depletion (MAD)</b></span>
            <span>10.0% – 18.0%</span>
            <span>Deficit alert zone. Schedule irrigation within the forecast window to prevent crop water stress.</span>
          </div>
          <div className="compare-row">
            <span><b>Permanent Wilting Point (PWP)</b></span>
            <span>&lt; 10.0%</span>
            <span>Critical deficit zone. Immediate emergency irrigation required to avoid yield loss.</span>
          </div>
        </div>

        <div className="insight-box" style={{ marginTop: "16px" }}>
          <HelpCircle size={20} />
          <div>
            <b>Important Scope &amp; Threshold Caveat</b>
            <p>
              The forecasting model predicts root-zone moisture (`SM_50cm`), while this separate decision layer compares predictions against configured thresholds (`18.0%` MAD, `10.0%` PWP). Optimal VWC thresholds vary by soil texture and crop root depth and are not claimed to be universally valid without site calibration.
            </p>
          </div>
        </div>
      </article>
    </div>
  );
}

export function ScenarioDataView({ currentInput, label }: { currentInput: PredictPayload | null; label: string }) {
  const [searchQuery, setSearchQuery] = useState("");
  const [sortAsc, setSortAsc] = useState(true);
  const [tablePage, setTablePage] = useState(1);
  const PAGE_SIZE = 25;

  const allTableRows = useMemo(() => {
    if (!currentInput) return [];
    const rows = [];
    for (let i = 0; i < currentInput.timestamps.length; i++) {
      const rawTs = currentInput.timestamps[i];
      const parsed = new Date(rawTs);
      const timeStr = isNaN(parsed.getTime())
        ? rawTs.slice(11, 16) || rawTs
        : parsed.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
      rows.push({
        step: i + 1,
        time: timeStr,
        fullTs: rawTs,
        sm50: currentInput.features.SM_50cm[i],
        sm5: currentInput.features.SM_5cm[i],
        temp50: currentInput.features.Temp_50cm[i],
        temp5: currentInput.features.Temp_5cm[i],
        rain: currentInput.features.Precipitation[i],
      });
    }
    const filtered = rows.filter((r) => r.time.includes(searchQuery) || r.fullTs.includes(searchQuery));
    return sortAsc ? filtered : filtered.reverse();
  }, [currentInput, searchQuery, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(allTableRows.length / PAGE_SIZE));
  const paginatedRows = useMemo(() => {
    const start = (tablePage - 1) * PAGE_SIZE;
    return allTableRows.slice(start, start + PAGE_SIZE);
  }, [allTableRows, tablePage]);

  useEffect(() => {
    setTablePage(1);
  }, [searchQuery, label]);

  function exportCsv() {
    if (!allTableRows.length) return;
    const header = "Step,Time,Full_Timestamp,SM_50cm_Percent,SM_5cm_Percent,Temp_50cm_C,Temp_5cm_C,Precipitation_mm\n";
    const body = allTableRows
      .map((r) => `${r.step},${r.time},${r.fullTs},${r.sm50},${r.sm5},${r.temp50},${r.temp5},${r.rain}`)
      .join("\n");
    const blob = new Blob([header + body], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `soilcast-${label}-96steps.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <article className="panel">
      <div className="panel-head">
        <div>
          <div className="panel-title">
            <span className="panel-icon blue"><Database size={18} /></span>
            <h2>Active Input Sensor Sequence (96 Time-Steps, 15m Cadence)</h2>
          </div>
          <p>Inspect, paginate, filter, and export the active 24h sliding window ({label})</p>
        </div>
        <button className="primary-btn" onClick={exportCsv}>
          <Download size={14} /> Export CSV ({allTableRows.length} rows)
        </button>
      </div>

      <div style={{ display: "flex", gap: "10px", margin: "14px 0", alignItems: "center", flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "8px", padding: "8px 12px", border: "1px solid #dce3ed", borderRadius: "8px", background: "#fff", flex: 1, maxWidth: "280px" }}>
          <Search size={14} color="#8a98ad" />
          <input
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search time or date..."
            style={{ border: 0, outline: 0, fontSize: "11px", width: "100%" }}
          />
        </div>
        <button className="outline-btn" onClick={() => setSortAsc(!sortAsc)}>
          Sort {sortAsc ? "Oldest First ↑" : "Newest First ↓"}
        </button>
        <small style={{ color: "#8a98ad", marginLeft: "auto" }}>
          Total Observations: <b>{allTableRows.length}</b>
        </small>
      </div>

      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "11px", textAlign: "left" }}>
          <thead>
            <tr style={{ background: "#f7f9fc", borderBottom: "1px solid #edf1f7", color: "#77879e" }}>
              <th style={{ padding: "10px 12px" }}>Step</th>
              <th style={{ padding: "10px 12px" }}>Time (15m)</th>
              <th style={{ padding: "10px 12px" }}>SM_50cm (% VWC)</th>
              <th style={{ padding: "10px 12px" }}>SM_5cm (% VWC)</th>
              <th style={{ padding: "10px 12px" }}>Temp_50cm (°C)</th>
              <th style={{ padding: "10px 12px" }}>Temp_5cm (°C)</th>
              <th style={{ padding: "10px 12px" }}>Rainfall (mm)</th>
            </tr>
          </thead>
          <tbody>
            {paginatedRows.map((r) => (
              <tr key={r.step} style={{ borderBottom: "1px solid #edf1f7" }}>
                <td style={{ padding: "9px 12px", color: "#8897ad" }}>#{r.step}</td>
                <td style={{ padding: "9px 12px", fontWeight: 700, color: "#25344f" }}>{r.time}</td>
                <td style={{ padding: "9px 12px", color: "#1e685c", fontWeight: 600 }}>{r.sm50.toFixed(2)}%</td>
                <td style={{ padding: "9px 12px" }}>{r.sm5.toFixed(2)}%</td>
                <td style={{ padding: "9px 12px" }}>{r.temp50.toFixed(1)}°C</td>
                <td style={{ padding: "9px 12px" }}>{r.temp5.toFixed(1)}°C</td>
                <td style={{ padding: "9px 12px", color: r.rain > 0 ? "#2b70b5" : "#8897ad" }}>
                  {r.rain > 0 ? `${r.rain.toFixed(1)} mm` : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="pagination-bar">
        <span>
          Showing {allTableRows.length > 0 ? (tablePage - 1) * PAGE_SIZE + 1 : 0} –{" "}
          {Math.min(tablePage * PAGE_SIZE, allTableRows.length)} of {allTableRows.length} observations
        </span>
        <div className="pagination-controls">
          <button
            className="outline-btn"
            disabled={tablePage === 1}
            onClick={() => setTablePage((p) => Math.max(1, p - 1))}
            style={{ padding: "4px 8px", fontSize: "11px" }}
          >
            <ChevronLeft size={13} style={{ display: "inline", verticalAlign: "middle" }} /> Prev
          </button>
          <span style={{ fontWeight: 700, margin: "0 4px" }}>
            Page {tablePage} of {totalPages}
          </span>
          <button
            className="outline-btn"
            disabled={tablePage >= totalPages}
            onClick={() => setTablePage((p) => Math.min(totalPages, p + 1))}
            style={{ padding: "4px 8px", fontSize: "11px" }}
          >
            Next <ChevronRight size={13} style={{ display: "inline", verticalAlign: "middle" }} />
          </button>
        </div>
      </div>
    </article>
  );
}
