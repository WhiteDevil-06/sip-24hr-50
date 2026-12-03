"""
Phase 8: Final End-to-End Workflow Validation Suite (Tests A through H).

Tests:
  A - Historical prediction: real historical observations -> forecast -> decision
  B - Custom simulation: synthetic 96x5 historical sequence -> forecast -> decision
  C - Multi-horizon comparison: same input -> 1h..48h predictions & timestamps
  D - Model comparison: same input -> LSTM, GRU, XGBoost, Persistence
  E - Forecast-window irrigation decision: 24h trajectory -> crossing & crossing hour
  F - Future rainfall scenarios: 0mm, 5mm, 25mm conditional forecasts & deltas
  G - Repeated rolling inference: initial -> new observations -> updated prediction & history
  H - Unsupported physical configuration: incompatible setup -> validation message -> 422 rejected
"""

import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app
from app.model_loader import get_model


def _make_synthetic_window(sm50_base: float = 14.5, rain_total: float = 0.0) -> dict:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    ts = [(now - timedelta(minutes=15 * (95 - i))).isoformat() for i in range(96)]
    return {
        "config_id": "iisc-berambadi-5feat-15min",
        "timestamps": ts,
        "features": {
            "SM_50cm": [round(sm50_base - 0.01 * i, 2) for i in range(96)],
            "SM_5cm": [round(sm50_base - 2.0, 2) for _ in range(96)],
            "Temp_50cm": [28.0] * 96,
            "Temp_5cm": [31.0] * 96,
            "Precipitation": [round(rain_total / 8.0, 2) if 55 <= i <= 62 else 0.0 for i in range(96)],
        },
    }


def test_phase8_workflows_a_through_h():
    with TestClient(app) as client:
        # Test A: Historical prediction
        hist_detail = client.get("/api/v1/historical-samples/HIST-001-DROUGHT").json()
        hist_payload = {
            "config_id": "iisc-berambadi-5feat-15min",
            "timestamps": hist_detail["timestamps"],
            "features": hist_detail["features"],
        }
        r_a = client.post("/api/v1/predict", json=hist_payload)
        assert r_a.status_code == 200
        assert r_a.json()["irrigation_advisory"]["action_required"] is True

        # Test B: Custom simulation
        sim_payload = _make_synthetic_window(sm50_base=14.5, rain_total=0.0)
        r_b = client.post("/api/v1/predict", json=sim_payload)
        assert r_b.status_code == 200
        assert "predicted_sm_50cm" in r_b.json()

        # Test C: Multi-horizon comparison
        r_c = client.post("/api/v1/predict/multi-horizon", json={**hist_payload, "arch": "gru"})
        assert r_c.status_code == 200
        horizons = r_c.json()["horizons"]
        assert [h["horizon_label"] for h in horizons] == ["1h", "4h", "8h", "12h", "15h", "24h", "48h"]
        assert len({h["forecast_timestamp"] for h in horizons}) == 7

        # Test D: Model comparison
        r_d = client.post("/api/v1/predict/compare-models", json=hist_payload)
        assert r_d.status_code == 200
        assert [m["model_id"] for m in r_d.json()["models"]] == ["lstm", "gru", "xgboost", "persistence"]

        # Test E: Forecast-window irrigation decision
        r_e = client.post("/api/v1/predict/trajectory", json={**hist_payload, "arch": "gru"})
        assert r_e.status_code == 200
        e_body = r_e.json()
        assert len(e_body["trajectory"]) == 24
        assert e_body["window_analysis"]["threshold_crossed"] is True
        assert e_body["window_analysis"]["estimated_crossing_hour"] is not None

        # Test F: Future rainfall scenarios
        r_f = client.post("/api/v1/predict/rainfall-scenarios", json={**hist_payload, "custom_rain_mm": 15.0})
        assert r_f.status_code == 200
        f_scenarios = r_f.json()["scenarios"]
        assert [s["scenario_id"] for s in f_scenarios] == ["no_rain", "light_rain", "heavy_rain", "custom_rain"]
        assert f_scenarios[2]["delta_end_vs_no_rain"] > f_scenarios[0]["delta_end_vs_no_rain"]

        # Test G: Repeated rolling inference (weights unchanged)
        model = get_model()
        w_before = hashlib.sha256(b"".join(p.cpu().numpy().tobytes() for p in model.state_dict().values())).hexdigest()
        ep = client.get("/api/v1/rolling-episodes/ROLL-001-STORM").json()
        init_win = {"timestamps": ep["timestamps"][:96], "features": {k: v[:96] for k, v in ep["features"].items()}}
        p0 = client.post("/api/v1/predict", json=init_win).json()
        step1 = client.post("/api/v1/predict/rolling-step", json={
            "current_window": init_win,
            "new_timestamps": ep["timestamps"][96:104],
            "new_features": {k: v[96:104] for k, v in ep["features"].items()},
            "previous_history": [{
                "step_index": 0,
                "input_window_end": p0["input_window_end"],
                "forecast_timestamp": p0["forecast_timestamp"],
                "current_sm_50cm": p0["current_sm_50cm"],
                "predicted_sm_50cm": p0["predicted_sm_50cm"],
                "predicted_change_24h": p0["predicted_change_24h"],
                "delta_from_previous_prediction": None,
                "rain_last_window_mm": sum(init_win["features"]["Precipitation"]),
                "irrigation_advisory": p0["irrigation_advisory"],
            }],
        })
        assert step1.status_code == 200
        assert step1.json()["model_weights_unchanged"] is True
        assert len(step1.json()["history"]) == 2
        w_after = hashlib.sha256(b"".join(p.cpu().numpy().tobytes() for p in model.state_dict().values())).hexdigest()
        assert w_before == w_after

        # Test H: Unsupported physical configuration
        val_bad = client.post("/api/v1/physical-configs/validate", json={"config_id": "shallow-30cm-hourly"})
        assert val_bad.status_code == 200
        assert val_bad.json()["compatible"] is False
        r_h = client.post("/api/v1/predict", json={**hist_payload, "config_id": "shallow-30cm-hourly"})
        assert r_h.status_code == 422
