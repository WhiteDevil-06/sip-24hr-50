"""
Unit & Integration Tests for Phase 7 Backend Research Endpoints:
  - /api/v1/predict/compare-models
  - /api/v1/predict/multi-horizon
  - /api/v1/predict/trajectory
  - /api/v1/predict/rainfall-scenarios
  - /api/v1/research-benchmarks
  - Phase 6 config_id rejection across new endpoints
"""

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app


def _load_sample_payload(idx: int = 0) -> dict:
    with open("data/historical_samples.json", "r", encoding="utf-8") as f:
        s = json.load(f)[idx]
    return {"timestamps": s["timestamps"], "features": s["features"]}


def test_compare_models_endpoint():
    payload = _load_sample_payload(0)
    with TestClient(app) as client:
        r = client.post("/api/v1/predict/compare-models", json=payload)
        assert r.status_code == 200
        body = r.json()
        ids = [m["model_id"] for m in body["models"]]
        assert ids == ["lstm", "gru", "xgboost", "persistence"]
        for m in body["models"]:
            assert isinstance(m["predicted_sm_50cm"], float)
            assert m["irrigation_advisory"]["recommendation"] in {
                "CRITICAL_DEFICIT", "DEFICIT_ALERT", "OPTIMAL_MOISTURE", "EXCESS_MOISTURE"
            }


def test_multi_horizon_endpoint():
    payload = _load_sample_payload(0)
    payload["arch"] = "gru"
    with TestClient(app) as client:
        r = client.post("/api/v1/predict/multi-horizon", json=payload)
        assert r.status_code == 200
        body = r.json()
        labels = [h["horizon_label"] for h in body["horizons"]]
        assert labels == ["1h", "4h", "8h", "12h", "15h", "24h", "48h"]


def test_multi_horizon_xgboost_endpoint():
    payload = _load_sample_payload(0)
    payload["arch"] = "xgboost"
    with TestClient(app) as client:
        r = client.post("/api/v1/predict/multi-horizon", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert body["model_arch"] == "direct_xgboost_7models"
        labels = [h["horizon_label"] for h in body["horizons"]]
        assert labels == ["1h", "4h", "8h", "12h", "15h", "24h", "48h"]
        for h in body["horizons"]:
            assert isinstance(h["predicted_sm_50cm"], float)
            assert h["irrigation_advisory"]["recommendation"] in {
                "CRITICAL_DEFICIT", "DEFICIT_ALERT", "OPTIMAL_MOISTURE", "EXCESS_MOISTURE"
            }


def test_trajectory_endpoint():
    payload = _load_sample_payload(0)
    payload["arch"] = "gru"
    with TestClient(app) as client:
        r = client.post("/api/v1/predict/trajectory", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert len(body["trajectory"]) == 24
        assert body["trajectory"][0]["hour_offset"] == 1
        assert body["trajectory"][-1]["hour_offset"] == 24
        wa = body["window_analysis"]
        assert "min_predicted_sm" in wa
        assert "threshold_crossed" in wa


def test_rainfall_scenarios_endpoint():
    payload = _load_sample_payload(4)  # HIST-005-WINTER
    payload["custom_rain_mm"] = 12.0
    with TestClient(app) as client:
        r = client.post("/api/v1/predict/rainfall-scenarios", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert len(body["scenarios"]) == 4
        assert "conditional" in body["disclaimer"].lower()
        no_rain = body["scenarios"][0]
        heavy_rain = body["scenarios"][2]
        assert heavy_rain["trajectory"][-1]["predicted_sm_50cm"] > no_rain["trajectory"][-1]["predicted_sm_50cm"]


def test_research_benchmarks_and_compatibility_guard():
    payload = _load_sample_payload(0)
    payload["config_id"] = "shallow-30cm-hourly"
    with TestClient(app) as client:
        r_bench = client.get("/api/v1/research-benchmarks")
        assert r_bench.status_code == 200
        bench = r_bench.json()
        assert bench["phase1_model_comparison"] is not None
        assert bench["phase2_multi_horizon"] is not None
        assert bench["phase3_forecast_window"] is not None
        assert bench["phase4_rainfall_scenarios"] is not None

        for ep in [
            "/api/v1/predict/compare-models",
            "/api/v1/predict/multi-horizon",
            "/api/v1/predict/trajectory",
            "/api/v1/predict/rainfall-scenarios",
        ]:
            r_err = client.post(ep, json=payload)
            assert r_err.status_code == 422
