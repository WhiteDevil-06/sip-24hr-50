"""
Tests for Phase 6: Physical Configuration & Model Compatibility Validation.
"""

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app


def test_list_physical_configs_contains_supported_and_examples():
    with TestClient(app) as client:
        r = client.get("/api/v1/physical-configs")
        assert r.status_code == 200
        data = r.json()
        assert data["supported"]["config_id"] == "iisc-berambadi-5feat-15min"
        assert data["supported"]["compatible"] is True
        assert len(data["supported"]["sensors"]) == 5
        assert len(data["unsupported_examples"]) >= 2


def test_validate_physical_config_accepts_supported_and_rejects_mismatches():
    with TestClient(app) as client:
        r_ok = client.post(
            "/api/v1/physical-configs/validate",
            json={"config_id": "iisc-berambadi-5feat-15min"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["compatible"] is True
        assert r_ok.json()["issues"] == []

        r_bad1 = client.post(
            "/api/v1/physical-configs/validate",
            json={"config_id": "shallow-30cm-hourly"},
        )
        assert r_bad1.status_code == 200
        b1 = r_bad1.json()
        assert b1["compatible"] is False
        assert any("sampling interval" in i.lower() for i in b1["issues"])
        assert "retraining" in b1["adaptation_guidance"].lower()

        r_bad2 = client.post(
            "/api/v1/physical-configs/validate",
            json={"config_id": "raw-ratio-units-15min"},
        )
        assert r_bad2.status_code == 200
        assert r_bad2.json()["compatible"] is False
        assert any("unit mismatch" in i.lower() for i in r_bad2.json()["issues"])


def test_predict_rejects_incompatible_physical_config_with_422():
    with open("data/historical_samples.json", "r", encoding="utf-8") as f:
        sample = json.load(f)[0]

    payload = {
        "config_id": "shallow-30cm-hourly",
        "timestamps": sample["timestamps"],
        "features": sample["features"],
    }
    with TestClient(app) as client:
        r = client.post("/api/v1/predict", json=payload)
        assert r.status_code == 422
        detail = r.json()["detail"]
        assert "incompatible" in str(detail).lower()


def test_rolling_step_enforces_physical_config_and_preserves_config_id():
    with open("data/rolling_episodes.json", "r", encoding="utf-8") as f:
        ep = json.load(f)[0]

    base_window = {
        "timestamps": ep["timestamps"][:96],
        "features": {k: v[:96] for k, v in ep["features"].items()},
    }
    new_timestamps = ep["timestamps"][96:100]
    new_features = {k: v[96:100] for k, v in ep["features"].items()}

    with TestClient(app) as client:
        # 1. Unsupported config_id must be rejected with HTTP 422 before inference
        bad_req = {
            "current_window": {**base_window, "config_id": "shallow-30cm-hourly"},
            "new_timestamps": new_timestamps,
            "new_features": new_features,
            "previous_history": [],
        }
        r_bad = client.post("/api/v1/predict/rolling-step", json=bad_req)
        assert r_bad.status_code == 422
        assert "incompatible" in str(r_bad.json()["detail"]).lower()

        # 2. Valid supported config_id must succeed and be preserved on updated_window
        good_req = {
            "current_window": {**base_window, "config_id": "iisc-berambadi-5feat-15min"},
            "new_timestamps": new_timestamps,
            "new_features": new_features,
            "previous_history": [],
        }
        r_ok = client.post("/api/v1/predict/rolling-step", json=good_req)
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["status"] == "success"
        assert body["model_weights_unchanged"] is True
        assert body["updated_window"]["config_id"] == "iisc-berambadi-5feat-15min"
        assert len(body["updated_window"]["timestamps"]) == 96
