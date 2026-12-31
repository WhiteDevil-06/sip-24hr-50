"""Regression tests for API security hardening, input bounds, and caching."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

import pytest
from fastapi.testclient import TestClient

from app.main import app, reset_rate_limiter
from app import research_loader

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=False) as session:
        yield session


@pytest.fixture(autouse=True)
def _clean_limiter():
    reset_rate_limiter()
    yield
    reset_rate_limiter()


@pytest.fixture
def sample_payload():
    sample = json.loads((ROOT / "data" / "historical_samples.json").read_text(encoding="utf-8"))[0]
    return {"config_id": "iisc-berambadi-5feat-15min", "timestamps": sample["timestamps"], "features": sample["features"]}


def test_security_headers_on_api_routes(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "permissions-policy" in r.headers
    assert "default-src 'none'" in r.headers["content-security-policy"]

    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "content-security-policy" not in docs.headers


@pytest.mark.parametrize("feature,value", [
    ("Temp_5cm", 1000.0),
    ("Temp_50cm", 80.1),
    ("Temp_5cm", -50.1),
    ("Precipitation", 500.1),
    ("Precipitation", 1e30),
])
def test_upper_and_sensor_bounds_rejected(client, sample_payload, feature, value):
    sample_payload["features"][feature][-1] = value
    r = client.post("/api/v1/predict", json=sample_payload)
    assert r.status_code == 400


def test_mixed_aware_timezone_offsets_rejected(client, sample_payload):
    t0 = datetime(2024, 5, 1, 0, 0, tzinfo=timezone.utc)
    ist = timezone(timedelta(hours=5, minutes=30))
    sample_payload["timestamps"] = [
        (t0 + timedelta(minutes=15 * i)).astimezone(ist if i % 2 else timezone.utc).isoformat()
        for i in range(96)
    ]
    r = client.post("/api/v1/predict", json=sample_payload)
    assert r.status_code == 422


def test_config_id_length_bounded(client, sample_payload):
    long_id = "A" * 200
    assert client.post("/api/v1/physical-configs/validate", json={"config_id": long_id}).status_code == 422
    sample_payload["config_id"] = long_id
    assert client.post("/api/v1/predict", json=sample_payload).status_code == 400


def test_rolling_step_forbids_extras_and_bounds_history(client):
    ep = json.loads((ROOT / "data" / "rolling_episodes.json").read_text(encoding="utf-8"))[0]
    init_win = {
        "config_id": "iisc-berambadi-5feat-15min",
        "timestamps": ep["timestamps"][:96],
        "features": {k: v[:96] for k, v in ep["features"].items()},
    }
    base = {
        "current_window": init_win,
        "new_timestamps": ep["timestamps"][96:100],
        "new_features": {k: v[96:100] for k, v in ep["features"].items()},
        "previous_history": [],
    }
    assert client.post("/api/v1/predict/rolling-step", json={**base, "unexpected": 1}).status_code == 400

    forged = {
        "step_index": -1,
        "input_window_end": "2024-07-14T23:45:00",
        "forecast_timestamp": "2024-07-15T23:45:00",
        "current_sm_50cm": 20.0,
        "predicted_sm_50cm": 999999.0,
        "predicted_change_24h": 0.0,
        "delta_from_previous_prediction": None,
        "rain_last_window_mm": -5.0,
        "irrigation_advisory": {
            "recommendation": "OPTIMAL_MOISTURE",
            "action_required": False,
            "urgency": "none",
            "current_value": 20.0,
            "predicted_value": 20.0,
            "optimal_range_min": 18.0,
            "optimal_range_max": 35.0,
            "wilting_point": 10.0,
            "field_capacity": 35.0,
            "explanation": "ok",
        },
    }
    assert client.post("/api/v1/predict/rolling-step", json={**base, "previous_history": [forged]}).status_code == 400

    valid_rec = {**forged, "step_index": 0, "predicted_sm_50cm": 20.0, "rain_last_window_mm": 0.0}
    assert client.post("/api/v1/predict/rolling-step", json={**base, "previous_history": [valid_rec] * 97}).status_code == 400

    assert client.post(
        "/api/v1/predict/rolling-step",
        json={
            **base,
            "new_timestamps": ep["timestamps"][96:] + ["2024-07-16T00:00:00"],
            "new_features": {k: v[96:] + [0.0] for k, v in ep["features"].items()},
        },
    ).status_code == 400


def test_rate_limit_and_body_size_cap(client, sample_payload, monkeypatch):
    monkeypatch.setenv("SOILCAST_RATE_LIMIT_PER_MIN", "2")
    assert client.post("/api/v1/predict", json=sample_payload).status_code == 200
    assert client.post("/api/v1/predict", json=sample_payload).status_code == 200
    r429 = client.post("/api/v1/predict", json=sample_payload)
    assert r429.status_code == 429
    assert "retry-after" in r429.headers

    monkeypatch.setenv("SOILCAST_MAX_BODY_BYTES", "100")
    r413 = client.post("/api/v1/predict", json=sample_payload)
    assert r413.status_code == 413


def test_404_does_not_echo_input_or_list_ids(client):
    r1 = client.get("/api/v1/historical-samples/UNKNOWN_PROBE_TOKEN")
    assert r1.status_code == 404
    assert "UNKNOWN_PROBE_TOKEN" not in r1.text
    assert "HIST-001-DROUGHT" not in r1.text

    r2 = client.get("/api/v1/rolling-episodes/UNKNOWN_ROLL_TOKEN")
    assert r2.status_code == 404
    assert "UNKNOWN_ROLL_TOKEN" not in r2.text
    assert "ROLL-001-STORM" not in r2.text


def test_research_benchmarks_cached():
    first = research_loader.load_research_benchmarks()
    second = research_loader.load_research_benchmarks()
    assert first["phase1_model_comparison"] is second["phase1_model_comparison"]


def test_no_unsafe_torch_load():
    pattern = re.compile(r"torch\.load\((?:[^()]|\([^()]*\))*\)")
    offenders = []
    for folder in ("backend", "src", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for match in pattern.findall(text):
                if "weights_only=True" not in match:
                    offenders.append(f"{path.relative_to(ROOT)}: {match}")
    assert not offenders, f"Found torch.load without weights_only=True: {offenders}"
