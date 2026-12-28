"""Regression checks for the serving contract and complete observation policy."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app import model_loader
from experiments.forecast_window.dataset import build_trajectory_windows
from experiments.multi_horizon.dataset import build_multi_horizon_windows
from experiments.rainfall_scenarios.models import build_conditioned_windows
from src.preprocessing import COMMON_FEATURES, PreprocessingPipeline, load_raw_dataset, load_scalers


@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=False) as session:
        yield session


@pytest.fixture
def payload():
    sample = json.loads(Path("data/historical_samples.json").read_text(encoding="utf-8"))[0]
    return {key: sample[key] for key in ("timestamps", "features")}


@pytest.mark.parametrize("key,value", [
    ("SM_50cm", True), ("SM_5cm", -1), ("SM_50cm", 150), ("SM_50cm", "22"),
    ("Temp_5cm", float("nan")), ("Temp_50cm", float("inf")),
    ("Precipitation", -0.1), ("unknown", 0),
])
def test_invalid_physical_data(client, payload, key, value):
    payload["features"].setdefault(key, [0] * 96)[-1] = value
    result = client.post("/api/v1/predict", content=json.dumps(payload),
                         headers={"Content-Type": "application/json"})
    assert result.status_code == 400
    assert "detail" in result.json()


def test_mixed_timestamps(client, payload):
    payload["timestamps"][0] += "Z"
    assert client.post("/api/v1/predict", json=payload).status_code == 422


def test_invalid_rolling_input(client, payload):
    body = {"current_window": payload, "new_timestamps": ["2024-05-07T16:30:00Z"],
            "new_features": {key: values[-1:] for key, values in payload["features"].items()}}
    assert client.post("/api/v1/predict/rolling-step", json=body).status_code == 422
    body["new_features"]["Precipitation"] = [-1]
    assert client.post("/api/v1/predict/rolling-step", json=body).status_code == 400


def test_config_and_rain(client, payload):
    url = "/api/v1/physical-configs/validate"
    assert client.post(url, json={}).json()["compatible"] is False
    config = client.get("/api/v1/physical-configs").json()["supported"]
    sensors = config["sensors"]
    body = {"config_id": config["config_id"], "sensors": [*sensors, sensors[0]]}
    assert client.post(url, json=body).json()["compatible"] is False
    for rain in [-1, True, 321]:
        response = client.post("/api/v1/predict/rainfall-scenarios",
                               json={**payload, "custom_rain_mm": rain})
        assert response.status_code == 400


def test_partial_outage(client, payload, monkeypatch):
    assert all(client.get("/api/v1/readiness").json().values())
    monkeypatch.setitem(app.state.capabilities, "compare", False)
    assert client.get("/health").json()["status"] == "degraded"
    assert client.post("/api/v1/predict/compare-models", json=payload).status_code == 503
    assert client.post("/api/v1/predict", json=payload).status_code == 200
    monkeypatch.setattr(model_loader, "_model", None)
    monkeypatch.setattr(model_loader, "_load_error", "private system path")
    r = client.post("/api/v1/predict", json=payload)
    assert r.status_code == 503 and "private system path" not in r.text


def test_provenance_and_origins(client, payload):
    r = client.get("/api/forecast", headers={"Origin": "https://untrusted.invalid"})
    assert "access-control-allow-origin" not in r.headers
    assert r.headers["x-soilcast-source"] == "historical/HIST-001-DROUGHT"
    assert [row["value"] for row in r.json()["observed"]] == payload["features"]["SM_50cm"]
    actual = client.post("/api/v1/predict", json=payload).json()
    assert r.json()["predictions"][0]["value"] == actual["predicted_sm_50cm"]


@pytest.fixture
def rows():
    df = pd.DataFrame({k: np.full(288, 20.0) for k in COMMON_FEATURES})
    df["timestamp"] = pd.date_range("2024-01-01", periods=288, freq="15min")
    df["Precipitation"] = 0.0
    return df


@pytest.mark.parametrize("issue", ["prefix", "gap", "target", "rain"])
def test_all_builders_exclude_invalid_windows(rows, issue):
    if issue == "prefix":
        rows.loc[:95, "SM_50cm"] = np.nan
    if issue == "gap":
        rows.loc[50:, "timestamp"] += pd.Timedelta(minutes=15)
    if issue == "target":
        rows.loc[191, "SM_50cm"] = np.nan
    if issue == "rain":
        rows.loc[25, "Precipitation"] = np.nan
    sample = rows.iloc[:192]
    scalers = load_scalers()
    assert not len(PreprocessingPipeline().create_sliding_windows(sample, False)[0])
    assert not len(build_trajectory_windows(sample, *scalers)[0])
    assert not len(build_conditioned_windows(sample, *scalers)[0])
    assert not len(build_multi_horizon_windows(rows, *scalers)[0])


def test_physical_event_cutoff_and_missing_future_rain(rows):
    sample = rows.iloc[:192].copy()
    sample.loc[[96, 100, 104], "Precipitation"] = [0.5, 0.75, 0.75]
    scalers = load_scalers()
    *_, raw = build_conditioned_windows(sample, *scalers, return_totals=True)
    assert raw.tolist() == [2.0]
    sample.loc[105, "Precipitation"] = np.nan
    assert not len(build_conditioned_windows(sample, *scalers)[0])
    assert len(PreprocessingPipeline().create_sliding_windows(sample, False)[0]) == 1


def test_missing_year_is_explicit(tmp_path):
    with pytest.raises(FileNotFoundError, match="2024_V1.csv"):
        load_raw_dataset(tmp_path, years=[2024])
