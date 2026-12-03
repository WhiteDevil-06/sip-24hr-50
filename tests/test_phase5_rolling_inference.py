"""
Unit & API Integration Tests for Phase 5: Repeated Inference & Rolling Updates.
"""

import hashlib
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app
from app.model_loader import get_model
from app.rolling import advance_rolling_window, generate_simulated_incoming_observations


def test_rolling_window_advances_fifo_and_validates_gap():
    with open("data/historical_samples.json", "r", encoding="utf-8") as f:
        sample = json.load(f)[0]

    ts = sample["timestamps"]
    feats = sample["features"]
    last_vals = {k: feats[k][-1] for k in feats}

    new_ts, new_feats = generate_simulated_incoming_observations(ts[-1], last_vals, steps=4, mode="rain_pulse")
    upd_ts, upd_feats = advance_rolling_window(ts, feats, new_ts, new_feats)

    assert len(upd_ts) == 96
    assert upd_ts[:92] == ts[4:]
    assert upd_ts[92:] == new_ts
    assert len(upd_feats["SM_50cm"]) == 96
    assert upd_feats["SM_50cm"][-4:] == new_feats["SM_50cm"]


def test_rolling_endpoints_and_weight_immutability():
    with TestClient(app) as client:
        # Hash weights before repeated inference
        model = get_model()
        h_before = hashlib.sha256(b"".join(p.cpu().numpy().tobytes() for p in model.state_dict().values())).hexdigest()

        # 1. List episodes
        r_list = client.get("/api/v1/rolling-episodes")
        assert r_list.status_code == 200
        eps = r_list.json()
        assert len(eps) >= 2

        # 2. Fetch episode detail
        ep_id = eps[0]["id"]
        r_det = client.get(f"/api/v1/rolling-episodes/{ep_id}")
        assert r_det.status_code == 200
        ep = r_det.json()
        assert len(ep["timestamps"]) == 192

        # 3. Initial predict at step 95
        init_payload = {
            "timestamps": ep["timestamps"][:96],
            "features": {k: v[:96] for k, v in ep["features"].items()},
        }
        r0 = client.post("/api/v1/predict", json=init_payload)
        assert r0.status_code == 200
        p0 = r0.json()

        # 4. Rolling step (+4 steps = +1h)
        req_step = {
            "current_window": init_payload,
            "new_timestamps": ep["timestamps"][96:100],
            "new_features": {k: v[96:100] for k, v in ep["features"].items()},
            "previous_history": [
                {
                    "step_index": 0,
                    "input_window_end": p0["input_window_end"],
                    "forecast_timestamp": p0["forecast_timestamp"],
                    "current_sm_50cm": p0["current_sm_50cm"],
                    "predicted_sm_50cm": p0["predicted_sm_50cm"],
                    "predicted_change_24h": p0["predicted_change_24h"],
                    "delta_from_previous_prediction": None,
                    "rain_last_window_mm": sum(init_payload["features"]["Precipitation"]),
                    "irrigation_advisory": p0["irrigation_advisory"],
                }
            ],
        }
        r1 = client.post("/api/v1/predict/rolling-step", json=req_step)
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["model_weights_unchanged"] is True
        assert len(body1["history"]) == 2
        assert len(body1["updated_window"]["timestamps"]) == 96
        assert body1["latest_prediction"]["delta_from_previous_prediction"] is not None

        # Verify model weights did not mutate
        h_after = hashlib.sha256(b"".join(p.cpu().numpy().tobytes() for p in model.state_dict().values())).hexdigest()
        assert h_before == h_after
