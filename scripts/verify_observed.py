"""Evaluate frozen checkpoints on complete observations. No fitting or file writes."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.research_loader import get_phase1_gru, get_phase1_xgb, get_rain_conditioned_gru
from experiments.model_comparison.features import build_xgboost_features
from experiments.rainfall_scenarios.models import build_conditioned_windows
from src.metrics import compute_metrics
from src.model import SoilMoistureLSTM
from src.preprocessing import (
    PreprocessingPipeline, load_raw_dataset, split_chronological,
)


@torch.inference_mode()
def evaluate(raw_dir: Path) -> dict:
    """Rebuild cohorts, check the handoff, then score in physical VWC units."""
    train, val, test = split_chronological(load_raw_dataset(raw_dir))
    pipe = PreprocessingPipeline().load_artifacts(ROOT / "models")
    np.testing.assert_allclose(train[pipe.feature_cols].min(), pipe.feature_scaler.data_min_)
    np.testing.assert_allclose(train[pipe.feature_cols].max(), pipe.feature_scaler.data_max_)
    report = {"windows": {}, "metrics": {}}
    for name, rows in (("train", train), ("validation", val), ("test", test)):
        x, y, meta = pipe.create_sliding_windows(rows)
        assert (meta.input_end - meta.input_start == np.timedelta64(1425, "m")).all()
        assert (meta.target_time - meta.input_end == np.timedelta64(24, "h")).all()
        assert np.isfinite(x).all() and np.isfinite(y).all()
        observed = rows.set_index("timestamp").loc[meta.target_time, pipe.target_col].to_numpy()
        np.testing.assert_allclose(meta.target_raw, observed)
        report["windows"][name] = len(x)

    def score(prediction):
        physical = pipe.target_scaler.inverse_transform(prediction.reshape(-1, 1)).ravel()
        assert np.isfinite(physical).all()
        return compute_metrics(observed, physical)

    report["metrics"]["persistence"] = score(x[:, -1, 0])
    for name, width in (("lstm_univariate", 1), ("best_model", 5), ("gru", 5)):
        if name == "gru":
            model = get_phase1_gru()
        else:
            model = SoilMoistureLSTM(input_size=width)
            model.load_state_dict(torch.load(ROOT / "models" / f"{name}.pt",
                                             map_location="cpu", weights_only=True))
        model.eval()
        batches = torch.from_numpy(x[:, :, :width]).split(512)
        report["metrics"][name] = score(torch.cat([model(b.contiguous()) for b in batches]).numpy())
    report["metrics"]["xgboost"] = score(get_phase1_xgb().predict(build_xgboost_features(x)))

    x, r, y, totals = build_conditioned_windows(
        test, pipe.feature_scaler, pipe.target_scaler, return_totals=True,
    )
    rain = totals > 2.0
    report["rain_windows"] = len(x)
    report["rain_over_2mm"] = int(rain.sum())
    observed = pipe.target_scaler.inverse_transform(y[rain, -1:]).ravel()
    model = get_rain_conditioned_gru()
    for name, rainfall in (("oracle", r[rain]), ("zero", np.zeros_like(r[rain]))):
        pairs = zip(torch.from_numpy(x[rain]).split(512), torch.from_numpy(rainfall).split(512))
        report["metrics"][name] = score(torch.cat([model(a, b)[:, -1] for a, b in pairs]).numpy())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    print(json.dumps(evaluate(parser.parse_args().raw_dir), indent=2))
