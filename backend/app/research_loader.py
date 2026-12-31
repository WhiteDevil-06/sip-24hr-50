"""
Phase 7 — Startup Loader for Verified Experimental Models & Research Benchmarks.

Loads Phase 1-4 artifacts at startup without mutating or retraining the reference
Phase 5 deployment model (models/best_model.pt):
  - Phase 1: Multivariate GRU (gru_best.pt), Multivariate XGBoost (xgb_best.json)
  - Phase 2: Multi-Output GRU (gru_multi_horizon.pt), Multi-Output LSTM (lstm_multi_horizon.pt)
  - Phase 3: 24-Step Trajectory GRU (traj_gru_best.pt), Trajectory LSTM (traj_lstm_best.pt)
  - Phase 4: Future-Rainfall-Conditioned GRU (rain_conditioned_gru.pt)
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.model_comparison.models import SoilMoistureGRU
from experiments.multi_horizon.models import (
    SoilMoistureMultiHorizonGRU,
    SoilMoistureMultiHorizonLSTM,
)
from experiments.forecast_window.models import (
    SoilMoistureTrajectoryGRU,
    SoilMoistureTrajectoryLSTM,
)
from experiments.rainfall_scenarios.models import SoilMoistureRainConditionedGRU


EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

_cache: Dict[str, Any] = {}


def get_phase1_gru() -> SoilMoistureGRU:
    if "phase1_gru" not in _cache:
        ckpt = EXPERIMENTS_DIR / "model_comparison" / "checkpoints" / "gru_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Phase 1 GRU checkpoint missing: {ckpt}")
        m = SoilMoistureGRU(input_size=5, hidden_size=64, num_layers=2, dropout=0.2)
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        m.eval()
        _cache["phase1_gru"] = m
    return _cache["phase1_gru"]


def get_phase1_xgb() -> xgb.XGBRegressor:
    if "phase1_xgb" not in _cache:
        ckpt = EXPERIMENTS_DIR / "model_comparison" / "checkpoints" / "xgb_best.json"
        if not ckpt.exists():
            raise FileNotFoundError(f"Phase 1 XGBoost checkpoint missing: {ckpt}")
        reg = xgb.XGBRegressor()
        reg.load_model(str(ckpt))
        _cache["phase1_xgb"] = reg
    return _cache["phase1_xgb"]


def get_multi_horizon_model(arch: str = "gru") -> torch.nn.Module:
    key = f"phase2_{arch}"
    if key not in _cache:
        if arch == "gru":
            ckpt = EXPERIMENTS_DIR / "multi_horizon" / "checkpoints" / "gru_multi_horizon.pt"
            m = SoilMoistureMultiHorizonGRU(input_size=5, hidden_size=64, num_layers=2, dropout=0.2, num_horizons=7)
        elif arch == "lstm":
            ckpt = EXPERIMENTS_DIR / "multi_horizon" / "checkpoints" / "lstm_multi_horizon.pt"
            m = SoilMoistureMultiHorizonLSTM(input_size=5, hidden_size=64, num_layers=2, dropout=0.2, num_horizons=7)
        else:
            raise ValueError(f"Unsupported multi-horizon arch: {arch}")
        if not ckpt.exists():
            raise FileNotFoundError(f"Multi-horizon checkpoint missing: {ckpt}")
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        m.eval()
        _cache[key] = m
    return _cache[key]


def get_multi_horizon_xgb_models() -> Dict[str, xgb.XGBRegressor]:
    """Lazy-load all 7 trained direct-horizon XGBoost models (1h..48h) without retraining."""
    key = "phase2_xgb_all"
    if key not in _cache:
        from experiments.multi_horizon.dataset import HORIZONS

        models: Dict[str, xgb.XGBRegressor] = {}
        ckpt_dir = EXPERIMENTS_DIR / "multi_horizon" / "checkpoints"
        for lbl, _ in HORIZONS:
            ckpt = ckpt_dir / f"xgb_{lbl}.json"
            if not ckpt.exists():
                raise FileNotFoundError(f"Multi-horizon XGBoost checkpoint missing: {ckpt}")
            reg = xgb.XGBRegressor()
            reg.load_model(str(ckpt))
            models[lbl] = reg
        _cache[key] = models
    return _cache[key]


def get_trajectory_model(arch: str = "gru") -> torch.nn.Module:
    key = f"phase3_traj_{arch}"
    if key not in _cache:
        if arch == "gru":
            ckpt = EXPERIMENTS_DIR / "forecast_window" / "checkpoints" / "traj_gru_best.pt"
            m = SoilMoistureTrajectoryGRU(input_size=5, hidden_size=64, num_layers=2, dropout=0.2, num_steps=24)
        elif arch == "lstm":
            ckpt = EXPERIMENTS_DIR / "forecast_window" / "checkpoints" / "traj_lstm_best.pt"
            m = SoilMoistureTrajectoryLSTM(input_size=5, hidden_size=64, num_layers=2, dropout=0.2, num_steps=24)
        else:
            raise ValueError(f"Unsupported trajectory arch: {arch}")
        if not ckpt.exists():
            raise FileNotFoundError(f"Trajectory checkpoint missing: {ckpt}")
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        m.eval()
        _cache[key] = m
    return _cache[key]


def get_rain_conditioned_gru() -> SoilMoistureRainConditionedGRU:
    if "phase4_rain_gru" not in _cache:
        ckpt = EXPERIMENTS_DIR / "rainfall_scenarios" / "checkpoints" / "rain_conditioned_gru.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Rain-conditioned GRU checkpoint missing: {ckpt}")
        m = SoilMoistureRainConditionedGRU(input_size=5, hidden_size=64, num_layers=2, dropout=0.2, num_steps=24)
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        m.eval()
        _cache["phase4_rain_gru"] = m
    return _cache["phase4_rain_gru"]


_benchmark_cache: Dict[str, tuple[tuple[int, int], Optional[dict]]] = {}


def load_research_benchmarks() -> Dict[str, Any]:
    """Reads empirical results.json artifacts from Phases 1-4 (no hardcoded metrics)."""
    def read_json(rel: str) -> Optional[dict]:
        p = EXPERIMENTS_DIR / rel
        if not p.exists():
            _benchmark_cache.pop(rel, None)
            return None
        stat = p.stat()
        sig = (stat.st_mtime_ns, stat.st_size)
        cached = _benchmark_cache.get(rel)
        if cached is not None and cached[0] == sig:
            return cached[1]
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        _benchmark_cache[rel] = (sig, data)
        return data

    return {
        "phase1_model_comparison": read_json("model_comparison/results.json"),
        "phase2_multi_horizon": read_json("multi_horizon/results.json"),
        "phase3_forecast_window": read_json("forecast_window/results.json"),
        "phase4_rainfall_scenarios": read_json("rainfall_scenarios/results.json"),
    }

def preload_research() -> dict[str, bool]:
    """Prepare each independent capability once, isolating unavailable artifacts."""
    _cache.clear()
    loaders = {
        "compare": lambda: (get_phase1_gru(), get_phase1_xgb()),
        "multi_gru": lambda: get_multi_horizon_model("gru"),
        "multi_lstm": lambda: get_multi_horizon_model("lstm"),
        "multi_xgboost": get_multi_horizon_xgb_models,
        "trajectory_gru": lambda: get_trajectory_model("gru"),
        "trajectory_lstm": lambda: get_trajectory_model("lstm"),
        "rain": get_rain_conditioned_gru,
    }
    ready = {}
    for name, load in loaders.items():
        try:
            load()
            ready[name] = True
        except Exception:
            logging.getLogger(__name__).exception("Could not load %s", name)
            ready[name] = False
    return ready
