"""
Phase 4: Scenario-Based Future Rainfall Forecasting Experiment.
Trains SoilMoistureRainConditionedGRU and evaluates:
  1. Ablation on 52,014 test windows (known future rain vs zero-rain assumption during rain events)
  2. Conditional Scenarios (0mm No Rain, 5mm Light Rain, 25mm Heavy Rain) on real historical sample.
"""

import json
import pickle
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.metrics import compute_metrics
from experiments.forecast_window.models import analyze_trajectory_window
from experiments.rainfall_scenarios.models import (
    SoilMoistureRainConditionedGRU,
    build_rain_scenario_vector,
    load_or_build_conditioned_splits,
)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    out_dir = Path("experiments/rainfall_scenarios")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80, flush=True)
    print("PHASE 4: SCENARIO-BASED FUTURE RAINFALL FORECASTING", flush=True)
    print("=" * 80, flush=True)

    print("Building/loading conditioned dataset...", flush=True)
    data = load_or_build_conditioned_splits()
    print(f"Loaded splits: X_train={data['X_train'].shape}, X_test={data['X_test'].shape}", flush=True)
    X_train, R_train, Y_train = data["X_train"][::4], data["R_train"][::4], data["Y_train"][::4]
    X_val, R_val, Y_val = data["X_val"], data["R_val"], data["Y_val"]
    X_test, R_test, Y_test = data["X_test"], data["R_test"], data["Y_test"]

    with open("models/target_scaler.pkl", "rb") as f:
        target_scaler = pickle.load(f)
    with open("models/feature_scaler.pkl", "rb") as f:
        feature_scaler = pickle.load(f)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(R_train, dtype=torch.float32),
        torch.tensor(Y_train, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(R_val, dtype=torch.float32),
        torch.tensor(Y_val, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = SoilMoistureRainConditionedGRU(input_size=5, hidden_size=64, num_layers=2, dropout=0.2, num_steps=24)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

    ckpt_path = ckpt_dir / "rain_conditioned_gru.pt"
    best_val = float("inf")
    patience_cnt = 0
    t0 = time.perf_counter()

    print(f"\nTraining SoilMoistureRainConditionedGRU (stride=4, N={len(X_train):,})...", flush=True)
    for epoch in range(1, 9):
        model.train()
        tr_loss = 0.0
        for xb, rb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb, rb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(train_loader.dataset)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, rb, yb in val_loader:
                va_loss += criterion(model(xb, rb), yb).item() * len(xb)
        va_loss /= len(val_loader.dataset)
        scheduler.step(va_loss)

        flag = ""
        if va_loss < best_val:
            best_val = va_loss
            patience_cnt = 0
            torch.save(model.state_dict(), ckpt_path)
            flag = "(* Saved)"
        else:
            patience_cnt += 1
        print(f"Epoch {epoch:02d}/08 | Train MSE: {tr_loss:.6f} | Val MSE: {va_loss:.6f} {flag}", flush=True)
        if patience_cnt >= 3:
            break

    train_sec = time.perf_counter() - t0
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()

    # Evaluate on Test Set: With Actual Future Rain vs Zero-Rain Assumption
    def infer_batch(x_arr, r_arr):
        preds = []
        with torch.no_grad():
            for s in range(0, len(x_arr), 1024):
                xb = torch.tensor(x_arr[s : s + 1024], dtype=torch.float32)
                rb = torch.tensor(r_arr[s : s + 1024], dtype=torch.float32)
                preds.append(model(xb, rb).numpy())
        sc = np.vstack(preds)
        return target_scaler.inverse_transform(sc.reshape(-1, 1)).reshape(sc.shape)

    Y_test_raw = target_scaler.inverse_transform(Y_test.reshape(-1, 1)).reshape(Y_test.shape)
    pred_with_rain = infer_batch(X_test, R_test)
    pred_no_rain = infer_batch(X_test, np.zeros_like(R_test))

    overall_m = compute_metrics(Y_test_raw[:, -1], pred_with_rain[:, -1])
    rain_mask = R_test.sum(axis=1) > 0.05  # > 2 mm future rain
    rain_m_with = compute_metrics(Y_test_raw[rain_mask, -1], pred_with_rain[rain_mask, -1])
    rain_m_zero = compute_metrics(Y_test_raw[rain_mask, -1], pred_no_rain[rain_mask, -1])

    print(f"\nTest 24h Endpoint (With Future Rain Covariate): RMSE={overall_m['rmse']:.4f}%, R2={overall_m['r2']:.4f}")
    print(f"Future-Rain Events (N={int(np.sum(rain_mask)):,}): With Rain RMSE={rain_m_with['rmse']:.4f}% vs Zero-Rain RMSE={rain_m_zero['rmse']:.4f}%")

    # Scenario Demonstration on HIST-005-WINTER (15.5% VWC, dry winter depletion near 18% boundary)
    with open("data/historical_samples.json", "r", encoding="utf-8") as f:
        hist_samples = json.load(f)
    sample = next((s for s in hist_samples if s["id"] == "HIST-005-WINTER"), hist_samples[0])

    feat_mat = np.column_stack([
        sample["features"]["SM_50cm"],
        sample["features"]["SM_5cm"],
        sample["features"]["Temp_50cm"],
        sample["features"]["Temp_5cm"],
        sample["features"]["Precipitation"],
    ]).astype(np.float32)
    x_sample_scaled = feature_scaler.transform(feat_mat)[np.newaxis, :, :].astype(np.float32)

    scenarios_cfg = [
        ("no_rain", "Scenario A: No Future Rainfall (0 mm)", 0.0),
        ("light_rain", "Scenario B: Light Future Rainfall (5 mm)", 5.0),
        ("heavy_rain", "Scenario C: Heavy Future Rainfall (25 mm)", 25.0),
    ]
    scenario_outputs = {}
    for key, label, rain_mm in scenarios_cfg:
        r_vec = build_rain_scenario_vector(rain_mm)[np.newaxis, :]
        traj_raw = infer_batch(x_sample_scaled, r_vec)[0].tolist()
        traj_rounded = [round(float(v), 3) for v in traj_raw]
        win_info = analyze_trajectory_window(traj_rounded, threshold_vwc=18.0)
        scenario_outputs[key] = {
            "label": label,
            "assumed_rain_mm": rain_mm,
            "disclaimer": "Conditional scenario forecast assuming hypothetical future rainfall, not a guaranteed weather forecast.",
            "trajectory_hourly": traj_rounded,
            "window_analysis": win_info,
            "recommendation": "IRRIGATION_INDICATED" if win_info["threshold_crossed"] else "NO_IRRIGATION_NEEDED",
        }

    results = {
        "train_time_sec": round(train_sec, 2),
        "best_val_mse": round(float(best_val), 6),
        "test_ablation": {
            "total_test_windows": int(len(X_test)),
            "overall_24h_with_future_rain": overall_m,
            "future_rain_events_count": int(np.sum(rain_mask)),
            "future_rain_24h_with_rain_covariate": rain_m_with,
            "future_rain_24h_zero_rain_baseline": rain_m_zero,
        },
        "sample_id": sample["id"],
        "sample_current_sm_50cm": sample["current_sm_50cm"],
        "scenarios": scenario_outputs,
    }

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved Phase 4 results to {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
