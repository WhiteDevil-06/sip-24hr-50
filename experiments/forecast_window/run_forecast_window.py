"""
Phase 3: Forecast-Window Irrigation Requirement Experiment
Compares Task A (Fixed-Time t+24h Scalar) vs. Task B (24h Trajectory Window Crossing).
"""

import csv
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from src.metrics import compute_metrics
from src.model import SoilMoistureLSTM
from src.train import evaluate_lstm_model, train_lstm_model
from experiments.forecast_window.dataset import (
    IRRIGATION_THRESHOLD_VWC,
    load_or_build_trajectory_splits,
)
from experiments.forecast_window.models import (
    SoilMoistureTrajectoryGRU,
    SoilMoistureTrajectoryLSTM,
)


def compute_window_classification_metrics(
    true_crossed: np.ndarray,
    pred_crossed: np.ndarray,
    current_sm: np.ndarray,
    threshold: float = IRRIGATION_THRESHOLD_VWC,
) -> Dict[str, float]:
    tp = int(np.sum(true_crossed & pred_crossed))
    fp = int(np.sum((~true_crossed) & pred_crossed))
    tn = int(np.sum((~true_crossed) & (~pred_crossed)))
    fn = int(np.sum(true_crossed & (~pred_crossed)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    acc = (tp + tn) / len(true_crossed) if len(true_crossed) > 0 else 0.0

    # New onset crossings: currently >= threshold, crosses < threshold during next 24h
    onset_mask = (current_sm >= threshold) & true_crossed
    onset_total = int(np.sum(onset_mask))
    onset_caught = int(np.sum(onset_mask & pred_crossed))
    onset_recall = onset_caught / onset_total if onset_total > 0 else 0.0

    return {
        "tp": tp,
        "fp_false_alerts": fp,
        "tn": tn,
        "fn_missed_events": fn,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "accuracy": round(float(acc), 4),
        "onset_crossings_total": onset_total,
        "onset_crossings_caught": onset_caught,
        "onset_crossing_recall": round(float(onset_recall), 4),
    }


def predict_trajectory_raw(model: torch.nn.Module, X: np.ndarray, target_scaler, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.tensor(X[start : start + batch_size], dtype=torch.float32)
            preds.append(model(xb).numpy())
    scaled = np.vstack(preds)
    return target_scaler.inverse_transform(scaled.reshape(-1, 1)).reshape(scaled.shape)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    out_dir = Path("experiments/forecast_window")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 3: FORECAST-WINDOW IRRIGATION REQUIREMENT (TASK A vs TASK B)")
    print("=" * 80)

    data = load_or_build_trajectory_splits()
    X_train, Y_train = data["X_train"], data["Y_train"]
    X_val, Y_val = data["X_val"], data["Y_val"]
    X_test, Y_test = data["X_test"], data["Y_test"]
    Y_test_min_raw = data["Y_test_min_raw"]
    Y_test_end_raw = data["Y_test_end_raw"]
    Y_test_cross_hr = data["Y_test_cross_hr"]

    with open("models/target_scaler.pkl", "rb") as f:
        target_scaler = pickle.load(f)

    current_sm_raw = target_scaler.inverse_transform(X_test[:, -1, 0].reshape(-1, 1)).flatten()
    Y_test_hourly_raw = target_scaler.inverse_transform(Y_test.reshape(-1, 1)).reshape(Y_test.shape)

    # Ground-truth Task B label: did SM_50cm drop < 18.0% at ANY 15-min step in [t+1..t+96]?
    true_window_crossed = Y_test_min_raw < IRRIGATION_THRESHOLD_VWC
    true_endpoint_crossed = Y_test_end_raw < IRRIGATION_THRESHOLD_VWC
    transient_dips = int(np.sum(true_window_crossed & (~true_endpoint_crossed)))

    print(f"  Test Windows: {len(X_test):,}")
    print(f"  Ground-Truth Window Crossings (<18%): {int(np.sum(true_window_crossed)):,}")
    print(f"  Transient Intra-Day Dips (min <18% but t+24h >=18%): {transient_dips:,}")

    results = {
        "threshold_vwc": IRRIGATION_THRESHOLD_VWC,
        "test_windows": int(len(X_test)),
        "true_window_crossings": int(np.sum(true_window_crossed)),
        "true_endpoint_crossings": int(np.sum(true_endpoint_crossed)),
        "transient_intraday_dips": transient_dips,
        "approaches": {},
    }

    # 1. Task A: Naive Persistence (y_t < 18%)
    pers_pred_crossed = current_sm_raw < IRRIGATION_THRESHOLD_VWC
    results["approaches"]["task_a_persistence"] = {
        "label": "Task A: Persistence Scalar (y_t < 18%)",
        "task_type": "Fixed-Time Scalar",
        "window_decision_metrics": compute_window_classification_metrics(
            true_window_crossed, pers_pred_crossed, current_sm_raw
        ),
    }

    # 2. Task A: Existing 24h Scalar LSTM (models/best_model.pt)
    lstm_scalar = SoilMoistureLSTM(input_size=5, hidden_size=64, num_layers=2, dropout=0.2)
    lstm_scalar.load_state_dict(torch.load("models/best_model.pt", map_location="cpu", weights_only=True))
    y_test_end_scaled = target_scaler.transform(Y_test_end_raw.reshape(-1, 1)).flatten()
    _, pred_scalar_lstm = evaluate_lstm_model(lstm_scalar, X_test, y_test_end_scaled, target_scaler=target_scaler)
    lstm_scalar_crossed = pred_scalar_lstm < IRRIGATION_THRESHOLD_VWC
    results["approaches"]["task_a_lstm_scalar"] = {
        "label": "Task A: 24h Scalar LSTM (y_hat_24h < 18%)",
        "task_type": "Fixed-Time Scalar",
        "window_decision_metrics": compute_window_classification_metrics(
            true_window_crossed, lstm_scalar_crossed, current_sm_raw
        ),
    }

    # 3. Task B: 24-Step Hourly Trajectory GRU
    print("\n[1/2] Training 24-Step Hourly Trajectory GRU...")
    traj_gru = SoilMoistureTrajectoryGRU(input_size=5, hidden_size=64, num_layers=2, dropout=0.2, num_steps=24)
    t0 = time.perf_counter()
    _ = train_lstm_model(
        model=traj_gru,
        X_train=X_train,
        y_train=Y_train,
        X_val=X_val,
        y_val=Y_val,
        epochs=8,
        batch_size=512,
        lr=0.001,
        patience=3,
        stride=4,
        checkpoint_path=ckpt_dir / "traj_gru_best.pt",
    )
    gru_train_sec = time.perf_counter() - t0
    pred_traj_gru = predict_trajectory_raw(traj_gru, X_test, target_scaler)
    gru_min = pred_traj_gru.min(axis=1)
    gru_crossed = gru_min < IRRIGATION_THRESHOLD_VWC

    # Crossing hour MAE on true positives where both true & pred crossed
    both_gru = true_window_crossed & gru_crossed & (Y_test_cross_hr > 0)
    pred_cross_hr_gru = np.argmax(pred_traj_gru < IRRIGATION_THRESHOLD_VWC, axis=1) + 1.0
    gru_cross_hr_mae = float(np.mean(np.abs(pred_cross_hr_gru[both_gru] - Y_test_cross_hr[both_gru]))) if np.any(both_gru) else None

    gru_hourly_rmse = [compute_metrics(Y_test_hourly_raw[:, h], pred_traj_gru[:, h])["rmse"] for h in range(24)]
    results["approaches"]["task_b_traj_gru"] = {
        "label": "Task B: 24h Trajectory GRU (min traj < 18%)",
        "task_type": "Forecast-Window Trajectory",
        "train_time_sec": round(gru_train_sec, 2),
        "mean_trajectory_rmse": round(float(np.mean(gru_hourly_rmse)), 4),
        "hourly_rmse": gru_hourly_rmse,
        "crossing_time_mae_hours": round(gru_cross_hr_mae, 2) if gru_cross_hr_mae is not None else None,
        "window_decision_metrics": compute_window_classification_metrics(
            true_window_crossed, gru_crossed, current_sm_raw
        ),
    }

    # 4. Task B: 24-Step Hourly Trajectory LSTM
    print("\n[2/2] Training 24-Step Hourly Trajectory LSTM...")
    traj_lstm = SoilMoistureTrajectoryLSTM(input_size=5, hidden_size=64, num_layers=2, dropout=0.2, num_steps=24)
    t0 = time.perf_counter()
    _ = train_lstm_model(
        model=traj_lstm,
        X_train=X_train,
        y_train=Y_train,
        X_val=X_val,
        y_val=Y_val,
        epochs=8,
        batch_size=512,
        lr=0.001,
        patience=3,
        stride=4,
        checkpoint_path=ckpt_dir / "traj_lstm_best.pt",
    )
    lstm_train_sec = time.perf_counter() - t0
    pred_traj_lstm = predict_trajectory_raw(traj_lstm, X_test, target_scaler)
    lstm_min = pred_traj_lstm.min(axis=1)
    lstm_crossed = lstm_min < IRRIGATION_THRESHOLD_VWC

    both_lstm = true_window_crossed & lstm_crossed & (Y_test_cross_hr > 0)
    pred_cross_hr_lstm = np.argmax(pred_traj_lstm < IRRIGATION_THRESHOLD_VWC, axis=1) + 1.0
    lstm_cross_hr_mae = float(np.mean(np.abs(pred_cross_hr_lstm[both_lstm] - Y_test_cross_hr[both_lstm]))) if np.any(both_lstm) else None

    lstm_hourly_rmse = [compute_metrics(Y_test_hourly_raw[:, h], pred_traj_lstm[:, h])["rmse"] for h in range(24)]
    results["approaches"]["task_b_traj_lstm"] = {
        "label": "Task B: 24h Trajectory LSTM (min traj < 18%)",
        "task_type": "Forecast-Window Trajectory",
        "train_time_sec": round(lstm_train_sec, 2),
        "mean_trajectory_rmse": round(float(np.mean(lstm_hourly_rmse)), 4),
        "hourly_rmse": lstm_hourly_rmse,
        "crossing_time_mae_hours": round(lstm_cross_hr_mae, 2) if lstm_cross_hr_mae is not None else None,
        "window_decision_metrics": compute_window_classification_metrics(
            true_window_crossed, lstm_crossed, current_sm_raw
        ),
    }

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = out_dir / "window_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Approach", "Type", "Precision", "Recall", "F1-Score", "FPR", "FNR", "False Alerts (FP)", "Missed Events (FN)", "Onset Recall"])
        for k in ["task_a_persistence", "task_a_lstm_scalar", "task_b_traj_gru", "task_b_traj_lstm"]:
            app = results["approaches"][k]
            dm = app["window_decision_metrics"]
            w.writerow([
                app["label"], app["task_type"], dm["precision"], dm["recall"], dm["f1_score"],
                dm["fpr"], dm["fnr"], dm["fp_false_alerts"], dm["fn_missed_events"], dm["onset_crossing_recall"]
            ])

    print(f"\nSaved Phase 3 results to {out_dir / 'results.json'} and {csv_path}")


if __name__ == "__main__":
    main()
