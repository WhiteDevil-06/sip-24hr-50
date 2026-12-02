"""
Phase 2: Multi-Horizon Forecasting Experiment
Evaluates Persistence, Multi-Output LSTM, Multi-Output GRU, and Direct XGBoost
across 7 horizons: 1h, 4h, 8h, 12h, 15h, 24h, 48h.
"""

import csv
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import xgboost as xgb

from src.metrics import compute_metrics
from src.train import train_lstm_model
from experiments.model_comparison.features import build_xgboost_features
from experiments.model_comparison.decision_eval import compute_decision_metrics
from experiments.multi_horizon.dataset import HORIZONS, load_or_build_multi_horizon_splits
from experiments.multi_horizon.models import (
    SoilMoistureMultiHorizonGRU,
    SoilMoistureMultiHorizonLSTM,
)


def evaluate_pytorch_multi(
    model: torch.nn.Module,
    X: np.ndarray,
    Y_scaled: np.ndarray,
    target_scaler,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, float]:
    model.eval()
    preds_list = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.tensor(X[start : start + batch_size], dtype=torch.float32)
            out = model(xb).numpy()
            preds_list.append(out)
    batch_ms = (time.perf_counter() - t0) * 1000.0
    preds_scaled = np.vstack(preds_list)
    preds_raw = target_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).reshape(preds_scaled.shape)
    return preds_raw, round(batch_ms, 2)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    out_dir = Path("experiments/multi_horizon")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 2: MULTI-HORIZON FORECASTING EXPERIMENT (1h to 48h)")
    print("=" * 80)

    print("\n[1/5] Loading/building aligned multi-horizon dataset...")
    t0 = time.perf_counter()
    data = load_or_build_multi_horizon_splits()
    X_train, Y_train = data["X_train"], data["Y_train"]
    X_val, Y_val = data["X_val"], data["Y_val"]
    X_test, Y_test = data["X_test"], data["Y_test"]
    print(f"  Dataset ready in {time.perf_counter() - t0:.1f}s")
    print(f"  Train: {X_train.shape} -> {Y_train.shape}")
    print(f"  Val:   {X_val.shape} -> {Y_val.shape}")
    print(f"  Test:  {X_test.shape} -> {Y_test.shape}")

    with open("models/target_scaler.pkl", "rb") as f:
        target_scaler = pickle.load(f)

    Y_test_raw = target_scaler.inverse_transform(Y_test.reshape(-1, 1)).reshape(Y_test.shape)
    Y_val_raw = target_scaler.inverse_transform(Y_val.reshape(-1, 1)).reshape(Y_val.shape)
    current_sm_raw = target_scaler.inverse_transform(X_test[:, -1, 0].reshape(-1, 1)).flatten()

    horizon_names = [h[0] for h in HORIZONS]
    results: Dict = {
        "horizons": [{"label": lbl, "steps": steps, "minutes": steps * 15} for lbl, steps in HORIZONS],
        "dataset": {
            "train_windows_total": int(len(X_train)),
            "train_windows_strided": int(len(X_train[::4])),
            "val_windows": int(len(X_val)),
            "test_windows": int(len(X_test)),
        },
        "models": {},
    }

    def record_model_eval(key: str, display_name: str, strategy: str, train_sec: float, batch_ms: float, preds_raw: np.ndarray):
        per_h = {}
        for h_idx, (h_lbl, h_steps) in enumerate(HORIZONS):
            yt = Y_test_raw[:, h_idx]
            yp = preds_raw[:, h_idx]
            reg_m = compute_metrics(yt, yp)
            dec_m = compute_decision_metrics(yt, yp, current_sm_raw, threshold=18.0)
            per_h[h_lbl] = {
                "steps": h_steps,
                "mae": reg_m["mae"],
                "rmse": reg_m["rmse"],
                "r2": reg_m["r2"],
                "decision_accuracy": dec_m["decision_accuracy"],
                "precision": dec_m["precision"],
                "recall": dec_m["recall"],
                "f1_score": dec_m["f1_score"],
                "onset_crossing_recall": dec_m["onset_crossing_recall"],
                "onset_crossings_total": dec_m["onset_crossings_total"],
                "fp_false_alerts": dec_m["fp_false_alerts"],
                "fn_missed_irrigation": dec_m["fn_missed_irrigation"],
            }
        results["models"][key] = {
            "display_name": display_name,
            "strategy": strategy,
            "train_time_sec": round(train_sec, 2),
            "batch_infer_time_ms": round(batch_ms, 2),
            "horizons": per_h,
        }

    # 2. Persistence Baseline
    print("\n[2/5] Evaluating Persistence Baseline across 7 horizons...")
    t0 = time.perf_counter()
    preds_pers = np.repeat(current_sm_raw[:, np.newaxis], len(HORIZONS), axis=1)
    pers_ms = (time.perf_counter() - t0) * 1000.0
    record_model_eval("persistence", "Naive Persistence", "y_hat(t+H) = y(t)", 0.0, pers_ms, preds_pers)

    # 3. Direct Multi-Output LSTM
    print("\n[3/5] Training Direct Multi-Output LSTM (7 outputs)...")
    lstm_multi = SoilMoistureMultiHorizonLSTM(input_size=5, hidden_size=64, num_layers=2, dropout=0.2, num_horizons=len(HORIZONS))
    t0 = time.perf_counter()
    _ = train_lstm_model(
        model=lstm_multi,
        X_train=X_train,
        y_train=Y_train,
        X_val=X_val,
        y_val=Y_val,
        epochs=8,
        batch_size=512,
        lr=0.001,
        patience=3,
        stride=4,
        checkpoint_path=ckpt_dir / "lstm_multi_horizon.pt",
    )
    lstm_train_sec = time.perf_counter() - t0
    preds_lstm, lstm_ms = evaluate_pytorch_multi(lstm_multi, X_test, Y_test, target_scaler)
    record_model_eval(
        "lstm",
        "Multi-Output LSTM",
        "Shared 2-layer LSTM (h=64) predicting 7 horizons simultaneously",
        lstm_train_sec,
        lstm_ms,
        preds_lstm,
    )

    # 4. Direct Multi-Output GRU
    print("\n[4/5] Training Direct Multi-Output GRU (7 outputs)...")
    gru_multi = SoilMoistureMultiHorizonGRU(input_size=5, hidden_size=64, num_layers=2, dropout=0.2, num_horizons=len(HORIZONS))
    t0 = time.perf_counter()
    _ = train_lstm_model(
        model=gru_multi,
        X_train=X_train,
        y_train=Y_train,
        X_val=X_val,
        y_val=Y_val,
        epochs=8,
        batch_size=512,
        lr=0.001,
        patience=3,
        stride=4,
        checkpoint_path=ckpt_dir / "gru_multi_horizon.pt",
    )
    gru_train_sec = time.perf_counter() - t0
    preds_gru, gru_ms = evaluate_pytorch_multi(gru_multi, X_test, Y_test, target_scaler)
    record_model_eval(
        "gru",
        "Multi-Output GRU",
        "Shared 2-layer GRU (h=64) predicting 7 horizons simultaneously",
        gru_train_sec,
        gru_ms,
        preds_gru,
    )

    # 5. Direct Multi-Horizon XGBoost (7 horizon-specific models)
    print("\n[5/5] Training 7 Direct-Horizon XGBoost models...")
    X_train_tab = build_xgboost_features(X_train[::4])
    Y_train_sub = Y_train[::4]
    X_val_tab = build_xgboost_features(X_val)
    X_test_tab = build_xgboost_features(X_test)

    preds_xgb = np.empty_like(Y_test_raw)
    xgb_train_total = 0.0
    xgb_infer_total_ms = 0.0

    for h_idx, (h_lbl, _) in enumerate(HORIZONS):
        t0 = time.perf_counter()
        reg = xgb.XGBRegressor(
            n_estimators=800,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method="hist",
            early_stopping_rounds=30,
            random_state=42,
            n_jobs=-1,
        )
        reg.fit(X_train_tab, Y_train_sub[:, h_idx], eval_set=[(X_val_tab, Y_val[:, h_idx])], verbose=False)
        xgb_train_total += time.perf_counter() - t0
        reg.save_model(str(ckpt_dir / f"xgb_{h_lbl}.json"))

        t1 = time.perf_counter()
        p_scaled = reg.predict(X_test_tab)
        xgb_infer_total_ms += (time.perf_counter() - t1) * 1000.0
        preds_xgb[:, h_idx] = target_scaler.inverse_transform(p_scaled.reshape(-1, 1)).flatten()
        m_h = compute_metrics(Y_test_raw[:, h_idx], preds_xgb[:, h_idx])
        print(f"  XGB [{h_lbl}]: best_iter={reg.best_iteration}, Test RMSE={m_h['rmse']:.4f}%, R2={m_h['r2']:.4f}")

    record_model_eval(
        "xgboost",
        "Direct XGBoost (7 models)",
        "7 separate horizon-specific XGBRegressor models (max_depth=4, 81 lag/hydro features)",
        xgb_train_total,
        xgb_infer_total_ms,
        preds_xgb,
    )

    # Save JSON + CSV Matrix
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = out_dir / "horizon_matrix.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Horizon", "MAE", "RMSE", "R2", "Decision Accuracy", "F1-Score", "Onset Crossing Recall"])
        for m_key in ["persistence", "lstm", "gru", "xgboost"]:
            m_obj = results["models"][m_key]
            for h_lbl in horizon_names:
                hm = m_obj["horizons"][h_lbl]
                writer.writerow([
                    m_obj["display_name"], h_lbl, hm["mae"], hm["rmse"], hm["r2"],
                    hm["decision_accuracy"], hm["f1_score"], hm["onset_crossing_recall"]
                ])

    print(f"\nSaved Phase 2 results to {out_dir / 'results.json'} and {csv_path}")


if __name__ == "__main__":
    main()
