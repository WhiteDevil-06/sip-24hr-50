"""
Phase 1: Fair Model Comparison Experiment
Compares Multivariate LSTM, Multivariate GRU, Multivariate XGBoost, and Naïve Persistence
on identical chronological splits (2016-2022 train, 2023 val, 2024-2025 test = 52,014 windows).
"""

import csv
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import xgboost as xgb

from src.preprocessing import load_scalers
from src.baseline import NaivePersistenceBaseline
from src.metrics import compute_metrics
from src.model import SoilMoistureLSTM
from src.train import evaluate_lstm_model, train_lstm_model
from experiments.model_comparison.models import SoilMoistureGRU
from experiments.model_comparison.features import build_xgboost_features, get_feature_names
from experiments.model_comparison.decision_eval import compute_decision_metrics, compute_regime_metrics


def measure_pytorch_single_latency_ms(model: torch.nn.Module, sample_x: np.ndarray, n_runs: int = 100) -> float:
    model.eval()
    x_t = torch.tensor(sample_x[:1], dtype=torch.float32)
    with torch.no_grad():
        for _ in range(5):
            _ = model(x_t)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model(x_t)
        elapsed = (time.perf_counter() - t0) / n_runs
    return round(elapsed * 1000.0, 4)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    out_dir = Path("experiments/model_comparison")
    ckpt_dir = out_dir / "checkpoints"
    pred_dir = out_dir / "predictions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    processed_dir = Path("data/processed")
    model_dir = Path("models")

    print("=" * 80)
    print("PHASE 1: MODEL COMPARISON EXPERIMENT (LSTM vs GRU vs XGBoost vs Persistence)")
    print("=" * 80)

    # 1. Load identical data splits and scalers
    X_train = np.load(processed_dir / "X_train.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    X_val = np.load(processed_dir / "X_val.npy")
    y_val = np.load(processed_dir / "y_val.npy")
    X_test = np.load(processed_dir / "X_test.npy")
    y_test = np.load(processed_dir / "y_test.npy")

    _, target_scaler = load_scalers(model_dir)
    with open(model_dir / "scaler_metadata.json", "r", encoding="utf-8") as f:
        scaler_meta = json.load(f)

    # Unscale test ground truth, current_sm_50cm, and 24h rain sum for regime & decision eval
    y_test_raw = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    current_sm_raw = target_scaler.inverse_transform(X_test[:, -1, 0].reshape(-1, 1)).flatten()
    precip_scale = scaler_meta["features_scale"][4]
    precip_offset = scaler_meta["features_min_offset"][4]
    rain_24h_raw = ((X_test[:, :, 4] - precip_offset) / precip_scale).sum(axis=1)

    reference = SoilMoistureLSTM(input_size=1)
    reference.load_state_dict(torch.load(model_dir / "lstm_univariate.pt", map_location="cpu", weights_only=True))
    uni_metrics, _ = evaluate_lstm_model(reference, X_test[:, :, :1], y_test, target_scaler=target_scaler)
    results = {
        "univariate_reference": {"test_metrics": uni_metrics},
        "dataset": {
            "train_windows_total": int(len(X_train)),
            "train_windows_strided": int(len(X_train[::4])),
            "val_windows": int(len(X_val)),
            "test_windows": int(len(X_test)),
            "features": scaler_meta["feature_cols"],
            "window_size": 96,
            "horizon_steps": 96,
        },
        "models": {},
    }

    # -----------------------------------------------------------------------
    # 2. Baseline: Naive Persistence
    # -----------------------------------------------------------------------
    print("\n[1/4] Evaluating Naive Persistence Baseline...")
    t0 = time.perf_counter()
    baseline = NaivePersistenceBaseline(target_idx=0)
    pers_metrics, y_pred_pers = baseline.evaluate(X_test, y_test, target_scaler=target_scaler)
    pers_batch_ms = (time.perf_counter() - t0) * 1000.0
    np.save(pred_dir / "y_test_pred_persistence.npy", y_pred_pers)

    results["models"]["persistence"] = {
        "display_name": "Naive Persistence",
        "params_or_complexity": "0 params (y_hat = y_t)",
        "train_time_sec": 0.0,
        "batch_infer_time_ms": round(pers_batch_ms, 2),
        "single_infer_latency_ms": 0.001,
        "test_metrics": pers_metrics,
        "decision_metrics": compute_decision_metrics(y_test_raw, y_pred_pers, current_sm_raw),
        "regime_metrics": compute_regime_metrics(y_test_raw, y_pred_pers, current_sm_raw, rain_24h_raw),
    }
    print(f"  Persistence -> MAE={pers_metrics['mae']:.4f}, RMSE={pers_metrics['rmse']:.4f}, R2={pers_metrics['r2']:.4f}")

    # -----------------------------------------------------------------------
    # 3. Model A: Existing Multivariate LSTM (Reference)
    # -----------------------------------------------------------------------
    print("\n[2/4] Evaluating Existing Multivariate LSTM (models/best_model.pt)...")
    lstm_model = SoilMoistureLSTM(input_size=5, hidden_size=64, num_layers=2, dropout=0.2)
    lstm_model.load_state_dict(torch.load(model_dir / "best_model.pt", map_location="cpu", weights_only=True))
    lstm_params = sum(p.numel() for p in lstm_model.parameters())

    t0 = time.perf_counter()
    lstm_metrics, y_pred_lstm = evaluate_lstm_model(lstm_model, X_test, y_test, target_scaler=target_scaler)
    lstm_batch_ms = (time.perf_counter() - t0) * 1000.0
    lstm_single_ms = measure_pytorch_single_latency_ms(lstm_model, X_test)
    np.save(pred_dir / "y_test_pred_lstm.npy", y_pred_lstm)

    results["models"]["lstm"] = {
        "display_name": "Multivariate LSTM",
        "params_or_complexity": f"{lstm_params:,} trainable params (2-layer, h=64)",
        "param_count": lstm_params,
        "train_time_sec": None,
        "train_note": "Pre-trained reference checkpoint (models/best_model.pt, 8 epochs max, stride=4)",
        "batch_infer_time_ms": round(lstm_batch_ms, 2),
        "single_infer_latency_ms": lstm_single_ms,
        "test_metrics": lstm_metrics,
        "decision_metrics": compute_decision_metrics(y_test_raw, y_pred_lstm, current_sm_raw),
        "regime_metrics": compute_regime_metrics(y_test_raw, y_pred_lstm, current_sm_raw, rain_24h_raw),
    }
    print(f"  LSTM -> MAE={lstm_metrics['mae']:.4f}, RMSE={lstm_metrics['rmse']:.4f}, R2={lstm_metrics['r2']:.4f}, single_ms={lstm_single_ms:.3f}")

    # -----------------------------------------------------------------------
    # 4. Model B: Multivariate GRU (Fair Tuning on Val)
    # -----------------------------------------------------------------------
    print("\n[3/4] Training & Tuning Multivariate GRU...")
    gru_configs = [
        {"name": "gru_h64_lr1e-3", "hidden_size": 64, "lr": 0.001},
        {"name": "gru_h96_lr1e-3", "hidden_size": 96, "lr": 0.001},
    ]
    best_gru_val_rmse = float("inf")
    best_gru_cfg = None
    best_gru_ckpt = ckpt_dir / "gru_best.pt"
    best_gru_train_sec = 0.0

    for cfg in gru_configs:
        cand_ckpt = ckpt_dir / f"{cfg['name']}.pt"
        gru_cand = SoilMoistureGRU(input_size=5, hidden_size=cfg["hidden_size"], num_layers=2, dropout=0.2)
        t0 = time.perf_counter()
        _ = train_lstm_model(
            model=gru_cand,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=8,
            batch_size=512,
            lr=cfg["lr"],
            patience=3,
            stride=4,
            checkpoint_path=cand_ckpt,
        )
        train_sec = time.perf_counter() - t0
        val_m, _ = evaluate_lstm_model(gru_cand, X_val, y_val, target_scaler=target_scaler)
        print(f"  GRU candidate {cfg['name']}: Val RMSE={val_m['rmse']:.4f}%, Val R2={val_m['r2']:.4f}, time={train_sec:.1f}s")
        if val_m["rmse"] < best_gru_val_rmse:
            best_gru_val_rmse = val_m["rmse"]
            best_gru_cfg = cfg
            best_gru_train_sec = train_sec
            torch.save(gru_cand.state_dict(), best_gru_ckpt)

    gru_model = SoilMoistureGRU(input_size=5, hidden_size=best_gru_cfg["hidden_size"], num_layers=2, dropout=0.2)
    gru_model.load_state_dict(torch.load(best_gru_ckpt, map_location="cpu", weights_only=True))
    gru_params = sum(p.numel() for p in gru_model.parameters())

    t0 = time.perf_counter()
    gru_metrics, y_pred_gru = evaluate_lstm_model(gru_model, X_test, y_test, target_scaler=target_scaler)
    gru_batch_ms = (time.perf_counter() - t0) * 1000.0
    gru_single_ms = measure_pytorch_single_latency_ms(gru_model, X_test)
    np.save(pred_dir / "y_test_pred_gru.npy", y_pred_gru)

    results["models"]["gru"] = {
        "display_name": "Multivariate GRU",
        "selected_config": best_gru_cfg,
        "params_or_complexity": f"{gru_params:,} trainable params (2-layer, h={best_gru_cfg['hidden_size']})",
        "param_count": gru_params,
        "train_time_sec": round(best_gru_train_sec, 2),
        "batch_infer_time_ms": round(gru_batch_ms, 2),
        "single_infer_latency_ms": gru_single_ms,
        "val_rmse": best_gru_val_rmse,
        "test_metrics": gru_metrics,
        "decision_metrics": compute_decision_metrics(y_test_raw, y_pred_gru, current_sm_raw),
        "regime_metrics": compute_regime_metrics(y_test_raw, y_pred_gru, current_sm_raw, rain_24h_raw),
    }
    print(f"  Best GRU ({best_gru_cfg['name']}) -> MAE={gru_metrics['mae']:.4f}, RMSE={gru_metrics['rmse']:.4f}, R2={gru_metrics['r2']:.4f}")

    # -----------------------------------------------------------------------
    # 5. Model C: Multivariate XGBoost (Lag + Hydrological Features, Val Tuned)
    # -----------------------------------------------------------------------
    print("\n[4/4] Extracting Tabular Features & Tuning Multivariate XGBoost...")
    t_feat0 = time.perf_counter()
    X_train_tab = build_xgboost_features(X_train[::4])
    y_train_sub = y_train[::4]
    X_val_tab = build_xgboost_features(X_val)
    X_test_tab = build_xgboost_features(X_test)
    feat_names = get_feature_names()
    feat_extract_sec = time.perf_counter() - t_feat0
    print(f"  Tabular features shape: {X_train_tab.shape} (extracted in {feat_extract_sec:.2f}s)")

    xgb_configs = [
        {"name": "xgb_d4_lr0.05", "max_depth": 4, "learning_rate": 0.05},
        {"name": "xgb_d6_lr0.05", "max_depth": 6, "learning_rate": 0.05},
        {"name": "xgb_d8_lr0.03", "max_depth": 8, "learning_rate": 0.03},
    ]

    best_xgb_val_rmse = float("inf")
    best_xgb_model = None
    best_xgb_cfg = None
    best_xgb_train_sec = 0.0

    y_val_raw = target_scaler.inverse_transform(y_val.reshape(-1, 1)).flatten()

    for cfg in xgb_configs:
        t0 = time.perf_counter()
        reg = xgb.XGBRegressor(
            n_estimators=800,
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method="hist",
            early_stopping_rounds=30,
            random_state=42,
            n_jobs=-1,
        )
        reg.fit(
            X_train_tab,
            y_train_sub,
            eval_set=[(X_val_tab, y_val)],
            verbose=False,
        )
        train_sec = time.perf_counter() - t0
        val_pred_scaled = reg.predict(X_val_tab)
        val_pred_raw = target_scaler.inverse_transform(val_pred_scaled.reshape(-1, 1)).flatten()
        val_m = compute_metrics(y_val_raw, val_pred_raw)
        print(f"  XGB candidate {cfg['name']} (best_iter={reg.best_iteration}): Val RMSE={val_m['rmse']:.4f}%, Val R2={val_m['r2']:.4f}, time={train_sec:.1f}s")
        if val_m["rmse"] < best_xgb_val_rmse:
            best_xgb_val_rmse = val_m["rmse"]
            best_xgb_model = reg
            best_xgb_cfg = {**cfg, "best_iteration": int(reg.best_iteration)}
            best_xgb_train_sec = train_sec

    best_xgb_ckpt = ckpt_dir / "xgb_best.json"
    best_xgb_model.save_model(str(best_xgb_ckpt))

    t0 = time.perf_counter()
    xgb_pred_scaled = best_xgb_model.predict(X_test_tab)
    xgb_batch_ms = (time.perf_counter() - t0) * 1000.0
    y_pred_xgb = target_scaler.inverse_transform(xgb_pred_scaled.reshape(-1, 1)).flatten()
    xgb_metrics = compute_metrics(y_test_raw, y_pred_xgb)
    np.save(pred_dir / "y_test_pred_xgb.npy", y_pred_xgb)

    # Single-sample latency for XGBoost (feature extraction + predict)
    sample_win = X_test[:1]
    t0 = time.perf_counter()
    for _ in range(100):
        _ = best_xgb_model.predict(build_xgboost_features(sample_win))
    xgb_single_ms = round(((time.perf_counter() - t0) / 100.0) * 1000.0, 4)

    importances = best_xgb_model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:15]
    top_features = [
        {"feature": feat_names[i], "importance": round(float(importances[i]), 5)}
        for i in top_idx
    ]

    results["models"]["xgboost"] = {
        "display_name": "Multivariate XGBoost",
        "selected_config": best_xgb_cfg,
        "params_or_complexity": f"{best_xgb_cfg['best_iteration']} trees (max_depth={best_xgb_cfg['max_depth']}, {len(feat_names)} features)",
        "n_features_engineered": len(feat_names),
        "train_time_sec": round(best_xgb_train_sec, 2),
        "batch_infer_time_ms": round(xgb_batch_ms, 2),
        "single_infer_latency_ms": xgb_single_ms,
        "val_rmse": best_xgb_val_rmse,
        "test_metrics": xgb_metrics,
        "decision_metrics": compute_decision_metrics(y_test_raw, y_pred_xgb, current_sm_raw),
        "regime_metrics": compute_regime_metrics(y_test_raw, y_pred_xgb, current_sm_raw, rain_24h_raw),
        "top_15_features": top_features,
    }
    print(f"  Best XGB ({best_xgb_cfg['name']}) -> MAE={xgb_metrics['mae']:.4f}, RMSE={xgb_metrics['rmse']:.4f}, R2={xgb_metrics['r2']:.4f}")

    # Save JSON + CSV summary
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = out_dir / "comparison_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model", "MAE (% VWC)", "RMSE (% VWC)", "R2",
            "Precision", "Recall", "F1-Score", "False Alerts (FP)", "Missed Irrig (FN)",
            "Onset Crossing Recall", "Single Latency (ms)", "Batch 52k Latency (ms)"
        ])
        for key in ["persistence", "lstm", "gru", "xgboost"]:
            m = results["models"][key]
            tm = m["test_metrics"]
            dm = m["decision_metrics"]
            writer.writerow([
                m["display_name"], tm["mae"], tm["rmse"], tm["r2"],
                dm["precision"], dm["recall"], dm["f1_score"],
                dm["fp_false_alerts"], dm["fn_missed_irrigation"],
                dm["onset_crossing_recall"], m["single_infer_latency_ms"], m["batch_infer_time_ms"],
            ])

    print("\n" + "=" * 80)
    print(f"Saved results to {out_dir / 'results.json'} and {csv_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
