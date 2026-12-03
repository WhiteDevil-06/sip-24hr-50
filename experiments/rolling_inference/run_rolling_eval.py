"""
Phase 5: Rolling Inference Validation & Demonstration Script.
Replays real 48h historical episodes and simulated incoming observation streams
using frozen PyTorch weights (zero retraining), preserving prediction history.
"""

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from app.model_loader import get_model, get_model_meta, get_scaler_meta, load_artifacts
from app.rolling import (
    advance_rolling_window,
    execute_frozen_inference,
    generate_simulated_incoming_observations,
)


def hash_model_weights(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for p in model.state_dict().values():
        h.update(p.cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    out_dir = Path("experiments/rolling_inference")
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    load_artifacts()
    model = get_model()
    scaler_meta = get_scaler_meta()
    model_meta = get_model_meta()

    weight_hash_before = hash_model_weights(model)

    with open("data/rolling_episodes.json", "r", encoding="utf-8") as f:
        episodes = json.load(f)

    step_stride = 8  # Advance 2 hours (8 * 15 min) per update across 24 hours (12 updates)
    episode_traces = {}

    for ep in episodes:
        cur_ts = ep["timestamps"][:96]
        cur_feats = {k: v[:96] for k, v in ep["features"].items()}

        history = []
        # Step 0: Initial forecast
        init_res = execute_frozen_inference(model, cur_ts, cur_feats, scaler_meta, model_meta, None)
        init_res["step_index"] = 0
        init_res["hours_elapsed"] = 0
        init_res["actual_future_24h_sm50"] = ep["ground_truth_future_24h_sm50"][0]
        history.append(init_res)

        prev_pred = init_res["predicted_sm_50cm"]

        for update_num, start_idx in enumerate(range(96, 192, step_stride), start=1):
            end_idx = start_idx + step_stride
            new_ts = ep["timestamps"][start_idx:end_idx]
            new_feats = {k: v[start_idx:end_idx] for k, v in ep["features"].items()}

            cur_ts, cur_feats = advance_rolling_window(cur_ts, cur_feats, new_ts, new_feats)
            res = execute_frozen_inference(model, cur_ts, cur_feats, scaler_meta, model_meta, prev_pred)
            res["step_index"] = update_num
            res["hours_elapsed"] = update_num * 2
            gt_idx = end_idx - 1 - 95
            res["actual_future_24h_sm50"] = ep["ground_truth_future_24h_sm50"][gt_idx]
            history.append(res)
            prev_pred = res["predicted_sm_50cm"]

        episode_traces[ep["id"]] = {
            "title": ep["title"],
            "history": history,
        }

    # Simulated Incoming Observations Demo (4 updates of 2 hours each = 8h drying followed by rain pulse)
    sim_ep = episodes[1]  # start from dry-down baseline
    sim_ts = sim_ep["timestamps"][:96]
    sim_feats = {k: v[:96] for k, v in sim_ep["features"].items()}
    sim_history = []
    init_sim = execute_frozen_inference(model, sim_ts, sim_feats, scaler_meta, model_meta, None)
    init_sim["step_index"] = 0
    init_sim["mode"] = "initial"
    sim_history.append(init_sim)
    prev_sim = init_sim["predicted_sm_50cm"]

    for step_idx, sim_mode in enumerate(["drying", "drying", "rain_pulse", "rain_pulse"], start=1):
        last_vals = {k: sim_feats[k][-1] for k in sim_feats}
        new_ts, new_feats = generate_simulated_incoming_observations(sim_ts[-1], last_vals, steps=8, mode=sim_mode)
        sim_ts, sim_feats = advance_rolling_window(sim_ts, sim_feats, new_ts, new_feats)
        res = execute_frozen_inference(model, sim_ts, sim_feats, scaler_meta, model_meta, prev_sim)
        res["step_index"] = step_idx
        res["mode"] = sim_mode
        sim_history.append(res)
        prev_sim = res["predicted_sm_50cm"]

    weight_hash_after = hash_model_weights(model)
    assert weight_hash_before == weight_hash_after, "Model weights changed during rolling inference!"

    results = {
        "weight_sha256_before": weight_hash_before,
        "weight_sha256_after": weight_hash_after,
        "weights_immutable": weight_hash_before == weight_hash_after,
        "historical_rolling_episodes": episode_traces,
        "simulated_stream_demo": sim_history,
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Plot both historical rolling episodes
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, ep_id in zip(axes, ["ROLL-001-STORM", "ROLL-002-DRYDOWN"]):
        hist = episode_traces[ep_id]["history"]
        hrs = [h["hours_elapsed"] for h in hist]
        curr = [h["current_sm_50cm"] for h in hist]
        pred = [h["predicted_sm_50cm"] for h in hist]
        gt = [h["actual_future_24h_sm50"] for h in hist]

        ax.plot(hrs, curr, label="Observed Current SM_50cm(t)", color="#64748b", marker="o", linewidth=1.8)
        ax.plot(hrs, pred, label="Rolling 24h Forecast (ŷ_t+24h)", color="#24817a", marker="s", linewidth=2.2)
        ax.plot(hrs, gt, label="Actual Future SM_50cm(t+24h)", color="#16a34a", linestyle="--", marker="^", linewidth=1.8)
        ax.axhline(18.0, color="#dc2626", linestyle=":", label="Irrigation Threshold (18.0%)")
        ax.set_title(ep_id)
        ax.set_xlabel("Simulation Time Elapsed (Hours)")
        ax.set_ylabel("SM_50cm (% VWC)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(plots_dir / "rolling_updates.png", dpi=150)
    plt.close()
    print("Phase 5 rolling validation complete. Weight hash verified immutable:", weight_hash_before[:16])


if __name__ == "__main__":
    main()
