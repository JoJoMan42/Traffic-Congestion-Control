"""
controller.py — Adaptive Traffic Signal Controller

Loads the trained LightGBM model and simulates real-time traffic signal
control by processing lane-by-lane congestion predictions.

The controller evaluates predicted vehicle counts for all 4 lanes at each
time step and applies an argmax policy: the lane with the highest predicted
congestion receives the green signal.

Signal decisions are written to the Streamlit dashboard state file
(../website/traffic_data.txt) in JSON format for live visualization.

Usage:
    python controller.py
"""

import pandas as pd
import numpy as np
import pickle
import json
import time
import os


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_signal_decision(predicted_scores):
    """
    Applies the argmax congestion policy.

    The lane with the highest predicted vehicle count is granted green,
    all other lanes receive red. This prioritizes clearing the most
    congested approach first.

    Args:
        predicted_scores: dict mapping lane IDs to predicted vehicle counts
                          e.g. {"L1": 31.5, "L2": 38.2, "L3": 22.1, "L4": 17.8}

    Returns:
        dict mapping lane IDs to signal state (True = green, False = red)
    """
    lanes = ["L1", "L2", "L3", "L4"]

    if not predicted_scores:
        return {lane: False for lane in lanes}

    # Argmax: find the lane with the highest predicted congestion
    highest_congestion_lane = max(predicted_scores, key=predicted_scores.get)

    signal_state = {lane: False for lane in lanes}
    signal_state[highest_congestion_lane] = True

    return signal_state


def write_dashboard_state(timestamp, predicted_scores, signal_state, output_path):
    """
    Writes the current signal decision to a JSON file consumed by the
    Streamlit dashboard for live visualization.

    Output format:
        {
            "timestamp": "2017-05-11 21:00:00",
            "predictions": {"L1": 31.5, "L2": 38.2, ...},
            "signals": {"L1": false, "L2": true, ...},
            "green_lane": "L2"
        }
    """
    green_lane = next((lane for lane, state in signal_state.items() if state), None)

    dashboard_data = {
        "timestamp": str(timestamp),
        "predictions": {k: round(float(v), 1) for k, v in predicted_scores.items()},
        "signals": signal_state,
        "green_lane": green_lane
    }

    with open(output_path, "w") as f:
        json.dump(dashboard_data, f, indent=2)


def run_controller():
    """
    Main control loop: loads the trained model, iterates through traffic
    snapshots, predicts per-lane congestion, and outputs signal decisions.
    """
    # ── Configuration ──
    MODEL_FILE = os.path.join(SCRIPT_DIR, "traffic_model.pkl")
    DATA_FILE = os.path.join(SCRIPT_DIR, "X_test_data.csv")
    DASHBOARD_FILE = os.path.join(SCRIPT_DIR, "..", "website", "traffic_data.txt")
    CYCLE_DELAY = 2  # seconds between signal phases (simulation speed)

    # ── Load Model & Data ──
    try:
        with open(MODEL_FILE, "rb") as f:
            model = pickle.load(f)
        print(f"[OK] Model loaded from '{MODEL_FILE}'")

        live_data_df = pd.read_csv(DATA_FILE, index_col='DateTime', parse_dates=True)
        print(f"[OK] Data loaded: {len(live_data_df):,} records from '{DATA_FILE}'")

        # LightGBM uses feature_name_, sklearn uses feature_names_in_
        if hasattr(model, 'feature_names_in_'):
            expected_features = list(model.feature_names_in_)
        else:
            expected_features = list(model.feature_name_)
        print(f"[OK] Model expects {len(expected_features)} features: {expected_features}")

    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("  Run train_model.py first to generate model and test data.")
        return

    # ── Simulation Loop ──
    print(f"\n{'=' * 60}")
    print(f"  ADAPTIVE TRAFFIC SIGNAL CONTROLLER - RUNNING")
    print(f"  Dashboard file: {os.path.abspath(DASHBOARD_FILE)}")
    print(f"{'=' * 60}\n")

    unique_timestamps = live_data_df.index.unique()

    for ts in unique_timestamps:
        current_data_snapshot = live_data_df.loc[ts]
        predicted_scores = {}

        for i in range(1, 5):
            lane = f"L{i}"
            junction_id = i

            try:
                # Extract data for this specific junction at this timestamp
                if isinstance(current_data_snapshot, pd.Series):
                    if current_data_snapshot['Junction'] == junction_id:
                        lane_data = current_data_snapshot.to_frame().T
                    else:
                        continue
                else:
                    lane_data = current_data_snapshot[
                        current_data_snapshot['Junction'] == junction_id
                    ]

                if not lane_data.empty:
                    prediction = model.predict(lane_data)[0]
                    predicted_scores[lane] = prediction

            except (KeyError, TypeError):
                continue

        # Apply argmax signal policy
        signal_decision = get_signal_decision(predicted_scores)

        # Write decision to dashboard state file
        write_dashboard_state(ts, predicted_scores, signal_decision, DASHBOARD_FILE)

        # Log to console
        green_lane = next((l for l, s in signal_decision.items() if s), "NONE")
        scores_str = " | ".join(
            f"{l}: {predicted_scores.get(l, 0):>5.0f}"
            f"{'[G]' if signal_decision.get(l) else '   '}"
            for l in ["L1", "L2", "L3", "L4"]
        )
        print(f"  [{ts}]  {scores_str}  -> GREEN: {green_lane}")

        time.sleep(CYCLE_DELAY)

    print(f"\n{'=' * 60}")
    print(f"  SIMULATION COMPLETE - {len(unique_timestamps)} cycles processed")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    run_controller()