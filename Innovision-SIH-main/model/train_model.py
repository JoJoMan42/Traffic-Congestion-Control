"""
train_model.py — Traffic Congestion Prediction Model Training Pipeline

Trains a LightGBM regression model on historical junction traffic data
to predict vehicle counts, enabling adaptive traffic signal control.

Features engineered:
  - Temporal: day_of_week, hour_of_day, is_weekend
  - Lag: vehicles_1_hour_ago, vehicles_2_hours_ago (per-junction)
  - Rolling: vehicles_rolling_mean_3h (per-junction)

Usage:
    python train_model.py

Outputs:
    - traffic_model.pkl    (serialized LightGBM model)
    - X_test_data.csv      (test feature set for controller simulation)
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pickle
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    # ─────────────────────────────────────────────
    # 1. LOAD RAW DATA
    # ─────────────────────────────────────────────
    print("=" * 60)
    print("  TRAFFIC PREDICTION MODEL - TRAINING PIPELINE")
    print("=" * 60)

    data_path = os.path.join(SCRIPT_DIR, "traffic.csv")
    df = pd.read_csv(data_path)
    print(f"\n[1/5] Loaded dataset: {len(df):,} records across "
          f"{df['Junction'].nunique()} junctions")

    df['DateTime'] = pd.to_datetime(df['DateTime'])

    # ─────────────────────────────────────────────
    # 2. FEATURE ENGINEERING
    # ─────────────────────────────────────────────
    print("[2/5] Engineering features...")

    # Temporal features
    df['day_of_week'] = df['DateTime'].dt.dayofweek    # Monday=0, Sunday=6
    df['hour_of_day'] = df['DateTime'].dt.hour
    df['is_weekend'] = (
        (df['day_of_week'] == 5) | (df['day_of_week'] == 6)
    ).astype(int)

    # Set index for time-series operations
    df = df.set_index('DateTime').sort_index()

    # Lag features — computed PER JUNCTION to prevent cross-junction
    # data leakage. Each junction's lag values come only from its own
    # historical records, not from a different junction that happens
    # to be adjacent in the sorted dataframe.
    df['vehicles_1_hour_ago'] = df.groupby('Junction')['Vehicles'].shift(1)
    df['vehicles_2_hours_ago'] = df.groupby('Junction')['Vehicles'].shift(2)
    df['vehicles_rolling_mean_3h'] = df.groupby('Junction')['Vehicles'].transform(
        lambda x: x.rolling(window=3).mean()
    )

    # Drop rows with NaN from lag/rolling computations
    df.dropna(inplace=True)

    # Drop ID column (not a predictive feature)
    df = df.drop(columns=['ID'])

    feature_cols = [c for c in df.columns if c != 'Vehicles']
    print(f"   Features: {feature_cols}")
    print(f"   Samples after cleaning: {len(df):,}")

    # ─────────────────────────────────────────────
    # 3. TRAIN / TEST SPLIT (chronological)
    # ─────────────────────────────────────────────
    target_column = 'Vehicles'
    features = [col for col in df.columns if col != target_column]

    X = df[features]
    y = df[target_column]

    # Chronological 90/10 split — no future data leakage
    cutoff_index = int(len(df) * 0.90)
    X_train, X_test = X[:cutoff_index], X[cutoff_index:]
    y_train, y_test = y[:cutoff_index], y[cutoff_index:]

    print(f"\n[3/5] Train/Test split (chronological 90/10):")
    print(f"   Training: {len(X_train):,} samples")
    print(f"   Testing:  {len(X_test):,} samples")

    # ─────────────────────────────────────────────
    # 4. MODEL TRAINING & EVALUATION
    # ─────────────────────────────────────────────
    print(f"\n[4/5] Training LightGBM Regressor...")

    model = lgb.LGBMRegressor(
        n_estimators=100,
        learning_rate=0.1,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)
    print("   Training complete.")

    # Evaluate on held-out test set
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print(f"\n   +-----------------------------------+")
    print(f"   |  MODEL PERFORMANCE                |")
    print(f"   |  MAE:  {mae:<6.2f} vehicles          |")
    print(f"   |  RMSE: {rmse:<6.2f} vehicles          |")
    print(f"   +-----------------------------------+")

    # Feature importance
    importance = dict(zip(features, model.feature_importances_))
    max_imp = max(importance.values())
    print(f"\n   Feature Importance:")
    for feat, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
        bar = "#" * int(imp / max_imp * 20)
        print(f"     {feat:>25s}  {bar} ({imp})")

    # ─────────────────────────────────────────────
    # 5. EXPORT ARTIFACTS
    # ─────────────────────────────────────────────
    print(f"\n[5/5] Exporting artifacts...")

    model_path = os.path.join(SCRIPT_DIR, "traffic_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"   [OK] Model saved to '{model_path}'")

    test_data_path = os.path.join(SCRIPT_DIR, "X_test_data.csv")
    X_test.to_csv(test_data_path, index=True)
    print(f"   [OK] Test data saved to '{test_data_path}'")

    print(f"\n{'=' * 60}")
    print(f"  DONE - Run controller.py to start signal simulation")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
