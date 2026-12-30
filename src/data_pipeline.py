import numpy as np
import pandas as pd


def generate_telemetry(n_rows: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic multivariate spacecraft telemetry with labeled anomalies."""
    np.random.seed(seed)
    timestamps = pd.date_range(start="2026-01-01", periods=n_rows, freq="5min")

    # Simulate realistic orbital cycles (sin/cos waves) + normal sensor noise
    t = np.linspace(0, 40 * np.pi, n_rows)
    temperature_c = 22.0 + 3.0 * np.sin(t) + np.random.normal(0, 0.8, n_rows)
    battery_voltage = 28.0 + 0.5 * np.cos(t) + np.random.normal(0, 0.25, n_rows)
    solar_current_a = np.maximum(0.2, 4.5 + 1.2 * np.sin(t) + np.random.normal(0, 0.2, n_rows))
    reaction_wheel_rpm = 1200.0 + np.random.normal(0, 25.0, n_rows)
    attitude_drift_deg = np.abs(np.random.normal(0.05, 0.02, n_rows))

    is_anomaly = np.zeros(n_rows, dtype=int)
    anomaly_type = np.array(["normal"] * n_rows, dtype=object)

    # Inject 3% realistic faults across 3 failure modes
    n_anomalies = int(n_rows * 0.03)
    anomaly_indices = np.random.choice(np.arange(20, n_rows - 20), size=n_anomalies, replace=False)

    for i, idx in enumerate(anomaly_indices):
        is_anomaly[idx] = 1
        mode = i % 3
        if mode == 0:
            temperature_c[idx] += np.random.uniform(10.0, 20.0)
            battery_voltage[idx] -= np.random.uniform(1.0, 2.5)
            anomaly_type[idx] = "thermal_spike"
        elif mode == 1:
            battery_voltage[idx] -= np.random.uniform(3.5, 6.0)
            solar_current_a[idx] = max(0.0, solar_current_a[idx] - np.random.uniform(2.0, 3.5))
            anomaly_type[idx] = "power_sag"
        else:
            reaction_wheel_rpm[idx] += np.random.choice([-1, 1]) * np.random.uniform(250, 500)
            attitude_drift_deg[idx] += np.random.uniform(0.5, 1.5)
            anomaly_type[idx] = "attitude_drift"

    return pd.DataFrame({
        "timestamp": timestamps,
        "temperature_c": np.round(temperature_c, 3),
        "battery_voltage": np.round(battery_voltage, 3),
        "solar_current_a": np.round(solar_current_a, 3),
        "reaction_wheel_rpm": np.round(reaction_wheel_rpm, 2),
        "attitude_drift_deg": np.round(attitude_drift_deg, 4),
        "is_anomaly": is_anomaly,
        "anomaly_type": anomaly_type,
    })


def validate_data(df: pd.DataFrame) -> None:
    """Automated schema & data quality checks before modeling."""
    required_cols = [
        "timestamp", "temperature_c", "battery_voltage",
        "solar_current_a", "reaction_wheel_rpm", "attitude_drift_deg",
        "is_anomaly", "anomaly_type"
    ]
    missing = set(required_cols) - set(df.columns)
    assert not missing, f"Missing columns: {missing}"
    assert df.isna().sum().sum() == 0, "Unexpected null values detected!"
    assert df["timestamp"].is_monotonic_increasing, "Timestamps are not sorted!"
    print("[PASS] Schema, null, and timestamp validation succeeded.")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling-window statistics to capture sudden shifts over time."""
    df = df.copy()
    sensors = [
        "temperature_c", "battery_voltage", "solar_current_a",
        "reaction_wheel_rpm", "attitude_drift_deg"
    ]
    for col in sensors:
        df[f"{col}_roll_mean_12"] = df[col].rolling(window=12, min_periods=1).mean()
        df[f"{col}_diff_1"] = df[col].diff().fillna(0.0)
    return df


if __name__ == "__main__":
    raw_df = generate_telemetry()
    validate_data(raw_df)
    raw_df.to_csv("data/raw_telemetry.csv", index=False)

    feat_df = engineer_features(raw_df)
    feat_df.to_csv("data/processed_telemetry.csv", index=False)

    print(f"Rows: {len(feat_df)} | Anomalies: {feat_df['is_anomaly'].sum()} ({feat_df['is_anomaly'].mean()*100:.1f}%)")
    print(f"Features created: {len(feat_df.columns)} columns -> data/processed_telemetry.csv")
    print("\nAnomaly breakdown:")
    print(feat_df["anomaly_type"].value_counts().to_string())