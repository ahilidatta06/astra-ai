import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score


def run_zscore_baseline(df: pd.DataFrame, sensors: list[str], threshold: float = 3.5) -> np.ndarray:
    z_scores = np.abs((df[sensors] - df[sensors].mean()) / df[sensors].std())
    return (z_scores.max(axis=1) > threshold).astype(int).values


def main():
    df = pd.read_csv("data/processed_telemetry.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    sensors = [
        "temperature_c", "battery_voltage", "solar_current_a",
        "reaction_wheel_rpm", "attitude_drift_deg"
    ]
    feature_cols = sensors + [f"{c}_diff_1" for c in sensors]

    X_raw = df[feature_cols]
    y_true = df["is_anomaly"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # 1. Z-Score Baseline
    pred_z = run_zscore_baseline(df, sensors, threshold=3.5)

    # 2. Isolation Forest
    iso = IsolationForest(contamination=0.03, random_state=42)
    pred_iso = (iso.fit_predict(X_scaled) == -1).astype(int)
    df["iso_score"] = np.round(iso.decision_function(X_scaled), 4)

    # 3. Local Outlier Factor (LOF)
    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.03)
    pred_lof = (lof.fit_predict(X_scaled) == -1).astype(int)

    df["pred_zscore"] = pred_z
    df["pred_iforest"] = pred_iso
    df["pred_lof"] = pred_lof
    df.to_csv("outputs/scored_telemetry.csv", index=False)
    df[df["pred_iforest"] == 1].to_csv("outputs/flagged_anomalies.csv", index=False)

    results = []
    for name, preds in [
        ("Z-Score Baseline", pred_z),
        ("Isolation Forest", pred_iso),
        ("Local Outlier Factor", pred_lof),
    ]:
        results.append({
            "Model": name,
            "Precision": round(precision_score(y_true, preds, zero_division=0), 4),
            "Recall": round(recall_score(y_true, preds, zero_division=0), 4),
            "F1_Score": round(f1_score(y_true, preds, zero_division=0), 4),
            "Flagged_Count": int(preds.sum()),
        })

    bench_df = pd.DataFrame(results)
    bench_df.to_csv("outputs/model_benchmark.csv", index=False)
    print("\n=== Astra AI: Model Benchmark Results ===")
    print(bench_df.to_string(index=False))

    ax = bench_df.set_index("Model")[["Precision", "Recall", "F1_Score"]].plot(
        kind="bar", figsize=(8, 4.5), color=["#2563eb", "#059669", "#f59e0b"]
    )
    ax.set_title("Astra AI — Anomaly Detection Model Benchmark")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("outputs/model_benchmark.png", dpi=150)
    print("\nSaved: outputs/scored_telemetry.csv, outputs/flagged_anomalies.csv, outputs/model_benchmark.png")


if __name__ == "__main__":
    main()