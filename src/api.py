from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

app = FastAPI(
    title="Astra AI — Spacecraft Telemetry Anomaly API",
    description="Real-time multivariate anomaly detection for spacecraft telemetry using Isolation Forest.",
    version="1.0.0",
)

# Load data and train model on startup
df = pd.read_csv("data/processed_telemetry.csv")
SENSORS = [
    "temperature_c",
    "battery_voltage",
    "solar_current_a",
    "reaction_wheel_rpm",
    "attitude_drift_deg",
]
FEATURE_COLS = SENSORS + [f"{c}_diff_1" for c in SENSORS]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[FEATURE_COLS])

model = IsolationForest(contamination=0.03, random_state=42)
model.fit(X_scaled)


class TelemetryInput(BaseModel):
    temperature_c: float = 22.0
    battery_voltage: float = 28.0
    solar_current_a: float = 4.5
    reaction_wheel_rpm: float = 1200.0
    attitude_drift_deg: float = 0.05


@app.get("/")
def health_check():
    return {"status": "online", "project": "Astra AI", "model": "IsolationForest"}


@app.get("/benchmark")
def get_benchmark():
    bench = pd.read_csv("outputs/model_benchmark.csv")
    return {"models": bench.to_dict(orient="records")}


@app.get("/anomalies")
def get_recent_anomalies(limit: int = 10):
    flagged = pd.read_csv("outputs/flagged_anomalies.csv").head(limit)
    return {"count": len(flagged), "anomalies": flagged.to_dict(orient="records")}


@app.post("/predict")
def predict_anomaly(data: TelemetryInput):
    row = {
        "temperature_c": data.temperature_c,
        "battery_voltage": data.battery_voltage,
        "solar_current_a": data.solar_current_a,
        "reaction_wheel_rpm": data.reaction_wheel_rpm,
        "attitude_drift_deg": data.attitude_drift_deg,
        "temperature_c_diff_1": data.temperature_c - df["temperature_c"].mean(),
        "battery_voltage_diff_1": data.battery_voltage - df["battery_voltage"].mean(),
        "solar_current_a_diff_1": data.solar_current_a - df["solar_current_a"].mean(),
        "reaction_wheel_rpm_diff_1": data.reaction_wheel_rpm - df["reaction_wheel_rpm"].mean(),
        "attitude_drift_deg_diff_1": data.attitude_drift_deg - df["attitude_drift_deg"].mean(),
    }
    X_new = pd.DataFrame([row])[FEATURE_COLS]
    X_new_scaled = scaler.transform(X_new)

    pred = int(model.predict(X_new_scaled)[0] == -1)
    score = float(np.round(model.decision_function(X_new_scaled)[0], 4))

    return {
        "is_anomaly": bool(pred),
        "anomaly_score": score,
        "status": "ALERT — ANOMALY DETECTED" if pred else "NOMINAL",
    }


@app.get("/dashboard")
def serve_dashboard():
    return FileResponse("src/index.html")
from pydantic import BaseModel
from src.rag import search_manual

class ManualQuery(BaseModel):
    query: str

@app.post("/manual-search")
def manual_search(payload: ManualQuery):
    return {"query": payload.query, "matches": search_manual(payload.query, k=2)}
