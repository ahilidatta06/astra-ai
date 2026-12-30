import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).resolve().parent.parent / "astra_telemetry.db"

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS telemetry_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                battery_voltage REAL,
                solar_current REAL,
                temperature_c REAL,
                reaction_wheel_rpm REAL,
                is_anomaly INTEGER,
                subsystem_alert TEXT
            )
        """)
        conn.commit()

def log_telemetry(battery_voltage: float, solar_current: float, temperature_c: float,
                  reaction_wheel_rpm: float, is_anomaly: bool, subsystem_alert: str = "NOMINAL"):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO telemetry_logs
            (timestamp, battery_voltage, solar_current, temperature_c, reaction_wheel_rpm, is_anomaly, subsystem_alert)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.utcnow().isoformat(timespec="seconds") + "Z",
            battery_voltage, solar_current, temperature_c, reaction_wheel_rpm,
            int(is_anomaly), subsystem_alert
        ))
        conn.commit()

def get_recent_logs(limit: int = 20):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM telemetry_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]

def get_kpi_summary():
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("""
            SELECT
                COUNT(*) AS total_readings,
                SUM(is_anomaly) AS total_anomalies,
                ROUND(AVG(battery_voltage), 2) AS avg_voltage,
                ROUND(AVG(temperature_c), 2) AS avg_temp
            FROM telemetry_logs
        """).fetchone()
    total = row[0] or 0
    anomalies = row[1] or 0
    return {
        "total_readings": total,
        "total_anomalies": anomalies,
        "anomaly_rate_pct": round((anomalies / total) * 100, 2) if total else 0.0,
        "avg_voltage": row[2] or 0.0,
        "avg_temp": row[3] or 0.0,
    }

init_db()
