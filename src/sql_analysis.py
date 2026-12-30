import sqlite3
import pandas as pd

df = pd.read_csv("outputs/scored_telemetry.csv")

conn = sqlite3.connect("data/astra_telemetry.db")
df.to_sql("telemetry", conn, if_exists="replace", index=False)

flag = "is_anomaly" if "is_anomaly" in df.columns else df.columns[-1]

query = f"""
SELECT
    COUNT(*) AS total_readings,
    SUM(CASE WHEN {flag} IN (1, -1) THEN 1 ELSE 0 END) AS total_anomalies,
    ROUND(
        100.0 * SUM(CASE WHEN {flag} IN (1, -1) THEN 1 ELSE 0 END) / COUNT(*),
        2
    ) AS anomaly_rate_pct
FROM telemetry;


summary = pd.read_sql_query(query, conn)
conn.close()

print("Astra AI - SQL KPI Summary")
print(summary.to_string(index=False))
