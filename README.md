<img width="1358" height="557" alt="Screenshot 2027-01-01 012251" src="https://github.com/user-attachments/assets/d52acf8d-a31c-4646-854a-b106b22b44a0" />
<img width="909" height="409" alt="Screenshot 2027-01-02 172156" src="https://github.com/user-attachments/assets/d9a7a86f-3a01-49c7-9dc4-1c74c8936110" />
<img width="870" height="508" alt="Screenshot 2027-01-02 172210" src="https://github.com/user-attachments/assets/8cf2e17b-0b9b-42ab-a502-1ca6e246ed71" />
Astra AI
========

An end-to-end spacecraft telemetry monitoring and flight-manual search API built with Python, FastAPI, SQLite, and Scikit-Learn, deployed live on Render.

Test it live (Swagger UI): [https://astra-ai-n9qx.onrender.com/docs](https://astra-ai-n9qx.onrender.com/docs)

Why I built this
----------------
When a spacecraft hits an anomaly—like a sudden battery voltage drop or overheating—operators don't have time to manually scan raw telemetry logs and flip through long flight manuals. I built Astra AI to combine both workflows into one lightweight API: it stores telemetry in SQL, calculates live health KPIs, exports data for BI tools, and pulls up the right recovery procedure from a plain-English query.

Tech Stack & Engineering Decisions
----------------------------------
- FastAPI, Pydantic & Uvicorn (src/api.py): Chosen for fast API development, automatic request validation, and built-in interactive documentation at /docs so anyone can test endpoints right in the browser.
- Scikit-Learn: TF-IDF & Cosine Similarity (src/rag.py): Instead of using a heavy GPU model or paid API keys, I implemented lightweight semantic search to match operator queries (e.g., "battery dropping below 24V") to recovery steps across Thermal, Power, Solar, and ADCS subsystems in milliseconds on free-tier hosting.
- SQLite (src/db.py & astra_telemetry.db): Chosen because it runs real SQL queries with zero external database server overhead, storing battery_voltage, solar_current, temperature_c, reaction_wheel_rpm, is_anomaly, and subsystem_alert.
- SQL KPI Aggregations (GET /kpis): Computes total readings, total anomalies, anomaly rate (%), average bus voltage, and average temperature directly inside SQL.
- CSV Streaming (GET /export-csv): Streams database rows directly into a downloadable astra_telemetry_export.csv file for instant analysis in Excel, Tableau, or Power BI.
- GitHub & Render: Configured for continuous deployment so every push to main automatically rebuilds and updates the live API.

API Endpoints
-------------
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| POST | /manual-search | Search flight-manual fault procedures with a plain-English query |
| GET | /sql-logs | Retrieve recent telemetry rows from SQLite (default: 20) |
| GET | /kpis | Fetch live SQL-aggregated health summary metrics |
| GET | /export-csv | Download telemetry logs as astra_telemetry_export.csv |

Run Locally
-----------
    git clone [https://github.com/ahilidatta06/astra-ai.git](https://github.com/ahilidatta06/astra-ai.git)
    cd astra-ai
    python3 -m venv venv
    source venv/bin/activate
    pip install fastapi uvicorn scikit-learn pydantic
    uvicorn src.api:app --reload

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) in your browser to test every endpoint.
