# Astra AI — Spacecraft Telemetry Anomaly Detection & RAG Assistant

End-to-end Data & AI project covering data cleaning, SQL KPI analysis, anomaly detection, Tableau dashboards, semantic search, and LLM-powered troubleshooting.

## Skills Demonstrated
- **Data & Business Analytics:** Python, SQL, KPI, EDA, Data Cleaning, Data Visualization, Tableau, Excel
- **AI & Machine Learning:** Generative AI, LLMs, Semantic Search, NLP, Scikit-Learn

## Project Structure
- `data/processed_telemetry.csv` — Cleaned telemetry dataset
- `data/manual.txt` — Spacecraft subsystem operations manual
- `src/train_and_benchmark.py` — EDA, data cleaning, and Scikit-Learn anomaly detection
- `src/sql_analysis.py` — SQLite KPI analysis (`total_readings`, `total_anomalies`, `anomaly_rate_pct`)
- `src/rag.py` — NLP / TF-IDF semantic search + Gemini LLM (`google-genai`) RAG assistant & evaluation
- `outputs/model_benchmark.png` — Model performance visualization
- `outputs/dashboard.png` — Tableau Public KPI dashboard
- `src/api.py`, `src/index.html` — Live web interface & API

## Quick Test
```bash
pip install -r requirements.txt
python src/sql_analysis.py
python src/rag.py
uvicorn src.api:app --host 0.0.0.0 --port 8000
