from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MANUAL_DOCS = [
    {
        "subsystem": "Thermal",
        "fault": "Overheat",
        "procedure": "Thermal Overheat (> 40°C): Adjust spacecraft attitude to reduce solar incidence, open secondary radiator louver, and throttle CPU/payload power to safe mode."
    },
    {
        "subsystem": "Power",
        "fault": "Voltage Drop",
        "procedure": "Battery Voltage Drop (< 24V): Shed non-critical secondary payloads, disable high-draw transmitters, and switch bus load to backup battery bank B."
    },
    {
        "subsystem": "Solar",
        "fault": "Low Current",
        "procedure": "Low Solar Array Current (< 2.5A): Verify solar panel tracking gimbal alignment, inspect telemetry for orbital eclipse entry, and confirm MPPT regulator status."
    },
    {
        "subsystem": "ADCS",
        "fault": "Reaction Wheel",
        "procedure": "Reaction Wheel Fault (< 500 RPM or > 3000 RPM): Initiate momentum desaturation cycle, verify bearing torque telemetry, and prepare redundant wheel handover."
    },
    {
        "subsystem": "ADCS",
        "fault": "Attitude Drift",
        "procedure": "Attitude Drift (> 0.5 deg): Engage star-tracker recalibration sequence, cross-check gyroscope bias, and fire backup RCS thrusters to restore pointing lock."
    },
]

_corpus = [doc["procedure"] for doc in MANUAL_DOCS]
_vectorizer = TfidfVectorizer(stop_words="english")
_matrix = _vectorizer.fit_transform(_corpus)

def search_manual(query: str, k: int = 2):
    """Run semantic TF-IDF search over the Astra AI spacecraft flight manual."""
    q_vec = _vectorizer.transform([query])
    scores = cosine_similarity(q_vec, _matrix).flatten()
    top_indices = scores.argsort()[::-1][:k]
    return [
        {
            **MANUAL_DOCS[i],
            "relevance_score": round(float(scores[i]), 4)
        }
        for i in top_indices
    ]
