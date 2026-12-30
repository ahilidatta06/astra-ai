import os
import time
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MANUAL_PATH = Path("data/manual.txt")

def load_manual_sections():
    if not MANUAL_PATH.exists():
        return []
    raw_text = MANUAL_PATH.read_text(encoding="utf-8")
    return [s.strip() for s in raw_text.split("\n\n") if s.strip()]

def search_manual(query: str, top_k: int = 1):
    sections = load_manual_sections()
    if not sections:
        return [{"match": "Manual not found.", "similarity_score": 0.0}]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    docs_matrix = vectorizer.fit_transform(sections)
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, docs_matrix).flatten()

    top_indices = scores.argsort()[::-1][:top_k]
    return [
        {
            "match": sections[idx],
            "similarity_score": round(float(scores[idx]), 4),
        }
        for idx in top_indices
    ]

def generate_rag_answer(query: str):
    start = time.perf_counter()
    retrieved = search_manual(query, top_k=1)[0]
    context = retrieved["match"]
    score = retrieved["similarity_score"]
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and score >= 0.10:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            prompt = (
                "You are Astra AI, a spacecraft mission control assistant. "
                "Using ONLY the manual excerpt below, give a concise, actionable fix.\n\n"
                f"Manual Excerpt:\n{context}\n\n"
                f"Operator Question: {query}"
            )
            response = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=prompt,
            )
            return {
                "query": query,
                "answer": response.text,
                "source_context": context,
                "similarity_score": score,
                "retrieval_latency_ms": latency_ms,
                "mode": "llm_rag",
            }
        except Exception:
            pass

    return {
        "query": query,
        "answer": context if score >= 0.10 else "No high-confidence match found in manual.",
        "source_context": context,
        "similarity_score": score,
        "retrieval_latency_ms": latency_ms,
        "mode": "retrieval_only",
    }

def evaluate_rag():
    test_cases = [
        ("battery voltage drop during eclipse", "[BATTERY_VOLTAGE_DROP]"),
        ("core avionics temperature overheating", "[THERMAL_OVERHEAT]"),
        ("solar array current below baseline", "[SOLAR_ARRAY_DEGRADATION]"),
        ("reaction wheel saturation attitude drift", "[ATTITUDE_DRIFT]"),
    ]
    hits = 0
    total_score = 0.0
    for query, expected_tag in test_cases:
        top_result = search_manual(query, top_k=1)[0]
        if expected_tag in top_result["match"]:
            hits += 1
        total_score += top_result["similarity_score"]

    hit_rate = round(100.0 * hits / len(test_cases), 1)
    avg_sim = round(total_score / len(test_cases), 4)
    print(f"RAG Evaluation | Hit Rate@1: {hit_rate}% | Mean Similarity: {avg_sim}")

if __name__ == "__main__":
    evaluate_rag()
    print(generate_rag_answer("battery voltage drop during eclipse"))
