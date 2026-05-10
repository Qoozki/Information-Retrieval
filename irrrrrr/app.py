from __future__ import annotations
import ollama
import json
import os
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request

from models import build_all_models
from query_handler import process_query

app = Flask(__name__, template_folder="templates", static_folder="static")
app.jinja_env.filters["zip"] = lambda a, b: list(zip(a, b))

# Build models once at startup
CORPUS_PATH = os.path.join(os.path.dirname(__file__), "data", "corpus.json")
print("[app] Building retrieval models (this happens once at startup)...")
DOCS, MODELS = build_all_models(CORPUS_PATH)
print(f"[app] Ready. {len(DOCS)} docs indexed across 3 models.")




@app.route("/")
def home():
    model_options = [
        {"key": "vsm",       "label": MODELS["vsm"].name},
        {"key": "bm25",      "label": MODELS["bm25"].name},
        {"key": "embedding", "label": MODELS["embedding"].name},
    ]
    return render_template("index.html",
                           model_options=model_options,
                           num_docs=len(DOCS))


import ollama

@app.route("/search", methods=["POST"])
def search():
    payload = request.get_json(force=True, silent=True) or {}
    query: str = (payload.get("query") or "").strip()
    model_key: str = payload.get("model") or "bm25"
    top_k: int = int(payload.get("top_k") or 10)

    if not query:
        return jsonify({"error": "Empty query"}), 400
    if model_key not in MODELS:
        return jsonify({"error": f"Unknown model: {model_key}"}), 400

    pq = process_query(query)
    model = MODELS[model_key]
    results = model.search(pq.expanded, phrases=pq.phrases, top_k=top_k)

    # --- NEW LLM INTEGRATION ---
    context_blocks = [f"Title: {r.title}\nContent: {r.snippet}" for r in results[:5]]
    context_str = "\n\n".join(context_blocks)
    
    prompt = f"""
    Based ONLY on the following search results, provide a short, 2-sentence summary to answer the user's query. 
    Query: {query}
    Search Results: {context_str}
    """
    
    try:
        summary_response = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': prompt}])
        llm_summary = summary_response['message']['content']
    except Exception as e:
        print(f"[LLM Error] Summarization failed: {e}")
        llm_summary = "LLM summarization is currently unavailable."

    # --- COMPLETE PAYLOAD ---
    payload_out: Dict[str, Any] = {
        "model_key": model_key,
        "model_name": model.name,
        "llm_summary": llm_summary,
        "processed_query": {
            "original": pq.original,
            "corrected": pq.corrected,
            "expanded": pq.expanded,
            "phrases": pq.phrases,
            "spelling_corrections": pq.spelling_corrections,
            "abbreviation_expansions": pq.abbreviation_expansions,
        },
        "notes": pq.display_notes(),
        "results": [
            {
                "rank": r.rank,
                "doc_id": r.doc_id,
                "title": r.title,
                "snippet": r.snippet,
                "link": r.link,
                "score": round(r.score, 4),
                "theme": r.theme,
                "type": r.type,
            } for r in results
        ],
    }
    
    return jsonify(payload_out)


@app.route("/evaluation")
def evaluation():
    summary_path = os.path.join(os.path.dirname(__file__), "results", "summary.json")
    per_q_path = os.path.join(os.path.dirname(__file__), "results", "per_query_results.json")
    fails_path = os.path.join(os.path.dirname(__file__), "results", "failure_cases.json")

    summary = None
    per_query = None
    failures = None
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
    if os.path.exists(per_q_path):
        with open(per_q_path) as f:
            per_query = json.load(f)
    if os.path.exists(fails_path):
        with open(fails_path) as f:
            failures = json.load(f)

    return render_template("evaluation.html",
                           summary=summary,
                           per_query=per_query,
                           failures=failures,
                           model_names={
                               "vsm": MODELS["vsm"].name,
                               "bm25": MODELS["bm25"].name,
                               "embedding": MODELS["embedding"].name,
                           })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
