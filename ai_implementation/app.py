"""
app.py — Retrieva · Milestone 3 (LLM-Augmented Retrieval)
Augmentation strategies:
  1. Query Rewriting   (Strategy 1)  — pre-retrieval
  2. Result Summarization (Strategy 2) — post-retrieval
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request

from models import build_all_models
from query_handler import process_query
from llm_augment import augment_query, augment_results

app = Flask(__name__, template_folder="templates", static_folder="static")
app.jinja_env.filters["zip"] = lambda a, b: list(zip(a, b))

CORPUS_PATH = os.path.join(os.path.dirname(__file__), "data", "corpus.json")
print("[app] Building retrieval models ...")
DOCS, MODELS = build_all_models(CORPUS_PATH)
print(f"[app] Ready. {len(DOCS)} docs indexed across 3 models.")


@app.route("/")
def home():
    model_options = [
        {"key": "vsm",       "label": MODELS["vsm"].name},
        {"key": "bm25",      "label": MODELS["bm25"].name},
        {"key": "embedding", "label": MODELS["embedding"].name},
    ]
    return render_template("index.html", model_options=model_options, num_docs=len(DOCS))


@app.route("/search", methods=["POST"])
def search():
    payload   = request.get_json(force=True, silent=True) or {}
    query     = (payload.get("query") or "").strip()
    model_key = payload.get("model") or "bm25"
    top_k     = int(payload.get("top_k") or 10)
    use_llm   = bool(payload.get("use_llm", True))

    if not query:
        return jsonify({"error": "Empty query"}), 400
    if model_key not in MODELS:
        return jsonify({"error": f"Unknown model: {model_key}"}), 400

    # Strategy 1: Query Rewriting
    rewrite_info = {"original": query, "rewritten": query, "changed": False}
    effective_query = query

    if use_llm:
        rw = augment_query(query)
        rewrite_info = {"original": rw.original, "rewritten": rw.rewritten, "changed": rw.changed}
        effective_query = rw.effective

    pq = process_query(effective_query)
    model = MODELS[model_key]
    results = model.search(pq.expanded, phrases=pq.phrases, top_k=top_k)

    results_dicts = [
        {"rank": r.rank, "doc_id": r.doc_id, "title": r.title,
         "snippet": r.snippet, "link": r.link, "score": round(r.score, 4),
         "theme": r.theme, "type": r.type}
        for r in results
    ]

    # Strategy 2: Result Summarization
    summary_info = {"summary": "", "source_count": 0}
    if use_llm:
        sr = augment_results(query, results_dicts)
        summary_info = {"summary": sr.summary, "source_count": sr.source_count}

    out = {
        "model_key":  model_key,
        "model_name": model.name,
        "llm_rewrite": rewrite_info,
        "llm_summary": summary_info,
        "processed_query": {
            "original": pq.original, "corrected": pq.corrected,
            "expanded": pq.expanded, "phrases": pq.phrases,
            "spelling_corrections": pq.spelling_corrections,
            "abbreviation_expansions": pq.abbreviation_expansions,
        },
        "notes":   pq.display_notes(),
        "results": results_dicts,
    }
    return jsonify(out)


@app.route("/evaluation")
def evaluation():
    def _load(path):
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return None

    base = os.path.dirname(__file__)
    return render_template(
        "evaluation.html",
        summary    = _load(os.path.join(base, "results", "summary.json")),
        per_query  = _load(os.path.join(base, "results", "per_query_results.json")),
        failures   = _load(os.path.join(base, "results", "failure_cases.json")),
        model_names = {
            "vsm":       MODELS["vsm"].name,
            "bm25":      MODELS["bm25"].name,
            "embedding": MODELS["embedding"].name,
        },
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
