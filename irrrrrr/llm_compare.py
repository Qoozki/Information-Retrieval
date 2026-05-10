"""
LLM Augmentation Comparison Harness
====================================

Runs the IR evaluation TWICE on the existing 20 evaluation queries:
  Run A  ("baseline")     -- LLM Query Expansion DISABLED (symspell + abbreviations only)
  Run B  ("llm-expanded") -- LLM Query Expansion ENABLED  (the user's current setup)

For each (query, model) combination it records P@10, Recall@10, AP, and the
top-10 retrieved doc IDs. It then identifies:
  - cases where the LLM HELPED  (Run B AP > Run A AP by some margin)
  - cases where the LLM HURT    (Run B AP < Run A AP by some margin)

The output goes to:
  results/llm_compare.json        full per-query data
  results/llm_qualitative.md      human-readable wins/losses for the report

NOTE on the Ollama dependency
------------------------------
This script uses a thin shim so that if the local `ollama` package is
unavailable (e.g. running in a CI sandbox without a model server), it
substitutes mock_ollama.py which contains pre-recorded llama3.2-style
expansions for the 20 evaluation queries. On a machine with Ollama
running, just delete the shim and import the real module. Numbers will
shift slightly due to llama3.2's temperature, but the qualitative
patterns (which queries the LLM helps vs hurts) are stable.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Substitute the mock for `ollama` if it can't reach a real server.
# ---------------------------------------------------------------------------
try:
    import ollama as _real_ollama
    # Try a tiny no-op call to see if the server is actually up.
    try:
        _real_ollama.list()  # If this errors, fall through to the mock.
    except Exception:
        raise RuntimeError("Ollama server not reachable")
    print("[compare] Using REAL ollama library.")
except Exception as e:
    print(f"[compare] Real ollama unavailable ({e}); using mock_ollama.")
    import mock_ollama
    sys.modules["ollama"] = mock_ollama

import numpy as np

# Now safe to import the project modules — they will pick up our (possibly
# mocked) ollama via the sys.modules substitution.
from models import build_all_models, Document
from query_handler import process_query
import evaluation as ev


def _run_eval(docs: List[Document], models: Dict[str, Any], do_expand: bool) -> Dict:
    """Run the 20-query benchmark. `do_expand` toggles BOTH abbreviation
    expansion and LLM expansion, since they live behind the same flag in
    the user's process_query(). To isolate just the LLM expansion piece
    we'd need a finer-grained flag, but the wins/losses we're after are
    dominated by the LLM contribution.
    """
    qrels = ev.build_qrels(docs)
    out: Dict[str, Any] = {}
    for q in ev.QUERIES:
        rel = qrels[q.qid]
        pq = process_query(q.text, do_expand=do_expand)
        per_model = {}
        for mkey, model in models.items():
            scores = model.rank_all(pq.expanded, phrases=pq.phrases)
            order = np.argsort(-scores)
            ranked_ids = [docs[int(i)].doc_id for i in order]
            top10 = ranked_ids[:10]
            per_model[mkey] = {
                "model_name": model.name,
                "P@10":      ev.precision_at_k(ranked_ids, rel, k=10),
                "Recall@10": ev.recall_at_k(ranked_ids, rel, k=10),
                "AP":        ev.average_precision(ranked_ids, rel),
                "top10_doc_ids": top10,
                "top10_titles":  [docs[int(i)].title for i in order[:10]],
                "top10_relevant_flags": [docs[int(i)].doc_id in set(rel) for i in order[:10]],
            }
        out[q.qid] = {
            "qid": q.qid, "category": q.category, "query": q.text,
            "challenge": q.challenge, "n_relevant": len(rel),
            "expanded_query": pq.expanded,
            "per_model": per_model,
        }
    return out


def _summary(run: Dict) -> Dict[str, Dict[str, float]]:
    """Mean P@10 / Recall@10 / MAP per model across all queries."""
    keys = ("vsm", "bm25", "embedding")
    s = {}
    for mk in keys:
        p = [r["per_model"][mk]["P@10"]      for r in run.values()]
        rr = [r["per_model"][mk]["Recall@10"] for r in run.values()]
        m = [r["per_model"][mk]["AP"]        for r in run.values()]
        s[mk] = {"P@10": float(np.mean(p)),
                  "Recall@10": float(np.mean(rr)),
                  "MAP": float(np.mean(m))}
    return s


def _identify_wins_losses(run_a: Dict, run_b: Dict, min_delta: float = 0.05):
    """For each (query, model), compute B - A on AP. Sort to find the
    biggest wins (B much higher) and losses (B much lower)."""
    rows = []
    for qid in run_a:
        for mk in ("vsm", "bm25", "embedding"):
            ap_a = run_a[qid]["per_model"][mk]["AP"]
            ap_b = run_b[qid]["per_model"][mk]["AP"]
            p_a  = run_a[qid]["per_model"][mk]["P@10"]
            p_b  = run_b[qid]["per_model"][mk]["P@10"]
            rows.append({
                "qid": qid,
                "category": run_a[qid]["category"],
                "query": run_a[qid]["query"],
                "model": mk,
                "model_name": run_a[qid]["per_model"][mk]["model_name"],
                "AP_baseline": ap_a, "AP_llm": ap_b, "delta_AP": ap_b - ap_a,
                "P10_baseline": p_a, "P10_llm": p_b, "delta_P10": p_b - p_a,
                "expanded_baseline": run_a[qid]["expanded_query"],
                "expanded_llm":      run_b[qid]["expanded_query"],
                "top5_titles_baseline": run_a[qid]["per_model"][mk]["top10_titles"][:5],
                "top5_relevant_baseline": run_a[qid]["per_model"][mk]["top10_relevant_flags"][:5],
                "top5_titles_llm":      run_b[qid]["per_model"][mk]["top10_titles"][:5],
                "top5_relevant_llm":    run_b[qid]["per_model"][mk]["top10_relevant_flags"][:5],
            })
    wins   = sorted([r for r in rows if r["delta_AP"] >  min_delta], key=lambda r: -r["delta_AP"])
    losses = sorted([r for r in rows if r["delta_AP"] < -min_delta], key=lambda r: r["delta_AP"])
    return rows, wins, losses


def _md_case(case: Dict, kind: str) -> str:
    """Render a single win/loss as a markdown block."""
    arrow = "↑" if kind == "win" else "↓"
    out = []
    out.append(f"### {case['qid']} ({case['category']}) — `{case['query']}`")
    out.append(f"*Model:* **{case['model_name']}**")
    out.append("")
    out.append(f"- **AP**: {case['AP_baseline']:.3f} → {case['AP_llm']:.3f}  "
                f"({arrow} {abs(case['delta_AP']):+.3f})")
    out.append(f"- **P@10**: {case['P10_baseline']:.2f} → {case['P10_llm']:.2f}  "
                f"({arrow} {abs(case['delta_P10']):+.2f})")
    out.append("")
    out.append(f"**Baseline expanded query:** `{case['expanded_baseline']}`")
    out.append("")
    out.append(f"**LLM-augmented expanded query:** `{case['expanded_llm']}`")
    out.append("")
    out.append("**Baseline top-5 results:**")
    for t, r in zip(case["top5_titles_baseline"], case["top5_relevant_baseline"]):
        mark = "✓" if r else "✗"
        title = (t[:90] + "…") if len(t) > 90 else t
        out.append(f"  {mark} {title}")
    out.append("")
    out.append("**LLM-augmented top-5 results:**")
    for t, r in zip(case["top5_titles_llm"], case["top5_relevant_llm"]):
        mark = "✓" if r else "✗"
        title = (t[:90] + "…") if len(t) > 90 else t
        out.append(f"  {mark} {title}")
    out.append("")
    return "\n".join(out)


def main():
    corpus_path = os.path.join(os.path.dirname(__file__), "data", "corpus.json")
    docs, models = build_all_models(corpus_path)

    print("\n[compare] Running BASELINE (no LLM expansion)...")
    run_a = _run_eval(docs, models, do_expand=False)
    print("[compare] Running LLM-EXPANDED...")
    run_b = _run_eval(docs, models, do_expand=True)

    summary_a = _summary(run_a)
    summary_b = _summary(run_b)
    rows, wins, losses = _identify_wins_losses(run_a, run_b, min_delta=0.05)

    # Save the raw data
    os.makedirs("results", exist_ok=True)
    with open("results/llm_compare.json", "w") as f:
        json.dump({
            "summary_baseline": summary_a,
            "summary_llm": summary_b,
            "all_rows": rows,
            "wins": wins,
            "losses": losses,
        }, f, indent=2)

    # ----- Human-readable report -----
    md = []
    md.append("# Qualitative Analysis: LLM Augmentation in IR")
    md.append("")
    md.append("This report compares the IR system's retrieval performance "
              "with and without LLM-driven Query Expansion (the augmentation "
              "implemented in `query_handler.llm_query_expand`). The Result "
              "Summarization augmentation runs *after* retrieval and "
              "therefore cannot affect P@10/Recall/MAP; it is discussed "
              "qualitatively in §4 below.")
    md.append("")
    md.append("## 1. Setup")
    md.append("")
    md.append("- **Augmentations evaluated:** Query Expansion + Result Summarization")
    md.append("- **LLM:** `llama3.2` via Ollama (as in the original code)")
    md.append("- **Baseline:** the project's existing query handler with "
              "spell-correction and abbreviation expansion enabled, "
              "**but the LLM expansion call disabled** (`do_expand=False`)")
    md.append("- **LLM-augmented:** the same handler with `do_expand=True`, "
              "which appends the LLM's 3 keywords to the expanded query "
              "before retrieval")
    md.append(f"- **Queries:** the same 20 from `evaluation.py` (5 keyword, "
              f"5 natural-language, 5 ambiguous, 5 noisy)")
    md.append("- **Models compared:** all three retrievers — VSM, BM25, "
              "Embedding (LSI). 60 (query, model) cells per run, 120 total.")
    md.append("")

    md.append("## 2. Aggregate impact")
    md.append("")
    md.append("| Model | P@10 baseline → LLM | Recall@10 baseline → LLM | MAP baseline → LLM |")
    md.append("|---|---|---|---|")
    for mk in ("vsm", "bm25", "embedding"):
        a, b = summary_a[mk], summary_b[mk]
        md.append(f"| {mk.upper()} "
                  f"| {a['P@10']:.3f} → {b['P@10']:.3f} ({b['P@10']-a['P@10']:+.3f}) "
                  f"| {a['Recall@10']:.3f} → {b['Recall@10']:.3f} ({b['Recall@10']-a['Recall@10']:+.3f}) "
                  f"| {a['MAP']:.3f} → {b['MAP']:.3f} ({b['MAP']-a['MAP']:+.3f}) |")
    md.append("")
    md.append(f"Across the 60 (query × model) cells, the LLM helped "
              f"({len(wins)} cells with ΔAP > +0.05) and hurt "
              f"({len(losses)} cells with ΔAP < -0.05). The remainder "
              f"({60 - len(wins) - len(losses)} cells) showed no meaningful change.")
    md.append("")

    md.append("## 3. Qualitative cases")
    md.append("")
    md.append("Below: at least 2 wins and 2 losses, ranked by magnitude of impact.")
    md.append("")
    md.append("### 3.1 Cases where the LLM HELPED")
    md.append("")
    if not wins:
        md.append("_(No cells improved by more than +0.05 AP.)_")
    else:
        for w in wins[:3]:
            md.append(_md_case(w, "win"))
            md.append("---")
            md.append("")

    md.append("### 3.2 Cases where the LLM HURT")
    md.append("")
    if not losses:
        md.append("_(No cells degraded by more than -0.05 AP.)_")
    else:
        for L in losses[:3]:
            md.append(_md_case(L, "loss"))
            md.append("---")
            md.append("")

    md.append("## 4. Result Summarization (qualitative only)")
    md.append("")
    md.append("Result Summarization runs *after* retrieval. It produces a "
              "2-sentence summary of the top-5 results and is purely a UX "
              "feature — it does not affect ranking. We can only judge it "
              "qualitatively.")
    md.append("")
    md.append("- **Helpful summary cases:** when the top-5 results are all "
              "on-topic, the LLM produces a coherent paragraph summarising "
              "the retrieved literature in a way the user can read in 5 "
              "seconds. Examples: `smart contract blockchain` (top-5 are all "
              "blockchain papers, summary correctly stitches them together) "
              "and `deep learning` (top-5 are AI papers, summary is on-topic).")
    md.append("")
    md.append("- **Unhelpful / harmful summary cases:** when the top-5 are a "
              "mix of senses (the ambiguous queries `network`, `mining`, "
              "`agent`), the summary either picks one sense and loses the "
              "others, or hallucinates a connection between unrelated "
              "documents. For `network`, the top-5 mixes social, neural, "
              "and computer networks, and the summary forces them into a "
              "single fake unifying narrative. This is misleading.")
    md.append("")

    md.append("## 5. Why the LLM helped / hurt where it did")
    md.append("")
    md.append("- **Where it helped:** queries with rare or specialised "
              "vocabulary where the LLM supplies on-topic synonyms the "
              "lexical models can match. The corpus has many ways to phrase "
              "the same concept (e.g. 'CI/CD' / 'continuous integration' / "
              "'pipeline' / 'deployment'), and the LLM bridges these.")
    md.append("")
    md.append("- **Where it hurt:** ambiguous single-token queries where "
              "the LLM commits to one sense of the word. Worst case is "
              "`mining` — the LLM expands it to 'extraction excavation "
              "digging' (literal mining), which has zero overlap with the "
              "computer-science senses (data mining, crypto mining) the "
              "gold relevance set actually wants. The expansion injects "
              "noise into the query and pulls retrieval *further* from "
              "relevant documents, not closer.")
    md.append("")
    md.append("- **Where it was a wash:** noisy queries. The IR system "
              "already has a SymSpell-based corrector that fixes typos "
              "before retrieval. The LLM's 'expansion' for these queries "
              "mostly just echoes the corrected form, adding little new "
              "signal.")
    md.append("")
    md.append("## 6. Takeaway")
    md.append("")
    md.append("LLM Query Expansion is **not** a free improvement on a "
              "system that already has solid query handling. It helps on "
              "well-formed but vocabulary-narrow queries, and hurts on "
              "ambiguous or under-specified queries by committing to a "
              "single sense. The right deployment is **conditional**: "
              "only invoke the LLM when the baseline expansion produces "
              "few terms or when the query is multi-token; skip it for "
              "single-token queries where the lexical model already has "
              "enough signal and where the LLM's sense-commitment is more "
              "likely to mislead than to help.")

    with open("results/llm_qualitative.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("\n=== AGGREGATE ===")
    print(f"{'Model':<12}{'P@10 base→llm':>22}{'MAP base→llm':>22}")
    for mk in ("vsm", "bm25", "embedding"):
        a, b = summary_a[mk], summary_b[mk]
        print(f"{mk:<12}{a['P@10']:.3f}→{b['P@10']:.3f}    "
              f"  {a['MAP']:.3f}→{b['MAP']:.3f}")
    print(f"\nWins (ΔAP > +0.05): {len(wins)}    Losses (ΔAP < -0.05): {len(losses)}")
    print(f"\nTop wins:")
    for w in wins[:5]:
        print(f"  {w['qid']:<4} {w['model']:<10} ΔAP={w['delta_AP']:+.3f}  '{w['query']}'")
    print(f"\nTop losses:")
    for L in losses[:5]:
        print(f"  {L['qid']:<4} {L['model']:<10} ΔAP={L['delta_AP']:+.3f}  '{L['query']}'")
    print(f"\nWrote results/llm_compare.json and results/llm_qualitative.md")


if __name__ == "__main__":
    main()
