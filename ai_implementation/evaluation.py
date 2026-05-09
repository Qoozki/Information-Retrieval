from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from models import Document, build_all_models
from query_handler import process_query


def _hay(d: Document) -> str:
    return (d.title + " " + d.text).lower()


def kw_all(*kws: str) -> Callable[[Document], bool]:
    """All keywords must appear in title+text."""
    kws_l = [k.lower() for k in kws]
    return lambda d: all(k in _hay(d) for k in kws_l)


def kw_any(*kws: str) -> Callable[[Document], bool]:
    kws_l = [k.lower() for k in kws]
    return lambda d: any(k in _hay(d) for k in kws_l)


def AND(*preds):
    return lambda d: all(p(d) for p in preds)


def OR(*preds):
    return lambda d: any(p(d) for p in preds)


def NOT(pred):
    return lambda d: not pred(d)


def in_themes(*themes: str) -> Callable[[Document], bool]:
    s = set(themes)
    return lambda d: d.theme in s


# Query definitions
@dataclass
class EvalQuery:
    qid: str
    category: str
    text: str
    description: str
    challenge: str
    relevance: Callable[[Document], bool]


QUERIES: List[EvalQuery] = [

    # 1. KEYWORD QUERIES (terse, lexical)
    EvalQuery(
        qid="K1", category="keyword",
        text="smart contract blockchain",
        description="Documents discussing smart contracts on blockchain platforms.",
        challenge=("Both terms are highly polysemous — 'smart' and 'contract' are common "
                   "English words. Naive lexical models may surface any blockchain doc."),
        relevance=AND(kw_any("smart contract"), in_themes("Blockchain", "Internet of Things")),
    ),
    EvalQuery(
        qid="K2", category="keyword",
        text="kubernetes docker container",
        description=("Documents about Kubernetes, Docker, or container orchestration in the "
                     "cloud / DevOps stack."),
        challenge=("Multi-term query; many docs casually mention kubernetes/docker in long "
                   "awesome-lists without containers being the topic — title/main-content "
                   "weighting matters."),
        relevance=AND(
            kw_any("kubernetes", "k8s", "docker", "container"),
            in_themes("Cloud Computing", "DevOps"),
        ),
    ),
    EvalQuery(
        qid="K3", category="keyword",
        text="intrusion detection system",
        description=("Documents about IDS / anomaly-detection / malware-detection / "
                     "attack-detection / monitoring in cyber/IoT contexts."),
        challenge=("Three-word lexical query. 'System' is a stopword-like high-frequency term, "
                   "so VSM/BM25 must lean on the rarer bigrams 'intrusion detection' / "
                   "'anomaly detection'."),
        relevance=AND(
            kw_any("intrusion", "anomaly detect", "attack detect", "malware detect",
                    "threat detect", "intrusion detection", "ids ", "siem",
                    "cybersecurity monitoring", "security monitoring"),
            in_themes("Cybersecurity", "Internet of Things", "Social Engineering"),
        ),
    ),
    EvalQuery(
        qid="K4", category="keyword",
        text="phishing social engineering",
        description=("Documents on phishing and social-engineering attacks — pretexting, "
                     "deceptive emails, impersonation, helpdesk attacks, etc."),
        challenge=("Two-term query covering an attack family. The Social-Engineering theme has "
                   "many awesome-list docs that name-drop the topic — title/topic weighting "
                   "matters more than raw frequency."),
        relevance=AND(
            kw_any("phishing", "spear phishing", "spear-phishing", "deceptive email",
                    "social engineering", "pretexting", "vishing", "smishing",
                    "impersonat", "fraudulent", "scam", "fake email"),
            in_themes("Cybersecurity", "Social Engineering"),
        ),
    ),
    EvalQuery(
        qid="K5", category="keyword",
        text="deep learning",
        description=("Documents that use, propose, or survey deep learning / neural networks "
                     "across any application domain."),
        challenge=("Strong bigram signal but 'learning' alone is one of the most frequent terms "
                   "in the corpus — models must lean on co-occurrence rather than single-term "
                   "IDF. 'Deep learning' also stems oddly ('deep'+'learn')."),
        relevance=AND(
            kw_any("deep learning", "neural network", "neural networks", "cnn", "lstm",
                    "transformer", "deep neural"),
            in_themes("Artificial Intelligence", "Cybersecurity", "Internet of Things",
                       "Quantum Computing", "Cloud Computing"),
        ),
    ),

    # 2. NATURAL LANGUAGE QUERIES (full questions)
    EvalQuery(
        qid="N1", category="natural_language",
        text="How does explainable AI help users trust intelligent systems?",
        description=("Docs on explainable / interpretable / transparent AI — including XAI for "
                     "healthcare, decision support, agriculture, conversational agents, etc."),
        challenge=("Many function words ('how', 'does', 'help', 'users') — the model must "
                   "discount them. The semantic concept is 'explainability', expressed in the "
                   "corpus through diverse vocabulary (interpretable, transparency, "
                   "explainability, XAI). Embedding model has an advantage on synonyms."),
        relevance=AND(
            kw_any("explainable", "xai", "interpretable", "interpretability",
                    "transparency", "transparent", "explainability", "explanation"),
            in_themes("Artificial Intelligence", "Cybersecurity", "Cloud Computing"),
        ),
    ),
    EvalQuery(
        qid="N2", category="natural_language",
        text="What are the main challenges of cloud computing security?",
        description="Docs on cloud security challenges, threats, privacy, or trust in the cloud.",
        challenge=("Long question with many filler words; legitimate hits use diverse vocabulary "
                   "(privacy, trust, threats, confidential, untrusted)."),
        relevance=AND(
            in_themes("Cloud Computing"),
            kw_any("security", "privacy", "trust", "confidential", "untrusted", "secure",
                    "vulnerability", "vulnerabilities", "threat", "attack", "breach"),
        ),
    ),
    EvalQuery(
        qid="N3", category="natural_language",
        text="How is machine learning used in cybersecurity for malware detection?",
        description=("Docs that apply ML/AI/deep-learning to cybersecurity tasks like "
                     "malware classification, intrusion detection, anomaly detection."),
        challenge=("Three-domain intersection (ML + cyber + malware/intrusion); narrow answer set "
                   "but query terms are frequent on their own — risk of topic drift."),
        relevance=AND(
            in_themes("Cybersecurity", "Social Engineering", "Artificial Intelligence"),
            kw_any("malware", "intrusion", "anomaly", "ransomware", "phishing", "attack detection"),
            kw_any("machine learning", "deep learning", "neural", "ai ", "artificial intelligence",
                    "classifier", "classification", "ml-based"),
        ),
    ),
    EvalQuery(
        qid="N4", category="natural_language",
        text="Why is continuous integration important for modern software teams?",
        description="Docs on CI / CI-CD / continuous delivery and DevOps practices.",
        challenge=("'Continuous integration' is a multi-word concept but the corpus also "
                   "discusses 'continuous deployment', 'pipelines', 'CI/CD'; query terms "
                   "'why', 'important', 'modern', 'teams' are mostly noise."),
        relevance=OR(
            kw_any("continuous integration", "continuous delivery", "continuous deployment",
                    "ci/cd", "ci pipeline", "cicd", "ci-cd"),
            AND(in_themes("DevOps"),
                kw_any("pipeline", "deployment", "devops practices", "build automation")),
        ),
    ),
    EvalQuery(
        qid="N5", category="natural_language",
        text="Can blockchain technology improve supply chain management?",
        description="Docs that apply blockchain / smart contracts to supply chains / logistics / provenance.",
        challenge=("Specific intersection (blockchain + supply chain) — relevant set is small; "
                   "query has long function-word tail."),
        relevance=OR(
            kw_all("supply chain"),
            AND(in_themes("Blockchain"), kw_any("logistics", "provenance", "tracking",
                                                  "traceability", "manufacturing")),
        ),
    ),

    # 3. AMBIGUOUS QUERIES (multiple senses / under-specified)
    EvalQuery(
        qid="A1", category="ambiguous",
        text="cloud security",
        description=("User likely means *cloud-computing* security, but 'cloud' also matches "
                     "atmospheric-science docs (CERN cloud chamber)."),
        challenge=("Polysemy of 'cloud' (compute vs atmospheric). The corpus contains a handful of "
                   "CERN atmospheric-cloud papers under the Cloud-Computing theme that lexical models "
                   "may surface as false positives."),
        relevance=AND(
            in_themes("Cloud Computing"),
            kw_any("security", "privacy", "trust", "confidential", "secure", "untrusted",
                    "encryption", "attack", "vulnerab", "threat"),
            NOT(kw_any("cosmic ray", "atmospheric", "aerosol", "cloud chamber")),
        ),
    ),
    EvalQuery(
        qid="A2", category="ambiguous",
        text="python",
        description=("Programming language. But 'python' also refers to the snake; the corpus "
                     "contains many awesome-lists where Python is mentioned in passing."),
        challenge=("Single-token query; almost no discrimination signal. Tests how each model "
                   "handles popularity vs topical relevance."),
        relevance=AND(
            kw_any("python"),
            kw_any("library", "libraries", "framework", "package", "packages", "tool",
                    "tools", "tutorial", "tutorials", "guide", "implementation", "code", "script",
                    "language", "programming"),
        ),
    ),
    EvalQuery(
        qid="A3", category="ambiguous",
        text="mining",
        description=("Genuinely polysemous in this corpus: cryptocurrency mining (proof-of-work, "
                     "Bitcoin/blockchain) vs data/graph/text mining (analytics)."),
        challenge=("Single token with two distinct technical senses living in two different "
                   "themes (Blockchain vs Cybersecurity/AI). Tests how each model resolves "
                   "lexical overload — the embedding model can in principle separate senses "
                   "via context, while VSM/BM25 only see one token."),
        relevance=OR(
            AND(kw_any("mining"),
                kw_any("blockchain", "bitcoin", "crypto", "cryptocurrency",
                        "proof of work", "proof-of-work", "miner", "miners")),
            AND(kw_any("mining"),
                kw_any("data mining", "graph mining", "text mining", "process mining",
                        "knowledge discovery", "pattern", "patterns")),
        ),
    ),
    EvalQuery(
        qid="A4", category="ambiguous",
        text="agent",
        description=("Could mean autonomous AI agent, software agent, or human agent. "
                     "User likely wants AI/multi-agent systems."),
        challenge=("Single ambiguous token. Multiple senses: AI agent, software agent, "
                   "intelligent agent, threat agent. Tests whether semantic models cluster "
                   "by sense better than bag-of-words."),
        relevance=AND(
            kw_any("agent", "agents", "multi-agent", "autonomous"),
            kw_any("intelligent", "artificial", "autonomous", "reinforcement", "decision",
                    "cognitive", "multi-agent", "rational"),
            in_themes("Artificial Intelligence", "Internet of Things", "Cloud Computing", "Blockchain"),
        ),
    ),
    EvalQuery(
        qid="A5", category="ambiguous",
        text="network",
        description=("'Network' could mean computer network, neural network, social network, "
                     "or sensor network. The user likely wants computer/sensor networks."),
        challenge=("Extreme polysemy. Without context, lexical models will reward any "
                   "frequent occurrence. Filters out neural-network and pure-social-network docs."),
        relevance=AND(
            kw_any("network", "networks", "networking"),
            in_themes("Internet of Things", "Cloud Computing", "Cybersecurity", "DevOps"),
            NOT(kw_any("neural network", "neural networks", "social network", "social networks")),
        ),
    ),

    # 4. NOISY / TYPO-HEAVY QUERIES
    EvalQuery(
        qid="T1", category="noisy",
        text="machne lerning algoritms",
        description="Misspellings of 'machine learning algorithms'.",
        challenge=("Three misspellings; without spelling correction, no exact-match signal. "
                   "Tests the spelling-correction layer."),
        relevance=kw_any("machine learning", "ml algorithm", "learning algorithm",
                          "deep learning", "supervised learning", "unsupervised learning",
                          "reinforcement learning"),
    ),
    EvalQuery(
        qid="T2", category="noisy",
        text="quntum cmputing",
        description="Misspellings of 'quantum computing'.",
        challenge=("Letters dropped from both words. Edit distance 1 each."),
        relevance=AND(
            kw_any("quantum"),
            in_themes("Quantum Computing"),
        ),
    ),
    EvalQuery(
        qid="T3", category="noisy",
        text="block chian smrt contractz",
        description="Misspellings of 'blockchain smart contracts'.",
        challenge=("Word-boundary error ('blockchain' split as 'block chian') + transpositions + "
                   "trailing 'z'. Stresses the corrector and the bigram-aware abbreviation logic."),
        relevance=AND(kw_any("smart contract"), in_themes("Blockchain")),
    ),
    EvalQuery(
        qid="T4", category="noisy",
        text="cybersec atacks IOT devises",
        description=("Mixed-case abbreviation + typos. Likely intent: cybersecurity attacks "
                     "on IoT devices."),
        challenge=("Tests case-insensitivity, abbreviation expansion ('IOT'), and spell-correction "
                   "('atacks', 'devises') simultaneously. Note 'devises' is itself an English word "
                   "(future tense of 'devise') — a known false-negative for context-free correctors."),
        relevance=AND(
            kw_any("iot", "internet of things"),
            kw_any("security", "attack", "vulnerab", "threat", "intrusion"),
            in_themes("Internet of Things", "Cybersecurity"),
        ),
    ),
    EvalQuery(
        qid="T5", category="noisy",
        text="DEvOps pipline kubernates",
        description="Mixed case, typos for 'DevOps pipeline kubernetes'.",
        challenge=("Case-handling + two typos in a multi-word query."),
        relevance=AND(
            kw_any("kubernetes", "k8s", "pipeline", "ci/cd", "continuous integration",
                    "continuous delivery", "cicd"),
            in_themes("DevOps", "Cloud Computing"),
        ),
    ),
]


# Build relevance sets and validate (>= 20 docs each)
def build_qrels(docs: List[Document]) -> Dict[str, List[int]]:
    qrels: Dict[str, List[int]] = {}
    for q in QUERIES:
        rel = [d.doc_id for d in docs if q.relevance(d)]
        qrels[q.qid] = rel
    return qrels


# Metrics
def precision_at_k(retrieved: Sequence[int], relevant: Sequence[int], k: int = 10) -> float:
    if k == 0:
        return 0.0
    rel_set = set(relevant)
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(1 for d in top if d in rel_set) / k


def recall_at_k(retrieved: Sequence[int], relevant: Sequence[int], k: int = 10) -> float:
    rel_set = set(relevant)
    if not rel_set:
        return 0.0
    top = retrieved[:k]
    return sum(1 for d in top if d in rel_set) / len(rel_set)


def average_precision(retrieved: Sequence[int], relevant: Sequence[int]) -> float:
    """Standard AP: mean of P@k over the positions where relevant docs are retrieved.
    AP is taken over the *full* ranked list (not truncated)."""
    rel_set = set(relevant)
    if not rel_set:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for i, d in enumerate(retrieved, start=1):
        if d in rel_set:
            hits += 1
            sum_prec += hits / i
    return sum_prec / len(rel_set)


# Main evaluation routine
@dataclass
class QueryResult:
    qid: str
    category: str
    query: str
    description: str
    challenge: str
    n_relevant: int
    per_model: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def evaluate(docs: List[Document], models: Dict[str, Any]) -> Tuple[List[QueryResult], Dict[str, Dict[str, float]]]:
    qrels = build_qrels(docs)
    results: List[QueryResult] = []

    # Aggregates
    agg: Dict[str, Dict[str, List[float]]] = {
        m: {"P@10": [], "Recall@10": [], "AP": []} for m in models
    }
    cat_agg: Dict[str, Dict[str, Dict[str, List[float]]]] = {}

    for q in QUERIES:
        rel = qrels[q.qid]
        qr = QueryResult(qid=q.qid, category=q.category, query=q.text,
                         description=q.description, challenge=q.challenge,
                         n_relevant=len(rel))

        # Process the query
        pq = process_query(q.text)
        for mkey, model in models.items():
            scores = model.rank_all(pq.expanded, phrases=pq.phrases)
            order = np.argsort(-scores)
            ranked_ids = [docs[i].doc_id for i in order]
            top10_ids = ranked_ids[:10]

            p10 = precision_at_k(ranked_ids, rel, k=10)
            r10 = recall_at_k(ranked_ids, rel, k=10)
            ap = average_precision(ranked_ids, rel)

            agg[mkey]["P@10"].append(p10)
            agg[mkey]["Recall@10"].append(r10)
            agg[mkey]["AP"].append(ap)

            cat_agg.setdefault(q.category, {}).setdefault(mkey, {"P@10": [], "Recall@10": [], "AP": []})
            cat_agg[q.category][mkey]["P@10"].append(p10)
            cat_agg[q.category][mkey]["Recall@10"].append(r10)
            cat_agg[q.category][mkey]["AP"].append(ap)

            top_titles = [docs[i].title for i in order[:10]]
            top_relevant_flags = [docs[i].doc_id in set(rel) for i in order[:10]]

            qr.per_model[mkey] = {
                "model_name": model.name,
                "P@10": p10,
                "Recall@10": r10,
                "AP": ap,
                "top10_doc_ids": top10_ids,
                "top10_titles": top_titles,
                "top10_relevant_flags": top_relevant_flags,
                "top10_scores": [float(scores[i]) for i in order[:10]],
            }
        results.append(qr)

    # Compute means
    summary: Dict[str, Dict[str, float]] = {}
    for mkey, metrics in agg.items():
        summary[mkey] = {
            "P@10": float(np.mean(metrics["P@10"])),
            "Recall@10": float(np.mean(metrics["Recall@10"])),
            "MAP": float(np.mean(metrics["AP"])),
        }
    summary["_by_category"] = {
        cat: {m: {k: float(np.mean(v)) for k, v in mm.items()}
              for m, mm in cat_agg[cat].items()}
        for cat in cat_agg
    }
    return results, summary


def find_failure_cases(results: List[QueryResult], top_n: int = 2) -> Dict[str, List[Dict[str, Any]]]:
    fails: Dict[str, List[Dict[str, Any]]] = {}
    model_keys = list(results[0].per_model.keys()) if results else []
    for mkey in model_keys:
        scored = []
        for qr in results:
            stats = qr.per_model[mkey]
            scored.append((stats["P@10"], stats["AP"], qr))
        scored.sort(key=lambda x: (x[0], x[1]))
        picked = []
        seen_cats = set()
        for p, ap, qr in scored:
            if qr.category not in seen_cats or len(picked) < top_n:
                picked.append({
                    "qid": qr.qid, "category": qr.category, "query": qr.query,
                    "P@10": p, "AP": ap,
                    "challenge": qr.challenge,
                    "n_relevant": qr.n_relevant,
                    "top5_titles": qr.per_model[mkey]["top10_titles"][:5],
                    "top5_relevant_flags": qr.per_model[mkey]["top10_relevant_flags"][:5],
                })
                seen_cats.add(qr.category)
            if len(picked) >= top_n:
                break
        fails[mkey] = picked
    return fails


# CLI - entry point
def main(corpus_path: str = "data/corpus.json",
         out_dir: str = "results") -> None:
    os.makedirs(out_dir, exist_ok=True)
    docs, models = build_all_models(corpus_path)

    qrels = build_qrels(docs)
    print("\n=== Relevance set sizes ===")
    print(f"{'qid':<5}{'cat':<18}{'n_rel':<8}{'query'}")
    for q in QUERIES:
        n = len(qrels[q.qid])
        flag = "OK" if n >= 20 else f"!! ONLY {n} (< 20)"
        print(f"{q.qid:<5}{q.category:<18}{n:<8}{q.text}   [{flag}]")

    results, summary = evaluate(docs, models)
    fails = find_failure_cases(results, top_n=2)

    # Print summary
    print("\n=== Overall metrics ===")
    print(f"{'Model':<28}{'P@10':>10}{'Recall@10':>14}{'MAP':>10}")
    for mkey in ["vsm", "bm25", "embedding"]:
        s = summary[mkey]
        print(f"{models[mkey].name:<28}{s['P@10']:>10.4f}{s['Recall@10']:>14.4f}{s['MAP']:>10.4f}")

    print("\n=== By category ===")
    for cat, m_data in summary["_by_category"].items():
        print(f"\n[{cat}]")
        for mkey in ["vsm", "bm25", "embedding"]:
            s = m_data[mkey]
            print(f"  {models[mkey].name:<28} P@10={s['P@10']:.3f}  R@10={s['Recall@10']:.3f}  MAP={s['AP']:.3f}")

    print("\n=== Failure cases (lowest-P@10 query per model) ===")
    for mkey, picks in fails.items():
        print(f"\n[{models[mkey].name}]")
        for p in picks:
            print(f"  - {p['qid']} ({p['category']}): \"{p['query']}\"  P@10={p['P@10']:.2f}  AP={p['AP']:.2f}")
            print(f"      relevant={p['n_relevant']}, top-5 titles:")
            for t, rel in zip(p["top5_titles"], p["top5_relevant_flags"]):
                mark = "✓" if rel else "✗"
                print(f"        {mark} {t[:90]}")

    # Persist artifacts
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    serializable = []
    for qr in results:
        serializable.append({
            "qid": qr.qid, "category": qr.category, "query": qr.query,
            "description": qr.description, "challenge": qr.challenge,
            "n_relevant": qr.n_relevant, "per_model": qr.per_model,
        })
    with open(os.path.join(out_dir, "per_query_results.json"), "w") as f:
        json.dump(serializable, f, indent=2)

    with open(os.path.join(out_dir, "failure_cases.json"), "w") as f:
        json.dump(fails, f, indent=2)

    with open(os.path.join(out_dir, "relevance_sizes.json"), "w") as f:
        json.dump({qid: len(rs) for qid, rs in qrels.items()}, f, indent=2)

    print(f"\nArtifacts written to {out_dir}/")


if __name__ == "__main__":
    main()
