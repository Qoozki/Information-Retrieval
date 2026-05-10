from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from preprocess import preprocess


# Document & result containers
@dataclass
class Document:
    doc_id: int
    title: str
    text: str
    link: str
    type: str
    theme: str

    @property
    def combined(self) -> str:
        """Title is repeated 3x to give it more weight (a standard IR trick)."""
        t = self.title.strip()
        return f"{t}. {t}. {t}. {self.text}"


@dataclass
class SearchResult:
    doc_id: int
    title: str
    snippet: str
    link: str
    score: float
    rank: int
    theme: str = ""
    type: str = ""


def _make_snippet(text: str, query_terms: Sequence[str], length: int = 200) -> str:
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    lower = text.lower()
    best_pos = -1
    for term in query_terms:
        if not term:
            continue
        pos = lower.find(term.lower())
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos
    if best_pos == -1:
        return (text[:length] + "…") if len(text) > length else text
    start = max(0, best_pos - length // 4)
    end = min(len(text), start + length)
    snippet = text[start:end]
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet


# Corpus loader
def load_corpus(path: str) -> List[Document]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    docs: List[Document] = []
    for i, r in enumerate(raw):
        docs.append(Document(
            doc_id=i,
            title=r.get("title", "").strip(),
            text=r.get("text", "").strip(),
            link=r.get("link", "").strip(),
            type=r.get("type", "").strip(),
            theme=r.get("theme", "").strip(),
        ))
    return docs


# Phrase boost — applied uniformly across all three models
def apply_phrase_boost(scores: np.ndarray,
                       docs: List[Document],
                       phrases: Sequence[str],
                       boost: float = 0.5) -> np.ndarray:
    """For each document, multiply its score by (1 + boost * #phrases_present).
    Phrase membership uses raw lower-cased substring matching on title+text.
    A boost of 0.5 means a doc with 1 phrase gets 1.5x its score, 2 phrases 2x, etc."""
    if not phrases:
        return scores
    out = scores.astype(np.float64).copy()
    for i, d in enumerate(docs):
        hay = (d.title + " " + d.text).lower()
        hits = sum(1 for p in phrases if p and p in hay)
        if hits:
            out[i] = out[i] * (1.0 + boost * hits)
    return out


# Model 1: Vector Space Model
class VSMModel:
    name = "VSM (TF-IDF + Cosine)"

    def __init__(self, docs: List[Document]):
        self.docs = docs
        self.vectorizer = TfidfVectorizer(
            tokenizer=preprocess,
            lowercase=False,
            token_pattern=None,
            min_df=1,
            max_df=0.95,
            norm="l2",
            sublinear_tf=True,
        )
        corpus_texts = [d.combined for d in docs]
        self.matrix = self.vectorizer.fit_transform(corpus_texts)
        self.matrix = normalize(self.matrix, norm="l2", copy=False)

    def search(self, query_text: str, phrases: Optional[Sequence[str]] = None,
               top_k: int = 10) -> List[SearchResult]:
        qv = self.vectorizer.transform([query_text])
        qv = normalize(qv, norm="l2", copy=False)
        sims = (self.matrix @ qv.T).toarray().ravel()
        if phrases:
            sims = apply_phrase_boost(sims, self.docs, phrases)
        return self._topk(sims, query_text, phrases or [], top_k)

    def rank_all(self, query_text: str, phrases: Optional[Sequence[str]] = None) -> np.ndarray:
        qv = self.vectorizer.transform([query_text])
        qv = normalize(qv, norm="l2", copy=False)
        sims = (self.matrix @ qv.T).toarray().ravel()
        if phrases:
            sims = apply_phrase_boost(sims, self.docs, phrases)
        return sims

    def _topk(self, scores: np.ndarray, query_text: str,
              phrases: Sequence[str], top_k: int) -> List[SearchResult]:
        order = np.argsort(-scores)[:top_k]
        terms = preprocess(query_text, do_stem=False) + list(phrases)
        results = []
        for rank, idx in enumerate(order, start=1):
            d = self.docs[int(idx)]
            results.append(SearchResult(
                doc_id=d.doc_id, title=d.title,
                snippet=_make_snippet(d.text, terms),
                link=d.link, score=float(scores[idx]), rank=rank,
                theme=d.theme, type=d.type,
            ))
        return results


# Model 2: BM25
class BM25Model:
    name = "BM25 (Okapi)"

    def __init__(self, docs: List[Document], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.tokenized = [preprocess(d.combined) for d in docs]
        self.bm25 = BM25Okapi(self.tokenized, k1=k1, b=b)

    def search(self, query_text: str, phrases: Optional[Sequence[str]] = None,
               top_k: int = 10) -> List[SearchResult]:
        q_tokens = preprocess(query_text)
        if not q_tokens:
            return []
        scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)
        if phrases:
            scores = apply_phrase_boost(scores, self.docs, phrases)
        return self._topk(scores, query_text, phrases or [], top_k)

    def rank_all(self, query_text: str, phrases: Optional[Sequence[str]] = None) -> np.ndarray:
        q_tokens = preprocess(query_text)
        if not q_tokens:
            return np.zeros(len(self.docs))
        scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)
        if phrases:
            scores = apply_phrase_boost(scores, self.docs, phrases)
        return scores

    def _topk(self, scores: np.ndarray, query_text: str,
              phrases: Sequence[str], top_k: int) -> List[SearchResult]:
        order = np.argsort(-scores)[:top_k]
        terms = preprocess(query_text, do_stem=False) + list(phrases)
        results = []
        for rank, idx in enumerate(order, start=1):
            d = self.docs[int(idx)]
            results.append(SearchResult(
                doc_id=d.doc_id, title=d.title,
                snippet=_make_snippet(d.text, terms),
                link=d.link, score=float(scores[idx]), rank=rank,
                theme=d.theme, type=d.type,
            ))
        return results


# Model 3: Embedding-based retrieval (LSI / Latent Semantic Indexing)
class EmbeddingModel:
    name = "Embedding (LSI / SVD-300)"

    def __init__(self, docs: List[Document], n_components: int = 300, random_state: int = 7):
        self.docs = docs
        self.vectorizer = TfidfVectorizer(
            tokenizer=preprocess,
            lowercase=False,
            token_pattern=None,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            norm="l2",
        )
        tfidf = self.vectorizer.fit_transform([d.combined for d in docs])
        max_k = min(tfidf.shape) - 1
        n = min(n_components, max_k) if max_k > 1 else 2
        self.svd = TruncatedSVD(n_components=n, random_state=random_state, n_iter=10)
        dense = self.svd.fit_transform(tfidf)
        self.embeddings = normalize(dense, norm="l2", axis=1, copy=False)
        self.n_components = n

    def _embed(self, text: str) -> np.ndarray:
        v = self.vectorizer.transform([text])
        d = self.svd.transform(v)
        d = normalize(d, norm="l2", axis=1, copy=False)
        return d.ravel()

    def search(self, query_text: str, phrases: Optional[Sequence[str]] = None,
               top_k: int = 10) -> List[SearchResult]:
        qv = self._embed(query_text)
        sims = self.embeddings @ qv
        if phrases:
            sims = apply_phrase_boost(sims, self.docs, phrases)
        return self._topk(sims, query_text, phrases or [], top_k)

    def rank_all(self, query_text: str, phrases: Optional[Sequence[str]] = None) -> np.ndarray:
        qv = self._embed(query_text)
        sims = self.embeddings @ qv
        if phrases:
            sims = apply_phrase_boost(sims, self.docs, phrases)
        return sims

    def _topk(self, scores: np.ndarray, query_text: str,
              phrases: Sequence[str], top_k: int) -> List[SearchResult]:
        order = np.argsort(-scores)[:top_k]
        terms = preprocess(query_text, do_stem=False) + list(phrases)
        results = []
        for rank, idx in enumerate(order, start=1):
            d = self.docs[int(idx)]
            results.append(SearchResult(
                doc_id=d.doc_id, title=d.title,
                snippet=_make_snippet(d.text, terms),
                link=d.link, score=float(scores[idx]), rank=rank,
                theme=d.theme, type=d.type,
            ))
        return results


# Convenience: unified registry
def build_all_models(corpus_path: str):
    docs = load_corpus(corpus_path)
    print(f"[models] Loaded {len(docs)} documents")
    print("[models] Building VSM...")
    vsm = VSMModel(docs)
    print("[models] Building BM25...")
    bm25 = BM25Model(docs)
    print("[models] Building Embedding (LSI)...")
    emb = EmbeddingModel(docs)
    return docs, {"vsm": vsm, "bm25": bm25, "embedding": emb}
