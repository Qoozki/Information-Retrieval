"""
llm_augment.py — Milestone 3 LLM Augmentation Strategies
Two strategies implemented:
  1. Query Rewriting   — sends the raw query to the LLM and gets a cleaner version
  2. Result Summarization — after retrieval, summarises the top-10 documents

Uses the Anthropic Messages API (claude-sonnet-4-20250514).
Falls back gracefully when the API is unavailable.
"""
from __future__ import annotations

import json
import os
import textwrap
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests

_API_URL = "https://api.anthropic.com/v1/messages"
_MODEL   = "claude-sonnet-4-20250514"
_HEADERS = {
    "Content-Type": "application/json",
    "anthropic-version": "2023-06-01",
}


def _call(system: str, user: str, max_tokens: int = 300) -> str:
    """Low-level wrapper around the Anthropic Messages endpoint."""
    body = {
        "model": _MODEL,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }
    try:
        r = requests.post(_API_URL, headers=_HEADERS, json=body, timeout=15)
        r.raise_for_status()
        data = r.json()
        return data["content"][0]["text"].strip()
    except Exception as exc:
        print(f"[LLM] API call failed: {exc}")
        return ""


# ── Strategy 1: Query Rewriting ───────────────────────────────────────────────

_REWRITE_SYS = textwrap.dedent("""
    You are an expert information-retrieval query optimizer.
    Given a raw user query (which may be conversational, noisy, or abbreviated),
    rewrite it as a concise, keyword-rich search query that will improve recall
    and precision in a document retrieval system.

    Rules:
    - Return ONLY the rewritten query — no explanation, no quotes, no punctuation
      other than what is part of the query itself.
    - Keep the query short (≤ 15 words).
    - Preserve intent; do not add topics not implied by the original.
    - Expand known abbreviations and fix obvious typos.
""").strip()


@dataclass
class RewriteResult:
    original: str
    rewritten: str
    changed: bool

    @property
    def effective(self) -> str:
        return self.rewritten if self.changed else self.original


def rewrite_query(query: str) -> RewriteResult:
    """Strategy 1 — returns a cleaner, more retrieval-friendly query."""
    rewritten = _call(_REWRITE_SYS, query, max_tokens=60)
    if not rewritten:
        return RewriteResult(original=query, rewritten=query, changed=False)
    changed = rewritten.lower().strip() != query.lower().strip()
    return RewriteResult(original=query, rewritten=rewritten, changed=changed)


# ── Strategy 2: Result Summarization ─────────────────────────────────────────

_SUMMARISE_SYS = textwrap.dedent("""
    You are a concise research assistant. You are given a user query and a list
    of retrieved document titles + short snippets from a specialised corpus.

    Write a 2–3 sentence summary that:
    - Directly answers what the query is about based on the retrieved documents.
    - Mentions 2–3 specific sub-themes or findings visible in the results.
    - Ends with a note if the results seem only partially relevant.

    Do NOT start with "Based on" or "The documents". Start with an active sentence.
    Return ONLY the summary paragraph.
""").strip()


@dataclass
class SummaryResult:
    query: str
    summary: str
    source_count: int


def summarise_results(query: str, results: List[Dict[str, Any]]) -> SummaryResult:
    """Strategy 2 — generates a short summary of the retrieved documents."""
    if not results:
        return SummaryResult(query=query, summary="No documents were retrieved.", source_count=0)

    doc_lines = []
    for i, r in enumerate(results[:10], start=1):
        title   = r.get("title", "")
        snippet = r.get("snippet", "")[:200]
        doc_lines.append(f"{i}. {title}\n   {snippet}")

    context = "\n\n".join(doc_lines)
    user_msg = f"Query: {query}\n\nRetrieved documents:\n{context}"

    summary = _call(_SUMMARISE_SYS, user_msg, max_tokens=200)
    if not summary:
        summary = "AI summary temporarily unavailable."

    return SummaryResult(query=query, summary=summary, source_count=len(results))


# ── Convenience: combined augmentation ───────────────────────────────────────

@dataclass
class AugmentedResult:
    rewrite: RewriteResult
    summary: Optional[SummaryResult] = None


def augment_query(query: str) -> RewriteResult:
    """Run only Strategy 1 before retrieval."""
    return rewrite_query(query)


def augment_results(query: str, results: List[Dict[str, Any]]) -> SummaryResult:
    """Run only Strategy 2 after retrieval."""
    return summarise_results(query, results)
