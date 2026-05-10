from __future__ import annotations

import re
from typing import List

from nltk.stem import PorterStemmer

#stop words
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "couldn", "did", "didn", "do",
    "does", "doesn", "doing", "don", "down", "during", "each", "few", "for", "from",
    "further", "had", "hadn", "has", "hasn", "have", "haven", "having", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in",
    "into", "is", "isn", "it", "its", "itself", "just", "ll", "m", "ma", "me",
    "might", "mightn", "more", "most", "must", "mustn", "my", "myself", "needn",
    "no", "nor", "not", "now", "o", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "ourselves", "out", "over", "own", "re", "s", "same",
    "shan", "she", "should", "shouldn", "so", "some", "such", "t", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up", "ve",
    "very", "was", "wasn", "we", "were", "weren", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "won", "would", "wouldn", "y",
    "you", "your", "yours", "yourself", "yourselves",
}

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_STEMMER = PorterStemmer()


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2]


def remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in STOPWORDS]


def stem(tokens: List[str]) -> List[str]:
    return [_STEMMER.stem(t) for t in tokens]


def preprocess(text: str, do_stem: bool = True, do_remove_stop: bool = True) -> List[str]:
    toks = tokenize(text)
    if do_remove_stop:
        toks = remove_stopwords(toks)
    if do_stem:
        toks = stem(toks)
    return toks


def preprocess_keep_phrases(text: str) -> List[str]:
    return tokenize(text)
