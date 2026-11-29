from __future__ import annotations
import ollama
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from symspellpy import SymSpell, Verbosity
import pkg_resources

# Abbreviation dictionary
ABBREVIATIONS: Dict[str, str] = {
    # AI / ML
    "ai": "artificial intelligence",
    "agi": "artificial general intelligence",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "rl": "reinforcement learning",
    "llm": "large language model",
    "xai": "explainable artificial intelligence",
    "gan": "generative adversarial network",
    "cnn": "convolutional neural network",
    "rnn": "recurrent neural network",
    "lstm": "long short term memory",
    "bert": "bidirectional encoder representations from transformers",
    # Cloud
    "iaas": "infrastructure as a service",
    "paas": "platform as a service",
    "saas": "software as a service",
    "faas": "function as a service",
    "k8s": "kubernetes",
    "aws": "amazon web services",
    "gcp": "google cloud platform",
    "vm": "virtual machine",
    "vpc": "virtual private cloud",
    # IoT / networking
    "iot": "internet of things",
    "iiot": "industrial internet of things",
    "mqtt": "message queuing telemetry transport",
    "coap": "constrained application protocol",
    "rfid": "radio frequency identification",
    "ble": "bluetooth low energy",
    "wsn": "wireless sensor network",
    # Quantum
    "qc": "quantum computing",
    "qkd": "quantum key distribution",
    "qec": "quantum error correction",
    "qaoa": "quantum approximate optimization algorithm",
    "vqe": "variational quantum eigensolver",
    "nisq": "noisy intermediate scale quantum",
    # DevOps / SE
    "ci": "continuous integration",
    "cd": "continuous delivery",
    "cicd": "continuous integration continuous delivery",
    "iac": "infrastructure as code",
    "sre": "site reliability engineering",
    "api": "application programming interface",
    # Blockchain
    "bc": "blockchain",
    "dlt": "distributed ledger technology",
    "nft": "non fungible token",
    "dao": "decentralized autonomous organization",
    "defi": "decentralized finance",
    "pow": "proof of work",
    "pos": "proof of stake",
    # Cybersecurity / Social engineering
    "ddos": "distributed denial of service",
    "dos": "denial of service",
    "mitm": "man in the middle",
    "xss": "cross site scripting",
    "sqli": "sql injection",
    "rce": "remote code execution",
    "apt": "advanced persistent threat",
    "ids": "intrusion detection system",
    "ips": "intrusion prevention system",
    "pii": "personally identifiable information",
    "siem": "security information and event management",
    "mfa": "multi factor authentication",
    "2fa": "two factor authentication",
    "vpn": "virtual private network",
    "tls": "transport layer security",
    "ssl": "secure sockets layer",
    # General
    "ir": "information retrieval",
    "tfidf": "term frequency inverse document frequency",
    "bm25": "best matching 25",
    "vsm": "vector space model",
    "lsi": "latent semantic indexing",
    "lsa": "latent semantic analysis",
}

# Phrase abbreviations
_ABBR_PATTERNS: List[Tuple[re.Pattern, str]] = sorted(
    [
        (re.compile(rf"(?<![A-Za-z0-9]){re.escape(k)}(?![A-Za-z0-9])", flags=re.IGNORECASE), v)
        for k, v in ABBREVIATIONS.items()
    ],
    key=lambda kv: -len(kv[1]),
)

# Spelling correction
_sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
_dict_path = pkg_resources.resource_filename("symspellpy", "frequency_dictionary_en_82_765.txt")
_sym.load_dictionary(_dict_path, term_index=0, count_index=1)


def _is_known(token: str) -> bool:
    t = token.lower()
    if t in ABBREVIATIONS:
        return True
    if len(t) <= 2:
        return True
    if any(ch.isdigit() or ch in "_-" for ch in t):
        return True
    return t in _sym.words


def correct_spelling(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    corrections: List[Tuple[str, str]] = []
    out: List[str] = []
    for tok in re.findall(r"\w+|\W+", text):
        if not tok.strip() or not tok[0].isalpha():
            out.append(tok)
            continue
        if _is_known(tok):
            out.append(tok)
            continue
        suggestions = _sym.lookup(tok.lower(), Verbosity.CLOSEST,
                                   max_edit_distance=2, transfer_casing=False)
        if suggestions and suggestions[0].term != tok.lower():
            out.append(suggestions[0].term)
            corrections.append((tok, suggestions[0].term))
        else:
            out.append(tok)
    return "".join(out), corrections

# keeps the word before abbriviation and after (eg. Ai -> Ai Artificial Intelligence) 
def expand_abbreviations(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    expansions: List[Tuple[str, str]] = []
    new_text = text
    for pat, expansion in _ABBR_PATTERNS:
        def _sub(m, _exp=expansion):
            expansions.append((m.group(0), _exp))
            return f"{m.group(0)} {_exp}"
        new_text = pat.sub(_sub, new_text)
    seen = set()
    uniq: List[Tuple[str, str]] = []
    for orig, exp in expansions:
        key = (orig.lower(), exp)
        if key not in seen:
            uniq.append((orig, exp))
            seen.add(key)
    return new_text, uniq


# Phrase extraction
_PHRASE_RE = re.compile(r'"([^"]+)"')


def extract_phrases(text: str) -> Tuple[str, List[str]]:
    phrases = [m.group(1).strip().lower() for m in _PHRASE_RE.finditer(text) if m.group(1).strip()]
    cleaned = _PHRASE_RE.sub(lambda m: m.group(1), text)  # keep words, drop quotes
    return cleaned, phrases


# explain what proccessed query did
@dataclass
class ProcessedQuery:
    original: str
    corrected: str
    expanded: str
    phrases: List[str]
    spelling_corrections: List[Tuple[str, str]] = field(default_factory=list)
    abbreviation_expansions: List[Tuple[str, str]] = field(default_factory=list)

    def display_notes(self) -> List[str]:
        notes: List[str] = []
        if self.spelling_corrections:
            parts = ", ".join(f"'{a}' → '{b}'" for a, b in self.spelling_corrections)
            notes.append(f"Spelling: {parts}")
        if self.abbreviation_expansions:
            parts = ", ".join(f"'{a}' → '{b}'" for a, b in self.abbreviation_expansions)
            notes.append(f"Expanded: {parts}")
        if self.phrases:
            parts = ", ".join(f'"{p}"' for p in self.phrases)
            notes.append(f"Phrase boost on: {parts}")
        return notes

def display_notes(self) -> List[str]:
    notes: List[str] = []
    if self.spelling_corrections:
        parts = ", ".join(f"'{a}' → '{b}'" for a, b in self.spelling_corrections)
        notes.append(f"Spelling: {parts}")
    if self.abbreviation_expansions:
        parts = ", ".join(f"'{a}' → '{b}'" for a, b in self.abbreviation_expansions)
        notes.append(f"Expanded: {parts}")
    if self.phrases:
        parts = ", ".join(f'"{p}"' for p in self.phrases)
        notes.append(f"Phrase boost on: {parts}")
    return notes

def llm_query_expand(query: str) -> str:
    prompt = f"Provide 3 highly relevant synonymous keywords for the search query: '{query}'. Output ONLY the keywords separated by spaces. No intro text."
    try:
        response = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': prompt}])
        return response['message']['content'].strip()
    except Exception as e:
        print(f"[LLM Error] Expansion failed: {e}")
        return ""

def process_query(text: str, do_spell: bool = True, do_expand: bool = True) -> ProcessedQuery:
    original = text
    phrase_free_text, phrases = extract_phrases(text)

    if do_spell:
        corrected, sp_corrections = correct_spelling(phrase_free_text)
    else:
        corrected, sp_corrections = phrase_free_text, []

    if do_expand:
        expanded, ab_expansions = expand_abbreviations(corrected)
        # --- NEW LLM INTEGRATION ---
        llm_keywords = llm_query_expand(phrase_free_text)
        if llm_keywords:
            expanded = expanded + " " + llm_keywords
    else:
        expanded, ab_expansions = corrected, []

    if phrases:
        expanded = expanded + " " + " ".join(phrases)

    return ProcessedQuery(
        original=original,
        corrected=corrected,
        expanded=expanded.lower(),
        phrases=phrases,
        spelling_corrections=sp_corrections,
        abbreviation_expansions=ab_expansions,
    )
