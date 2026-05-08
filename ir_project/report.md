# Retrieva — Retrieval System & Experimental Framework

A coursework project that designs and experimentally evaluates an information
retrieval system under realistic conditions: three retrieval models, four
query-handling features, a 564-document corpus, and a 20-query benchmark
spanning four difficulty categories.

---

## 1. System overview

### 1.1 Corpus

The corpus is the 564-document collection provided in `final_corpus.json`,
spanning **eight technical themes**: Artificial Intelligence (61), Social
Engineering (67), Cybersecurity (74), Blockchain (70), Cloud Computing (74),
Internet of Things (73), Quantum Computing (73), DevOps (72). Document types:
Research Abstract (399), Technical Blog (99), GitHub README (58), Wikipedia
Article (8). Each document carries `title`, `text`, `link`, `type`, and
`theme` fields.

A small but useful quirk: a handful of "Cloud Computing" theme documents are
in fact about *atmospheric clouds* at CERN's CLOUD experiment — these are
deliberately exploited by the ambiguous-query test set.

### 1.2 Architecture

The system is split into clean modules so each concern can be tested in
isolation:

| File | Responsibility |
|---|---|
| `preprocess.py` | Lower-casing, regex tokenisation, English stopword removal, Porter stemming |
| `query_handler.py` | Spelling correction, abbreviation expansion, phrase extraction, case folding |
| `models.py` | VSM, BM25, and Embedding (LSI) models with a unified `search()` interface |
| `evaluation.py` | 20-query benchmark, gold relevance judgments, P@10 / Recall / MAP / failure cases |
| `app.py` + templates | Flask GUI (search box, model dropdown, top-10 view, evaluation dashboard) |

### 1.3 Retrieval models

**VSM (TF-IDF + cosine).** Term-frequency vectors with sublinear scaling
(`tf' = 1 + log tf`), inverse document frequency, L2 normalisation. Cosine
similarity reduces to a dot product after normalisation. Built on
`sklearn.feature_extraction.text.TfidfVectorizer`. Tokens come from the same
preprocessing pipeline used everywhere else (Porter stemmer, English
stopwords, `min_df = 1`, `max_df = 0.95`). The document title is
concatenated three times before vectorisation so its terms get higher weight
— a standard, well-known trick.

**BM25 (Okapi).** Probabilistic ranking with the canonical Okapi formula,
`k₁ = 1.5`, `b = 0.75`, using the `rank_bm25` package. BM25 saturates term
frequency (so a document repeating "blockchain" 50 times doesn't score 50×
higher than one that says it once) and normalises by document length. These
two properties matter on this corpus because document lengths vary by an
order of magnitude (short README snippets vs full Wikipedia articles).

**Embedding (LSI / SVD-300).** A TF-IDF matrix is projected to a 300-dim
semantic subspace via Truncated SVD, and queries are compared in that subspace
with cosine similarity. Latent Semantic Indexing (Deerwester et al., 1990) is
a textbook embedding method that captures synonymy and polysemy by exposing
latent topics. It was chosen over a neural sentence encoder for two reasons:
(a) the runtime environment cannot reach external model hubs, and (b) LSI
provides a *meaningful* contrast with the lexical models — it can match
queries to documents that share zero surface tokens. With `n_components = 300`,
roughly 80 % of the variance is preserved on this corpus.

### 1.4 Query handling

All four required features are implemented and visible in the GUI banner.

1. **Spelling correction** — SymSpell's symmetric-delete algorithm with
   maximum edit distance 2 and the bundled 82 k-word English frequency
   dictionary. The corrector skips tokens that contain digits, are part of
   the abbreviation table, or are already in-vocabulary.

2. **Abbreviation expansion** — A curated dictionary of ~70 acronyms covering
   all eight themes (AI, ML, NLP, IoT, MQTT, K8s, QKD, DDoS, MFA, etc.).
   Expansion is *additive*: the original token is preserved and the
   expansion is appended (`AI in healthcare` → `AI artificial intelligence
   in healthcare`) so retrieval still matches both the abbreviation and its
   long form.

3. **Case insensitivity** — All text is lower-cased before tokenisation and
   comparison; the abbreviation patterns are case-insensitive regexes.

4. **Phrase matching** — Quoted segments (`"smart contract"`) are extracted
   first (so the spell-corrector can't mangle them), then a multiplicative
   phrase boost (1 + 0.5 × #phrases-found) is applied to documents that
   contain each phrase as a literal substring. This is applied identically
   across all three models.

The pipeline runs in this order: **extract phrases → spell-correct →
expand abbreviations → lower-case → re-attach phrases**.

### 1.5 Snippet generation

The result snippet is centred on the first occurrence of any query term and
truncated to ~200 characters with leading/trailing ellipses. If no query
term appears in the body, the first 200 characters are shown.

---

## 2. Query design (experimental setup)

20 queries divided into four categories of five queries each. Every query
has at least 20 documents in its relevance set.

Relevance is encoded **declaratively** in `evaluation.py` (predicates like
"contains keyword X *and* belongs to theme Y"), not as hard-coded doc-id
lists. This makes the gold standard reproducible and auditable.

### 2.1 Keyword queries

| QID | Query | \|R\| | Why it's challenging |
|---|---|---|---|
| K1 | `smart contract blockchain` | 29 | Both "smart" and "contract" are common English words; lexical models can drift toward any blockchain document. |
| K2 | `kubernetes docker container` | 26 | Many docs mention these tools in passing inside long awesome-list READMEs without them being the topic — title weighting matters. |
| K3 | `intrusion detection system` | 20 | "system" is stopword-frequent; the model must rely on the rarer bigram "intrusion detection" / "anomaly detection". |
| K4 | `phishing social engineering` | 25 | Two-term query; the Social-Engineering theme has many awesome-list docs that name-drop the topic — title/topic weighting matters more than raw frequency. |
| K5 | `deep learning` | 34 | Strong bigram signal but "learning" alone is among the most frequent tokens in the corpus, and Porter stems "deep" + "learn" oddly. |

### 2.2 Natural-language queries

| QID | Query | \|R\| | Why it's challenging |
|---|---|---|---|
| N1 | "How does explainable AI help users trust intelligent systems?" | 33 | Function words ("how", "does", "help") dominate; relevant docs use diverse vocabulary (XAI, interpretable, transparency, explainability). |
| N2 | "What are the main challenges of cloud computing security?" | 27 | Long question with filler words; legitimate hits use diverse vocabulary (privacy, trust, threats, confidential, untrusted). |
| N3 | "How is machine learning used in cybersecurity for malware detection?" | 22 | Three-domain intersection (ML × cyber × malware); each term is frequent on its own — risk of topic drift. |
| N4 | "Why is continuous integration important for modern software teams?" | 54 | "Continuous integration" is a multi-word concept that the corpus also expresses as CI, CD, CI/CD, pipeline. |
| N5 | "Can blockchain technology improve supply chain management?" | 26 | Specific intersection (blockchain × supply chain); long function-word tail. |

### 2.3 Ambiguous queries

| QID | Query | \|R\| | Why it's challenging |
|---|---|---|---|
| A1 | `cloud security` | 27 | "Cloud" is genuinely polysemous in this corpus — atmospheric-cloud CERN papers live in the Cloud-Computing theme as false positives. |
| A2 | `python` | 64 | Single token; programming language vs. snake. Almost no discrimination signal. |
| A3 | `mining` | 21 | Genuinely polysemous: cryptocurrency mining vs. data/graph/text mining, sitting in two different themes. |
| A4 | `agent` | 40 | Multiple senses: AI agent, software agent, autonomous agent, threat agent. |
| A5 | `network` | 77 | Extreme polysemy: computer network, neural network, social network, sensor network. The relevance rule excludes the neural-network and pure-social-network senses. |

### 2.4 Noisy / typo-heavy queries

| QID | Query | \|R\| | Why it's challenging |
|---|---|---|---|
| T1 | `machne lerning algoritms` | 81 | Three misspellings of "machine learning algorithms"; without correction there's no exact-match signal. |
| T2 | `quntum cmputing` | 68 | Letters dropped from both words; edit distance 1 each. |
| T3 | `block chian smrt contractz` | 28 | Word-boundary error ("blockchain" split as "block chian") + transpositions + trailing 'z'. |
| T4 | `cybersec atacks IOT devises` | 30 | Mixed case + abbreviation expansion (IOT) + spell-correction (atacks) — and "devises" is itself an English word, exposing a known failure mode of context-free correctors. |
| T5 | `DEvOps pipline kubernates` | 38 | Mixed case + two typos in a multi-word query. |

---

## 3. Evaluation metrics

For each query *q* with relevance set *R(q)* and ranked list *L(q)*:

- **Precision@10** — fraction of the top-10 ranked documents that are
  relevant: |L₁₀(q) ∩ R(q)| / 10.
- **Recall@10** — fraction of relevant documents recovered in the top-10:
  |L₁₀(q) ∩ R(q)| / |R(q)|.
- **Average Precision (AP)** — mean of the precision values *at the
  positions where relevant documents are retrieved*, computed over the full
  ranked list of all 564 documents.
- **MAP** — mean of AP across all 20 queries.

All metrics use the gold relevance judgments encoded in `evaluation.py`.
The full per-query JSON is in `results/per_query_results.json`.

---

## 4. Results

### 4.1 Overall

| Model | P@10 | Recall@10 | MAP |
|---|---:|---:|---:|
| VSM (TF-IDF + Cosine) | 0.660 | 0.203 | 0.505 |
| **BM25 (Okapi)** | **0.830** | **0.262** | **0.633** |
| Embedding (LSI / SVD-300) | 0.660 | 0.201 | 0.514 |

**BM25 wins on every metric.** This is the standard finding in IR literature
on short, lexically-clean queries against a heterogeneous topical corpus:
BM25's term-frequency saturation and length normalisation outperform raw
TF-IDF cosine, while LSI's dimensionality reduction loses some of the
specificity needed to rank well at the top of the list.

### 4.2 By query category

| Category | VSM P@10 / R@10 / MAP | BM25 P@10 / R@10 / MAP | LSI P@10 / R@10 / MAP |
|---|---|---|---|
| Keyword | 0.720 / 0.278 / 0.543 | **0.860 / 0.336 / 0.705** | 0.700 / 0.263 / 0.561 |
| Natural language | 0.520 / 0.174 / 0.331 | **0.820 / 0.282 / 0.517** | 0.520 / 0.174 / 0.348 |
| Ambiguous | 0.720 / 0.204 / 0.595 | **0.780 / 0.229 / 0.644** | 0.700 / 0.202 / 0.572 |
| Noisy | 0.680 / 0.154 / 0.551 | **0.860 / 0.200 / 0.666** | 0.720 / 0.163 / 0.576 |

A few patterns are worth flagging:

- **The natural-language gap is dramatic** (BM25 0.82 P@10 vs VSM/LSI 0.52).
  Long questions contain many function words; BM25's IDF down-weights them
  more aggressively than cosine on a sublinear-tf basis.

- **LSI does not beat BM25 anywhere.** It comes closest on ambiguous
  queries, where you might expect semantic projection to disambiguate
  senses, but it can't quite catch up. The corpus is small (564 docs)
  relative to the SVD's 300-dim subspace, so the latent topics are noisy.

- **All three models are surprisingly robust on noisy queries** thanks to
  the spelling-correction layer that runs before scoring — recovery is
  effectively perfect for T1, T2, T3, T5, and only T4 ("devises") trips
  the corrector.

### 4.3 Per-query metrics

Available in full in `results/per_query_results.json` and rendered live on
the `/evaluation` page of the GUI. The most striking per-query patterns:

- BM25 hits **P@10 = 1.00** on K1 (smart contract blockchain), K3 (intrusion
  detection), and several noisy queries — its top 10 are entirely relevant.
- VSM and LSI struggle on **K5 (deep learning)** with P@10 = 0.30, dragged
  down by short awesome-lists that mention "deep learning" once.
- All three models fail on **A5 (network)** — the polysemy is too extreme
  for any single-token retrieval to resolve.
- On **T4** (cybersec atacks IOT devises), all models recover the IoT
  security topic correctly via abbreviation expansion + spelling correction.

---

## 5. Failure-case analysis (per model)

The evaluation harness automatically picks the lowest-P@10 queries per model.
What follows is an interpretation of *why* each failure happens.

### 5.1 VSM — failure on **K5 "deep learning"** (P@10 = 0.30)

```
✓ Deep Learning in Industrial Internet of Things ...
✓ Edge Intelligence: Paving the Last Mile of AI with Edge Computing
✗ QAISim: A Toolkit for Modeling and Simulation of AI in Quantum Cloud
✗ Multi-agent Reinforcement Learning-based In-place Scaling Engine ...
✗ Entangling Disciplines: Causality, Entropy and Time-Travel ...
```

VSM matches the unigrams "deep" and "learn" independently — and "learn" is
extremely frequent in the corpus, so any document containing "learning" or
"learning-based" gets a non-trivial match. Without BM25's term-frequency
saturation, common terms dominate the cosine score. Stemming makes this
worse here because "deep" stems to "deep" and "learning" stems to "learn",
both of which appear in many off-topic contexts (reinforcement learning,
machine-learning toolkits, even time-travel papers that discuss "learning"
peripherally).

A second failure for VSM is **N2 "What are the main challenges of cloud
computing security?"** (P@10 = 0.40). The cosine model retrieves the
keyword-matched docs but its lack of length normalisation (relative to
BM25) lets shorter cloud-computing surveys edge out the actually-on-topic
cloud-security papers.

### 5.2 BM25 — failure on **A5 "network"** (P@10 = 0.40)

```
✗ Multi-layered Social Networks
✓ AWS VPC Networking for Kubernetes
✓ Optimizing Distributed Networking with Big Data Scheduling ...
✗ An Introductory Review of Spiking Neural Network and Artificial NN ...
✗ PiChu: Accelerating Block Broadcasting in Blockchain Networks ...
```

BM25's strength is also its weakness here: it ranks documents by lexical
match, and "network" is genuinely the most-discussed token across social
networks, neural networks, sensor networks, and computer networks. The gold
relevance set explicitly excludes neural-network and pure-social-network
docs, so BM25 surfaces many false positives. No purely lexical model can
disambiguate this query without an external sense classifier.

The second BM25 failure is **K5 "deep learning"** (P@10 = 0.60), the
mirror image of VSM's failure: BM25 still includes some awesome-lists
that mention deep learning peripherally.

### 5.3 LSI — failure on **A5 "network"** (P@10 = 0.30)

```
✗ Quantifying Social Network Dynamics
✗ Label-dependent Feature Extraction in Social Networks ...
✗ Multi-layered Social Networks
✓ Optimizing Distributed Networking with Big Data Scheduling ...
✗ Spiking Neural Network and Artificial Neural Network ...
```

LSI fails *worse* than BM25 on A5 — and the reason is illuminating. The
SVD projection finds latent topics, and "network" co-occurs heavily with
"social network analysis" and "neural network" terms in the corpus, so
the latent dimensions for "network" are biased toward those senses. The
embedding effectively collapses the distinct senses of "network" into a
single dense vector that's *closest* to the largest-volume sense (social
networks), not the user's intended computer-network sense.

LSI's second failure is **N2** (cloud-security challenges, P@10 = 0.40),
where it makes the same mistake as VSM but for a different reason: in the
latent space, "challenges of cloud computing" is geometrically close to
generic cloud-architecture papers, swamping the security-specific ones.

### 5.4 What the failures tell us

A consistent pattern: **all three models fail in the same places — but for
different reasons.**

- VSM fails when high-frequency stems dilute the signal (no saturation).
- BM25 fails when polysemy means lexical overlap doesn't imply relevance.
- LSI fails when the dominant latent sense isn't the user's intended one.

The natural next step would be a query-time *re-ranker* on top of BM25
(e.g. a small cross-encoder on the BM25 top-100). That's outside the scope
of this assignment, but the failure cases show exactly where it would help.

---

## 6. Reproducing the results

```bash
pip install flask numpy scikit-learn rank_bm25 nltk symspellpy
cd ir_project
python evaluation.py            # writes results/*.json
python app.py                   # GUI on http://127.0.0.1:5000
```

`evaluation.py` is deterministic — Truncated SVD uses a fixed
`random_state = 7`. Re-running yields identical numbers.

---

## 7. Limitations & honest caveats

1. **Gold relevance is rule-based, not human-annotated.** Each rule is
   defended in §2 and the rules are conservative (they require both
   keyword *and* theme membership where appropriate), but a human
   annotator would catch edge cases the predicates miss.

2. **The embedding model is LSI, not a transformer.** A pretrained
   sentence-encoder would likely close the gap with BM25 on natural-language
   queries. The runtime environment for this submission cannot download
   one, but the architecture (`models.EmbeddingModel`) is a drop-in
   replacement target.

3. **The corpus is small.** 564 documents is enough to demonstrate the
   methodology and produce stable rankings, but is at the lower end of
   what BM25/LSI are designed for. Some relevance sets are still small
   (K3 = 20, A3 = 21) and individual failures can swing those scores.

4. **The spelling corrector is context-free.** It correctly fixes most
   misspellings but cannot detect *real-word* errors (T4: "devises" is
   left alone because it's a valid English word).

5. **The phrase boost is multiplicative, not a hard filter.** A document
   without the phrase can still be retrieved if it scores highly on the
   bag-of-words component — chosen deliberately so that paraphrases don't
   get hard-locked out.

---

## 8. File index

```
ir_project/
├── README.md                  # quick start
├── report.md                  # this document
├── data/corpus.json           # 564-document corpus
├── preprocess.py              # tokenization + stemming
├── query_handler.py           # spell + abbr + phrase + case
├── models.py                  # VSM, BM25, LSI
├── evaluation.py              # 20 queries, gold qrels, metrics
├── app.py                     # Flask GUI
├── templates/index.html       # search page
├── templates/evaluation.html  # results dashboard
├── static/style.css           # scholarly aesthetic
├── static/app.js              # search interactions
└── results/
    ├── summary.json
    ├── per_query_results.json
    ├── failure_cases.json
    └── relevance_sizes.json
```
